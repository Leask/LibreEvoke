#!/usr/bin/env python3
"""Train paper-shaped TopK SAEs on the frozen M1911 activation cache."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

SCHEMA = "m1911_nomic_latent_terms_sae_v1"
CACHE_SCHEMA = "m1911_nomic_activation_cache_v1"
RESUME_SCHEMA = "m1911_nomic_latent_terms_sae_resume_v1"
DEFAULT_SEEDS = "1911,1912,1913,1914,1915"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--latent-dims", type=int, default=32_768)
    parser.add_argument("--active-k", type=int, default=16)
    parser.add_argument("--aux-k", type=int, default=512)
    parser.add_argument("--aux-coefficient", type=float, default=1.0 / 32.0)
    parser.add_argument("--dead-token-threshold", type=int, default=10_000_000)
    parser.add_argument("--batch-size", type=int, default=4_096)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--validation-batch-size", type=int, default=4_096)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clearml-project", default="II42/M1911")
    parser.add_argument(
        "--clearml-task",
        default="m1911-nomic-latent-terms-topk-sae",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1911-sae] {message}", flush=True)


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def atomic_json_write(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def autocast_context(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class TopKSAE(nn.Module):
    """Gao-style TopK SAE with tied initialization and sparse decoding."""

    def __init__(
        self,
        input_dim: int,
        latent_dims: int,
        active_k: int,
        decoder_bias: torch.Tensor,
    ) -> None:
        super().__init__()
        if not 0 < active_k <= latent_dims:
            raise ValueError("active-k must be in [1, latent-dims]")
        self.input_dim = input_dim
        self.latent_dims = latent_dims
        self.active_k = active_k
        decoder = torch.empty(latent_dims, input_dim)
        nn.init.kaiming_uniform_(decoder, a=math.sqrt(5.0))
        decoder = functional.normalize(decoder, dim=1)
        self.decoder_weight = nn.Parameter(decoder)
        self.encoder_weight = nn.Parameter(decoder.clone())
        self.encoder_bias = nn.Parameter(torch.zeros(latent_dims))
        self.decoder_bias = nn.Parameter(decoder_bias.float().clone())

    def pre_activations(self, inputs: torch.Tensor) -> torch.Tensor:
        centered = inputs - self.decoder_bias
        return functional.linear(
            centered,
            self.encoder_weight,
            self.encoder_bias,
        )

    def select(
        self,
        pre_activations: torch.Tensor,
        *,
        k: int | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = pre_activations
        if mask is not None:
            values = values.masked_fill(~mask.unsqueeze(0), -torch.inf)
        selected_k = min(k or self.active_k, values.shape[1])
        values, indices = torch.topk(values, selected_k, dim=1)
        return functional.relu(values), indices

    def decode_sparse(
        self,
        values: torch.Tensor,
        indices: torch.Tensor,
        *,
        add_bias: bool,
    ) -> torch.Tensor:
        if values.shape != indices.shape or values.ndim != 2:
            raise ValueError("sparse decoder values and indices must be 2D peers")
        decoded: torch.Tensor | None = None
        for offset in range(0, indices.shape[1], self.active_k):
            end = min(offset + self.active_k, indices.shape[1])
            vectors = self.decoder_weight[indices[:, offset:end]]
            contribution = torch.einsum(
                "bk,bkh->bh",
                values[:, offset:end],
                vectors,
            )
            decoded = contribution if decoded is None else decoded + contribution
        if decoded is None:
            raise ValueError("sparse decoder requires at least one active feature")
        return decoded + self.decoder_bias if add_bias else decoded

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.pre_activations(inputs)
        values, indices = self.select(pre)
        reconstruction = self.decode_sparse(values, indices, add_bias=True)
        return reconstruction, values, indices, pre

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.decoder_weight.copy_(functional.normalize(self.decoder_weight, dim=1))


def normalized_mse(
    inputs: torch.Tensor,
    reconstruction: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    error = torch.square(inputs - reconstruction).sum(dim=-1)
    scale = torch.square(inputs - center).sum(dim=-1).clamp_min(1.0e-8)
    return (error / scale).mean()


def aux_loss(
    model: TopKSAE,
    inputs: torch.Tensor,
    reconstruction: torch.Tensor,
    pre_activations: torch.Tensor,
    dead_mask: torch.Tensor,
    aux_k: int,
) -> torch.Tensor:
    dead_count = int(dead_mask.sum())
    if dead_count == 0:
        return inputs.new_zeros(())
    values, indices = model.select(
        pre_activations,
        k=min(aux_k, dead_count),
        mask=dead_mask,
    )
    residual = (inputs - reconstruction).detach()
    prediction = model.decode_sparse(values, indices, add_bias=False)
    numerator = torch.square(residual - prediction).sum(dim=-1)
    denominator = torch.square(residual).sum(dim=-1).clamp_min(1.0e-8)
    loss = (numerator / denominator).mean()
    return loss if torch.isfinite(loss) else inputs.new_zeros(())


def cache_mean(values: np.ndarray, count: int, batch_size: int) -> torch.Tensor:
    total: torch.Tensor | None = None
    seen = 0
    for offset in range(0, count, batch_size):
        batch = torch.from_numpy(
            np.asarray(values[offset : min(offset + batch_size, count)]).copy()
        ).float()
        batch_sum = batch.sum(dim=0, dtype=torch.float64)
        total = batch_sum if total is None else total + batch_sum
        seen += len(batch)
    if total is None or seen == 0:
        raise ValueError("empty activation cache")
    return (total / seen).float()


@torch.no_grad()
def validation_metrics(
    model: TopKSAE,
    values: np.ndarray,
    count: int,
    offsets: Sequence[Mapping[str, int]],
    *,
    center: torch.Tensor,
    batch_size: int,
    device: torch.device,
    never_active: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    center_device = center.to(device)
    losses = []
    cosines = []
    token_usage = torch.zeros(model.latent_dims, dtype=torch.int64)
    for offset in range(0, count, batch_size):
        batch = (
            torch.from_numpy(
                np.asarray(values[offset : min(offset + batch_size, count)]).copy()
            )
            .float()
            .to(device)
        )
        with autocast_context(device):
            reconstruction, active_values, indices, _pre = model(batch)
            validation_loss = normalized_mse(
                batch,
                reconstruction,
                center_device,
            )
        losses.append(float(validation_loss))
        cosines.append(
            float(
                functional.cosine_similarity(
                    batch,
                    reconstruction,
                    dim=-1,
                ).mean()
            )
        )
        used_indices = indices[active_values > 0].cpu().reshape(-1)
        token_usage.scatter_add_(
            0,
            used_indices,
            torch.ones(len(used_indices), dtype=torch.int64),
        )
    document_frequency = torch.zeros(model.latent_dims, dtype=torch.int64)
    document_nonzero = []
    for row in offsets:
        start = int(row["start"])
        end = int(row["end"])
        active: set[int] = set()
        for offset in range(start, end, batch_size):
            batch = (
                torch.from_numpy(
                    np.asarray(values[offset : min(offset + batch_size, end)]).copy()
                )
                .float()
                .to(device)
            )
            with autocast_context(device):
                active_values, indices = model.select(model.pre_activations(batch))
            used_indices = indices[active_values > 0].cpu().reshape(-1)
            active.update(int(item) for item in used_indices)
        if active:
            selected = torch.tensor(sorted(active), dtype=torch.long)
            document_frequency[selected] += 1
        document_nonzero.append(len(active))
    sorted_df = torch.sort(document_frequency, descending=True).values
    document_count = max(len(offsets), 1)
    total_postings = int(document_frequency.sum())
    head_count = max(1, math.ceil(model.latent_dims * 0.01))
    probabilities = token_usage.float() / max(int(token_usage.sum()), 1)
    nonzero_probabilities = probabilities[probabilities > 0]
    entropy = float(-(nonzero_probabilities * nonzero_probabilities.log()).sum())
    return {
        "normalized_mse": statistics.fmean(losses),
        "reconstruction_cosine": statistics.fmean(cosines),
        "validation_active_feature_ratio": float((token_usage > 0).float().mean()),
        "train_never_active_ratio": float(never_active.float().mean()),
        "token_usage_entropy": entropy,
        "document_mean_nonzero": statistics.fmean(document_nonzero),
        "document_max_df_ratio": float(sorted_df[0] / document_count),
        "document_head_1pct_posting_share": float(
            sorted_df[:head_count].sum() / max(total_postings, 1)
        ),
    }


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover
        log(f"ClearML unavailable: {exc}")
        return None


def load_metadata(root: Path) -> dict[str, Any]:
    payload = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if payload.get("schema") != CACHE_SCHEMA:
        raise ValueError(f"invalid M1911 activation cache: {root}")
    return payload


def checkpoint_payload(
    model: TopKSAE,
    *,
    args: argparse.Namespace,
    seed: int,
    metrics: Mapping[str, float],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "seed": seed,
        "config": {
            "latent_dims": args.latent_dims,
            "active_k": args.active_k,
            "aux_k": args.aux_k,
            "aux_coefficient": args.aux_coefficient,
            "dead_token_threshold": args.dead_token_threshold,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "warmup_fraction": args.warmup_fraction,
            "weight_decay": args.weight_decay,
            "model_id": metadata["artifacts"]["model_id"],
            "model_revision": metadata["artifacts"]["model_revision"],
            "code_revision": metadata["artifacts"]["code_revision"],
            "document_prefix": metadata["config"]["document_prefix"],
        },
        "metrics": dict(metrics),
        "state_dict": {
            key: value.detach().cpu().to(torch.bfloat16)
            for key, value in model.state_dict().items()
        },
    }


def resume_identity(
    args: argparse.Namespace,
    metadata: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "latent_dims": args.latent_dims,
        "active_k": args.active_k,
        "aux_k": args.aux_k,
        "aux_coefficient": args.aux_coefficient,
        "dead_token_threshold": args.dead_token_threshold,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "warmup_fraction": args.warmup_fraction,
        "weight_decay": args.weight_decay,
        "smoke": args.smoke,
        "activation_surface": dict(metadata["surface"]),
        "model_revision": metadata["artifacts"]["model_revision"],
        "code_revision": metadata["artifacts"]["code_revision"],
    }


def save_resume(
    path: Path,
    *,
    identity: Mapping[str, Any],
    model: TopKSAE,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    epoch: int,
    batch_index: int,
    tokens_seen: int,
    last_active: torch.Tensor,
    history: Sequence[Mapping[str, Any]],
) -> None:
    atomic_torch_save(
        {
            "schema": RESUME_SCHEMA,
            "identity": dict(identity),
            "step": step,
            "epoch": epoch,
            "batch_index": batch_index,
            "tokens_seen": tokens_seen,
            "last_active": last_active,
            "history": [dict(row) for row in history],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        path,
    )


def load_resume(
    path: Path,
    *,
    identity: Mapping[str, Any],
    model: TopKSAE,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != RESUME_SCHEMA:
        raise ValueError(f"invalid M1911 resume schema: {path}")
    if payload.get("identity") != dict(identity):
        raise ValueError(f"M1911 resume identity mismatch: {path}")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    return payload


def train_seed(
    seed: int,
    train_values: np.ndarray,
    validation_values: np.ndarray,
    metadata: Mapping[str, Any],
    *,
    args: argparse.Namespace,
    center: torch.Tensor,
    device: torch.device,
    task: Any | None,
) -> dict[str, Any]:
    seed_everything(seed)
    train_count = int(metadata["surface"]["train_tokens"])
    validation_count = int(metadata["surface"]["validation_tokens"])
    input_dim = int(metadata["surface"]["hidden_size"])
    model = TopKSAE(
        input_dim,
        args.latent_dims,
        args.active_k,
        center,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(train_count / args.batch_size)
    total_steps = 1_000 if args.smoke else steps_per_epoch * args.epochs
    warmup_steps = max(1, round(total_steps * args.warmup_fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_scale(
            max(step, 1),
            total_steps,
            warmup_steps,
        ),
    )
    identity = resume_identity(args, metadata, seed)
    resume_path = args.output_dir / f"seed-{seed}.resume.pt"
    last_active = torch.zeros(args.latent_dims, dtype=torch.int64)
    center_device = center.to(device)
    tokens_seen = 0
    step = 0
    epoch = 0
    batch_index = 0
    history: list[dict[str, Any]] = []
    if args.resume and resume_path.exists():
        payload = load_resume(
            resume_path,
            identity=identity,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        step = int(payload["step"])
        epoch = int(payload["epoch"])
        batch_index = int(payload["batch_index"])
        tokens_seen = int(payload["tokens_seen"])
        last_active = payload["last_active"].clone()
        history = [dict(row) for row in payload["history"]]
        log(f"resumed seed={seed} step={step}/{total_steps}")
    model.train()
    while step < total_steps:
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(train_count, generator=generator)
        while batch_index < steps_per_epoch:
            if step >= total_steps:
                break
            offset = batch_index * args.batch_size
            indices = order[offset : offset + args.batch_size].numpy()
            batch = (
                torch.from_numpy(np.asarray(train_values[indices]).copy())
                .float()
                .to(device)
            )
            with autocast_context(device):
                reconstruction, active_values, active_indices, pre = model(batch)
                main_loss = normalized_mse(
                    batch,
                    reconstruction,
                    center_device,
                )
                dead_mask = (tokens_seen - last_active >= args.dead_token_threshold).to(
                    device
                )
                auxiliary = aux_loss(
                    model,
                    batch,
                    reconstruction,
                    pre,
                    dead_mask,
                    args.aux_k,
                )
                loss = main_loss + args.aux_coefficient * auxiliary
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss seed={seed} step={step + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            model.normalize_decoder()
            step += 1
            batch_index += 1
            tokens_seen += len(batch)
            used = torch.unique(active_indices[active_values > 0].detach().cpu())
            last_active[used] = tokens_seen
            if task is not None:
                logger = task.get_logger()
                logger.report_scalar(
                    f"seed_{seed}",
                    "loss",
                    float(loss.detach()),
                    step,
                )
                logger.report_scalar(
                    f"seed_{seed}",
                    "aux_loss",
                    float(auxiliary.detach()),
                    step,
                )
            if step % args.checkpoint_every == 0 or step == total_steps:
                row = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "main_loss": float(main_loss.detach()),
                    "aux_loss": float(auxiliary.detach()),
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    "tokens_seen": tokens_seen,
                    "dead_feature_ratio": float(
                        (tokens_seen - last_active >= args.dead_token_threshold)
                        .float()
                        .mean()
                    ),
                }
                history.append(row)
                log(
                    f"seed={seed} step={step}/{total_steps} "
                    f"loss={row['loss']:.6f} dead={row['dead_feature_ratio']:.6f}"
                )
                next_epoch = epoch
                next_batch_index = batch_index
                if next_batch_index >= steps_per_epoch:
                    next_epoch += 1
                    next_batch_index = 0
                save_resume(
                    resume_path,
                    identity=identity,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    epoch=next_epoch,
                    batch_index=next_batch_index,
                    tokens_seen=tokens_seen,
                    last_active=last_active,
                    history=history,
                )
        if batch_index >= steps_per_epoch:
            epoch += 1
            batch_index = 0
    never_active = last_active == 0
    metrics = validation_metrics(
        model,
        validation_values,
        validation_count,
        metadata["validation_offsets"],
        center=center_device,
        batch_size=args.validation_batch_size,
        device=device,
        never_active=never_active,
    )
    checkpoint = args.output_dir / f"seed-{seed}.pt"
    atomic_torch_save(
        checkpoint_payload(
            model,
            args=args,
            seed=seed,
            metrics=metrics,
            metadata=metadata,
        ),
        checkpoint,
    )
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "seed": seed,
        "checkpoint": str(checkpoint.resolve()),
        "history": history,
        "validation": metrics,
    }


def selection_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    metrics = row["validation"]
    return (
        float(metrics["normalized_mse"]),
        float(metrics["document_max_df_ratio"]),
        float(metrics["train_never_active_ratio"]),
        -float(metrics["token_usage_entropy"]),
    )


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {args.output_dir}")
        if (args.output_dir / "summary.json").exists():
            log(f"already complete: {args.output_dir / 'summary.json'}")
            return
    else:
        args.output_dir.mkdir(parents=True)
    metadata = load_metadata(args.activation_root)
    train_values = np.load(
        args.activation_root / "train.f16.npy",
        mmap_mode="r",
    )
    validation_values = np.load(
        args.activation_root / "validation.f16.npy",
        mmap_mode="r",
    )
    train_count = int(metadata["surface"]["train_tokens"])
    center = cache_mean(train_values, train_count, args.batch_size)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if args.smoke:
        seeds = seeds[:1]
    if not seeds:
        raise ValueError("at least one seed is required")
    device = torch.device(args.device)
    task = init_clearml(args)
    runs = []
    for seed in seeds:
        run_path = args.output_dir / f"seed-{seed}.json"
        checkpoint = args.output_dir / f"seed-{seed}.pt"
        if args.resume and run_path.exists() and checkpoint.exists():
            run = json.loads(run_path.read_text(encoding="utf-8"))
            if int(run.get("seed", -1)) != seed:
                raise ValueError(f"invalid completed seed record: {run_path}")
            log(f"skip completed seed={seed}")
        else:
            run = train_seed(
                seed,
                train_values,
                validation_values,
                metadata,
                args=args,
                center=center,
                device=device,
                task=task,
            )
            atomic_json_write(run, run_path)
            resume_path = args.output_dir / f"seed-{seed}.resume.pt"
            resume_path.unlink(missing_ok=True)
        runs.append(run)
    selected = min(runs, key=selection_key)
    payload = {
        "schema": SCHEMA,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "inputs": {
            "activation_metadata": file_signature(
                args.activation_root / "metadata.json"
            ),
            "activation_schema": metadata["schema"],
            "activation_surface": metadata["surface"],
        },
        "runs": runs,
        "selected_seed": selected["seed"],
        "selected_checkpoint": selected["checkpoint"],
        "selection_rule": (
            "lexicographic qrels-free: validation normalized MSE, "
            "document maxDF, never-active ratio, negative usage entropy"
        ),
        "retrieval_labels_used": False,
    }
    atomic_json_write(payload, args.output_dir / "summary.json")
    log(
        f"selected seed={payload['selected_seed']} "
        f"checkpoint={payload['selected_checkpoint']}"
    )
    if task is not None:
        task.upload_artifact("summary", artifact_object=payload)
        task.close()


if __name__ == "__main__":
    main()
