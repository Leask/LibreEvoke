#!/usr/bin/env python3
"""Train fixed-support Granite impact calibrators for M1914."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

import prepare_m1910_latent_terms_bmp_surface as native
from prepare_m1914_granite_calibration_cache import (
    CANDIDATES_PER_ROW,
    SCHEMA as CACHE_SCHEMA,
)


SCHEMA = "m1914_granite_fixed_support_calibrator_v1"
BRANCHES = ("global_power", "diagonal", "combined")
VOCABULARY_SIZE = 50_265
GAMMA_MIN = 0.5
GAMMA_MAX = 2.0
TERM_LOG_LIMIT = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--margin-weight", type=float, default=0.05)
    parser.add_argument("--term-regularization", type=float, default=1e-4)
    parser.add_argument("--gamma-regularization", type=float, default=1e-3)
    parser.add_argument("--evaluate-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1914)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clearml-project", default="II42/M1914")
    parser.add_argument(
        "--clearml-task",
        default="m1914-granite-fixed-support-calibration",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1914-train] {message}", flush=True)


def inverse_bounded_gamma(value: float) -> float:
    ratio = (value - GAMMA_MIN) / (GAMMA_MAX - GAMMA_MIN)
    return math.log(ratio / (1.0 - ratio))


class FixedSupportCalibrator(nn.Module):
    def __init__(self, branch: str) -> None:
        super().__init__()
        if branch not in BRANCHES:
            raise ValueError(f"unknown M1914 branch: {branch}")
        self.branch = branch
        initial_gamma = inverse_bounded_gamma(1.0)
        if branch in {"global_power", "combined"}:
            self.raw_gamma_query = nn.Parameter(torch.tensor(initial_gamma))
            self.raw_gamma_document = nn.Parameter(torch.tensor(initial_gamma))
        else:
            self.register_buffer("raw_gamma_query", torch.tensor(initial_gamma))
            self.register_buffer("raw_gamma_document", torch.tensor(initial_gamma))
        if branch in {"diagonal", "combined"}:
            self.raw_term_log_scale = nn.Parameter(
                torch.zeros(VOCABULARY_SIZE)
            )
        else:
            self.register_buffer(
                "raw_term_log_scale",
                torch.zeros(VOCABULARY_SIZE),
            )
        self.raw_score_scale = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def bounded_gamma(raw: torch.Tensor) -> torch.Tensor:
        return GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * torch.sigmoid(raw)

    def gamma_query(self) -> torch.Tensor:
        return self.bounded_gamma(self.raw_gamma_query)

    def gamma_document(self) -> torch.Tensor:
        return self.bounded_gamma(self.raw_gamma_document)

    def term_log_scale(self) -> torch.Tensor:
        return TERM_LOG_LIMIT * torch.tanh(self.raw_term_log_scale)

    def score_scale(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.raw_score_scale, -4.0, 4.0))

    def forward(
        self,
        term_ids: torch.Tensor,
        query_values: torch.Tensor,
        document_values: torch.Tensor,
    ) -> torch.Tensor:
        mask = term_ids >= 0
        safe_ids = term_ids.clamp_min(0)
        query = query_values.float().clamp_min(0.0).pow(self.gamma_query())
        document = (
            document_values.float()
            .clamp_min(0.0)
            .pow(self.gamma_document())
        )
        term_scale = torch.exp(self.term_log_scale()[safe_ids])
        contributions = query * document * term_scale * mask
        return contributions.sum(dim=-1) * self.score_scale()

    def regularization(
        self,
        term_ids: torch.Tensor,
        *,
        term_weight: float,
        gamma_weight: float,
    ) -> torch.Tensor:
        result = torch.zeros((), device=term_ids.device)
        if self.branch in {"diagonal", "combined"}:
            touched = term_ids[term_ids >= 0]
            if touched.numel():
                result = result + term_weight * (
                    self.term_log_scale()[touched].square().mean()
                )
        if self.branch in {"global_power", "combined"}:
            result = result + gamma_weight * (
                (self.gamma_query() - 1.0).square()
                + (self.gamma_document() - 1.0).square()
            )
        return result

    def export(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "gamma_query": float(self.gamma_query().detach().cpu()),
            "gamma_document": float(self.gamma_document().detach().cpu()),
            "score_scale": float(self.score_scale().detach().cpu()),
            "term_log_scale": self.term_log_scale().detach().cpu().numpy(),
        }


def load_features(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    payload = np.load(path)
    required = {
        "term_ids",
        "query_values",
        "document_values",
        "teacher_scores",
    }
    if not required.issubset(payload.files):
        raise ValueError(f"invalid M1914 feature cache: {path}")
    if payload["term_ids"].shape[1] != CANDIDATES_PER_ROW:
        raise ValueError(f"invalid M1914 candidate shape: {path}")
    return {
        "term_ids": torch.from_numpy(payload["term_ids"]).to(device),
        "query_values": torch.from_numpy(payload["query_values"]).to(device),
        "document_values": torch.from_numpy(payload["document_values"]).to(
            device
        ),
        "teacher_scores": torch.from_numpy(payload["teacher_scores"]).to(device),
    }


def distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    margin_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kl = functional.kl_div(
        functional.log_softmax(student.float(), dim=-1),
        functional.softmax(teacher.float(), dim=-1),
        reduction="batchmean",
    )
    student_margin = student[:, :1] - student[:, 1:]
    teacher_margin = teacher[:, :1] - teacher[:, 1:]
    margin = functional.mse_loss(student_margin.float(), teacher_margin.float())
    return kl + margin_weight * margin, kl, margin


@torch.inference_mode()
def evaluate(
    model: FixedSupportCalibrator,
    features: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    student = model(
        features["term_ids"],
        features["query_values"],
        features["document_values"],
    )
    teacher = features["teacher_scores"]
    _, kl, margin = distillation_loss(student, teacher, margin_weight=0.05)
    positive_pairwise = (student[:, :1] > student[:, 1:]).float().mean()
    return {
        "positive_pairwise": float(positive_pairwise),
        "teacher_top1_agreement": float(
            (student.argmax(dim=1) == teacher.argmax(dim=1)).float().mean()
        ),
        "positive_top1": float((student.argmax(dim=1) == 0).float().mean()),
        "teacher_kl": float(kl),
        "margin_mse": float(margin),
        "finite": float(torch.isfinite(student).all()),
    }


def eligible(
    metrics: Mapping[str, float],
    baseline: Mapping[str, float],
) -> bool:
    pairwise = metrics["positive_pairwise"]
    teacher_top1 = metrics["teacher_top1_agreement"]
    improves = (
        pairwise > baseline["positive_pairwise"]
        or teacher_top1 > baseline["teacher_top1_agreement"]
    )
    safe = (
        pairwise >= baseline["positive_pairwise"] - 0.005
        and teacher_top1 >= baseline["teacher_top1_agreement"] - 0.005
        and metrics["finite"] == 1.0
    )
    return bool(improves and safe)


def selection_key(metrics: Mapping[str, float]) -> tuple[float, ...]:
    return (
        metrics["positive_pairwise"],
        metrics["teacher_top1_agreement"],
        metrics["positive_top1"],
        -metrics["teacher_kl"],
    )


def training_schedule(rows: int, args: argparse.Namespace) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    batches = []
    while len(batches) < args.steps:
        order = torch.randperm(rows, generator=generator)
        for start in range(0, rows, args.batch_size):
            batch = order[start : start + args.batch_size]
            if len(batch) == args.batch_size:
                batches.append(batch)
                if len(batches) == args.steps:
                    break
    return torch.stack(batches)


def snapshot(model: FixedSupportCalibrator) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def train_branch(
    branch: str,
    train: Mapping[str, torch.Tensor],
    validation: Mapping[str, torch.Tensor],
    baseline: Mapping[str, float],
    schedule: torch.Tensor,
    args: argparse.Namespace,
    task: Any | None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    model = FixedSupportCalibrator(branch).to(args.device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    history = []
    initial = evaluate(model, validation)
    history.append({"step": 0, "eligible": False, **initial})
    best_metrics: dict[str, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_step: int | None = None

    for step, indices in enumerate(schedule, start=1):
        batch_indices = indices.to(args.device)
        term_ids = train["term_ids"][batch_indices]
        student = model(
            term_ids,
            train["query_values"][batch_indices],
            train["document_values"][batch_indices],
        )
        teacher = train["teacher_scores"][batch_indices]
        objective, kl, margin = distillation_loss(
            student,
            teacher,
            args.margin_weight,
        )
        regularization = model.regularization(
            term_ids,
            term_weight=args.term_regularization,
            gamma_weight=args.gamma_regularization,
        )
        loss = objective + regularization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if task is not None and step % 10 == 0:
            logger = task.get_logger()
            logger.report_scalar(branch, "loss", float(loss.detach()), step)
            logger.report_scalar(branch, "kl", float(kl.detach()), step)
            logger.report_scalar(branch, "margin", float(margin.detach()), step)

        if step % args.evaluate_every == 0 or step == args.steps:
            metrics = evaluate(model, validation)
            is_eligible = eligible(metrics, baseline)
            record = {
                "step": step,
                "eligible": is_eligible,
                "gamma_query": float(model.gamma_query().detach().cpu()),
                "gamma_document": float(model.gamma_document().detach().cpu()),
                "score_scale": float(model.score_scale().detach().cpu()),
                **metrics,
            }
            history.append(record)
            log(
                f"branch={branch} step={step} eligible={is_eligible} "
                f"pair={metrics['positive_pairwise']:.4f} "
                f"top1={metrics['teacher_top1_agreement']:.4f} "
                f"positive={metrics['positive_top1']:.4f} "
                f"kl={metrics['teacher_kl']:.4f}"
            )
            if is_eligible and (
                best_metrics is None
                or selection_key(metrics) > selection_key(best_metrics)
            ):
                best_metrics = dict(metrics)
                best_state = snapshot(model)
                best_step = step

    return (
        {
            "branch": branch,
            "history": history,
            "selected_step": best_step,
            "selected_metrics": best_metrics,
        },
        best_state,
    )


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
        task.connect(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            }
        )
        return task
    except Exception as exc:  # pragma: no cover
        log(f"ClearML unavailable: {exc}")
        return None


def write_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# M1914 Granite Fixed-Support Calibration Summary",
        "",
        f"Decision: **{payload['decision']}**",
        "",
        "| Branch | Selected step | Pairwise | Teacher top1 | Positive top1 | KL |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in payload["branches"]:
        metrics = run["selected_metrics"]
        if metrics is None:
            lines.append(f"| {run['branch']} | - | - | - | - | - |")
        else:
            lines.append(
                f"| {run['branch']} | {run['selected_step']} | "
                f"{metrics['positive_pairwise']:.6f} | "
                f"{metrics['teacher_top1_agreement']:.6f} | "
                f"{metrics['positive_top1']:.6f} | "
                f"{metrics['teacher_kl']:.6f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.steps != 1_000 or args.seed != 1914:
        raise ValueError("M1914 step budget and seed are locked")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    metadata = json.loads(
        (args.cache_root / "summary.json").read_text(encoding="utf-8")
    )
    if metadata.get("schema") != CACHE_SCHEMA:
        raise ValueError("invalid M1914 cache metadata")
    device = torch.device(args.device)
    train = load_features(args.cache_root / "train.npz", device)
    validation = load_features(args.cache_root / "validation.npz", device)
    baseline_model = FixedSupportCalibrator("global_power").to(device)
    baseline = evaluate(baseline_model, validation)
    schedule = training_schedule(train["term_ids"].shape[0], args)
    task = init_clearml(args)

    branch_runs = []
    states: dict[str, dict[str, torch.Tensor]] = {}
    for branch in BRANCHES:
        run, state = train_branch(
            branch,
            train,
            validation,
            baseline,
            schedule,
            args,
            task,
        )
        branch_runs.append(run)
        if state is not None:
            states[branch] = state

    eligible_runs = [
        run for run in branch_runs if run["selected_metrics"] is not None
    ]
    selected_run = (
        max(eligible_runs, key=lambda run: selection_key(run["selected_metrics"]))
        if eligible_runs
        else None
    )
    decision = (
        "authorize_complete_fiqa_fixed_support_replay"
        if selected_run is not None
        else "stop_fixed_support_calibration"
    )
    args.output_dir.mkdir(parents=True)
    selected_artifact = None
    if selected_run is not None:
        branch = selected_run["branch"]
        model = FixedSupportCalibrator(branch)
        model.load_state_dict(states[branch])
        exported = model.export()
        selected_artifact = "selected_calibrator.npz"
        np.savez_compressed(
            args.output_dir / selected_artifact,
            branch=np.asarray(exported["branch"]),
            gamma_query=np.asarray(exported["gamma_query"], dtype=np.float32),
            gamma_document=np.asarray(
                exported["gamma_document"],
                dtype=np.float32,
            ),
            score_scale=np.asarray(exported["score_scale"], dtype=np.float32),
            term_log_scale=exported["term_log_scale"].astype(np.float32),
        )

    payload = {
        "schema": SCHEMA,
        "decision": decision,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "inputs": {
            "cache_summary": native.file_signature(
                args.cache_root / "summary.json"
            ),
            "train": native.file_signature(args.cache_root / "train.npz"),
            "validation": native.file_signature(
                args.cache_root / "validation.npz"
            ),
        },
        "baseline": baseline,
        "branches": branch_runs,
        "selected_branch": (
            selected_run["branch"] if selected_run is not None else None
        ),
        "selected_step": (
            selected_run["selected_step"] if selected_run is not None else None
        ),
        "selected_artifact": selected_artifact,
        "fiqa_used": False,
        "support_changed": False,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(payload, args.output_dir / "summary.md")
    if task is not None:
        task.upload_artifact("summary", artifact_object=payload)
        task.close()
    log(f"decision={decision} selected={payload['selected_branch']}")


if __name__ == "__main__":
    main()
