#!/usr/bin/env python3
"""Run the M1905 standard-SPLADE control against the completed M1904 run."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

import train_m1901_paired_sae_splade_canary as base
import train_m1902_sae_splade_depth_confirmation as depth
import train_m1904_sae_splade_full_ramp as full


SCHEMA = "m1905_paired_standard_splade_full_ramp_v1"
PARTIAL_SCHEMA = "m1905_paired_standard_splade_full_ramp_partial_v1"
IR_MILESTONES = full.IR_MILESTONES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--m1903-summary", type=Path, required=True)
    parser.add_argument("--m1904-summary", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=10_000)
    parser.add_argument("--selection-rows", type=int, default=128)
    parser.add_argument("--confirmation-rows", type=int, default=512)
    parser.add_argument("--ir-steps", type=int, default=10_000)
    parser.add_argument("--ir-batch-size", type=int, default=8)
    parser.add_argument("--ir-learning-rate", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ir-warmup-steps", type=int, default=40)
    parser.add_argument("--flops-ramp-steps", type=int, default=6000)
    parser.add_argument("--lambda-query", type=float, default=0.06)
    parser.add_argument("--lambda-document", type=float, default=0.04)
    parser.add_argument("--margin-weight", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--query-max-length", type=int, default=32)
    parser.add_argument("--document-max-length", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1903)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clearml-project", default="II42/M1900")
    parser.add_argument(
        "--clearml-task",
        default="m1905-paired-standard-splade-full-ramp",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1905] {message}", flush=True)


def load_m1904(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != full.SCHEMA:
        raise ValueError(f"not an M1904 summary: {path}")
    return payload


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1905 staging: {staging}") from exc
        if payload.get("schema") != PARTIAL_SCHEMA or payload.get("target") != str(
            output_dir.resolve()
        ):
            raise RuntimeError(f"invalid M1905 staging marker: {marker}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                "schema": PARTIAL_SCHEMA,
                "target": str(output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return staging


def train_full_ramp(
    model: base.StandardSplade,
    tokenizer: Any,
    training_rows: Sequence[Mapping[str, Any]],
    selection_rows: Sequence[Mapping[str, Any]],
    confirmation_rows: Sequence[Mapping[str, Any]],
    reference: Mapping[str, Any],
    schedule: np.ndarray,
    *,
    args: argparse.Namespace,
    checkpoint_dir: Path,
    device: torch.device,
    task: Any | None,
) -> dict[str, Any]:
    selection_baseline = base.evaluate_ir(
        model,
        tokenizer,
        selection_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    confirmation_baseline = base.evaluate_ir(
        model,
        tokenizer,
        confirmation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.ir_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: base.learning_rate_scale(
            max(step, 1),
            steps=args.ir_steps,
            warmup=args.ir_warmup_steps,
        ),
    )
    evaluations: list[dict[str, Any]] = []
    best_key: tuple[float, ...] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_step: int | None = None
    model.train()
    for step in range(1, args.ir_steps + 1):
        batch = [training_rows[int(index)] for index in schedule[step - 1]]
        with base.autocast_context(device):
            queries = base.encode_texts(
                model,
                tokenizer,
                [row["query"] for row in batch],
                device=device,
                max_length=args.query_max_length,
            )
            documents = base.encode_texts(
                model,
                tokenizer,
                [text for row in batch for text in (row["pos"], *row["negs"][:8])],
                device=device,
                max_length=args.document_max_length,
            ).reshape(len(batch), 9, -1)
            student = torch.einsum("bv,bcv->bc", queries, documents)
            teacher = torch.tensor(
                [[row["pos_score"], *row["neg_scores"][:8]] for row in batch],
                dtype=torch.float32,
                device=device,
            )
            kl, margin = base.distillation_losses(student, teacher)
            query_weight = base.flops_weight(
                step,
                target=args.lambda_query,
                ramp_steps=args.flops_ramp_steps,
            )
            document_weight = base.flops_weight(
                step,
                target=args.lambda_document,
                ramp_steps=args.flops_ramp_steps,
            )
            loss = (
                kl
                + args.margin_weight * margin
                + query_weight * base.flops_loss(queries)
                + document_weight
                * base.flops_loss(documents.reshape(-1, documents.shape[-1]))
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite M1905 loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar(
                "standard_splade",
                "loss",
                float(loss.detach()),
                step,
            )
            logger.report_scalar(
                "standard_splade",
                "kl",
                float(kl.detach()),
                step,
            )
            logger.report_scalar(
                "standard_splade",
                "flops_d_weight",
                document_weight,
                step,
            )
        if step not in IR_MILESTONES:
            continue
        metrics = base.evaluate_ir(
            model,
            tokenizer,
            selection_rows,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            batch_size=args.eval_batch_size,
        )
        branch_gate = base.branch_gate(selection_baseline, metrics)
        floor = full.selection_floor(reference["selection"], metrics)
        eligible = bool(branch_gate["pass"] and floor["pass"])
        evaluation = {
            "step": step,
            "metrics": metrics,
            "branch_gate": branch_gate,
            "selection_floor": floor,
            "eligible": eligible,
            "query_flops_weight": query_weight,
            "document_flops_weight": document_weight,
        }
        evaluations.append(evaluation)
        key = full.frontier_key(metrics)
        if eligible and (best_key is None or key > best_key):
            best_key = key
            best_state = full.clone_state(model)
            best_step = step
        log(
            f"step={step} eligible={eligible} "
            f"pair={metrics['pairwise_agreement']:.6f} "
            f"top1={metrics['positive_top1']:.6f} "
            f"kl={metrics['kl']:.6f} "
            f"d_flops={metrics['document_cost']['flops']:.6f} "
            f"d_maxdf={metrics['document_cost']['max_df']:.6f} "
            f"d_weight={document_weight:.6f}"
        )
        model.train()
    if best_state is None or best_step is None:
        return {
            "selection_baseline": selection_baseline,
            "selection_evaluations": evaluations,
            "selected_step": None,
            "confirmation_baseline": confirmation_baseline,
            "confirmation": None,
            "confirmation_gate": None,
        }
    model.load_state_dict(best_state, strict=True)
    confirmation = base.evaluate_ir(
        model,
        tokenizer,
        confirmation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    confirmation_gate = base.branch_gate(
        confirmation_baseline,
        confirmation,
    )
    base.save_checkpoint(
        checkpoint_dir / f"standard_splade_selected_step{best_step}.pt",
        model,
        stage=f"ir_standard_selected_step{best_step}",
    )
    return {
        "selection_baseline": selection_baseline,
        "selection_evaluations": evaluations,
        "selected_step": best_step,
        "confirmation_baseline": confirmation_baseline,
        "confirmation": confirmation,
        "confirmation_gate": confirmation_gate,
    }


def comparison_gate(
    standard: Mapping[str, Any],
    sae: Mapping[str, Any],
    *,
    ramp_steps: int,
) -> dict[str, Any]:
    standard_metrics = standard.get("confirmation")
    sae_metrics = sae.get("confirmation")
    standard_post_ramp = bool(
        standard_metrics is not None
        and int(standard.get("selected_step") or 0) >= ramp_steps
    )
    sae_post_ramp = bool(
        sae_metrics is not None and int(sae.get("selected_step") or 0) >= ramp_steps
    )
    if standard_post_ramp != sae_post_ramp:
        standard_wins = standard_post_ramp
        return {
            "comparable_post_ramp_checkpoints": False,
            "sae_post_ramp_survivor": sae_post_ramp,
            "standard_post_ramp_survivor": standard_post_ramp,
            "sae_specific_progress": not standard_wins,
            "standard_splade_dominates": standard_wins,
            "decision": (
                "standard_splade_only_post_ramp_survivor"
                if standard_wins
                else "sae_only_post_ramp_survivor"
            ),
        }
    if not standard_post_ramp:
        return {
            "comparable_post_ramp_checkpoints": False,
            "sae_post_ramp_survivor": False,
            "standard_post_ramp_survivor": False,
            "sae_specific_progress": False,
            "standard_splade_dominates": False,
            "decision": "inconclusive_missing_post_ramp_checkpoint",
        }
    assert isinstance(standard_metrics, Mapping)
    assert isinstance(sae_metrics, Mapping)

    def dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
        ranking_gain = (
            float(left["pairwise_agreement"])
            >= float(right["pairwise_agreement"]) + 0.005
            or float(left["positive_top1"]) >= float(right["positive_top1"]) + 0.02
        )
        cost_safe = (
            float(left["document_cost"]["max_df"])
            <= float(right["document_cost"]["max_df"]) + 0.02
            and float(left["document_cost"]["mean_nonzero"])
            <= float(right["document_cost"]["mean_nonzero"]) * 1.15
        )
        return ranking_gain and cost_safe

    sae_wins = dominates(sae_metrics, standard_metrics)
    standard_wins = dominates(standard_metrics, sae_metrics)
    if sae_wins and not standard_wins:
        decision = "sae_specific_progress"
    elif standard_wins and not sae_wins:
        decision = "standard_splade_dominates"
    else:
        decision = "inconclusive_non_dominating_frontiers"
    return {
        "comparable_post_ramp_checkpoints": True,
        "sae_post_ramp_survivor": True,
        "standard_post_ramp_survivor": True,
        "sae_specific_progress": sae_wins and not standard_wins,
        "standard_splade_dominates": standard_wins and not sae_wins,
        "decision": decision,
    }


def render(payload: Mapping[str, Any]) -> str:
    comparison = payload["comparison"]
    lines = [
        "# M1905 Paired Standard-SPLADE Full Ramp",
        "",
        f"Decision: **{comparison['decision']}**",
        "",
        "| Step | Eligible | Pairwise | Pos top1 | KL | D nnz | D FLOPS | D maxDF |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for evaluation in payload["standard_branch"]["selection_evaluations"]:
        metrics = evaluation["metrics"]
        lines.append(
            f"| {evaluation['step']} | {evaluation['eligible']} | "
            f"{metrics['pairwise_agreement']:.6f} | "
            f"{metrics['positive_top1']:.6f} | {metrics['kl']:.6f} | "
            f"{metrics['document_cost']['mean_nonzero']:.2f} | "
            f"{metrics['document_cost']['flops']:.6f} | "
            f"{metrics['document_cost']['max_df']:.6f} |"
        )
    lines.extend(
        [
            "",
            f"Selected standard step: `{payload['standard_branch']['selected_step']}`",
            f"Selected SAE step: `{payload['m1904']['branch']['selected_step']}`",
            "",
            "This is a bounded paired mechanism diagnostic, not an official",
            "standard-SPLADE paper reproduction.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_locked_config(args: argparse.Namespace) -> None:
    if args.smoke:
        return
    expected = {
        "train_rows": 10_000,
        "selection_rows": 128,
        "confirmation_rows": 512,
        "ir_steps": 10_000,
        "ir_batch_size": 8,
        "ir_learning_rate": 2.0e-5,
        "weight_decay": 0.01,
        "ir_warmup_steps": 40,
        "flops_ramp_steps": 6000,
        "lambda_query": 0.06,
        "lambda_document": 0.04,
        "margin_weight": 0.05,
        "max_grad_norm": 1.0,
        "query_max_length": 32,
        "document_max_length": 256,
        "eval_batch_size": 2,
        "seed": 1903,
    }
    mismatches = {
        name: (getattr(args, name), value)
        for name, value in expected.items()
        if getattr(args, name) != value
    }
    if mismatches:
        raise ValueError(f"M1905 locked config mismatch: {mismatches}")


def main() -> None:
    args = parse_args()
    validate_locked_config(args)
    staging = prepare_staging(args.output_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = base.resolve_device(args.device)
    task = base.init_clearml(args)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    training_rows = base.load_rows(args.train_data, args.train_rows)
    validation = base.load_rows(
        args.validation_data,
        args.selection_rows + args.confirmation_rows,
    )
    selection_rows, confirmation_rows = depth.split_validation(
        validation,
        selection_rows=args.selection_rows,
        confirmation_rows=args.confirmation_rows,
    )
    reference = full.load_reference(args.m1903_summary)
    m1904 = load_m1904(args.m1904_summary)
    model = base.build_standard_model(args.model_path, device)
    schedule = base.paired_schedule(
        rows=len(training_rows),
        steps=args.ir_steps,
        batch_size=args.ir_batch_size,
        seed=args.seed,
    )
    standard = train_full_ramp(
        model,
        tokenizer,
        training_rows,
        selection_rows,
        confirmation_rows,
        reference,
        schedule,
        args=args,
        checkpoint_dir=staging,
        device=device,
        task=task,
    )
    comparison = comparison_gate(
        standard,
        m1904["branch"],
        ramp_steps=args.flops_ramp_steps,
    )
    payload = {
        "schema": SCHEMA,
        "config": {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "ir_milestones": list(IR_MILESTONES),
        },
        "reference": reference,
        "m1904": m1904,
        "standard_branch": standard,
        "comparison": comparison,
        "retrieval_labels_used": False,
        "paper_fidelity": "bounded_same_surface_control_not_official_64way",
    }
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "summary.md").write_text(
        render(payload),
        encoding="utf-8",
    )
    if task is not None:
        task.upload_artifact("m1905_summary", payload)
        task.close()
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)
    log(f"decision={comparison['decision']}")


if __name__ == "__main__":
    main()
