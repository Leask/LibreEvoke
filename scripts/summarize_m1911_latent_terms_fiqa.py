#!/usr/bin/env python3
"""Summarize five frozen M1911 FiQA surfaces without reselection."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SCHEMA = "m1911_nomic_latent_terms_fiqa_summary_v1"
PARTIAL_SCHEMA = "m1911_nomic_latent_terms_fiqa_summary_partial_v1"
METRICS = (
    ("NDCG@10", "ndcg_at_10"),
    ("MAP@100", "map_at_100"),
    ("Recall@100", "recall_at_100"),
    ("MRR@20", "mrr_at_20"),
    ("candidate_upper_bound", "candidate_upper_bound"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--surface-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def mean_std(rows: list[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    result = {}
    for label, source_key in METRICS:
        values = [float(row[source_key]) for row in rows]
        result[label] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    return result


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1911 summary staging: {staging}") from exc
        if (
            payload.get("schema") != PARTIAL_SCHEMA
            or payload.get("target") != str(output_dir.resolve())
        ):
            raise RuntimeError(f"invalid M1911 summary marker: {marker}")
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


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        "# M1911 Nomic Latent Terms FiQA",
        "",
        "| Seed | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["runs"]:
        quality = row["quality"]
        lines.append(
            f"| {row['seed']} | {quality['ndcg_at_10']:.6f} | "
            f"{quality['map_at_100']:.6f} | "
            f"{quality['recall_at_100']:.6f} | "
            f"{quality['mrr_at_20']:.6f} | "
            f"{quality['candidate_upper_bound']:.6f} |"
        )
    lines.extend(["", "## Five-Seed Mean And Standard Deviation", ""])
    for metric, values in payload["aggregate"].items():
        lines.append(f"- `{metric}`: `{values['mean']:.6f} ± {values['std']:.6f}`")
    lines.extend(
        [
            "",
            f"Representative seed selected before retrieval: "
            f"`{payload['selected_seed']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    training = json.loads(args.training_summary.read_text(encoding="utf-8"))
    runs = []
    for run in training["runs"]:
        seed = int(run["seed"])
        surface_path = args.surface_root / f"seed-{seed}" / "summary.json"
        surface = json.loads(surface_path.read_text(encoding="utf-8"))
        full = next(row for row in surface["surfaces"] if row["name"] == "full")
        runs.append(
            {
                "seed": seed,
                "checkpoint": run["checkpoint"],
                "surface_summary": str(surface_path.resolve()),
                "quality": full["quality"],
                "documents": full["documents"],
                "queries": full["queries"],
            }
        )
    payload = {
        "schema": SCHEMA,
        "training_summary": str(args.training_summary.resolve()),
        "selected_seed": int(training["selected_seed"]),
        "runs": runs,
        "aggregate": mean_std([row["quality"] for row in runs]),
        "retrieval_used_for_seed_selection": False,
    }
    staging = prepare_staging(args.output_dir)
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "summary.md").write_text(
        render(payload),
        encoding="utf-8",
    )
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)


if __name__ == "__main__":
    main()
