#!/usr/bin/env python3
"""Summarize the locked M1914 broad3 exact-BMP transfer."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prepare_m1914_granite_transfer_surfaces import DATASETS


SCHEMA = "m1914_granite_fixed_support_transfer_native_summary_v1"
HEAD_METRICS = ("ndcg_at_10", "map_at_100", "mrr_at_20")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def delta(
    parent: Mapping[str, float],
    calibrated: Mapping[str, float],
) -> dict[str, float]:
    return {key: float(calibrated[key] - parent[key]) for key in parent}


def macro(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def load_native(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "m1660_official_bmp_engine_v1":
        raise ValueError(f"invalid M1914 native summary: {path}")
    return payload


def transfer_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    parent_macro = macro([row["parent_quality"] for row in rows])
    calibrated_macro = macro([row["calibrated_quality"] for row in rows])
    macro_delta = delta(parent_macro, calibrated_macro)
    head_improvements = sum(macro_delta[metric] > 0.0 for metric in HEAD_METRICS)
    severe_head_harm = []
    for row in rows:
        harmed = [
            metric for metric in HEAD_METRICS if row["delta"][metric] < -0.001
        ]
        if len(harmed) >= 2:
            severe_head_harm.append(
                {"dataset": row["dataset"], "metrics": harmed}
            )
    exact = all(
        row[mode]["exactness"]["strict_boundary_match_ratio"] == 1.0
        and row[mode]["exactness"]["returned_score_match_ratio"] == 1.0
        for row in rows
        for mode in ("parent", "calibrated")
    )
    latency_safe = all(
        row["calibrated"]["latency"]["bmp"]["p95_ms"]
        <= 1.02 * row["parent"]["latency"]["bmp"]["p95_ms"]
        for row in rows
    )
    index_safe = all(
        row["calibrated"]["index"]["bytes"]
        <= 1.02 * row["parent"]["index"]["bytes"]
        for row in rows
    )
    checks = {
        "at_least_two_head_macro_improvements": head_improvements >= 2,
        "macro_recall_floor": macro_delta["recall_at_100"] >= -0.002,
        "row_recall_floor": all(
            row["delta"]["recall_at_100"] >= -0.005 for row in rows
        ),
        "no_severe_row_head_harm": not severe_head_harm,
        "exactness": exact,
        "latency_safe": latency_safe,
        "index_safe": index_safe,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "head_macro_improvements": head_improvements,
        "severe_head_harm": severe_head_harm,
        "parent_macro": parent_macro,
        "calibrated_macro": calibrated_macro,
        "macro_delta": macro_delta,
    }


def write_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# M1914 Granite Fixed-Support Broad3 Native Transfer",
        "",
        f"Decision: **{payload['decision']}**",
        "",
        "| Dataset | Mode | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | p95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["rows"]:
        for mode in ("parent", "calibrated"):
            native = row[mode]
            quality = native["quality"]["official_bmp"]
            lines.append(
                f"| {row['dataset']} | {mode} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{native['latency']['bmp']['p95_ms']:.3f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    surface_summary = json.loads(
        (args.surface_root / "summary.json").read_text(encoding="utf-8")
    )
    rows = []
    for dataset in DATASETS:
        parent = load_native(
            args.native_root / dataset / "parent" / "summary.json"
        )
        calibrated = load_native(
            args.native_root / dataset / "calibrated" / "summary.json"
        )
        parent_quality = parent["quality"]["official_bmp"]
        calibrated_quality = calibrated["quality"]["official_bmp"]
        rows.append(
            {
                "dataset": dataset,
                "parent": parent,
                "calibrated": calibrated,
                "parent_quality": parent_quality,
                "calibrated_quality": calibrated_quality,
                "delta": delta(parent_quality, calibrated_quality),
            }
        )
    gate = transfer_gate(rows)
    decision = (
        "authorize_m1915_fixed_budget_support_audit"
        if gate["pass"]
        else "stop_before_support_reallocation"
    )
    payload = {
        "schema": SCHEMA,
        "decision": decision,
        "surface_summary": str(args.surface_root / "summary.json"),
        "calibration": surface_summary["calibration"],
        "rows": rows,
        "gate": gate,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(payload, args.output_dir / "summary.md")
    print(json.dumps({"decision": decision, "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
