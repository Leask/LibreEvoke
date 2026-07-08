#!/usr/bin/env python3
"""Diagnose P15b lost-hit cases against the accepted P14 package."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


P15B_OUTPUT_ROOT = Path("/home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1")
P15B_RUN_NAME = "qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z"
P15B_VALIDATION_FULL = P15B_OUTPUT_ROOT / f"{P15B_RUN_NAME}_validation_full"
P15B_TEST_FULL = P15B_OUTPUT_ROOT / f"{P15B_RUN_NAME}_test_full"
P15B_COMPARE_SUMMARY = P15B_OUTPUT_ROOT / f"{P15B_RUN_NAME}_p15_vs_p14_summary.json"
P15B_PACKAGE = Path(
    "/home/huoju/leask/runs/rankstage-l-p15b-checkpoint-eval-v1/"
    "qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_top50safe_combo_package"
)
P14_PACKAGE = Path(
    "/home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/"
    "qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value != "" else 0.0


def lost_rows(path: Path) -> list[dict[str, str]]:
    rows = []
    for row in read_csv(path):
        if fnum(row, "delta_hit@20") < 0 or fnum(row, "delta_hit@50") < 0 or fnum(row, "delta_hit@100") < 0:
            rows.append(row)
    return rows


def per_query_index(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    return {(r["surface"], r["query_id"]): r for r in read_csv(path)}


def candidate_index(path: Path, query_keys: set[tuple[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            key = (obj.get("surface", ""), obj.get("query_id", ""))
            if key in query_keys:
                out[key] = obj
    return out


def summarize_candidate(obj: dict[str, Any] | None) -> dict[str, Any] | None:
    if not obj:
        return None
    labels = obj.get("labels") or []
    original_ranks = obj.get("rankstage_l_original_ranks") or []
    doc_ids = obj.get("candidate_doc_ids") or []
    scores = obj.get("scores") or obj.get("rankstage_l_scores") or []
    positives = []
    for idx, label in enumerate(labels):
        if float(label) <= 0:
            continue
        item = {
            "rerank_rank": idx + 1,
            "original_rank": original_ranks[idx] if idx < len(original_ranks) else None,
            "doc_id": doc_ids[idx] if idx < len(doc_ids) else None,
        }
        if idx < len(scores):
            item["score"] = scores[idx]
        positives.append(item)
    cascade = obj.get("rankstage_l_cascade") or {}
    gate = cascade.get("gate") or {}
    gate_children = []
    for child in gate.get("children") or []:
        gate_children.append(
            {
                "feature": child.get("feature"),
                "op": child.get("op"),
                "threshold": child.get("threshold"),
                "value": child.get("value"),
                "passed": child.get("passed"),
            }
        )
    return {
        "action": cascade.get("action"),
        "rerank_depth": cascade.get("rerank_depth"),
        "source_score_model_id": cascade.get("source_score_model_id"),
        "gate_passed": gate.get("passed"),
        "gate_children": gate_children,
        "first_positive_rank": positives[0]["rerank_rank"] if positives else None,
        "first_positive_original_rank": positives[0]["original_rank"] if positives else None,
        "positives_top100": [p for p in positives if p["rerank_rank"] <= 100],
        "positive_count": len(positives),
    }


def compact_perq(row: dict[str, str] | None) -> dict[str, Any] | None:
    if not row:
        return None
    keys = [
        "surface",
        "query_id",
        "split",
        "dataset",
        "baseline_cohort",
        "first_positive_rank",
        "baseline_first_positive_rank",
        "hit@20",
        "hit@50",
        "hit@100",
        "delta_ndcg@20",
        "delta_hit@20",
        "delta_hit@50",
        "delta_hit@100",
        "win_loss_ndcg@20",
    ]
    out: dict[str, Any] = {}
    for key in keys:
        if key in row:
            out[key] = row[key]
    return out


def metric_label(row: dict[str, str]) -> str:
    losses = []
    for k in ("delta_hit@20", "delta_hit@50", "delta_hit@100"):
        if fnum(row, k) < 0:
            losses.append(k.replace("delta_", "lost_"))
    return ",".join(losses)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# P15b Lost-Hit Diagnostic",
        "",
        "## Summary",
        "",
        f"- P15b package accepted as best: `{report['accept_as_best_checkpoint']}`",
        "- P14 remains the accepted effect artifact.",
        "- This diagnostic is read-only over completed eval/package outputs.",
        "",
        "## Lost Cases",
        "",
        "| source | split | surface | query_id | cohort | loss | baseline first positive | P15b first positive | package action | gate reason | P14 action | P14 first positive |",
        "|---|---|---|---|---|---|---:|---:|---|---|---|---:|",
    ]
    for case in report["cases"]:
        p15b_pkg = case.get("p15b_package") or {}
        p14_pkg = case.get("p14_package") or {}
        perq = case["per_query"]
        gate_reason = ""
        children = p15b_pkg.get("gate_children") or []
        if children:
            gate_reason = "; ".join(
                f"{c.get('feature')}={c.get('value')} {'pass' if c.get('passed') else 'fail'}"
                for c in children
            )
        lines.append(
            "| {source} | {split} | {surface} | `{query_id}` | {cohort} | {loss} | {base_fp} | {p15b_fp} | {p15b_action} | {gate_reason} | {p14_action} | {p14_fp} |".format(
                source=case["source"],
                split=perq.get("split", ""),
                surface=perq.get("surface", ""),
                query_id=perq.get("query_id", ""),
                cohort=perq.get("baseline_cohort", ""),
                loss=case["loss"],
                base_fp=perq.get("baseline_first_positive_rank", ""),
                p15b_fp=perq.get("first_positive_rank", ""),
                p15b_action=p15b_pkg.get("action", ""),
                gate_reason=gate_reason,
                p14_action=p14_pkg.get("action", ""),
                p14_fp=p14_pkg.get("first_positive_rank", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Detailed JSON",
            "",
            "See the sibling `.json` file for positive doc ids/ranks and full gate children.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=P15B_OUTPUT_ROOT / f"{P15B_RUN_NAME}_lost_hit_diagnostic",
    )
    args = parser.parse_args()

    paths = {
        "p15b_package_test": P15B_PACKAGE
        / "test/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_test_v1_per_query.csv",
        "p15b_package_validation": P15B_PACKAGE
        / "validation/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_validation_v1_per_query.csv",
        "p15b_depth100_test": P15B_TEST_FULL
        / "eval/depth100/qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_test_full_test_top100_depth100_negative_log_rank_a0p5_per_query.csv",
        "p15b_depth100_validation": P15B_VALIDATION_FULL
        / "eval/depth100/qwen4_p15bcap8_checkpoint_formal_eval_20260706T045858Z_validation_full_validation_top100_depth100_negative_log_rank_a0p5_per_query.csv",
        "p14_package_test": P14_PACKAGE
        / "test/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_test_v1_per_query.csv",
        "p14_package_validation": P14_PACKAGE
        / "validation/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_validation_v1_per_query.csv",
        "p15b_candidate_test": P15B_PACKAGE
        / "test/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_test_v1_candidate_rows.jsonl",
        "p15b_candidate_validation": P15B_PACKAGE
        / "validation/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_validation_v1_candidate_rows.jsonl",
        "p14_candidate_test": P14_PACKAGE
        / "test/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_test_v1_candidate_rows.jsonl",
        "p14_candidate_validation": P14_PACKAGE
        / "validation/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_validation_v1_candidate_rows.jsonl",
        "compare_summary": P15B_COMPARE_SUMMARY,
    }

    sources = [
        ("p15b_package_test", paths["p15b_package_test"], "test"),
        ("p15b_depth100_test", paths["p15b_depth100_test"], "test"),
        ("p15b_depth100_validation", paths["p15b_depth100_validation"], "validation"),
    ]

    lost_by_source: list[tuple[str, dict[str, str]]] = []
    query_keys: set[tuple[str, str]] = set()
    for source, path, _split in sources:
        for row in lost_rows(path):
            lost_by_source.append((source, row))
            query_keys.add((row["surface"], row["query_id"]))

    p15b_test_idx = candidate_index(paths["p15b_candidate_test"], query_keys)
    p15b_val_idx = candidate_index(paths["p15b_candidate_validation"], query_keys)
    p14_test_idx = candidate_index(paths["p14_candidate_test"], query_keys)
    p14_val_idx = candidate_index(paths["p14_candidate_validation"], query_keys)
    p15b_pkg_perq = {
        **per_query_index(paths["p15b_package_test"]),
        **per_query_index(paths["p15b_package_validation"]),
    }
    p14_pkg_perq = {
        **per_query_index(paths["p14_package_test"]),
        **per_query_index(paths["p14_package_validation"]),
    }

    cases = []
    for source, row in lost_by_source:
        key = (row["surface"], row["query_id"])
        split = row["split"]
        p15b_pkg = p15b_test_idx.get(key) if split == "test" else p15b_val_idx.get(key)
        p14_pkg = p14_test_idx.get(key) if split == "test" else p14_val_idx.get(key)
        cases.append(
            {
                "source": source,
                "loss": metric_label(row),
                "per_query": compact_perq(row),
                "p15b_package_per_query": compact_perq(p15b_pkg_perq.get(key)),
                "p14_package_per_query": compact_perq(p14_pkg_perq.get(key)),
                "p15b_package": summarize_candidate(p15b_pkg),
                "p14_package": summarize_candidate(p14_pkg),
            }
        )

    compare_summary = json.loads(paths["compare_summary"].read_text(encoding="utf-8"))
    report = {
        "accept_as_best_checkpoint": compare_summary.get("accept_as_best_checkpoint"),
        "paths": {k: str(v) for k, v in paths.items()},
        "cases": cases,
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / "p15b_lost_hit_diagnostic.json"
    md_path = args.output_root / "p15b_lost_hit_diagnostic.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "cases": len(cases)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
