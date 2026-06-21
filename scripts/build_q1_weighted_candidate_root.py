#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from typing import Any


DEFAULT_INPUT_ROOT = Path(
    "/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1"
    "/embedded_candidate_roots/q1_train_pplx_candidate_root",
)
DEFAULT_OUTPUT_ROOT = Path(
    "/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1"
    "/embedded_candidate_roots/q1_train_pplx_candidate_root_weighted_v2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Q1-DATA train candidate-root variant with adjusted "
            "row_weight values. Non-candidate files are hard-linked when "
            "possible, so no embedding recomputation is needed."
        ),
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--preset",
        choices=["full_corpus_guard_v1"],
        default="full_corpus_guard_v1",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def hardlink_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def source_family(row: dict[str, Any]) -> str:
    value = row.get("source_family")
    if value is None:
        metadata = row.get("metadata") or {}
        value = metadata.get("source_family")
    return str(value or "")


def row_category(row: dict[str, Any]) -> str:
    value = row.get("row_category")
    if value is None:
        metadata = row.get("metadata") or {}
        value = metadata.get("row_category")
    return str(value or "")


def full_corpus_guard_weight(row: dict[str, Any]) -> float:
    family = source_family(row)
    category = row_category(row)
    original = float(row.get("row_weight", 1.0) or 1.0)

    if category == "dense_miss":
        return max(original, 4.0)
    if category == "candidate_hit_score_low":
        return max(original, 2.5)
    if category == "not_retrieved_by_controls":
        return max(original, 1.5)
    if "noharm_retention:" in family:
        return 2.0
    if "c6_continuity:fiqa" in family:
        return 1.5
    if "c6_continuity:nfcorpus" in family:
        return 1.5
    if "c6_continuity:scifact" in family:
        return 1.5
    if "scientific_biomedical_technical:nfcorpus" in family:
        return 1.5
    if "scientific_biomedical_technical:scifact" in family:
        return 1.5
    if "entity_finance:fiqa" in family:
        return 1.5
    if "argument_failure:nfcorpus" in family:
        return 1.5
    if "web_search_weak:msmarco" in family:
        return 0.3
    if "long_tail_stackexchange:" in family:
        return 0.5
    if "beir_qa_fact:" in family:
        return 0.7
    if category == "bm25_sae_hit":
        return 0.75
    return original


def assign_weight(row: dict[str, Any], *, preset: str) -> float:
    if preset == "full_corpus_guard_v1":
        return full_corpus_guard_weight(row)
    raise ValueError(f"unsupported preset: {preset}")


def main() -> None:
    args = parse_args()
    input_root = args.input_root
    output_root = args.output_root
    input_rows = input_root / "candidate_rows.jsonl"
    output_rows = output_root / "candidate_rows.jsonl"
    if not input_rows.is_file():
        raise FileNotFoundError(input_rows)
    if output_root.exists() and not args.force:
        raise FileExistsError(f"output exists; pass --force: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    file_actions = {}
    for src in sorted(input_root.iterdir()):
        if not src.is_file() or src.name == "candidate_rows.jsonl":
            continue
        file_actions[src.name] = hardlink_or_copy(src, output_root / src.name)

    by_weight: Counter[float] = Counter()
    by_family: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    changed = 0
    rows = 0
    with input_rows.open("r", encoding="utf-8") as src, output_rows.open(
        "w",
        encoding="utf-8",
    ) as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            old_weight = float(row.get("row_weight", 1.0) or 1.0)
            new_weight = assign_weight(row, preset=args.preset)
            row["row_weight"] = float(new_weight)
            row["row_weight_preset"] = args.preset
            if new_weight != old_weight:
                changed += 1
            rows += 1
            by_weight[float(new_weight)] += 1
            by_family[source_family(row)] += 1
            by_category[row_category(row)] += 1
            dst.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "preset": args.preset,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "rows": rows,
        "changed_rows": changed,
        "file_actions": file_actions,
        "row_weight_counts": {
            str(weight): count for weight, count in sorted(by_weight.items())
        },
        "top_source_families": by_family.most_common(40),
        "row_categories": by_category.most_common(),
    }
    (output_root / "row_weight_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
