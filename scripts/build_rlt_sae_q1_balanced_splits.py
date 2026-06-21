#!/usr/bin/env python3
"""Build CPU-only source-balanced split manifests from RLT-SAE-Q1-DATA rows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_DATA_BANK_DIR = Path("/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1")

SUPERVISED_ROW_FILES = [
    "candidate_rows.enriched.jsonl",
    "beir_qrels.enriched.jsonl",
    "trec_dl_qrels.enriched.jsonl",
    "stackexchange_pairs.enriched.jsonl",
]

MINING_ROW_FILES = [
    "trec_dl_candidate_sources.enriched.jsonl",
]

TRAIN_BUCKET_QUOTAS = {
    "c6_continuity": 0.20,
    "beir_qa_fact": 0.25,
    "scientific_biomedical_technical": 0.15,
    "entity_finance": 0.10,
    "long_tail_stackexchange": 0.10,
    "web_search_weak": 0.08,
    "argument_failure": 0.07,
    "noharm_retention": 0.05,
}

EVAL_BUCKET_QUOTAS = {
    "c6_continuity": 0.12,
    "beir_qa_fact": 0.20,
    "scientific_biomedical_technical": 0.15,
    "entity_finance": 0.10,
    "long_tail_stackexchange": 0.12,
    "web_search_weak": 0.25,
    "argument_failure": 0.06,
}

MINING_BUCKET_QUOTAS = {
    "trec_dl_official_candidates": 0.70,
    "local_candidate_surfaces": 0.30,
}

C6_DATASETS = {"fiqa", "scifact", "nfcorpus", "quora"}
BEIR_QA_FACT_DATASETS = {"nq", "hotpotqa", "fever", "climate-fever"}
SCI_BIOMED_TECH_DATASETS = {"scifact", "scidocs", "trec-covid", "nfcorpus"}
ENTITY_FINANCE_DATASETS = {"dbpedia-entity", "fiqa"}
LONG_TAIL_DATASETS = {
    "cqadupstack",
    "stackexchange-accepted-answer",
    "stackexchange-duplicate",
}
WEB_SEARCH_DATASETS = {
    "msmarco",
    "trec-dl-2019-passage",
    "trec-dl-2019-document",
    "trec-dl-2020-passage",
    "trec-dl-2020-document",
}
ARGUMENT_FAILURE_DATASETS = {"arguana", "webis-touche2020", "nfcorpus"}
NOHARM_ROW_CATEGORIES = {
    "bm25_sae_hit",
    "bm25_dense_hit",
    "not_retrieved_by_controls",
}


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-bank-dir", type=Path, default=DEFAULT_DATA_BANK_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-train-rows", type=int, default=100_000)
    parser.add_argument("--target-gate-dev-rows", type=int, default=30_000)
    parser.add_argument("--target-heldout-rows", type=int, default=30_000)
    parser.add_argument("--target-mining-rows", type=int, default=50_000)
    parser.add_argument("--seed", default="rlt-sae-q1-source-balanced-v1")
    return parser.parse_args()


def quota_counts(total: int, quotas: dict[str, float]) -> dict[str, int]:
    raw = {bucket: total * weight for bucket, weight in quotas.items()}
    counts = {bucket: int(value) for bucket, value in raw.items()}
    remainder = max(0, total - sum(counts.values()))
    for bucket, _value in sorted(
        raw.items(),
        key=lambda item: (item[1] - int(item[1]), item[0]),
        reverse=True,
    )[:remainder]:
        counts[bucket] += 1
    return counts


def row_identity(row: dict[str, Any]) -> str:
    parts = [
        row.get("row_kind"),
        row.get("source_bank_id"),
        row.get("source_path"),
        row.get("source_member"),
        row.get("source_row_index"),
        row.get("query_id"),
        row.get("doc_id"),
        row.get("row_category"),
    ]
    return "|".join("" if part is None else str(part) for part in parts)


def stable_score(seed: str, split_name: str, bucket: str, row: dict[str, Any]) -> int:
    key = f"{seed}|{split_name}|{bucket}|{row_identity(row)}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)


def supervised_buckets(row: dict[str, Any]) -> list[str]:
    row_kind = row.get("row_kind")
    dataset_id = row.get("dataset_id")
    row_category = row.get("row_category")
    buckets: list[str] = []

    if row_kind == "candidate_row" and row_category in NOHARM_ROW_CATEGORIES:
        buckets.append("noharm_retention")
    if row_kind == "candidate_row" and dataset_id in C6_DATASETS:
        buckets.append("c6_continuity")
    if row_kind == "beir_qrel" and dataset_id in BEIR_QA_FACT_DATASETS:
        buckets.append("beir_qa_fact")
    if row_kind == "beir_qrel" and dataset_id in SCI_BIOMED_TECH_DATASETS:
        buckets.append("scientific_biomedical_technical")
    if row_kind in {"beir_qrel", "candidate_row"} and dataset_id in ENTITY_FINANCE_DATASETS:
        buckets.append("entity_finance")
    if (
        row_kind in {"beir_qrel", "stackexchange_pair"}
        and dataset_id in LONG_TAIL_DATASETS
    ):
        buckets.append("long_tail_stackexchange")
    if row_kind in {"beir_qrel", "trec_dl_qrel"} and dataset_id in WEB_SEARCH_DATASETS:
        buckets.append("web_search_weak")
    failure_tags = set(row.get("failure_tag") or [])
    if (
        row_kind in {"beir_qrel", "candidate_row"}
        and dataset_id in ARGUMENT_FAILURE_DATASETS
    ) or failure_tags.intersection(
        {"nfcorpus_fallback", "webis_broad_topic", "argument_broad_topic"}
    ):
        buckets.append("argument_failure")

    return buckets


def mining_buckets(row: dict[str, Any]) -> list[str]:
    row_kind = row.get("row_kind")
    if row_kind == "trec_dl_candidate_source":
        return ["trec_dl_official_candidates"]
    if row_kind == "candidate_row":
        return ["local_candidate_surfaces"]
    return []


def consider(
    heaps: dict[tuple[str, str], list[tuple[int, int, dict[str, Any]]]],
    quotas: dict[tuple[str, str], int],
    sequence: int,
    split_name: str,
    bucket: str,
    score: int,
    row: dict[str, Any],
) -> None:
    quota = quotas.get((split_name, bucket), 0)
    if quota <= 0:
        return
    heap = heaps[(split_name, bucket)]
    item = (-score, sequence, row)
    if len(heap) < quota:
        heapq.heappush(heap, item)
    elif score < -heap[0][0]:
        heapq.heapreplace(heap, item)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                yield idx, json.loads(line)
            except json.JSONDecodeError:
                continue


def build_samples(args: argparse.Namespace) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows_dir = args.data_bank_dir / "rows"
    split_targets = {
        "train": args.target_train_rows,
        "gate_dev": args.target_gate_dev_rows,
        "heldout": args.target_heldout_rows,
        "mining": args.target_mining_rows,
    }
    split_quotas: dict[tuple[str, str], int] = {}
    for split_name, target in split_targets.items():
        if split_name == "train":
            quota_source = TRAIN_BUCKET_QUOTAS
        elif split_name == "mining":
            quota_source = MINING_BUCKET_QUOTAS
        else:
            quota_source = EVAL_BUCKET_QUOTAS
        for bucket, count in quota_counts(target, quota_source).items():
            split_quotas[(split_name, bucket)] = count

    heaps: dict[tuple[str, str], list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
    eligible_counts: Counter[tuple[str, str]] = Counter()
    scanned_counts: Counter[str] = Counter()
    bad_files: list[dict[str, Any]] = []
    sequence = 0

    for file_name in SUPERVISED_ROW_FILES:
        path = rows_dir / file_name
        if not path.exists():
            bad_files.append({"path": str(path), "issue": "missing_supervised_row_file"})
            continue
        for _idx, row in iter_jsonl(path):
            sequence += 1
            scanned_counts[file_name] += 1
            split_role = row.get("split_role")
            if split_role not in {"train", "gate_dev", "heldout"}:
                continue
            for bucket in supervised_buckets(row):
                if split_role == "train":
                    quota_bucket = TRAIN_BUCKET_QUOTAS
                else:
                    quota_bucket = EVAL_BUCKET_QUOTAS
                if bucket not in quota_bucket:
                    continue
                eligible_counts[(split_role, bucket)] += 1
                score = stable_score(args.seed, split_role, bucket, row)
                consider(heaps, split_quotas, sequence, split_role, bucket, score, row)

    for file_name in MINING_ROW_FILES + ["candidate_rows.enriched.jsonl"]:
        path = rows_dir / file_name
        if not path.exists():
            bad_files.append({"path": str(path), "issue": "missing_mining_row_file"})
            continue
        for _idx, row in iter_jsonl(path):
            sequence += 1
            scanned_counts[file_name] += 1
            for bucket in mining_buckets(row):
                eligible_counts[("mining", bucket)] += 1
                score = stable_score(args.seed, "mining", bucket, row)
                consider(heaps, split_quotas, sequence, "mining", bucket, score, row)

    samples: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "gate_dev": [],
        "heldout": [],
        "mining": [],
    }
    for (split_name, bucket), heap in heaps.items():
        for negative_score, _sequence, row in sorted(heap, reverse=True):
            sampled = dict(row)
            sampled["sampler_version"] = "rlt-sae-q1-source-balanced-v1"
            sampled["sampler_seed"] = args.seed
            sampled["sampler_target_split"] = split_name
            sampled["sampler_bucket"] = bucket
            sampled["sampler_score"] = -negative_score
            sampled["sampler_row_identity"] = row_identity(row)
            samples[split_name].append(sampled)

    for split_rows in samples.values():
        split_rows.sort(
            key=lambda row: (
                str(row.get("sampler_bucket")),
                int(row.get("sampler_score") or 0),
                str(row.get("sampler_row_identity")),
            )
        )

    manifest = {
        "sampler_version": "rlt-sae-q1-source-balanced-v1",
        "seed": args.seed,
        "data_bank_dir": str(args.data_bank_dir),
        "entry_semantics": (
            "weighted_entries; the same source row may appear in multiple buckets "
            "when the Q1 plan intentionally overweights noharm or failure slices"
        ),
        "target_rows": split_targets,
        "quota_rows": {
            f"{split}:{bucket}": count
            for (split, bucket), count in sorted(split_quotas.items())
        },
        "actual_rows": {split: len(rows) for split, rows in samples.items()},
        "unique_row_identities": {
            split: len({row.get("sampler_row_identity") for row in rows})
            for split, rows in samples.items()
        },
        "duplicate_entries": {
            split: len(rows) - len({row.get("sampler_row_identity") for row in rows})
            for split, rows in samples.items()
        },
        "eligible_rows": {
            f"{split}:{bucket}": count
            for (split, bucket), count in sorted(eligible_counts.items())
        },
        "scanned_rows": dict(scanned_counts),
        "shortfalls": {
            f"{split}:{bucket}": max(0, split_quotas[(split, bucket)] - len(heaps[(split, bucket)]))
            for split, bucket in sorted(split_quotas)
            if split_quotas[(split, bucket)] > len(heaps[(split, bucket)])
        },
        "bucket_policy": {
            "train": TRAIN_BUCKET_QUOTAS,
            "gate_dev": EVAL_BUCKET_QUOTAS,
            "heldout": EVAL_BUCKET_QUOTAS,
            "mining": MINING_BUCKET_QUOTAS,
            "note": (
                "Rows may appear in more than one sampler bucket when an ablation "
                "needs explicit overweighting, for example noharm plus C6 continuity."
            ),
        },
        "bad_files": bad_files,
    }
    return samples, manifest


def write_samples(output_dir: Path, samples: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for split_name, rows in samples.items():
        path = output_dir / f"q1_{split_name}.source_balanced.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json_dumps(row) + "\n")
        outputs[split_name] = str(path)
    return outputs


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or (args.data_bank_dir / "splits")
    samples, manifest = build_samples(args)
    outputs = write_samples(output_dir, samples)
    manifest["outputs"] = outputs
    write_json(output_dir / "q1_source_balanced_manifest.json", manifest)
    print(json.dumps({"output_dir": str(output_dir), **manifest["actual_rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
