#!/usr/bin/env python3
"""Build the CPU-only RLT-SAE-Q1-DATA v1 data bank from local files.

This script intentionally performs only file reads and JSON/TSV reshaping. It
does not download datasets, compute embeddings, run torch, or start training.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html as html_lib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


DEFAULT_RUNS_ROOT = Path("/home/huoju/leask/runs")
DEFAULT_BEIR_ROOT = Path("/home/huoju/leask/data/beir_official")
DEFAULT_TREC_DL_ROOT = Path("/home/huoju/leask/data/trec_dl")
DEFAULT_STACKEXCHANGE_ROOT = Path("/home/huoju/leask/data/stackexchange")
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS_ROOT / "ii42-rlt-sae-q1-data-v1"

DATASET_META: dict[str, dict[str, Any]] = {
    "fiqa": {
        "domain_id": "finance",
        "task_type": "finance_qa",
        "q1_tier": "tier0_continuity",
        "failure_tag": [],
    },
    "scifact": {
        "domain_id": "scientific",
        "task_type": "fact_verification",
        "q1_tier": "tier0_continuity",
        "failure_tag": [],
    },
    "nfcorpus": {
        "domain_id": "biomedical",
        "task_type": "biomedical_qa",
        "q1_tier": "tier0_continuity",
        "failure_tag": ["nfcorpus_fallback"],
    },
    "quora": {
        "domain_id": "duplicate_question",
        "task_type": "duplicate",
        "q1_tier": "tier0_continuity",
        "failure_tag": [],
    },
    "trec-covid": {
        "domain_id": "biomedical",
        "task_type": "biomedical_search",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": [],
    },
    "nq": {
        "domain_id": "open_qa",
        "task_type": "qa",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": [],
    },
    "hotpotqa": {
        "domain_id": "open_qa",
        "task_type": "multi_hop_qa",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": [],
    },
    "dbpedia-entity": {
        "domain_id": "entity",
        "task_type": "entity",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": ["dbpedia_tail_map"],
    },
    "fever": {
        "domain_id": "fact_checking",
        "task_type": "fact_verification",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": [],
    },
    "climate-fever": {
        "domain_id": "climate",
        "task_type": "fact_verification",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": [],
    },
    "scidocs": {
        "domain_id": "scientific",
        "task_type": "citation_prediction",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": [],
    },
    "arguana": {
        "domain_id": "argument",
        "task_type": "argument",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": ["argument_broad_topic"],
    },
    "webis-touche2020": {
        "domain_id": "argument",
        "task_type": "argument",
        "q1_tier": "tier1_beir_multidomain",
        "failure_tag": ["webis_broad_topic"],
    },
    "cqadupstack": {
        "domain_id": "stackexchange",
        "task_type": "duplicate",
        "q1_tier": "tier3_long_tail",
        "failure_tag": ["long_tail_stackexchange"],
    },
    "msmarco": {
        "domain_id": "web_search",
        "task_type": "web_search",
        "q1_tier": "tier2_web_search_weak",
        "failure_tag": [],
    },
    "trec-dl-2019-passage": {
        "domain_id": "web_search",
        "task_type": "web_search_deep_qrel",
        "q1_tier": "tier2_trec_dl_deep",
        "failure_tag": [],
    },
    "trec-dl-2020-passage": {
        "domain_id": "web_search",
        "task_type": "web_search_deep_qrel",
        "q1_tier": "tier2_trec_dl_deep",
        "failure_tag": [],
    },
    "trec-dl-2019-document": {
        "domain_id": "web_search",
        "task_type": "document_search_deep_qrel",
        "q1_tier": "tier2_trec_dl_deep",
        "failure_tag": [],
    },
    "trec-dl-2020-document": {
        "domain_id": "web_search",
        "task_type": "document_search_deep_qrel",
        "q1_tier": "tier2_trec_dl_deep",
        "failure_tag": [],
    },
    "stackexchange-archive": {
        "domain_id": "stackexchange",
        "task_type": "accepted_answer_or_duplicate_raw_archive",
        "q1_tier": "tier3_long_tail",
        "failure_tag": ["long_tail_stackexchange"],
    },
    "stackexchange-accepted-answer": {
        "domain_id": "stackexchange",
        "task_type": "accepted_answer_qa",
        "q1_tier": "tier3_long_tail",
        "failure_tag": ["long_tail_stackexchange"],
    },
    "stackexchange-duplicate": {
        "domain_id": "stackexchange",
        "task_type": "duplicate",
        "q1_tier": "tier3_long_tail",
        "failure_tag": ["long_tail_stackexchange"],
    },
}

EXPECTED_Q1_SOURCES = {
    "candidate_c6_continuity": "existing candidate rows from C6/RLT surfaces",
    "beir_official": "local BEIR qrels/query/corpus cache",
    "msmarco": "local BEIR msmarco qrels/query/corpus cache",
    "trec_dl": "TREC DL deep qrels or rows",
    "stackexchange": "StackExchange accepted-answer / duplicate raw dumps",
    "lotte": "LoTTE long-tail rows",
    "bright": "BRIGHT stress heldout rows",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def parse_beir_id(value: str | None) -> tuple[str | None, str | None, str | None]:
    if not value:
        return None, None, None
    parts = value.split(":")
    if len(parts) >= 4 and parts[0].startswith("beir"):
        return parts[0], parts[1], parts[2]
    if len(parts) >= 5 and parts[0] == "m130-pplx":
        # Example: m130-pplx:train:beir15:fiqa:q:0
        for idx, part in enumerate(parts):
            if part.startswith("beir") and idx + 2 < len(parts):
                return part, parts[idx + 1], parts[idx + 2]
    if len(parts) >= 3 and parts[0] in {"m39", "m60"}:
        # Older local candidate surfaces use m39/m60 instead of beir15.
        return parts[0], parts[1], parts[2]
    return None, None, None


def normalize_dataset_id(dataset_id: str | None) -> str | None:
    if not dataset_id:
        return None
    if dataset_id == "m39-trec-covid-broad-neighborhood":
        return "trec-covid"
    return dataset_id


def dataset_meta(dataset_id: str | None) -> dict[str, Any]:
    if not dataset_id:
        dataset_id = "unknown"
    meta = dict(DATASET_META.get(dataset_id, {}))
    meta.setdefault("domain_id", "unknown")
    meta.setdefault("task_type", "unknown")
    meta.setdefault("q1_tier", "unknown")
    meta.setdefault("failure_tag", [])
    return meta


def split_to_role(split: str | None) -> str:
    if split in {"train", "training"}:
        return "train"
    if split in {"dev", "validation", "val"}:
        return "gate_dev"
    if split in {"test", "heldout"}:
        return "heldout"
    return "unknown"


def label_priority(positive_source: str) -> int:
    priorities = {
        "human_qrel": 0,
        "trec_deep_qrel": 1,
        "weak_human_qrel": 2,
        "stackexchange_accepted_answer": 2,
        "stackexchange_duplicate_link": 2,
        "strong_pseudo": 2,
        "dense_teacher": 3,
        "heuristic": 4,
        "candidate_labels": 4,
    }
    return priorities.get(positive_source, 4)


def infer_positive_source(row_kind: str, dataset_id: str | None, split: str | None) -> str:
    if row_kind == "beir_qrel":
        if dataset_id == "msmarco":
            return "weak_human_qrel"
        return "human_qrel"
    if split in {"train", "validation"}:
        return "candidate_labels"
    return "heuristic"


def infer_candidate_source(row: dict[str, Any]) -> list[str]:
    sources: list[str] = []
    if "bm25_scores" in row:
        sources.append("bm25")
    if "dense_scores" in row:
        sources.append("dense")
    if "sae_scores" in row or "sparse_scores" in row:
        sources.append("sparse_dot")
    if "latent_bm25_scores" in row:
        sources.append("latent_bm25")
    return sources


def infer_hard_negative_type(row_category: str | None) -> list[str]:
    if not row_category:
        return []
    mapping = {
        "dense_miss": ["dense_neighbor_nonrel"],
        "candidate_hit_score_low": ["score_low_positive"],
        "bm25_hit_score_low": ["score_low_positive"],
        "dense_hit_bm25_false_positive": ["dense_neighbor_nonrel", "bm25_false_positive"],
        "not_retrieved_by_controls": ["control_miss"],
        "bm25_sae_hit": ["positive_preserving"],
        "bm25_dense_hit": ["positive_preserving"],
        "q06_query": ["mixed_candidate_query"],
    }
    return mapping.get(row_category, [])


def qrel_doc_id(dataset_id: str, doc_id: str) -> str:
    if doc_id.startswith("beir"):
        return doc_id
    return f"beir15:{dataset_id}:d:{doc_id}"


def qrel_query_id(dataset_id: str, query_id: str) -> str:
    if query_id.startswith("beir"):
        return query_id
    return f"beir15:{dataset_id}:q:{query_id}"


def trec_dl_query_id(year: str, raw_query_id: str) -> str:
    return f"trec-dl:{year}:q:{raw_query_id}"


def trec_dl_doc_id(year: str, task: str, raw_doc_id: str) -> str:
    if task == "passage":
        return f"beir15:msmarco:d:{raw_doc_id}"
    return f"trec-dl:{year}:doc:{raw_doc_id}"


def trec_dl_dataset_id(year: str, task: str) -> str:
    suffix = "passage" if task == "passage" else "document"
    return f"trec-dl-{year}-{suffix}"


def trec_dl_split_role(year: str) -> str:
    if str(year) == "2019":
        return "gate_dev"
    if str(year) == "2020":
        return "heldout"
    return "heldout"


def open_text_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def find_7z_binary() -> str | None:
    for name in ["7z", "7za", "7zz"]:
        path = shutil.which(name)
        if path:
            return path
    return None


def iter_7z_xml_rows(seven_zip: str, archive: Path, member: str):
    proc = subprocess.Popen(
        [seven_zip, "x", "-so", str(archive), member],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        if proc.stdout is None:
            raise RuntimeError("7z stdout was not captured")
        for _event, elem in ET.iterparse(proc.stdout, events=("end",)):
            if elem.tag == "row":
                yield dict(elem.attrib)
            elem.clear()
        stderr = ""
        if proc.stderr is not None:
            stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
        return_code = proc.wait()
        if return_code != 0:
            raise RuntimeError(
                f"7z exited with code {return_code} for {archive.name}:{member}: {stderr}"
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


STACKEXCHANGE_TAG_RE = re.compile(r"<[^>]+>")
STACKEXCHANGE_WS_RE = re.compile(r"\s+")


def clean_stackexchange_text(value: str | None, max_chars: int = 4096) -> str:
    if not value:
        return ""
    text = html_lib.unescape(value)
    text = STACKEXCHANGE_TAG_RE.sub(" ", text)
    text = STACKEXCHANGE_WS_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "..."
    return text


def stackexchange_post_id(site: str, kind: str, raw_id: str | None) -> str:
    return f"stackexchange:{site}:{kind}:{raw_id or 'unknown'}"


def stable_stackexchange_split_role(key: str) -> str:
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < 0.90:
        return "train"
    if bucket < 0.95:
        return "gate_dev"
    return "heldout"


def stackexchange_question_record(site: str, row: dict[str, str]) -> dict[str, Any]:
    title = clean_stackexchange_text(row.get("Title"), max_chars=512)
    body = clean_stackexchange_text(row.get("Body"))
    query_text = f"{title}\n{body}".strip() if title else body
    return {
        "post_id": row.get("Id"),
        "question_id": stackexchange_post_id(site, "q", row.get("Id")),
        "title": title,
        "body_text": body,
        "query_text": query_text,
        "tags": row.get("Tags"),
        "score": parse_int_or_none(row.get("Score")),
        "view_count": parse_int_or_none(row.get("ViewCount")),
        "answer_count": parse_int_or_none(row.get("AnswerCount")),
        "creation_date": row.get("CreationDate"),
        "accepted_answer_id": row.get("AcceptedAnswerId"),
        "closed_date": row.get("ClosedDate"),
        "content_license": row.get("ContentLicense"),
    }


def parse_int_or_none(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def fast_file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(1024 * 1024))
        if stat.st_size > 1024 * 1024:
            handle.seek(max(0, stat.st_size - 1024 * 1024))
            digest.update(handle.read(1024 * 1024))
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256_head_tail_1m": digest.hexdigest(),
    }


def count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        for _ in handle:
            count += 1
    return count


def discover_candidate_files(runs_root: Path) -> list[Path]:
    return sorted(runs_root.glob("*candidate-rows*/candidate_rows.jsonl"))


def discover_beir_datasets(beir_root: Path) -> list[Path]:
    if not beir_root.exists():
        return []
    return sorted(
        p
        for p in beir_root.iterdir()
        if p.is_dir() and (p / "queries.jsonl").exists() and (p / "corpus.jsonl").exists()
    )


def discover_trec_dl_years(trec_dl_root: Path) -> list[Path]:
    if not trec_dl_root.exists():
        return []
    return sorted(p for p in trec_dl_root.iterdir() if p.is_dir() and p.name.isdigit())


def discover_stackexchange_archives(stackexchange_root: Path) -> list[Path]:
    if not stackexchange_root.exists():
        return []
    roots = [
        stackexchange_root / "archive" / "raw",
        stackexchange_root / "manual_current",
    ]
    archives: list[Path] = []
    for root in roots:
        if root.exists():
            archives.extend(sorted(root.glob("*.7z")))
    return sorted(archives)


def counter_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    return (
        row.get("row_kind", "unknown"),
        row.get("split_role", "unknown"),
        row.get("dataset_id", "unknown"),
        row.get("domain_id", "unknown"),
        row.get("task_type", "unknown"),
        row.get("source_bank_id", "unknown"),
        row.get("row_category", "unknown"),
    )


def bump_stats(stats: dict[str, Counter], row: dict[str, Any]) -> None:
    stats["by_row_kind"][row.get("row_kind", "unknown")] += 1
    stats["by_split_role"][row.get("split_role", "unknown")] += 1
    stats["by_dataset"][row.get("dataset_id", "unknown")] += 1
    stats["by_domain"][row.get("domain_id", "unknown")] += 1
    stats["by_task_type"][row.get("task_type", "unknown")] += 1
    stats["by_q1_tier"][row.get("q1_tier", "unknown")] += 1
    stats["by_source_bank"][row.get("source_bank_id", "unknown")] += 1
    stats["by_row_category"][row.get("row_category", "unknown")] += 1
    stats["by_positive_source"][row.get("positive_source", "unknown")] += 1
    stats["split_role_source_balance"][counter_key(row)] += 1


def enrich_candidate_rows(
    candidate_files: list[Path],
    collection_sizes: dict[str, int],
    output_path: Path,
    stats: dict[str, Counter],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out:
        for path in candidate_files:
            source_bank_id = path.parent.name
            row_count = 0
            bad_json = 0
            source_info = fast_file_fingerprint(path)
            source_info.update({"source_bank_id": source_bank_id, "row_kind": "candidate_row"})
            with path.open("r", encoding="utf-8") as handle:
                for idx, line in enumerate(handle):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        bad_json += 1
                        access_issues.append(
                            {
                                "severity": "warning",
                                "source": str(path),
                                "issue": "bad_json_candidate_row",
                                "line_index": idx,
                                "detail": str(exc),
                            }
                        )
                        continue
                    _, raw_dataset_id, _ = parse_beir_id(row.get("query_id") or row.get("id"))
                    dataset_id = normalize_dataset_id(raw_dataset_id)
                    meta = dataset_meta(dataset_id)
                    split = row.get("split")
                    positive_source = infer_positive_source("candidate_row", dataset_id, split)
                    row_category = row.get("row_category") or "candidate_unspecified"
                    enriched = dict(row)
                    enriched.update(
                        {
                            "row_kind": "candidate_row",
                            "source_bank_id": source_bank_id,
                            "source_path": str(path),
                            "source_row_index": idx,
                            "source_dataset_id": raw_dataset_id or "unknown",
                            "dataset_id": dataset_id or "unknown",
                            "corpus_id": f"beir15:{dataset_id}" if dataset_id else "unknown",
                            "domain_id": meta["domain_id"],
                            "task_type": meta["task_type"],
                            "q1_tier": meta["q1_tier"],
                            "split_role": split_to_role(split),
                            "candidate_source": infer_candidate_source(row),
                            "hard_negative_type": infer_hard_negative_type(row_category),
                            "positive_source": positive_source,
                            "label_priority": label_priority(positive_source),
                            "failure_tag": meta["failure_tag"],
                            "idf_scope": "local",
                            "atom_df_source": "not_materialized_cpu_file_bank",
                            "doc_length_scope": "corpus_local",
                            "collection_size": collection_sizes.get(dataset_id or ""),
                            "row_category": row_category,
                        }
                    )
                    out.write(json_dumps(enriched) + "\n")
                    bump_stats(stats, enriched)
                    row_count += 1
            source_info["rows"] = row_count
            source_info["bad_json_rows"] = bad_json
            source_files.append(source_info)
    return source_files, access_issues


def build_collection_sizes(beir_datasets: list[Path]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for dataset_dir in beir_datasets:
        corpus_path = dataset_dir / "corpus.jsonl"
        if corpus_path.exists():
            sizes[dataset_dir.name] = count_lines(corpus_path)
    return sizes


def enrich_beir_qrels(
    beir_datasets: list[Path],
    collection_sizes: dict[str, int],
    output_path: Path,
    stats: dict[str, Counter],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out:
        for dataset_dir in beir_datasets:
            dataset_id = dataset_dir.name
            qrels_dir = dataset_dir / "qrels"
            if not qrels_dir.exists():
                access_issues.append(
                    {
                        "severity": "warning",
                        "source": str(dataset_dir),
                        "issue": "missing_qrels_dir",
                        "detail": "Dataset has queries/corpus but no qrels directory.",
                    }
                )
                continue
            meta = dataset_meta(dataset_id)
            for qrel_path in sorted(qrels_dir.glob("*.tsv")):
                split = qrel_path.stem
                row_count = 0
                bad_rows = 0
                source_info = fast_file_fingerprint(qrel_path)
                source_info.update(
                    {
                        "source_bank_id": f"beir_official:{dataset_id}:{split}",
                        "row_kind": "beir_qrel",
                        "dataset_id": dataset_id,
                        "split": split,
                    }
                )
                with qrel_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle, delimiter="\t")
                    required = {"query-id", "corpus-id", "score"}
                    if not required.issubset(set(reader.fieldnames or [])):
                        access_issues.append(
                            {
                                "severity": "error",
                                "source": str(qrel_path),
                                "issue": "unexpected_qrels_header",
                                "detail": reader.fieldnames,
                            }
                        )
                        continue
                    for idx, row in enumerate(reader):
                        try:
                            score = float(row["score"])
                        except (TypeError, ValueError):
                            bad_rows += 1
                            continue
                        positive_source = infer_positive_source("beir_qrel", dataset_id, split)
                        enriched = {
                            "row_kind": "beir_qrel",
                            "source_bank_id": f"beir_official:{dataset_id}:{split}",
                            "source_path": str(qrel_path),
                            "source_row_index": idx,
                            "query_id": qrel_query_id(dataset_id, row["query-id"]),
                            "doc_id": qrel_doc_id(dataset_id, row["corpus-id"]),
                            "label": score,
                            "dataset_id": dataset_id,
                            "corpus_id": f"beir15:{dataset_id}",
                            "domain_id": meta["domain_id"],
                            "task_type": meta["task_type"],
                            "q1_tier": meta["q1_tier"],
                            "split": split,
                            "split_role": split_to_role(split),
                            "row_category": "human_qrel" if dataset_id != "msmarco" else "weak_qrel",
                            "candidate_source": [],
                            "hard_negative_type": [],
                            "positive_source": positive_source,
                            "label_priority": label_priority(positive_source),
                            "failure_tag": meta["failure_tag"],
                            "idf_scope": "local",
                            "atom_df_source": "not_materialized_cpu_file_bank",
                            "doc_length_scope": "corpus_local",
                            "collection_size": collection_sizes.get(dataset_id),
                        }
                        out.write(json_dumps(enriched) + "\n")
                        bump_stats(stats, enriched)
                        row_count += 1
                source_info["rows"] = row_count
                source_info["bad_rows"] = bad_rows
                source_files.append(source_info)
                if bad_rows:
                    access_issues.append(
                        {
                            "severity": "warning",
                            "source": str(qrel_path),
                            "issue": "bad_qrel_rows_skipped",
                            "count": bad_rows,
                        }
                    )
    return source_files, access_issues


def write_query_inventory(
    beir_datasets: list[Path],
    collection_sizes: dict[str, int],
    output_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out:
        for dataset_dir in beir_datasets:
            dataset_id = dataset_dir.name
            meta = dataset_meta(dataset_id)
            query_path = dataset_dir / "queries.jsonl"
            row_count = 0
            bad_json = 0
            source_info = fast_file_fingerprint(query_path)
            source_info.update({"source_bank_id": f"beir_official:{dataset_id}:queries"})
            with query_path.open("r", encoding="utf-8") as handle:
                for idx, line in enumerate(handle):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        bad_json += 1
                        continue
                    out.write(
                        json_dumps(
                            {
                                "row_kind": "beir_query",
                                "source_bank_id": f"beir_official:{dataset_id}:queries",
                                "source_path": str(query_path),
                                "source_row_index": idx,
                                "query_id": qrel_query_id(dataset_id, str(row.get("_id"))),
                                "query_text": row.get("text", ""),
                                "dataset_id": dataset_id,
                                "corpus_id": f"beir15:{dataset_id}",
                                "domain_id": meta["domain_id"],
                                "task_type": meta["task_type"],
                                "q1_tier": meta["q1_tier"],
                                "failure_tag": meta["failure_tag"],
                                "collection_size": collection_sizes.get(dataset_id),
                            }
                        )
                        + "\n"
                    )
                    row_count += 1
            source_info["rows"] = row_count
            source_info["bad_json_rows"] = bad_json
            source_files.append(source_info)
            if bad_json:
                access_issues.append(
                    {
                        "severity": "warning",
                        "source": str(query_path),
                        "issue": "bad_query_json_rows_skipped",
                        "count": bad_json,
                    }
                )
    return source_files, access_issues


def trec_dl_qrel_category(task: str, grade: float) -> tuple[str, int, list[str]]:
    if task == "passage":
        binary = int(grade >= 2.0)
        if grade == 1.0:
            return "trec_deep_passage_same_topic_not_answer", binary, ["same_topic_not_answer"]
    else:
        binary = int(grade >= 1.0)
    if binary:
        return "trec_deep_qrel_positive", binary, []
    return "trec_deep_qrel_nonrelevant", binary, ["nist_nonrelevant"]


def enrich_trec_dl_qrels(
    trec_dl_years: list[Path],
    output_path: Path,
    stats: dict[str, Counter],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    specs = [
        ("passage", "{year}qrels-pass.txt"),
        ("document", "{year}qrels-docs.txt"),
    ]
    with output_path.open("w", encoding="utf-8") as out:
        for year_dir in trec_dl_years:
            year = year_dir.name
            split_role = trec_dl_split_role(year)
            for task, pattern in specs:
                qrel_path = year_dir / pattern.format(year=year)
                if not qrel_path.exists():
                    access_issues.append(
                        {
                            "severity": "warning",
                            "source": str(qrel_path),
                            "issue": "missing_trec_dl_qrels",
                            "year": year,
                            "task": task,
                        }
                    )
                    continue
                dataset_id = trec_dl_dataset_id(year, task)
                meta = dataset_meta(dataset_id)
                row_count = 0
                bad_rows = 0
                source_info = fast_file_fingerprint(qrel_path)
                source_info.update(
                    {
                        "source_bank_id": f"trec_dl:{year}:{task}:qrels",
                        "row_kind": "trec_dl_qrel",
                        "dataset_id": dataset_id,
                        "split_role": split_role,
                    }
                )
                with qrel_path.open("r", encoding="utf-8") as handle:
                    for idx, line in enumerate(handle):
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 4:
                            bad_rows += 1
                            continue
                        raw_query_id, _iteration, raw_doc_id, grade_text = parts[:4]
                        try:
                            grade = float(grade_text)
                        except ValueError:
                            bad_rows += 1
                            continue
                        row_category, binary_label, hard_negative_type = trec_dl_qrel_category(
                            task, grade
                        )
                        enriched = {
                            "row_kind": "trec_dl_qrel",
                            "source_bank_id": f"trec_dl:{year}:{task}:qrels",
                            "source_path": str(qrel_path),
                            "source_row_index": idx,
                            "query_id": trec_dl_query_id(year, raw_query_id),
                            "doc_id": trec_dl_doc_id(year, task, raw_doc_id),
                            "raw_query_id": raw_query_id,
                            "raw_doc_id": raw_doc_id,
                            "label": grade,
                            "binary_label": binary_label,
                            "dataset_id": dataset_id,
                            "corpus_id": (
                                "beir15:msmarco"
                                if task == "passage"
                                else f"trec-dl:{year}:document"
                            ),
                            "domain_id": meta["domain_id"],
                            "task_type": meta["task_type"],
                            "q1_tier": meta["q1_tier"],
                            "split": f"trec-dl-{year}",
                            "split_role": split_role,
                            "row_category": row_category,
                            "candidate_source": ["trec_nist_pool"],
                            "hard_negative_type": hard_negative_type,
                            "positive_source": "trec_deep_qrel",
                            "label_priority": label_priority("trec_deep_qrel"),
                            "failure_tag": meta["failure_tag"],
                            "idf_scope": "local",
                            "atom_df_source": "not_materialized_cpu_file_bank",
                            "doc_length_scope": "corpus_local",
                            "collection_size": None,
                        }
                        out.write(json_dumps(enriched) + "\n")
                        bump_stats(stats, enriched)
                        row_count += 1
                source_info["rows"] = row_count
                source_info["bad_rows"] = bad_rows
                source_files.append(source_info)
                if bad_rows:
                    access_issues.append(
                        {
                            "severity": "warning",
                            "source": str(qrel_path),
                            "issue": "bad_trec_dl_qrel_rows_skipped",
                            "count": bad_rows,
                        }
                    )
    return source_files, access_issues


def write_trec_dl_queries(
    trec_dl_years: list[Path],
    output_path: Path,
    stats: dict[str, Counter],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out:
        for year_dir in trec_dl_years:
            year = year_dir.name
            query_path = year_dir / f"msmarco-test{year}-queries.tsv.gz"
            if not query_path.exists():
                access_issues.append(
                    {
                        "severity": "warning",
                        "source": str(query_path),
                        "issue": "missing_trec_dl_queries",
                        "year": year,
                    }
                )
                continue
            dataset_id = trec_dl_dataset_id(year, "passage")
            meta = dataset_meta(dataset_id)
            row_count = 0
            bad_rows = 0
            source_info = fast_file_fingerprint(query_path)
            source_info.update(
                {
                    "source_bank_id": f"trec_dl:{year}:queries",
                    "row_kind": "trec_dl_query",
                    "dataset_id": dataset_id,
                    "split_role": trec_dl_split_role(year),
                }
            )
            with open_text_maybe_gzip(query_path) as handle:
                for idx, line in enumerate(handle):
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    parts = line.split("\t", 1)
                    if len(parts) != 2:
                        bad_rows += 1
                        continue
                    raw_query_id, query_text = parts
                    enriched = {
                        "row_kind": "trec_dl_query",
                        "source_bank_id": f"trec_dl:{year}:queries",
                        "source_path": str(query_path),
                        "source_row_index": idx,
                        "query_id": trec_dl_query_id(year, raw_query_id),
                        "raw_query_id": raw_query_id,
                        "query_text": query_text,
                        "dataset_id": dataset_id,
                        "corpus_id": "beir15:msmarco",
                        "domain_id": meta["domain_id"],
                        "task_type": meta["task_type"],
                        "q1_tier": meta["q1_tier"],
                        "split": f"trec-dl-{year}",
                        "split_role": trec_dl_split_role(year),
                        "row_category": "query_metadata",
                        "candidate_source": [],
                        "hard_negative_type": [],
                        "positive_source": "none",
                        "label_priority": 4,
                        "failure_tag": meta["failure_tag"],
                    }
                    out.write(json_dumps(enriched) + "\n")
                    bump_stats(stats, enriched)
                    row_count += 1
            source_info["rows"] = row_count
            source_info["bad_rows"] = bad_rows
            source_files.append(source_info)
    return source_files, access_issues


def write_trec_dl_candidate_sources(
    trec_dl_years: list[Path],
    output_path: Path,
    stats: dict[str, Counter],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out:
        for year_dir in trec_dl_years:
            year = year_dir.name
            split_role = trec_dl_split_role(year)
            passage_path = year_dir / f"msmarco-passagetest{year}-top1000.tsv.gz"
            doc_path = year_dir / f"msmarco-doctest{year}-top100.gz"
            for task, path in [("passage", passage_path), ("document", doc_path)]:
                if not path.exists():
                    access_issues.append(
                        {
                            "severity": "warning",
                            "source": str(path),
                            "issue": "missing_trec_dl_candidate_source",
                            "year": year,
                            "task": task,
                        }
                    )
                    continue
                dataset_id = trec_dl_dataset_id(year, task)
                meta = dataset_meta(dataset_id)
                row_count = 0
                bad_rows = 0
                source_info = fast_file_fingerprint(path)
                source_info.update(
                    {
                        "source_bank_id": f"trec_dl:{year}:{task}:candidate_source",
                        "row_kind": "trec_dl_candidate_source",
                        "dataset_id": dataset_id,
                        "split_role": split_role,
                    }
                )
                with open_text_maybe_gzip(path) as handle:
                    for idx, line in enumerate(handle):
                        line = line.rstrip("\n")
                        if not line:
                            continue
                        if task == "passage":
                            parts = line.split("\t", 3)
                            if len(parts) != 4:
                                bad_rows += 1
                                continue
                            raw_query_id, raw_doc_id, query_text, doc_text = parts
                            rank = None
                            score = None
                        else:
                            parts = line.split()
                            if len(parts) < 6:
                                bad_rows += 1
                                continue
                            raw_query_id, _q0, raw_doc_id, rank_text, score_text, _run = parts[:6]
                            query_text = None
                            doc_text = None
                            try:
                                rank = int(rank_text)
                                score = float(score_text)
                            except ValueError:
                                bad_rows += 1
                                continue
                        enriched = {
                            "row_kind": "trec_dl_candidate_source",
                            "source_bank_id": (
                                f"trec_dl:{year}:{task}:candidate_source"
                            ),
                            "source_path": str(path),
                            "source_row_index": idx,
                            "query_id": trec_dl_query_id(year, raw_query_id),
                            "doc_id": trec_dl_doc_id(year, task, raw_doc_id),
                            "raw_query_id": raw_query_id,
                            "raw_doc_id": raw_doc_id,
                            "query_text": query_text,
                            "doc_text": doc_text,
                            "rank": rank,
                            "score": score,
                            "dataset_id": dataset_id,
                            "corpus_id": (
                                "beir15:msmarco"
                                if task == "passage"
                                else f"trec-dl:{year}:document"
                            ),
                            "domain_id": meta["domain_id"],
                            "task_type": meta["task_type"],
                            "q1_tier": meta["q1_tier"],
                            "split": f"trec-dl-{year}",
                            "split_role": split_role,
                            "row_category": "trec_dl_official_candidate_source",
                            "candidate_source": [
                                "official_top1000"
                                if task == "passage"
                                else "official_top100"
                            ],
                            "hard_negative_type": [],
                            "positive_source": "unlabeled_candidate_source",
                            "label_priority": 4,
                            "failure_tag": meta["failure_tag"],
                        }
                        out.write(json_dumps(enriched) + "\n")
                        bump_stats(stats, enriched)
                        row_count += 1
                source_info["rows"] = row_count
                source_info["bad_rows"] = bad_rows
                source_files.append(source_info)
    return source_files, access_issues


def write_stackexchange_archive_inventory(
    archives: list[Path],
    output_path: Path,
    stats: dict[str, Counter],
    materialization_status: str = "downloaded",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dataset_meta("stackexchange-archive")

    with output_path.open("w", encoding="utf-8") as out:
        for idx, archive in enumerate(archives):
            site = archive.name[:-3] if archive.name.endswith(".7z") else archive.stem
            source_bank_id = f"stackexchange_archive:{site}"
            source_info = fast_file_fingerprint(archive)
            source_info.update(
                {
                    "source_bank_id": source_bank_id,
                    "row_kind": "stackexchange_archive",
                    "dataset_id": "stackexchange-archive",
                    "site": site,
                    "materialization_status": materialization_status,
                    "rows": 1,
                }
            )
            source_files.append(source_info)
            row = {
                "row_kind": "stackexchange_archive",
                "source_bank_id": source_bank_id,
                "source_path": str(archive),
                "source_row_index": idx,
                "site": site,
                "dataset_id": "stackexchange-archive",
                "corpus_id": f"stackexchange:{site}",
                "domain_id": meta["domain_id"],
                "task_type": meta["task_type"],
                "q1_tier": meta["q1_tier"],
                "split_role": "raw_source",
                "row_category": "raw_7z_archive",
                "candidate_source": [],
                "hard_negative_type": [],
                "positive_source": "raw_archive_unparsed",
                "label_priority": 4,
                "failure_tag": meta["failure_tag"],
                "archive_size_bytes": archive.stat().st_size,
                "materialization_status": materialization_status,
            }
            out.write(json_dumps(row) + "\n")
            bump_stats(stats, row)

    return source_files, access_issues


def materialize_stackexchange_pairs(
    archives: list[Path],
    output_path: Path,
    stats: dict[str, Counter],
    max_accepted_per_site: int,
    max_duplicates_per_site: int,
    max_question_cache_per_site: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_files: list[dict[str, Any]] = []
    access_issues: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not archives:
        output_path.write_text("", encoding="utf-8")
        return source_files, access_issues

    seven_zip = find_7z_binary()
    if not seven_zip:
        output_path.write_text("", encoding="utf-8")
        access_issues.append(
            {
                "severity": "warning",
                "source": str(output_path),
                "issue": "stackexchange_parser_missing_7z",
                "detail": "Install 7z/7za/7zz to stream Posts.xml and PostLinks.xml.",
            }
        )
        return source_files, access_issues

    accepted_meta = dataset_meta("stackexchange-accepted-answer")
    duplicate_meta = dataset_meta("stackexchange-duplicate")

    with output_path.open("w", encoding="utf-8") as out:
        for archive in archives:
            site = archive.name[:-3] if archive.name.endswith(".7z") else archive.stem
            source_bank_id = f"stackexchange_archive:{site}:streamed_xml"
            source_info = fast_file_fingerprint(archive)
            source_info.update(
                {
                    "source_bank_id": source_bank_id,
                    "row_kind": "stackexchange_pair",
                    "dataset_id": "stackexchange-archive",
                    "site": site,
                    "max_accepted_per_site": max_accepted_per_site,
                    "max_duplicates_per_site": max_duplicates_per_site,
                    "max_question_cache_per_site": max_question_cache_per_site,
                }
            )

            question_cache: dict[str, dict[str, Any]] = {}
            pending_by_answer: dict[str, dict[str, Any]] = {}
            accepted_rows = 0
            duplicate_rows = 0
            posts_rows_scanned = 0
            postlinks_rows_scanned = 0

            try:
                if max_accepted_per_site > 0:
                    for idx, row in enumerate(iter_7z_xml_rows(seven_zip, archive, "Posts.xml")):
                        posts_rows_scanned = idx + 1
                        post_id = row.get("Id")
                        post_type = row.get("PostTypeId")
                        if not post_id:
                            continue
                        if post_type == "1":
                            question = stackexchange_question_record(site, row)
                            if len(question_cache) < max_question_cache_per_site:
                                question_cache[post_id] = question
                            accepted_answer_id = row.get("AcceptedAnswerId")
                            if (
                                accepted_answer_id
                                and accepted_rows + len(pending_by_answer)
                                < max_accepted_per_site
                            ):
                                pending_by_answer[accepted_answer_id] = question
                        elif post_type == "2":
                            question = pending_by_answer.pop(post_id, None)
                            if question is None:
                                continue
                            split_key = f"{site}:accepted:{question['post_id']}:{post_id}"
                            split_role = stable_stackexchange_split_role(split_key)
                            answer_text = clean_stackexchange_text(row.get("Body"))
                            enriched = {
                                "row_kind": "stackexchange_pair",
                                "source_bank_id": source_bank_id,
                                "source_path": str(archive),
                                "source_member": "Posts.xml",
                                "source_row_index": idx,
                                "site": site,
                                "relation_type": "accepted_answer",
                                "query_id": question["question_id"],
                                "doc_id": stackexchange_post_id(site, "a", post_id),
                                "raw_query_id": question["post_id"],
                                "raw_doc_id": post_id,
                                "query_title": question["title"],
                                "query_text": question["query_text"],
                                "doc_text": answer_text,
                                "label": 1,
                                "binary_label": 1,
                                "dataset_id": "stackexchange-accepted-answer",
                                "corpus_id": f"stackexchange:{site}",
                                "domain_id": accepted_meta["domain_id"],
                                "task_type": accepted_meta["task_type"],
                                "q1_tier": accepted_meta["q1_tier"],
                                "split": split_role,
                                "split_role": split_role,
                                "row_category": "stackexchange_accepted_answer_positive",
                                "candidate_source": ["stackexchange_accepted_answer"],
                                "hard_negative_type": [],
                                "positive_source": "stackexchange_accepted_answer",
                                "label_priority": label_priority(
                                    "stackexchange_accepted_answer"
                                ),
                                "failure_tag": accepted_meta["failure_tag"],
                                "idf_scope": "local",
                                "atom_df_source": "not_materialized_cpu_file_bank",
                                "doc_length_scope": "corpus_local",
                                "collection_size": None,
                                "question_score": question["score"],
                                "answer_score": parse_int_or_none(row.get("Score")),
                                "question_view_count": question["view_count"],
                                "question_answer_count": question["answer_count"],
                                "question_creation_date": question["creation_date"],
                                "answer_creation_date": row.get("CreationDate"),
                                "question_tags": question["tags"],
                                "content_license": row.get("ContentLicense")
                                or question["content_license"],
                            }
                            out.write(json_dumps(enriched) + "\n")
                            bump_stats(stats, enriched)
                            accepted_rows += 1
                            if accepted_rows >= max_accepted_per_site:
                                pending_by_answer.clear()
                                break
            except Exception as exc:  # noqa: BLE001 - keep source-specific issue context.
                access_issues.append(
                    {
                        "severity": "warning",
                        "source": str(archive),
                        "issue": "stackexchange_posts_parse_failed",
                        "site": site,
                        "detail": str(exc),
                    }
                )

            try:
                if max_duplicates_per_site > 0 and question_cache:
                    for idx, link in enumerate(
                        iter_7z_xml_rows(seven_zip, archive, "PostLinks.xml")
                    ):
                        postlinks_rows_scanned = idx + 1
                        if link.get("LinkTypeId") != "3":
                            continue
                        post_id = link.get("PostId")
                        related_post_id = link.get("RelatedPostId")
                        if not post_id or not related_post_id:
                            continue
                        query_question = question_cache.get(post_id)
                        related_question = question_cache.get(related_post_id)
                        if query_question is None or related_question is None:
                            continue
                        split_key = f"{site}:duplicate:{post_id}:{related_post_id}"
                        split_role = stable_stackexchange_split_role(split_key)
                        enriched = {
                            "row_kind": "stackexchange_pair",
                            "source_bank_id": source_bank_id,
                            "source_path": str(archive),
                            "source_member": "PostLinks.xml",
                            "source_row_index": idx,
                            "site": site,
                            "relation_type": "duplicate_question",
                            "query_id": query_question["question_id"],
                            "doc_id": related_question["question_id"],
                            "raw_query_id": post_id,
                            "raw_doc_id": related_post_id,
                            "query_title": query_question["title"],
                            "doc_title": related_question["title"],
                            "query_text": query_question["query_text"],
                            "doc_text": related_question["query_text"],
                            "label": 1,
                            "binary_label": 1,
                            "dataset_id": "stackexchange-duplicate",
                            "corpus_id": f"stackexchange:{site}",
                            "domain_id": duplicate_meta["domain_id"],
                            "task_type": duplicate_meta["task_type"],
                            "q1_tier": duplicate_meta["q1_tier"],
                            "split": split_role,
                            "split_role": split_role,
                            "row_category": "stackexchange_duplicate_question_positive",
                            "candidate_source": ["stackexchange_postlinks_duplicate"],
                            "hard_negative_type": [],
                            "positive_source": "stackexchange_duplicate_link",
                            "label_priority": label_priority(
                                "stackexchange_duplicate_link"
                            ),
                            "failure_tag": duplicate_meta["failure_tag"],
                            "idf_scope": "local",
                            "atom_df_source": "not_materialized_cpu_file_bank",
                            "doc_length_scope": "corpus_local",
                            "collection_size": None,
                            "query_score": query_question["score"],
                            "doc_score": related_question["score"],
                            "query_view_count": query_question["view_count"],
                            "doc_view_count": related_question["view_count"],
                            "query_tags": query_question["tags"],
                            "doc_tags": related_question["tags"],
                            "link_creation_date": link.get("CreationDate"),
                        }
                        out.write(json_dumps(enriched) + "\n")
                        bump_stats(stats, enriched)
                        duplicate_rows += 1
                        if duplicate_rows >= max_duplicates_per_site:
                            break
            except Exception as exc:  # noqa: BLE001 - keep source-specific issue context.
                access_issues.append(
                    {
                        "severity": "warning",
                        "source": str(archive),
                        "issue": "stackexchange_postlinks_parse_failed",
                        "site": site,
                        "detail": str(exc),
                    }
                )

            source_info.update(
                {
                    "rows": accepted_rows + duplicate_rows,
                    "accepted_answer_rows": accepted_rows,
                    "duplicate_question_rows": duplicate_rows,
                    "posts_rows_scanned": posts_rows_scanned,
                    "postlinks_rows_scanned": postlinks_rows_scanned,
                    "question_cache_rows": len(question_cache),
                }
            )
            source_files.append(source_info)

    return source_files, access_issues


def stats_to_json(stats: dict[str, Counter]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, counter in stats.items():
        if key == "split_role_source_balance":
            rows = []
            for (
                row_kind,
                split_role,
                dataset_id,
                domain_id,
                task_type,
                source_bank_id,
                row_category,
            ), count in counter.most_common():
                rows.append(
                    {
                        "row_kind": row_kind,
                        "split_role": split_role,
                        "dataset_id": dataset_id,
                        "domain_id": domain_id,
                        "task_type": task_type,
                        "source_bank_id": source_bank_id,
                        "row_category": row_category,
                        "rows": count,
                    }
                )
            out[key] = rows
        else:
            out[key] = dict(counter.most_common())
    return out


def build_access_issues(
    runs_root: Path,
    beir_root: Path,
    trec_dl_root: Path,
    stackexchange_root: Path,
    candidate_files: list[Path],
    beir_datasets: list[Path],
    trec_dl_years: list[Path],
    stackexchange_archives: list[Path],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not runs_root.exists():
        issues.append(
            {
                "severity": "error",
                "source": str(runs_root),
                "issue": "missing_runs_root",
                "detail": "No candidate rows can be discovered.",
            }
        )
    if not candidate_files:
        issues.append(
            {
                "severity": "error",
                "source": str(runs_root),
                "issue": "missing_candidate_rows",
                "detail": EXPECTED_Q1_SOURCES["candidate_c6_continuity"],
            }
        )
    if not beir_root.exists():
        issues.append(
            {
                "severity": "error",
                "source": str(beir_root),
                "issue": "missing_beir_official_root",
                "detail": EXPECTED_Q1_SOURCES["beir_official"],
            }
        )
    available = {p.name for p in beir_datasets}
    for required in [
        "fiqa",
        "scifact",
        "nfcorpus",
        "quora",
        "trec-covid",
        "nq",
        "hotpotqa",
        "dbpedia-entity",
        "fever",
        "climate-fever",
        "scidocs",
        "arguana",
        "webis-touche2020",
        "cqadupstack",
        "msmarco",
    ]:
        if required not in available:
            issues.append(
                {
                    "severity": "warning",
                    "source": str(beir_root / required),
                    "issue": "missing_expected_beir_dataset",
                    "dataset_id": required,
                }
            )
    if not trec_dl_years:
        issues.append(
            {
                "severity": "warning",
                "source": str(trec_dl_root),
                "issue": "not_materialized_in_local_q1_data_v1",
                "detail": EXPECTED_Q1_SOURCES["trec_dl"],
            }
        )
    if not stackexchange_archives:
        issues.append(
            {
                "severity": "warning",
                "source": str(stackexchange_root),
                "issue": "not_materialized_in_local_q1_data_v1",
                "detail": EXPECTED_Q1_SOURCES["stackexchange"],
            }
        )
    for missing_source, detail in [
        ("lotte", EXPECTED_Q1_SOURCES["lotte"]),
        ("bright", EXPECTED_Q1_SOURCES["bright"]),
    ]:
        issues.append(
            {
                "severity": "info",
                "source": missing_source,
                "issue": "not_materialized_in_local_q1_data_v1",
                "detail": detail,
            }
        )
    return issues


def add_candidate_surface_issues(
    access_issues: list[dict[str, Any]],
    beir_datasets: list[Path],
    stats_json: dict[str, Any],
) -> None:
    candidate_datasets = {
        row["dataset_id"]
        for row in stats_json.get("split_role_source_balance", [])
        if row.get("row_kind") == "candidate_row" and row.get("dataset_id") != "unknown"
    }
    for dataset_dir in beir_datasets:
        dataset_id = dataset_dir.name
        if dataset_id in candidate_datasets:
            continue
        access_issues.append(
            {
                "severity": "info",
                "source": str(dataset_dir),
                "issue": "qrels_only_no_candidate_surface_detected",
                "dataset_id": dataset_id,
                "detail": "Included as BEIR qrel/query metadata rows; no local candidate_rows.jsonl source was found for this dataset.",
            }
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--beir-root", type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument("--trec-dl-root", type=Path, default=DEFAULT_TREC_DL_ROOT)
    parser.add_argument(
        "--stackexchange-root",
        type=Path,
        default=DEFAULT_STACKEXCHANGE_ROOT,
    )
    parser.add_argument("--stackexchange-max-accepted-per-site", type=int, default=2000)
    parser.add_argument("--stackexchange-max-duplicates-per-site", type=int, default=1000)
    parser.add_argument("--stackexchange-max-question-cache-per-site", type=int, default=50000)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir: Path = args.output_dir
    rows_dir = output_dir / "rows"
    stats_dir = output_dir / "stats"
    manifest_dir = output_dir / "manifest"
    for directory in [rows_dir, stats_dir, manifest_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    started_at = utc_now()
    candidate_files = discover_candidate_files(args.runs_root)
    beir_datasets = discover_beir_datasets(args.beir_root)
    trec_dl_years = discover_trec_dl_years(args.trec_dl_root)
    stackexchange_archives = discover_stackexchange_archives(args.stackexchange_root)
    access_issues = build_access_issues(
        args.runs_root,
        args.beir_root,
        args.trec_dl_root,
        args.stackexchange_root,
        candidate_files,
        beir_datasets,
        trec_dl_years,
        stackexchange_archives,
    )

    stats: dict[str, Counter] = defaultdict(Counter)
    collection_sizes = build_collection_sizes(beir_datasets)

    candidate_sources, candidate_issues = enrich_candidate_rows(
        candidate_files,
        collection_sizes,
        rows_dir / "candidate_rows.enriched.jsonl",
        stats,
    )
    qrel_sources, qrel_issues = enrich_beir_qrels(
        beir_datasets, collection_sizes, rows_dir / "beir_qrels.enriched.jsonl", stats
    )
    query_sources, query_issues = write_query_inventory(
        beir_datasets, collection_sizes, rows_dir / "beir_queries.enriched.jsonl"
    )
    trec_qrel_sources, trec_qrel_issues = enrich_trec_dl_qrels(
        trec_dl_years, rows_dir / "trec_dl_qrels.enriched.jsonl", stats
    )
    trec_query_sources, trec_query_issues = write_trec_dl_queries(
        trec_dl_years, rows_dir / "trec_dl_queries.enriched.jsonl", stats
    )
    trec_candidate_sources, trec_candidate_issues = write_trec_dl_candidate_sources(
        trec_dl_years, rows_dir / "trec_dl_candidate_sources.enriched.jsonl", stats
    )
    stackexchange_sources, stackexchange_issues = write_stackexchange_archive_inventory(
        stackexchange_archives,
        rows_dir / "stackexchange_archives.enriched.jsonl",
        stats,
        materialization_status="parsed_with_streaming_xml",
    )
    stackexchange_pair_sources, stackexchange_pair_issues = materialize_stackexchange_pairs(
        stackexchange_archives,
        rows_dir / "stackexchange_pairs.enriched.jsonl",
        stats,
        args.stackexchange_max_accepted_per_site,
        args.stackexchange_max_duplicates_per_site,
        args.stackexchange_max_question_cache_per_site,
    )
    access_issues.extend(candidate_issues)
    access_issues.extend(qrel_issues)
    access_issues.extend(query_issues)
    access_issues.extend(trec_qrel_issues)
    access_issues.extend(trec_query_issues)
    access_issues.extend(trec_candidate_issues)
    access_issues.extend(stackexchange_issues)
    access_issues.extend(stackexchange_pair_issues)

    stats_json = stats_to_json(stats)
    add_candidate_surface_issues(access_issues, beir_datasets, stats_json)
    write_json(stats_dir / "split_role_source_balance.json", stats_json)
    write_json(stats_dir / "collection_sizes.json", collection_sizes)

    source_files = (
        candidate_sources
        + qrel_sources
        + query_sources
        + trec_qrel_sources
        + trec_query_sources
        + trec_candidate_sources
        + stackexchange_sources
        + stackexchange_pair_sources
    )
    total_rows = {
        "candidate_rows": sum(item.get("rows", 0) for item in candidate_sources),
        "beir_qrel_rows": sum(item.get("rows", 0) for item in qrel_sources),
        "beir_query_rows": sum(item.get("rows", 0) for item in query_sources),
        "trec_dl_qrel_rows": sum(item.get("rows", 0) for item in trec_qrel_sources),
        "trec_dl_query_rows": sum(item.get("rows", 0) for item in trec_query_sources),
        "trec_dl_candidate_source_rows": sum(
            item.get("rows", 0) for item in trec_candidate_sources
        ),
        "stackexchange_archive_rows": sum(
            item.get("rows", 0) for item in stackexchange_sources
        ),
        "stackexchange_pair_rows": sum(
            item.get("rows", 0) for item in stackexchange_pair_sources
        ),
    }
    status = "ready"
    if any(issue["severity"] == "error" for issue in access_issues):
        status = "partial"
    elif any(issue["issue"].endswith("no_candidate_surface_detected") for issue in access_issues):
        status = "partial"

    lineage = {
        "artifact_id": "RLT-SAE-Q1-DATA",
        "version": "v1",
        "created_at": started_at,
        "completed_at": utc_now(),
        "command": " ".join([os.path.basename(__file__)] + sys.argv[1:]),
        "cpu_only": True,
        "forbidden_operations_not_performed": [
            "gpu_precompute",
            "torch_gpu",
            "embedding_export",
            "training",
            "tmux_training",
            "checkpoint_delete",
            "remote_branch_update",
        ],
        "inputs": {
            "runs_root": str(args.runs_root),
            "beir_root": str(args.beir_root),
            "trec_dl_root": str(args.trec_dl_root),
            "stackexchange_root": str(args.stackexchange_root),
            "candidate_files": [str(p) for p in candidate_files],
            "beir_datasets": [p.name for p in beir_datasets],
            "trec_dl_years": [p.name for p in trec_dl_years],
            "stackexchange_archives": [str(p) for p in stackexchange_archives],
            "stackexchange_max_accepted_per_site": args.stackexchange_max_accepted_per_site,
            "stackexchange_max_duplicates_per_site": args.stackexchange_max_duplicates_per_site,
            "stackexchange_max_question_cache_per_site": (
                args.stackexchange_max_question_cache_per_site
            ),
        },
        "outputs": {
            "candidate_rows_enriched": str(rows_dir / "candidate_rows.enriched.jsonl"),
            "beir_qrels_enriched": str(rows_dir / "beir_qrels.enriched.jsonl"),
            "beir_queries_enriched": str(rows_dir / "beir_queries.enriched.jsonl"),
            "trec_dl_qrels_enriched": str(rows_dir / "trec_dl_qrels.enriched.jsonl"),
            "trec_dl_queries_enriched": str(rows_dir / "trec_dl_queries.enriched.jsonl"),
            "trec_dl_candidate_sources_enriched": str(
                rows_dir / "trec_dl_candidate_sources.enriched.jsonl"
            ),
            "stackexchange_archives_enriched": str(
                rows_dir / "stackexchange_archives.enriched.jsonl"
            ),
            "stackexchange_pairs_enriched": str(
                rows_dir / "stackexchange_pairs.enriched.jsonl"
            ),
            "split_role_source_balance": str(stats_dir / "split_role_source_balance.json"),
            "collection_sizes": str(stats_dir / "collection_sizes.json"),
            "manifest": str(manifest_dir / "manifest.json"),
            "lineage": str(manifest_dir / "lineage.json"),
        },
        "source_files": source_files,
    }
    manifest = {
        "artifact_id": "RLT-SAE-Q1-DATA",
        "version": "v1",
        "status": status,
        "created_at": started_at,
        "output_dir": str(output_dir),
        "total_rows": total_rows,
        "dataset_count": len(collection_sizes),
        "source_file_count": len(source_files),
        "access_issues": access_issues,
        "metadata_contract": {
            "required_row_fields": [
                "query_id",
                "dataset_id",
                "corpus_id",
                "domain_id",
                "task_type",
                "split_role",
                "row_category",
                "candidate_source",
                "hard_negative_type",
                "positive_source",
                "label_priority",
                "failure_tag",
                "idf_scope",
                "collection_size",
            ],
            "label_priority": {
                "0": "human_qrel",
                "1": "trec_deep_qrel",
                "2": "weak_human_qrel_or_strong_pseudo_or_stackexchange_community_label",
                "3": "dense_teacher",
                "4": "heuristic_or_candidate_labels",
            },
        },
        "stats_preview": {
            "by_row_kind": stats_json.get("by_row_kind", {}),
            "by_split_role": stats_json.get("by_split_role", {}),
            "by_dataset": stats_json.get("by_dataset", {}),
            "by_q1_tier": stats_json.get("by_q1_tier", {}),
        },
    }
    write_json(manifest_dir / "lineage.json", lineage)
    write_json(manifest_dir / "manifest.json", manifest)
    write_json(output_dir / "README.json", {"manifest": str(manifest_dir / "manifest.json")})

    print(json.dumps({"output_dir": str(output_dir), "status": status, **total_rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
