#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


SURFACE_ROOTS = {
    'qa_heldout': Path(
        '/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/'
        'candidate_roots/qa_heldout/B800'
    ),
    'mix_dev_fullold': Path(
        '/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/'
        'candidate_roots/mix_dev_fullold/B800'
    ),
}

BEIR_OFFICIAL_ROOT = Path('/home/huoju/leask/data/beir_official')


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            count += 1
    return count


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    exists = path.exists()
    is_file = path.is_file()
    is_symlink = path.is_symlink()
    stat_path = path
    try:
        stat = stat_path.stat()
    except FileNotFoundError:
        stat = None
    record: dict[str, Any] = {
        'path': str(path),
        'exists': exists,
        'is_file': is_file,
        'is_symlink': is_symlink,
        'resolved_path': str(path.resolve(strict=False)),
        'size_bytes': stat.st_size if stat is not None else None,
        'mtime_ns': stat.st_mtime_ns if stat is not None else None,
        'sha256': file_sha256(path) if is_file else None,
    }
    return record


def stable_bucket(value: str, modulo: int = 1000) -> int:
    digest = hashlib.sha256(value.encode('utf-8')).hexdigest()
    return int(digest[:16], 16) % modulo


def split_for_query(query_id: str) -> str:
    bucket = stable_bucket(query_id)
    if bucket < 800:
        return 'train'
    if bucket < 900:
        return 'validation'
    return 'test'


ID_KIND_MARKERS = {'d', 'q', 'synq'}


def parse_beir15_id(identifier: str) -> tuple[str, str, str]:
    parts = identifier.split(':')
    if len(parts) >= 4 and parts[0] == 'beir15':
        for index in range(2, len(parts)):
            if parts[index] in ID_KIND_MARKERS:
                return ':'.join(parts[1:index]), parts[index], ':'.join(parts[index + 1 :])
        return parts[1], parts[2], ':'.join(parts[3:])
    return 'unknown', 'unknown', identifier


def dataset_dir_name(dataset: str) -> str:
    return dataset.replace(':', '-').replace('webis-touche-2020', 'webis-touche2020')


def dataset_from_id(identifier: str) -> str:
    dataset, _kind, _raw = parse_beir15_id(identifier)
    return dataset


def raw_id(identifier: str) -> str:
    _dataset, _kind, raw = parse_beir15_id(identifier)
    return raw


def first_positive_rank(labels: Sequence[float], *, limit: int | None = None) -> int | None:
    rows = labels if limit is None else labels[:limit]
    for index, label in enumerate(rows, start=1):
        if float(label) > 0.0:
            return index
    return None


def ndcg_at(labels: Sequence[float], k: int) -> float:
    top = [float(value) for value in labels[:k]]
    gains = [
        (math.pow(2.0, max(label, 0.0)) - 1.0) / math.log2(index + 2.0)
        for index, label in enumerate(top)
    ]
    dcg = sum(gains)
    ideal_labels = sorted((float(value) for value in labels), reverse=True)[:k]
    ideal = sum(
        (math.pow(2.0, max(label, 0.0)) - 1.0) / math.log2(index + 2.0)
        for index, label in enumerate(ideal_labels)
    )
    return dcg / ideal if ideal > 0.0 else 0.0


def mrr_at(labels: Sequence[float], k: int) -> float:
    rank = first_positive_rank(labels, limit=k)
    return 1.0 / rank if rank is not None else 0.0


def hit_at(labels: Sequence[float], k: int) -> float:
    return 1.0 if first_positive_rank(labels, limit=k) is not None else 0.0


def per_query_metrics(labels: Sequence[float]) -> dict[str, float | int | None]:
    rank = first_positive_rank(labels)
    return {
        'ndcg@10': ndcg_at(labels, 10),
        'ndcg@20': ndcg_at(labels, 20),
        'ndcg@100': ndcg_at(labels, 100),
        'mrr@20': mrr_at(labels, 20),
        'hit@20': hit_at(labels, 20),
        'hit@50': hit_at(labels, 50),
        'hit@100': hit_at(labels, 100),
        'first_positive_rank': rank,
    }


METRIC_KEYS = (
    'ndcg@10',
    'ndcg@20',
    'ndcg@100',
    'mrr@20',
    'hit@20',
    'hit@50',
    'hit@100',
)


def summarize_metric_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: statistics.fmean(float(row.get(key, 0.0)) for row in rows)
        for key in METRIC_KEYS
    }


def paired_bootstrap(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    *,
    metrics: Sequence[str] = METRIC_KEYS,
    samples: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    if len(baseline_rows) != len(candidate_rows):
        raise ValueError('baseline and candidate rows must have the same length')
    n = len(baseline_rows)
    if n == 0:
        return {
            metric: {'mean_delta': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0}
            for metric in metrics
        }
    deltas_by_metric = {
        metric: [
            float(candidate.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
            for baseline, candidate in zip(baseline_rows, candidate_rows)
        ]
        for metric in metrics
    }
    if samples <= 0:
        return {
            metric: {
                'mean_delta': statistics.fmean(deltas),
                'ci95_low': statistics.fmean(deltas),
                'ci95_high': statistics.fmean(deltas),
            }
            for metric, deltas in deltas_by_metric.items()
        }
    rng = random.Random(seed)
    output: dict[str, dict[str, float]] = {}
    for metric, deltas in deltas_by_metric.items():
        means: list[float] = []
        for _sample in range(samples):
            total = 0.0
            for _ in range(n):
                total += deltas[rng.randrange(n)]
            means.append(total / n)
        means.sort()
        low_index = min(len(means) - 1, max(0, int(0.025 * len(means))))
        high_index = min(len(means) - 1, max(0, int(0.975 * len(means)) - 1))
        output[metric] = {
            'mean_delta': statistics.fmean(deltas),
            'ci95_low': means[low_index],
            'ci95_high': means[high_index],
        }
    return output


def sort_with_scores(
    doc_ids: Sequence[str],
    labels: Sequence[float],
    scores: Sequence[float],
    *,
    rerank_depth: int,
) -> tuple[list[str], list[float], list[float]]:
    depth = min(rerank_depth, len(doc_ids))
    head = list(range(depth))
    head.sort(key=lambda index: (-float(scores[index]), index))
    order = head + list(range(depth, len(doc_ids)))
    return (
        [str(doc_ids[index]) for index in order],
        [float(labels[index]) for index in order],
        [float(scores[index]) for index in order],
    )


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean_by_group(rows: Sequence[dict[str, Any]], group_key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key) or 'unknown')].append(row)
    return {
        key: {'queries': len(items), **summarize_metric_rows(items)}
        for key, items in sorted(groups.items())
    }


def count_distribution(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def cohort_for_first_positive(rank: int | None) -> str:
    if rank is None:
        return 'pool_miss'
    if rank <= 20:
        return 'rrf_hit_control'
    if rank <= 50:
        return 'headroom_21_50'
    if rank <= 100:
        return 'boundary_51_100'
    return 'headroom_101_800'
