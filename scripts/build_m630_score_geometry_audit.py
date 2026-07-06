#!/usr/bin/env python3
"""Build M630 P1-vs-dense score-geometry audit and calibration rows.

M630 is a first-stage diagnostic/training line.  It freezes P1.3-a010 and
uses aligned dense top100 rankings only as audit/training targets.  BM25 and
fixed fused scores are not model features here.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_m628_top100_promotion_dataset import atom_features
from build_m628_top100_promotion_dataset import idf_from_token_sets
from build_m628_top100_promotion_dataset import lexical_features
from build_m628_top100_promotion_dataset import load_atom_rows
from build_m628_top100_promotion_dataset import text_from_atom
from build_m628_top100_promotion_dataset import tokenize
from build_m629_native_boundary_dataset import dataset_from_gap_path
from build_m629_native_boundary_dataset import gap_paths
from build_m629_native_boundary_dataset import iter_jsonl
from build_m629_native_boundary_dataset import stable_split
from train_m629_native_boundary_ranker import rank_value
from train_m629_native_boundary_ranker import reciprocal_rank


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m630_p1p4_score_geometry_audit_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M630 P1-vs-dense score geometry audit dataset.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-query-jsonl', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--datasets')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--dense-top-k', type=int, default=100)
    parser.add_argument('--dense-temperature', type=float, default=20.0)
    parser.add_argument('--split-salt', default='m630-p1p4-v1')
    parser.add_argument('--train-fraction', type=float, default=0.8)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.dense_top_k <= 0:
        raise ValueError('--dense-top-k must be positive')
    if args.dense_temperature <= 0.0:
        raise ValueError('--dense-temperature must be positive')
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1')


def parse_datasets(value: str | None) -> set[str] | None:
    if value is None:
        return None
    result = {item.strip() for item in value.split(',') if item.strip()}
    return result or None


def dense_rankings_path(dense_root: Path, dataset: str) -> Path:
    return dense_root / dataset / 'dense_rankings.jsonl'


def load_dense_rankings(
    path: Path,
    *,
    dense_top_k: int,
) -> dict[str, list[str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rankings: dict[str, list[str]] = {}
    for row in iter_jsonl(path):
        doc_ids = row.get('doc_ids')
        if not isinstance(doc_ids, list):
            raise ValueError(f'{path}: doc_ids must be a list')
        rankings[str(row['query_id'])] = [
            str(doc_id) for doc_id in doc_ids[:dense_top_k]
        ]
    return rankings


def dense_target_raw(rank: int | None, *, temperature: float) -> float:
    if rank is None:
        return 0.0
    return math.exp(-float(rank - 1) / temperature)


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(xs, ys, strict=True)
    )
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    denom = math.sqrt(x_var * y_var)
    return None if denom <= 0.0 else numerator / denom


def percentile(value: float, values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(1 for item in values if item <= value) / len(values)


def rank_percentile(rank: int | None, *, max_rank: int) -> float:
    if rank is None or max_rank <= 1:
        return 0.0
    return max(0.0, 1.0 - ((rank - 1.0) / (max_rank - 1.0)))


def softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    denom = sum(exps)
    if denom <= 0.0:
        return [0.0 for _item in values]
    return [value / denom for value in exps]


def kl_divergence(target: list[float], candidate: list[float]) -> float | None:
    if len(target) != len(candidate) or not target:
        return None
    total = 0.0
    used = False
    for t_value, c_value in zip(target, candidate, strict=True):
        if t_value <= 0.0:
            continue
        used = True
        total += t_value * math.log(t_value / max(c_value, 1e-12))
    return total if used else None


def dcg(rels: list[float]) -> float:
    return sum(
        (2.0 ** rel - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(rels, start=1)
    )


def qrel_stats(rows: list[dict[str, Any]]) -> dict[str, float]:
    rels = [
        float(row.get('rel_score') or 1.0)
        for row in rows
        if int(row.get('label') or 0) > 0
    ]
    return {
        'qrel_count_total': float(len(rels)),
        'qrel_ideal_dcg_10': dcg(sorted(rels, reverse=True)[:10]),
    }


def p1_candidate_rows(
    rows: list[dict[str, Any]],
    *,
    candidate_k: int,
) -> list[dict[str, Any]]:
    candidates = []
    for row in rows:
        if row.get('candidate_present') is False:
            continue
        p1_rank = rank_value(row, 'p1_rank')
        if p1_rank is None or p1_rank > candidate_k:
            continue
        candidates.append(row)
    return sorted(
        candidates,
        key=lambda row: (rank_value(row, 'p1_rank') or 10**9, str(row['doc_id'])),
    )


def p1_query_local_features(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    scores = [numeric(row, 'p1_score') for row in rows]
    mean_score = sum(scores) / len(scores) if scores else 0.0
    variance = (
        sum((value - mean_score) ** 2 for value in scores) / len(scores)
        if scores else 0.0
    )
    std_score = math.sqrt(variance)
    max_rank = max((rank_value(row, 'p1_rank') or 0 for row in rows), default=0)
    result = {}
    for row in rows:
        doc_id = str(row['doc_id'])
        score = numeric(row, 'p1_score')
        result[doc_id] = {
            'p1_rank_pct': rank_percentile(
                rank_value(row, 'p1_rank'),
                max_rank=max_rank,
            ),
            'p1_score_pct': percentile(score, scores),
            'p1_score_qz': (
                0.0 if std_score <= 0.0 else (score - mean_score) / std_score
            ),
        }
    return result


def query_audit(
    *,
    candidate_rows: list[dict[str, Any]],
    dataset: str,
    dense_docs: list[str],
    dense_temperature: float,
    dense_top_k: int,
    query_id: str,
) -> dict[str, Any]:
    dense_docs = dense_docs[:dense_top_k]
    dense_rank = {doc_id: index + 1 for index, doc_id in enumerate(dense_docs)}
    candidate_doc_ids = {str(row['doc_id']) for row in candidate_rows}
    p1_top100 = {
        str(row['doc_id'])
        for row in candidate_rows
        if (rank_value(row, 'p1_rank') or 10**9) <= 100
    }
    dense_set = set(dense_docs)
    common_docs = [doc_id for doc_id in dense_docs if doc_id in candidate_doc_ids]
    dense_rank_values = [float(dense_rank[doc_id]) for doc_id in common_docs]
    p1_rank_by_doc = {
        str(row['doc_id']): rank_value(row, 'p1_rank')
        for row in candidate_rows
    }
    p1_rank_values = [
        float(p1_rank_by_doc[doc_id] or 10**9)
        for doc_id in common_docs
    ]
    target_raw = [
        dense_target_raw(
            dense_rank.get(str(row['doc_id'])),
            temperature=dense_temperature,
        )
        for row in candidate_rows
    ]
    target_sum = sum(target_raw)
    target_dist = (
        [value / target_sum for value in target_raw]
        if target_sum > 0.0 else []
    )
    p1_dist = softmax([numeric(row, 'p1_zscore') for row in candidate_rows])
    kl = (
        kl_divergence(target_dist, p1_dist)
        if target_dist and len(target_dist) == len(p1_dist) else None
    )
    dense_total_mass = sum(
        dense_target_raw(index + 1, temperature=dense_temperature)
        for index, _doc_id in enumerate(dense_docs)
    )
    missing_dense_docs = [
        doc_id for doc_id in dense_docs if doc_id not in candidate_doc_ids
    ]
    missing_dense_mass = sum(
        dense_target_raw(dense_rank[doc_id], temperature=dense_temperature)
        for doc_id in missing_dense_docs
    )
    return {
        'dataset': dataset,
        'dense_pairwise_order_agreement': dense_pairwise_order_agreement(
            dense_docs=dense_docs,
            p1_rank_by_doc=p1_rank_by_doc,
        ),
        'dense_rank_p1_rank_pearson': pearson(dense_rank_values, p1_rank_values),
        'dense_target_missing_mass_share': (
            missing_dense_mass / dense_total_mass if dense_total_mass else 0.0
        ),
        'dense_top100_in_p1_candidate': len(common_docs),
        'dense_top100_in_p1_candidate_rate': (
            len(common_docs) / len(dense_docs) if dense_docs else 0.0
        ),
        'dense_top100_in_p1_top100': len(dense_set & p1_top100),
        'dense_top100_in_p1_top100_rate': (
            len(dense_set & p1_top100) / len(dense_docs) if dense_docs else 0.0
        ),
        'dense_top100_missing_p1_candidate': len(missing_dense_docs),
        'p1_candidate_count': len(candidate_rows),
        'p1_softmax_dense_kl': kl,
        'p1_top100_dense_precision': (
            len(dense_set & p1_top100) / len(p1_top100) if p1_top100 else 0.0
        ),
        'query_id': query_id,
    }


def dense_pairwise_order_agreement(
    *,
    dense_docs: list[str],
    p1_rank_by_doc: dict[str, int | None],
) -> float | None:
    present = [doc_id for doc_id in dense_docs if p1_rank_by_doc.get(doc_id)]
    if len(present) < 2:
        return None
    agreed = 0
    total = 0
    for left_index, left_doc in enumerate(present):
        left_rank = p1_rank_by_doc[left_doc] or 10**9
        for right_doc in present[left_index + 1:]:
            total += 1
            if left_rank < (p1_rank_by_doc[right_doc] or 10**9):
                agreed += 1
    return agreed / total if total else None


def enrich_rows(
    *,
    args: argparse.Namespace,
    candidate_rows: list[dict[str, Any]],
    dataset: str,
    dense_rank: dict[str, int],
    doc_atoms: dict[str, dict[str, Any]],
    doc_tokens: dict[str, set[str]],
    idf: dict[str, float],
    query_atoms: dict[str, dict[str, Any]],
    query_tokens_by_id: dict[str, set[str]],
    query_qrel_stats: dict[str, float],
    query_id: str,
) -> list[dict[str, Any]]:
    query_features = p1_query_local_features(candidate_rows)
    query_tokens = query_tokens_by_id.get(query_id, set())
    enriched = []
    for row in candidate_rows:
        doc_id = str(row['doc_id'])
        p1_rank = rank_value(row, 'p1_rank')
        d_rank = dense_rank.get(doc_id)
        out = {
            'atom_conflict_rate': 0.0,
            'atom_negative_mass': 0.0,
            'atom_positive_mass': 0.0,
            'atom_shared_count': 0.0,
            'atom_shared_doc_frac': 0.0,
            'atom_shared_query_frac': 0.0,
            'atom_signed_dot': 0.0,
            'atom_weighted_overlap': 0.0,
            'candidate_present': True,
            'dataset': dataset,
            'dense_rank': d_rank,
            'dense_target_raw': dense_target_raw(
                d_rank,
                temperature=args.dense_temperature,
            ),
            'dense_top10': bool(d_rank is not None and d_rank <= 10),
            'dense_top100': d_rank is not None,
            'doc_id': doc_id,
            'has_doc_text': 1.0 if doc_id in doc_atoms else 0.0,
            'has_query_text': 1.0 if query_id in query_atoms else 0.0,
            'is_p1_top100': bool(p1_rank is not None and p1_rank <= 100),
            'label': int(row.get('label') or 0),
            'p1_rank': p1_rank,
            'p1_rr': reciprocal_rank(p1_rank),
            'p1_score': row.get('p1_score'),
            'p1_zscore': row.get('p1_zscore'),
            'qrel_count_total': query_qrel_stats['qrel_count_total'],
            'qrel_ideal_dcg_10': query_qrel_stats['qrel_ideal_dcg_10'],
            'query_id': query_id,
            'rel_score': float(row.get('rel_score') or 0.0),
            'split': stable_split(
                dataset=dataset,
                query_id=query_id,
                split_salt=args.split_salt,
                train_fraction=args.train_fraction,
            ),
        }
        out.update(query_features.get(doc_id, {}))
        out.update(lexical_features(
            doc_tokens=doc_tokens.get(doc_id, set()),
            idf=idf,
            query_tokens=query_tokens,
        ))
        out['term_coverage'] = out['lexical_coverage']
        out.update(atom_features(
            doc_row=doc_atoms.get(doc_id),
            query_row=query_atoms.get(query_id),
        ))
        enriched.append(out)
    return enriched


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for row in rows for key in row})
    out: dict[str, Any] = {'query_count': len(rows)}
    for key in keys:
        values = [
            float(row[key])
            for row in rows
            if isinstance(row.get(key), (int, float)) and row.get(key) is not None
        ]
        if values:
            out[key] = sum(values) / len(values)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_jsonl = (
        args.output_jsonl
        or output_root / 'm630_p1p4_score_geometry_dataset.jsonl'
    )
    output_json = (
        args.output_json
        or output_root / 'm630_p1p4_score_geometry_audit.json'
    )
    output_query_jsonl = (
        args.output_query_jsonl
        or output_root / 'm630_p1p4_score_geometry_query_audit.jsonl'
    )
    output_md = (
        args.output_md
        or output_root / 'm630_p1p4_score_geometry_audit.md'
    )
    selected_datasets = parse_datasets(args.datasets)
    started = time.monotonic()
    query_audits = []
    dataset_audits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_queries: dict[str, set[str]] = {'eval': set(), 'train': set()}
    row_count = 0
    with output_jsonl.open('w', encoding='utf-8') as row_handle:
        for gap_path in gap_paths(args.gap_root):
            dataset = dataset_from_gap_path(gap_path)
            if selected_datasets is not None and dataset not in selected_datasets:
                continue
            dense_rankings = load_dense_rankings(
                dense_rankings_path(args.dense_root, dataset),
                dense_top_k=args.dense_top_k,
            )
            rows_by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in iter_jsonl(gap_path):
                rows_by_query[str(row['query_id'])].append(row)
            candidates_by_query = {
                query_id: p1_candidate_rows(
                    rows,
                    candidate_k=args.candidate_k,
                )
                for query_id, rows in sorted(rows_by_query.items())
                if query_id in dense_rankings
            }
            qrel_stats_by_query = {
                query_id: qrel_stats(rows)
                for query_id, rows in sorted(rows_by_query.items())
                if query_id in dense_rankings
            }
            dataset_root = args.atom_root / dataset
            query_atoms = load_atom_rows(
                dataset_root / 'queries.p1_atoms.jsonl',
                ids=set(candidates_by_query),
            )
            doc_ids = {
                str(row['doc_id'])
                for candidates in candidates_by_query.values()
                for row in candidates
            }
            doc_atoms = load_atom_rows(
                dataset_root / 'documents.p1_atoms.jsonl',
                ids=doc_ids,
            )
            query_tokens_by_id = {
                query_id: tokenize(text_from_atom(query_atoms.get(query_id)))
                for query_id in candidates_by_query
            }
            doc_tokens = {
                doc_id: tokenize(text_from_atom(doc_atoms.get(doc_id)))
                for doc_id in doc_ids
            }
            idf = idf_from_token_sets(doc_tokens.values())
            for query_id, candidates in candidates_by_query.items():
                dense_docs = dense_rankings.get(query_id)
                if not dense_docs:
                    continue
                audit = query_audit(
                    candidate_rows=candidates,
                    dataset=dataset,
                    dense_docs=dense_docs,
                    dense_temperature=args.dense_temperature,
                    dense_top_k=args.dense_top_k,
                    query_id=query_id,
                )
                query_audits.append(audit)
                dataset_audits[dataset].append(audit)
                dense_rank = {
                    doc_id: index + 1
                    for index, doc_id in enumerate(dense_docs[:args.dense_top_k])
                }
                for out in enrich_rows(
                    args=args,
                    candidate_rows=candidates,
                    dataset=dataset,
                    dense_rank=dense_rank,
                    doc_atoms=doc_atoms,
                    doc_tokens=doc_tokens,
                    idf=idf,
                    query_atoms=query_atoms,
                    query_tokens_by_id=query_tokens_by_id,
                    query_qrel_stats=qrel_stats_by_query[query_id],
                    query_id=query_id,
                ):
                    row_handle.write(json.dumps(out, sort_keys=True) + '\n')
                    row_count += 1
                    split_queries[out['split']].add(f'{dataset}\0{query_id}')
    dataset_summary = {
        dataset: summarize(rows)
        for dataset, rows in sorted(dataset_audits.items())
    }
    payload = {
        'config': {
            'candidate_k': args.candidate_k,
            'datasets': sorted(selected_datasets) if selected_datasets else None,
            'dense_root': str(args.dense_root),
            'dense_temperature': args.dense_temperature,
            'dense_top_k': args.dense_top_k,
            'gap_root': str(args.gap_root),
            'split_salt': args.split_salt,
            'train_fraction': args.train_fraction,
        },
        'created_at_unix': time.time(),
        'dataset_summary': dataset_summary,
        'elapsed_seconds': time.monotonic() - started,
        'macro': summarize(query_audits),
        'output_jsonl': str(output_jsonl),
        'row_count': row_count,
        'split_query_counts': {
            split: len(query_ids)
            for split, query_ids in sorted(split_queries.items())
        },
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    with output_query_jsonl.open('w', encoding='utf-8') as handle:
        for row in query_audits:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    render_markdown(output_md, payload)
    return payload


def format_value(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['macro']
    lines = [
        '# M630-A / P1.4 Score Geometry Audit',
        '',
        'Status: audit dataset built; no P1.4 model promoted.',
        '',
        f"- Dataset rows: `{payload['row_count']}`",
        f"- Train queries: `{payload['split_query_counts'].get('train', 0)}`",
        f"- Eval queries: `{payload['split_query_counts'].get('eval', 0)}`",
        '',
        '## Macro',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key in (
        'query_count',
        'dense_top100_in_p1_candidate_rate',
        'dense_top100_in_p1_top100_rate',
        'p1_top100_dense_precision',
        'dense_rank_p1_rank_pearson',
        'dense_pairwise_order_agreement',
        'dense_target_missing_mass_share',
        'p1_softmax_dense_kl',
    ):
        lines.append(f'| `{key}` | {format_value(macro.get(key))} |')
    lines.extend([
        '',
        '## Dataset Matrix',
        '',
        '| Dataset | Queries | Dense in P1 cand | Dense in P1 top100 | '
        'P1 top100 dense precision | Rank corr | Pairwise | KL |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in payload['dataset_summary'].items():
        lines.append(
            f"| `{dataset}` | {int(row.get('query_count', 0))} | "
            f"{format_value(row.get('dense_top100_in_p1_candidate_rate'))} | "
            f"{format_value(row.get('dense_top100_in_p1_top100_rate'))} | "
            f"{format_value(row.get('p1_top100_dense_precision'))} | "
            f"{format_value(row.get('dense_rank_p1_rank_pearson'))} | "
            f"{format_value(row.get('dense_pairwise_order_agreement'))} | "
            f"{format_value(row.get('p1_softmax_dense_kl'))} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'output_jsonl': payload['output_jsonl'],
        'row_count': payload['row_count'],
        'split_query_counts': payload['split_query_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
