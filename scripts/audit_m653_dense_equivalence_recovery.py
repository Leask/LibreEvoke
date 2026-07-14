#!/usr/bin/env python3
"""Audit first-stage dense-equivalence gaps for P1.3/M549U.

M653-A is diagnostic only.  It compares frozen P1.3 native rows against the
aligned dense top-k reference and does not optimize qrels, BM25, rerankers, or
learned gates.  The goal is to decide whether the next useful first-stage work
is support recovery, rank geometry repair, score calibration, or better dense
teacher artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_NATIVE_ROOT = Path(
    'runs/m608_p1p3_native_shared15_v1/'
    'p1p3_signed_dot_query_shared15',
)
DEFAULT_QUERY_ATOM_ROOT = Path(
    'runs/m608_p1p3_signed_dot_query_atoms_shared15_v1',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m653_dense_equivalence_audit_v1')
DEFAULT_SOURCE = 'P1.3'
DEFAULT_TOP_KS = '10,50,100,256'
CANARY_DATASETS = {'arguana', 'cqadupstack', 'fiqa', 'scidocs'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit P1.3 first-stage dense-equivalence gaps.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--native-root', type=Path, default=DEFAULT_NATIVE_ROOT)
    parser.add_argument(
        '--query-atom-root',
        type=Path,
        default=DEFAULT_QUERY_ATOM_ROOT,
    )
    parser.add_argument('--source', default=DEFAULT_SOURCE)
    parser.add_argument('--top-ks', default=DEFAULT_TOP_KS)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-query-jsonl', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)
    if not args.native_root.exists():
        raise FileNotFoundError(args.native_root)
    if not args.query_atom_root.exists():
        raise FileNotFoundError(args.query_atom_root)
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')


def parse_top_ks(raw: str) -> list[int]:
    top_ks = []
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError('top-k values must be positive')
        top_ks.append(value)
    if not top_ks:
        raise ValueError('--top-ks must not be empty')
    return sorted(set(top_ks))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            yield row


def int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return numerator / denominator


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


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
    denominator = math.sqrt(x_var * y_var)
    if denominator == 0.0:
        return None
    return numerator / denominator


def none_sub(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def dataset_from_gap_path(path: Path) -> str:
    suffix = '_m604_p1_scorer_gap.jsonl'
    if path.name.endswith(suffix):
        return path.name[:-len(suffix)]
    return path.stem


def load_dense_rankings(
    dense_root: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    rankings: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(dense_root.glob('*/dense_rankings.jsonl')):
        dataset = path.parent.name
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            doc_ids = row.get('doc_ids')
            if not isinstance(doc_ids, list):
                raise ValueError(f'{path}: doc_ids must be a list')
            scores = row.get('scores')
            if scores is not None and not isinstance(scores, list):
                raise ValueError(f'{path}: scores must be a list when present')
            if isinstance(scores, list) and len(scores) != len(doc_ids):
                raise ValueError(f'{path}: scores length must match doc_ids')
            rankings[dataset][query_id] = {
                'doc_ids': [str(doc_id) for doc_id in doc_ids],
                'scores': [
                    float(score)
                    for score in scores
                ] if isinstance(scores, list) else None,
            }
    return dict(rankings)


def load_gap_rows(
    gap_root: Path,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for path in sorted(gap_root.glob('*_m604_p1_scorer_gap.jsonl')):
        dataset = dataset_from_gap_path(path)
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            rows[dataset][query_id].append(row)
    return {
        dataset: dict(query_rows)
        for dataset, query_rows in rows.items()
    }


def load_query_metadata(
    query_atom_root: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    metadata: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(query_atom_root.glob('*/queries.p1_atoms.jsonl')):
        dataset = path.parent.name
        for row in iter_jsonl(path):
            query_id = str(row.get('id'))
            text = str(row.get('text') or '')
            atom_ids = row.get('atom_ids') or []
            metadata[dataset][query_id] = {
                'query_text_length': len(text),
                'query_token_length': len(text.split()),
                'query_atom_count': len(atom_ids)
                if isinstance(atom_ids, list)
                else None,
            }
    return dict(metadata)


def load_native_query_metrics(
    native_root: Path,
    *,
    source: str,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for dataset_dir in sorted(native_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        eval_path = dataset_dir / source / 'eval.json'
        if not eval_path.exists():
            continue
        payload = json.loads(eval_path.read_text(encoding='utf-8'))
        query_rows = {}
        for row in payload.get('query_rows', []):
            query_id = str(row.get('query_id'))
            query_rows[query_id] = row.get('metrics', {})
        output[dataset_dir.name] = {
            'summary': payload.get('summary', {}),
            'query_rows': query_rows,
            'eval_json': str(eval_path),
        }
    return output


def rank_maps(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, float], dict[str, float]]:
    ranks: dict[str, int] = {}
    scores: dict[str, float] = {}
    zscores: dict[str, float] = {}
    for row in rows:
        doc_id = str(row.get('doc_id'))
        rank = int_or_none(row.get('p1_rank'))
        score = float_or_none(row.get('p1_score'))
        zscore = float_or_none(row.get('p1_zscore'))
        if rank is not None:
            ranks[doc_id] = rank
        if score is not None:
            scores[doc_id] = score
        if zscore is not None:
            zscores[doc_id] = zscore
    return ranks, scores, zscores


def label_stats(rows: list[dict[str, Any]]) -> dict[str, int]:
    positive = 0
    candidate_positive = 0
    for row in rows:
        label = int_or_none(row.get('label'))
        rel_score = float_or_none(row.get('rel_score'))
        is_positive = (
            label is not None and label > 0
        ) or (
            label is None and rel_score is not None and rel_score > 0.0
        )
        if is_positive:
            positive += 1
            if row.get('candidate_present') is not False:
                candidate_positive += 1
    return {
        'positive_rows': positive,
        'candidate_positive_rows': candidate_positive,
    }


def topk_metrics(
    *,
    dense_docs: list[str],
    dense_scores: list[float] | None,
    p1_ranks: dict[str, int],
    p1_scores: dict[str, float],
    p1_zscores: dict[str, float],
    requested_k: int,
    available_dense_k: int,
) -> dict[str, Any]:
    dense_slice = dense_docs[:min(requested_k, available_dense_k)]
    dense_score_map = (
        {
            doc_id: float(score)
            for doc_id, score in zip(dense_docs, dense_scores, strict=True)
        }
        if dense_scores is not None
        else {}
    )
    dense_set = set(dense_slice)
    p1_topk = {
        doc_id
        for doc_id, rank in p1_ranks.items()
        if rank <= requested_k
    }
    p1_candidate = {
        doc_id
        for doc_id, rank in p1_ranks.items()
        if rank <= max(requested_k, 1000)
    }
    common = dense_set & p1_topk
    valid_dense_topk = available_dense_k >= requested_k

    dense_zscores = [
        p1_zscores[doc_id]
        for doc_id in dense_slice
        if doc_id in p1_zscores
    ]
    false_zscores = [
        p1_zscores[doc_id]
        for doc_id in p1_topk
        if doc_id not in dense_set and doc_id in p1_zscores
    ]
    p1_scores_for_dense = [
        p1_scores[doc_id]
        for doc_id in dense_slice
        if doc_id in p1_scores
    ]
    p1_scores_for_false = [
        p1_scores[doc_id]
        for doc_id in p1_topk
        if doc_id not in dense_set and doc_id in p1_scores
    ]
    p1_ranks_for_dense = [
        float(p1_ranks[doc_id])
        for doc_id in dense_slice
        if doc_id in p1_ranks
    ]
    dense_raw_scores = [
        dense_score_map[doc_id]
        for doc_id in dense_slice
        if doc_id in dense_score_map
    ]
    false_raw_scores = [
        dense_score_map[doc_id]
        for doc_id in p1_topk
        if doc_id not in dense_set and doc_id in dense_score_map
    ]
    dense_tail_raw_scores = [
        dense_score_map[doc_id]
        for doc_id in dense_slice[max(0, requested_k - 20):]
        if doc_id in dense_score_map
    ]
    dense_rank_values = []
    p1_rank_values = []
    for dense_rank, doc_id in enumerate(dense_slice, start=1):
        if doc_id in p1_ranks:
            dense_rank_values.append(float(dense_rank))
            p1_rank_values.append(float(p1_ranks[doc_id]))

    return {
        f'dense_top{requested_k}_available': valid_dense_topk,
        f'dense_top{requested_k}_available_count': len(dense_slice),
        f'dense_top{requested_k}_p1_top{requested_k}_overlap': (
            safe_div(len(common), requested_k)
            if valid_dense_topk
            else None
        ),
        f'dense_available_top{requested_k}_p1_top{requested_k}_overlap': (
            safe_div(len(common), len(dense_slice))
        ),
        f'dense_available_top{requested_k}_p1_candidate_coverage': (
            safe_div(len(dense_set & p1_candidate), len(dense_slice))
        ),
        f'p1_top{requested_k}_dense_available_precision': safe_div(
            len(common),
            len(p1_topk),
        ),
        f'p1_top{requested_k}_dense_available_jaccard': safe_div(
            len(common),
            len(dense_set | p1_topk),
        ),
        f'dense_top{requested_k}_docs_with_p1_rank': len(p1_ranks_for_dense),
        f'dense_top{requested_k}_mean_p1_rank': mean(p1_ranks_for_dense),
        f'dense_top{requested_k}_rank_corr': pearson(
            dense_rank_values,
            p1_rank_values,
        ),
        f'dense_top{requested_k}_mean_p1_zscore': mean(dense_zscores),
        f'p1_top{requested_k}_not_dense_mean_p1_zscore': mean(false_zscores),
        f'dense_top{requested_k}_vs_false_zscore_margin': none_sub(
            mean(dense_zscores),
            mean(false_zscores),
        ),
        f'dense_top{requested_k}_mean_p1_score': mean(p1_scores_for_dense),
        f'p1_top{requested_k}_not_dense_mean_p1_score': mean(p1_scores_for_false),
        f'dense_top{requested_k}_vs_false_score_margin': none_sub(
            mean(p1_scores_for_dense),
            mean(p1_scores_for_false),
        ),
        f'dense_top{requested_k}_mean_raw_dense_score': mean(dense_raw_scores),
        f'p1_top{requested_k}_not_dense_mean_raw_dense_score': mean(
            false_raw_scores,
        ),
        f'dense_top{requested_k}_vs_false_raw_dense_margin': none_sub(
            mean(dense_raw_scores),
            mean(false_raw_scores),
        ),
        f'dense_top{requested_k}_tail20_mean_raw_dense_score': mean(
            dense_tail_raw_scores,
        ),
        f'dense_top{requested_k}_tail20_vs_false_raw_dense_margin': none_sub(
            mean(dense_tail_raw_scores),
            mean(false_raw_scores),
        ),
    }


def dense_top100_gap_metrics(
    dense_docs: list[str],
    p1_ranks: dict[str, int],
) -> dict[str, Any]:
    dense100 = dense_docs[:100]
    if not dense100:
        return {}
    preserved = 0
    outside100_inside256 = 0
    outside256_inside1000 = 0
    missing_candidate = 0
    ranks = []
    examples = {
        'outside_p1_top100_inside_top256': [],
        'outside_p1_top256_inside_candidate': [],
        'missing_p1_candidate': [],
    }
    for doc_id in dense100:
        rank = p1_ranks.get(doc_id)
        if rank is not None:
            ranks.append(float(rank))
        if rank is not None and rank <= 100:
            preserved += 1
        elif rank is not None and rank <= 256:
            outside100_inside256 += 1
            if len(examples['outside_p1_top100_inside_top256']) < 10:
                examples['outside_p1_top100_inside_top256'].append(doc_id)
        elif rank is not None and rank <= 1000:
            outside256_inside1000 += 1
            if len(examples['outside_p1_top256_inside_candidate']) < 10:
                examples['outside_p1_top256_inside_candidate'].append(doc_id)
        else:
            missing_candidate += 1
            if len(examples['missing_p1_candidate']) < 10:
                examples['missing_p1_candidate'].append(doc_id)
    count = len(dense100)
    return {
        'dense_top100_inside_p1_top256': safe_div(
            preserved + outside100_inside256,
            count,
        ),
        'dense_top100_preserved_in_p1_top100': safe_div(preserved, count),
        'dense_top100_outside_p1_top100_inside_top256': safe_div(
            outside100_inside256,
            count,
        ),
        'dense_top100_outside_p1_top256_inside_candidate': safe_div(
            outside256_inside1000,
            count,
        ),
        'dense_top100_missing_p1_candidate': safe_div(
            missing_candidate,
            count,
        ),
        'dense_top100_mean_p1_rank': mean(ranks),
        'dense_top100_preserved_count': preserved,
        'dense_top100_outside_p1_top100_inside_top256_count': (
            outside100_inside256
        ),
        'dense_top100_outside_p1_top256_inside_candidate_count': (
            outside256_inside1000
        ),
        'dense_top100_missing_p1_candidate_count': missing_candidate,
        'gap_examples': examples,
    }


def query_metrics(
    *,
    dataset: str,
    query_id: str,
    rows: list[dict[str, Any]],
    dense_ranking: dict[str, Any],
    query_metadata: dict[str, Any] | None,
    native_metrics: dict[str, Any] | None,
    top_ks: list[int],
) -> dict[str, Any]:
    p1_ranks, p1_scores, p1_zscores = rank_maps(rows)
    dense_docs = list(dense_ranking['doc_ids'])
    dense_scores = dense_ranking.get('scores')
    available_dense_k = len(dense_docs)
    output: dict[str, Any] = {
        'dataset': dataset,
        'query_id': query_id,
        'available_dense_k': available_dense_k,
        'audit_row_count': len(rows),
        **label_stats(rows),
    }
    if query_metadata:
        output.update(query_metadata)
    if native_metrics:
        for key, value in native_metrics.items():
            output[f'native_{key}'] = value
    for top_k in top_ks:
        output.update(
            topk_metrics(
                dense_docs=dense_docs,
                dense_scores=dense_scores,
                p1_ranks=p1_ranks,
                p1_scores=p1_scores,
                p1_zscores=p1_zscores,
                requested_k=top_k,
                available_dense_k=available_dense_k,
            ),
        )
    output.update(dense_top100_gap_metrics(dense_docs, p1_ranks))
    return output


def average_key(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if isinstance(row.get(key), (int, float)) and row.get(key) is not None
    ]
    return mean(values)


def summarize_rows(rows: list[dict[str, Any]], top_ks: list[int]) -> dict[str, Any]:
    metric_keys = [
        'available_dense_k',
        'audit_row_count',
        'positive_rows',
        'candidate_positive_rows',
        'query_text_length',
        'query_token_length',
        'query_atom_count',
        'native_ndcg_at_10',
        'native_map_at_100',
        'native_recall_at_100',
        'native_mrr_at_20',
        'native_candidate_upper_bound',
        'native_dense_overlap_at_100',
        'dense_top100_preserved_in_p1_top100',
        'dense_top100_outside_p1_top100_inside_top256',
        'dense_top100_outside_p1_top256_inside_candidate',
        'dense_top100_missing_p1_candidate',
        'dense_top100_inside_p1_top256',
        'dense_top100_mean_p1_rank',
    ]
    for top_k in top_ks:
        metric_keys.extend([
            f'dense_top{top_k}_p1_top{top_k}_overlap',
            f'dense_available_top{top_k}_p1_top{top_k}_overlap',
            f'dense_available_top{top_k}_p1_candidate_coverage',
            f'p1_top{top_k}_dense_available_precision',
            f'p1_top{top_k}_dense_available_jaccard',
            f'dense_top{top_k}_docs_with_p1_rank',
            f'dense_top{top_k}_mean_p1_rank',
            f'dense_top{top_k}_rank_corr',
            f'dense_top{top_k}_mean_p1_zscore',
            f'p1_top{top_k}_not_dense_mean_p1_zscore',
            f'dense_top{top_k}_vs_false_zscore_margin',
            f'dense_top{top_k}_mean_p1_score',
            f'p1_top{top_k}_not_dense_mean_p1_score',
            f'dense_top{top_k}_vs_false_score_margin',
            f'dense_top{top_k}_mean_raw_dense_score',
            f'p1_top{top_k}_not_dense_mean_raw_dense_score',
            f'dense_top{top_k}_vs_false_raw_dense_margin',
            f'dense_top{top_k}_tail20_mean_raw_dense_score',
            f'dense_top{top_k}_tail20_vs_false_raw_dense_margin',
        ])
    summary: dict[str, Any] = {'query_count': len(rows)}
    for key in metric_keys:
        summary[key] = average_key(rows, key)
    for top_k in top_ks:
        available_key = f'dense_top{top_k}_available'
        summary[available_key] = all(
            bool(row.get(available_key))
            for row in rows
        ) if rows else False
    return summary


def dataset_macro(
    dataset_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows = list(dataset_summaries.values())
    if not rows:
        return {'dataset_count': 0}
    keys = sorted({key for row in rows for key in row})
    output: dict[str, Any] = {'dataset_count': len(rows)}
    for key in keys:
        values = [
            float(row[key])
            for row in rows
            if isinstance(row.get(key), (int, float)) and row.get(key) is not None
        ]
        if values:
            output[key] = sum(values) / len(values)
    output['query_count'] = sum(int(row.get('query_count') or 0) for row in rows)
    return output


def bucket_summaries(
    rows: list[dict[str, Any]],
    *,
    top_ks: list[int],
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        token_length = int(row.get('query_token_length') or 0)
        positives = int(row.get('positive_rows') or 0)
        if token_length <= 4:
            buckets['query_len_0_4'].append(row)
        elif token_length <= 12:
            buckets['query_len_5_12'].append(row)
        else:
            buckets['query_len_13_plus'].append(row)
        if positives <= 1:
            buckets['positive_rows_0_1'].append(row)
        elif positives <= 4:
            buckets['positive_rows_2_4'].append(row)
        else:
            buckets['positive_rows_5_plus'].append(row)
    return {
        bucket: summarize_rows(bucket_rows, top_ks)
        for bucket, bucket_rows in sorted(buckets.items())
    }


def analyze(args: argparse.Namespace, top_ks: list[int]) -> dict[str, Any]:
    dense_rankings = load_dense_rankings(args.dense_root)
    gap_rows = load_gap_rows(args.gap_root)
    query_metadata = load_query_metadata(args.query_atom_root)
    native_metrics = load_native_query_metrics(args.native_root, source=args.source)
    all_query_rows: list[dict[str, Any]] = []
    input_summaries = []

    for dataset in sorted(set(dense_rankings) & set(gap_rows)):
        dense_queries = dense_rankings[dataset]
        gap_queries = gap_rows[dataset]
        common_query_ids = sorted(set(dense_queries) & set(gap_queries))
        for query_id in common_query_ids:
            all_query_rows.append(
                query_metrics(
                    dataset=dataset,
                    query_id=query_id,
                    rows=gap_queries[query_id],
                    dense_ranking=dense_queries[query_id],
                    query_metadata=query_metadata.get(dataset, {}).get(query_id),
                    native_metrics=(
                        native_metrics.get(dataset, {})
                        .get('query_rows', {})
                        .get(query_id)
                    ),
                    top_ks=top_ks,
                ),
            )
        input_summaries.append({
            'dataset': dataset,
            'dense_query_count': len(dense_queries),
            'gap_query_count': len(gap_queries),
            'common_query_count': len(common_query_ids),
            'missing_dense_query_count': len(set(gap_queries) - set(dense_queries)),
            'missing_gap_query_count': len(set(dense_queries) - set(gap_queries)),
            'native_eval_json': native_metrics.get(dataset, {}).get('eval_json'),
        })

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_query_rows:
        grouped[str(row['dataset'])].append(row)
    dataset_summaries = {
        dataset: summarize_rows(rows, top_ks)
        for dataset, rows in sorted(grouped.items())
    }
    canary_rows = [
        row for row in all_query_rows if row['dataset'] in CANARY_DATASETS
    ]
    return {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'scope': {
            'source': args.source,
            'gap_root': str(args.gap_root),
            'dense_root': str(args.dense_root),
            'native_root': str(args.native_root),
            'query_atom_root': str(args.query_atom_root),
            'candidate_k': args.candidate_k,
            'requested_top_ks': top_ks,
            'canary_datasets': sorted(CANARY_DATASETS),
        },
        'artifact_limitations': {
            'dense_rankings_have_raw_scores': any(
                query.get('scores') is not None
                for dataset_queries in dense_rankings.values()
                for query in dataset_queries.values()
            ),
            'dense_rankings_max_available_k': max(
                (
                    int(row.get('available_dense_k') or 0)
                    for row in all_query_rows
                ),
                default=0,
            ),
            'support_cosine_available': False,
            'active_support_recall_available': False,
            'top256_dense_overlap_available': all(
                int(row.get('available_dense_k') or 0) >= 256
                for row in all_query_rows
            ) if all_query_rows else False,
        },
        'input_summaries': input_summaries,
        'dataset_summaries': dataset_summaries,
        'macro_by_query': summarize_rows(all_query_rows, top_ks),
        'macro_by_dataset': dataset_macro(dataset_summaries),
        'canary_macro_by_query': summarize_rows(canary_rows, top_ks),
        'buckets': bucket_summaries(all_query_rows, top_ks=top_ks),
        'worst_dense_top100_queries': sorted(
            all_query_rows,
            key=lambda row: (
                row.get('dense_top100_preserved_in_p1_top100') or 0.0,
                row.get('dense_top100_missing_p1_candidate') or 0.0,
                row['dataset'],
                row['query_id'],
            ),
        )[:30],
        '_query_rows': all_query_rows,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_matrix(
    dataset_summaries: dict[str, dict[str, Any]],
) -> list[str]:
    lines = [
        '| Dataset | Q | O@10 | O@50 | O@100 | O@256 | '
        'Dense100 in P1 top256 | Raw tail margin | Rank corr@100 | '
        'CUB | Recall@100 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for dataset, row in dataset_summaries.items():
        lines.append(
            f"| `{dataset}` | {fmt(row.get('query_count'))} | "
            f"{fmt(row.get('dense_top10_p1_top10_overlap'))} | "
            f"{fmt(row.get('dense_top50_p1_top50_overlap'))} | "
            f"{fmt(row.get('dense_top100_p1_top100_overlap'))} | "
            f"{fmt(row.get('dense_top256_p1_top256_overlap'))} | "
            f"{fmt(row.get('dense_top100_inside_p1_top256'))} | "
            f"{fmt(row.get('dense_top100_tail20_vs_false_raw_dense_margin'))} | "
            f"{fmt(row.get('dense_top100_rank_corr'))} | "
            f"{fmt(row.get('native_candidate_upper_bound'))} | "
            f"{fmt(row.get('native_recall_at_100'))} | "
            f"{fmt(row.get('native_map_at_100'))} |"
        )
    return lines


def render_macro_row(label: str, row: dict[str, Any]) -> str:
    return (
        f"| {label} | {fmt(row.get('query_count'))} | "
        f"{fmt(row.get('dense_top10_p1_top10_overlap'))} | "
        f"{fmt(row.get('dense_top50_p1_top50_overlap'))} | "
        f"{fmt(row.get('dense_top100_p1_top100_overlap'))} | "
        f"{fmt(row.get('dense_top256_p1_top256_overlap'))} | "
        f"{fmt(row.get('dense_top100_inside_p1_top256'))} | "
        f"{fmt(row.get('dense_top100_tail20_vs_false_raw_dense_margin'))} | "
        f"{fmt(row.get('dense_top100_rank_corr'))} | "
        f"{fmt(row.get('native_candidate_upper_bound'))} | "
        f"{fmt(row.get('native_recall_at_100'))} | "
        f"{fmt(row.get('native_map_at_100'))} |"
    )


def interpretation(payload: dict[str, Any]) -> list[str]:
    macro = payload['macro_by_query']
    overlap100 = macro.get('dense_top100_p1_top100_overlap')
    top256 = macro.get('dense_available_top256_p1_top256_overlap')
    dense100_in_top256 = macro.get('dense_top100_inside_p1_top256')
    missing = macro.get('dense_top100_missing_p1_candidate')
    rank_corr = macro.get('dense_top100_rank_corr')
    raw_tail_margin = macro.get('dense_top100_tail20_vs_false_raw_dense_margin')
    lines: list[str] = []

    if missing is not None and missing > 0.02:
        lines.append(
            '- Dense top100 candidate/support missing is non-trivial.  The next '
            'first-stage compiler must prioritize support preservation before '
            'margin calibration.',
        )
    if (
        overlap100 is not None
        and dense100_in_top256 is not None
        and dense100_in_top256 > overlap100 + 0.03
    ):
        lines.append(
            '- Many dense top100 documents are present by P1 top256 but not '
            'top100.  This points to rank/score geometry deformation rather '
            'than pure support absence.',
        )
    if raw_tail_margin is not None and raw_tail_margin < 0.02:
        lines.append(
            '- The raw dense margin between dense ranks 80-100 and false P1 '
            'top100 documents is very thin.  The next compiler objective '
            'should treat this as a high-precision boundary calibration '
            'problem, not a broad support movement problem.',
        )
    if top256 is not None and overlap100 is not None and top256 < overlap100:
        lines.append(
            '- True dense/P1 overlap@256 is not higher than overlap@100 on the '
            'score-export surface.  Deeper rank geometry should be measured '
            'directly before assuming top256 support is safer.',
        )
    if rank_corr is not None and rank_corr < 0.90:
        lines.append(
            '- Dense/P1 rank correlation is below the desired floor.  Pairwise '
            'dense order should be a first-stage loss if support gates hold.',
        )
    if not lines:
        lines.append(
            '- Dense top100 support and rank geometry are already mostly '
            'preserved on this artifact surface.  The next useful step is '
            'either raw dense-score calibration or exporting deeper dense '
            'top256 rankings, not qrels/BM25 optimization.',
        )
    return lines


def render_markdown(payload: dict[str, Any], output_json: Path) -> str:
    limitations = payload['artifact_limitations']
    lines = [
        '# M653 / P1 Dense-Equivalence Audit',
        '',
        'Status: diagnostic completed.',
        '',
        'This is a first-stage audit for `P1.3 / M549U native signed-dot`.  '
        'It freezes doc posting/index geometry and uses BM25/qrels only as '
        'external context from existing native eval artifacts.  No scorer, '
        'reranker, learned gate, or qrels-driven objective is promoted here.',
        '',
        '## Scope',
        '',
        f"- Gap root: `{payload['scope']['gap_root']}`",
        f"- Dense root: `{payload['scope']['dense_root']}`",
        f"- Native root: `{payload['scope']['native_root']}`",
        f"- Source: `{payload['scope']['source']}`",
        f"- Requested top-k: `{payload['scope']['requested_top_ks']}`",
        '',
        '## Artifact Limits',
        '',
        f"- Dense rankings max available k: `{limitations['dense_rankings_max_available_k']}`",
        f"- Raw dense scores available: `{fmt(limitations['dense_rankings_have_raw_scores'])}`",
        f"- True dense top256 overlap available: `{fmt(limitations['top256_dense_overlap_available'])}`",
        f"- Support cosine available: `{fmt(limitations['support_cosine_available'])}`",
        f"- Active support recall available: `{fmt(limitations['active_support_recall_available'])}`",
        '',
        '`O@256` is true only when the dense root exports at least 256 docs.  '
        '`Dense100 in P1 top256` always measures available dense top100 against '
        'the P1 top256 boundary.',
        '',
        '## Dataset Matrix',
        '',
        *render_matrix(payload['dataset_summaries']),
        '',
        '## Macro',
        '',
        '| Macro | Q | O@10 | O@50 | O@100 | O@256 | '
        'Dense100 in P1 top256 | Raw tail margin | Rank corr@100 | '
        'CUB | Recall@100 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
        render_macro_row('Query-weighted', payload['macro_by_query']),
        render_macro_row('Dataset-weighted', payload['macro_by_dataset']),
        render_macro_row('Canary query-weighted', payload['canary_macro_by_query']),
        '',
        '## Gap Classification',
        '',
        '| Macro | Preserved top100 | Outside top100 inside top256 | '
        'Outside top256 inside cand | Missing candidate |',
        '| --- | ---: | ---: | ---: | ---: |',
        (
            '| Query-weighted | '
            f"{fmt(payload['macro_by_query'].get('dense_top100_preserved_in_p1_top100'))} | "
            f"{fmt(payload['macro_by_query'].get('dense_top100_outside_p1_top100_inside_top256'))} | "
            f"{fmt(payload['macro_by_query'].get('dense_top100_outside_p1_top256_inside_candidate'))} | "
            f"{fmt(payload['macro_by_query'].get('dense_top100_missing_p1_candidate'))} |"
        ),
        (
            '| Dataset-weighted | '
            f"{fmt(payload['macro_by_dataset'].get('dense_top100_preserved_in_p1_top100'))} | "
            f"{fmt(payload['macro_by_dataset'].get('dense_top100_outside_p1_top100_inside_top256'))} | "
            f"{fmt(payload['macro_by_dataset'].get('dense_top100_outside_p1_top256_inside_candidate'))} | "
            f"{fmt(payload['macro_by_dataset'].get('dense_top100_missing_p1_candidate'))} |"
        ),
        '',
        '## Interpretation',
        '',
        *interpretation(payload),
        '',
        '## Next Step',
        '',
        '- Do not start BM25/reranker work from this report.',
        '- If training follows, checkpoint selection must gate on dense '
        'overlap/support first and retrieval metrics second.',
        '- Before claiming `@256`, export aligned dense rankings with '
        '`--top-k 256` or higher.',
        '- Before accepting support claims, make compiler training emit support '
        'cosine and active-support recall in the selected-checkpoint JSON.',
        '',
        '## Artifacts',
        '',
        f"- JSON: `{output_json}`",
        f"- Query JSONL: `{payload['output_query_jsonl']}`",
        '',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    validate_args(args)
    top_ks = parse_top_ks(args.top_ks)
    output_root = args.output_root
    output_json = args.output_json or (
        output_root / 'm653_dense_equivalence_audit.json'
    )
    output_query_jsonl = args.output_query_jsonl or (
        output_root / 'm653_dense_equivalence_query_rows.jsonl'
    )
    output_md = args.output_md or Path(
        'docs/research-reports/m0600-m0699/ii42-m653-dense-equivalence-audit-report.md',
    )

    payload = analyze(args, top_ks)
    query_rows = payload.pop('_query_rows')
    payload['output_query_jsonl'] = str(output_query_jsonl)
    write_json(output_json, payload)
    write_jsonl(output_query_jsonl, query_rows)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(
        render_markdown(payload, output_json),
        encoding='utf-8',
    )
    print(f'[m653] wrote {output_json}')
    print(f'[m653] wrote {output_query_jsonl}')
    print(f'[m653] wrote {output_md}')


if __name__ == '__main__':
    main()
