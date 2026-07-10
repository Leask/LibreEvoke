#!/usr/bin/env python3
"""M1257 reserve1 document movement audit.

M1256 showed that the low-tail atom itself does not expose a safe qrels-free
row separator.  M1257 moves one level down: compare the native document lists
for reserve0 and reserve1, then ask whether query-time document movement
features explain reserve1 help/harm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1255_corrected_low_reserve_native import corrected_low_tail_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1257_reserve1_document_movement_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit reserve1 document movement observability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def query_key(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def query_rows(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    predictions: list[tuple[int, float, float]],
) -> list[dict[str, Any]]:
    if predictions:
        query = generated_query(
            example['context']['query'],
            predictions,
            scale=1.0,
        )
    else:
        query = example['context']['query']
    feature_rows = query_native_hybrid_feature_rows(
        conn,
        args=example['context']['eval_args'],
        doc_ord_map_table=example['doc_ord_map_table'],
        query=query,
    )
    return baseline_order(feature_rows)


def ranked_docs(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def metrics_from_rows(
    rows: list[dict[str, Any]],
    qrels: dict[str, float],
) -> dict[str, float]:
    return metrics_for_query(
        ranked_docs(rows),
        qrels,
        candidate_k=1000,
    )


def docs_in_top(docs: list[str], k: int) -> set[str]:
    return set(docs[:k])


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def mean_rank_shift(
    docs0: list[str],
    docs1: list[str],
    *,
    top_k: int,
) -> float:
    rank0 = {doc_id: index for index, doc_id in enumerate(docs0, start=1)}
    rank1 = {doc_id: index for index, doc_id in enumerate(docs1, start=1)}
    common = docs_in_top(docs0, top_k) & docs_in_top(docs1, top_k)
    if not common:
        return 0.0
    return sum(rank0[doc_id] - rank1[doc_id] for doc_id in common) / len(common)


def source_count(row_by_doc: dict[str, dict[str, Any]], docs: set[str]) -> float:
    if not docs:
        return 0.0
    return sum(
        float(row_by_doc.get(doc_id, {}).get('source_count') or 0.0)
        for doc_id in docs
    ) / len(docs)


def movement_features(
    rows0: list[dict[str, Any]],
    rows1: list[dict[str, Any]],
) -> dict[str, float]:
    docs0 = ranked_docs(rows0)
    docs1 = ranked_docs(rows1)
    row_by_doc1 = {str(row['doc_id']): row for row in rows1}
    features: dict[str, float] = {}
    for k in (10, 20, 100):
        set0 = docs_in_top(docs0, k)
        set1 = docs_in_top(docs1, k)
        new_docs = set1 - set0
        dropped_docs = set0 - set1
        features[f'top{k}_overlap'] = float(len(set0 & set1))
        features[f'top{k}_new'] = float(len(new_docs))
        features[f'top{k}_dropped'] = float(len(dropped_docs))
        features[f'top{k}_jaccard'] = jaccard(set0, set1)
        features[f'top{k}_new_source_count'] = source_count(row_by_doc1, new_docs)
        features[f'top{k}_rank_shift'] = mean_rank_shift(docs0, docs1, top_k=k)
    top10_0 = docs_in_top(docs0, 10)
    top20_1 = docs_in_top(docs1, 20)
    top100_1 = docs_in_top(docs1, 100)
    features['head10_out20'] = float(len(top10_0 - top20_1))
    features['head10_out100'] = float(len(top10_0 - top100_1))
    features['top100_any_change'] = float(features['top100_new'] > 0.0)
    return features


def bucket_value(feature: str, value: float) -> str:
    if feature.endswith('_jaccard'):
        if value >= 0.99:
            return 'stable'
        if value >= 0.95:
            return 'small_move'
        return 'large_move'
    if feature.endswith('_new') or feature.endswith('_dropped'):
        if value <= 0:
            return '0'
        if value <= 2:
            return '1-2'
        return '3+'
    if feature.endswith('_rank_shift'):
        if value < -0.1:
            return 'down'
        if value > 0.1:
            return 'up'
        return 'flat'
    if feature == 'head10_out100':
        return 'yes' if value > 0 else 'no'
    if feature == 'top100_any_change':
        return 'yes' if value > 0 else 'no'
    return 'all'


def bucket_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    features = (
        'top10_new',
        'top20_new',
        'top100_new',
        'top10_jaccard',
        'top20_jaccard',
        'top100_jaccard',
        'top10_rank_shift',
        'top20_rank_shift',
        'top100_rank_shift',
        'head10_out100',
        'top100_any_change',
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for feature in features:
            bucket = bucket_value(feature, float(row['features'][feature]))
            grouped[f'{feature}:{bucket}'].append(row)
    return dict(grouped)


def summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    labels = Counter()
    for row in rows:
        for key, value in row['labels'].items():
            labels[key] += int(value)
    mean_delta = {
        key: sum(float(row['delta'][key]) for row in rows) / count
        for key in METRIC_KEYS
    }
    return {
        'count': count,
        'label_rates': {
            key: value / count for key, value in labels.items()
        },
        'mean_delta': mean_delta,
        'mean_score_delta': sum(
            float(row['score_delta']) for row in rows
        ) / count,
    }


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def row_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'dataset': row['dataset'],
        'delta': row['delta'],
        'features': row['features'],
        'query_id': row['query_id'],
        'score_delta': row['score_delta'],
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    sources = payload['surface']['sources']
    delta = metric_delta(
        sources['m1257_reserve0_s1']['summary'],
        sources['m1257_reserve1_s1']['summary'],
    )
    lines = [
        '# M1257 Reserve1 Document Movement',
        '',
        'M1257 compares native document movement between reserve0 and reserve1.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Reserve1 vs Reserve0',
        '',
        '| dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
        f'| {fmt_delta(delta)} | {score_delta(delta):.6f} |',
        '',
        '## Buckets',
        '',
        '| Bucket | Count | AnyNeg | CubNeg | RankNeg | RecallNeg | MeanScoreDelta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(payload['buckets'].items()):
        rates = row['label_rates']
        lines.append(
            f'| `{name}` | {row["count"]} | '
            f'{rates.get("any_negative", 0.0):.4f} | '
            f'{rates.get("cub_negative", 0.0):.4f} | '
            f'{rates.get("rank_negative", 0.0):.4f} | '
            f'{rates.get("recall_negative", 0.0):.4f} | '
            f'{row["mean_score_delta"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    buckets = payload['buckets']
    changed = buckets.get('top100_any_change:yes', {})
    stable = buckets.get('top100_any_change:no', {})
    changed_score = float(changed.get('mean_score_delta', 0.0))
    stable_score = float(stable.get('mean_score_delta', 0.0))
    if changed_score > stable_score + 0.001:
        return (
            'Top100 movement is informative and positive.  Test a movement-aware '
            'source feature before any broader policy promotion.'
        )
    head_loss = buckets.get('head10_out100:yes', {})
    if head_loss and float(head_loss.get('mean_score_delta', 0.0)) < 0.0:
        return (
            'Head displacement is harmful.  A hard protected-head constraint is '
            'worth testing as a source-construction rule.'
        )
    return (
        'Document movement does not expose a strong safe separator.  Keep '
        'reserve1 as a training/source target, not a guarded default.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    rows = []
    reserve0_rows = []
    reserve1_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        folds = []
        for heldout in datasets:
            train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
            train_atoms = [
                row
                for dataset_row in train_rows
                for row in dataset_row['atom_rows']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
            for example in test_examples:
                base = all_ranked_predictions(example, allowed)[:8]
                tail = corrected_low_tail_predictions(
                    example,
                    allowed,
                    exclude={atom_id for atom_id, _score, _delta in base},
                    top_n=1,
                )
                rows0 = query_rows(conn, example=example, predictions=base)
                rows1 = query_rows(conn, example=example, predictions=[*base, *tail])
                metrics0 = metrics_from_rows(rows0, example['context']['qrels'])
                metrics1 = metrics_from_rows(rows1, example['context']['qrels'])
                delta = metric_delta(metrics0, metrics1)
                features = movement_features(rows0, rows1)
                row = {
                    'dataset': example['dataset'],
                    'delta': delta,
                    'features': features,
                    'labels': {
                        'any_negative': any(value < 0.0 for value in delta.values()),
                        'cub_negative': delta['candidate_upper_bound'] < 0.0,
                        'rank_negative': any(
                            delta[key] < 0.0
                            for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
                        ),
                        'recall_negative': delta['recall_at_100'] < 0.0,
                    },
                    'metrics0': metrics0,
                    'metrics1': metrics1,
                    'query_id': query_key(example),
                    'score_delta': score_delta(delta),
                }
                rows.append(row)
                reserve0_rows.append({
                    'dataset': example['dataset'],
                    'metrics': metrics0,
                    'query_id': query_key(example),
                    'selected_count': len(base),
                })
                reserve1_rows.append({
                    'dataset': example['dataset'],
                    'metrics': metrics1,
                    'query_id': query_key(example),
                    'selected_count': len(base) + len(tail),
                })
            folds.append(fold)
    reserve0_summary = summarize_query_rows(reserve0_rows)
    reserve1_summary = summarize_query_rows(reserve1_rows)
    buckets = {
        name: summarize_bucket(group)
        for name, group in bucket_rows(rows).items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1257_reserve1_document_movement.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1257_reserve1_document_movement.md'
    )
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
        'm1257_reserve0_s1': source_row(
            baseline=baseline,
            name='m1257_reserve0_s1',
            summary=reserve0_summary,
        ),
        'm1257_reserve1_s1': source_row(
            baseline=baseline,
            name='m1257_reserve1_s1',
            summary=reserve1_summary,
        ),
    }
    payload = {
        'buckets': buckets,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(rows),
        'schema': 'm1257_reserve1_document_movement_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'top_best': [
            row_snapshot(row)
            for row in sorted(rows, key=lambda item: item['score_delta'], reverse=True)[:20]
        ],
        'top_worst': [
            row_snapshot(row)
            for row in sorted(rows, key=lambda item: item['score_delta'])[:20]
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': payload['query_count'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
