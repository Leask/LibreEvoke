#!/usr/bin/env python3
"""M1337 row anatomy for M1336 prefix-tail blend.

M1336 found a local structural signal: rank-prefix plus a low-weight whole
candidate-tail blend improved hard-row macro score and preserved macro CUB, but
it hurt cqadupstack ranking and webis-touche2020 Recall.  M1337 replays only
rank_prefix and candidate_tail_s0.5, then inspects query/document/atom movement
to decide whether the harm is localized enough to repair.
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
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from audit_m1318_two_stage_row_anatomy import dataset_summary
from audit_m1318_two_stage_row_anatomy import metric_delta
from audit_m1318_two_stage_row_anatomy import query_harm_summary
from audit_m1332_source_objective_construction import build_sources_for_fold
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from replay_m1336_prefix_tail_blend_native import blend_predictions
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1337_prefix_tail_row_anatomy_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit row harm for M1336 candidate-tail blend.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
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
    parser.add_argument('--tail-scale', type=float, default=0.5)
    return parser.parse_args()


def ranked_docs(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def top_set(docs: list[str], k: int) -> set[str]:
    return set(docs[:k])


def relevant_docs(qrels: dict[str, float]) -> set[str]:
    return {str(doc_id) for doc_id, value in qrels.items() if float(value) > 0.0}


def evaluate_query(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    predictions: list[tuple[int, float, float]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    query = example['context']['query']
    if predictions:
        query = generated_query(query, predictions, scale=1.0)
    feature_rows = query_native_hybrid_feature_rows(
        conn,
        args=example['context']['eval_args'],
        doc_ord_map_table=example['doc_ord_map_table'],
        query=query,
    )
    rows = baseline_order(feature_rows)
    docs = ranked_docs(rows)
    metrics = metrics_for_query(
        docs,
        example['context']['qrels'],
        candidate_k=1000,
    )
    return rows, metrics


def summarize_variant(
    *,
    baseline: dict[str, Any],
    rows: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    summary = summarize_rows(rows)
    return source_row(
        baseline=baseline,
        name=variant,
        summary=summary,
    ) | {
        'datasets': dataset_summary(rows),
        'query_harm': query_harm_summary(rows),
    }


def diff_metrics(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {key: float(left[key]) - float(right[key]) for key in METRIC_KEYS}


def movement_features(
    *,
    blend_docs: list[str],
    prefix_docs: list[str],
    qrels: dict[str, float],
) -> dict[str, float]:
    rel = relevant_docs(qrels)
    out: dict[str, float] = {}
    for k in (10, 20, 100):
        prefix_top = top_set(prefix_docs, k)
        blend_top = top_set(blend_docs, k)
        new_docs = blend_top - prefix_top
        dropped_docs = prefix_top - blend_top
        union = prefix_top | blend_top
        out[f'top{k}_new'] = float(len(new_docs))
        out[f'top{k}_dropped'] = float(len(dropped_docs))
        out[f'top{k}_jaccard'] = (
            len(prefix_top & blend_top) / len(union) if union else 1.0
        )
        out[f'top{k}_new_relevant'] = float(len(new_docs & rel))
        out[f'top{k}_dropped_relevant'] = float(len(dropped_docs & rel))
    out['top100_relevant_balance'] = (
        out['top100_new_relevant'] - out['top100_dropped_relevant']
    )
    return out


def tail_stats(
    tail: list[tuple[int, float, float]],
) -> dict[str, float]:
    if not tail:
        return {
            'tail_abs_sum': 0.0,
            'tail_count': 0.0,
            'tail_neg_count': 0.0,
            'tail_pos_count': 0.0,
            'tail_signed_sum': 0.0,
        }
    deltas = [float(delta) for _atom_id, _score, delta in tail]
    return {
        'tail_abs_sum': sum(abs(delta) for delta in deltas),
        'tail_count': float(len(tail)),
        'tail_neg_count': float(sum(1 for delta in deltas if delta < 0.0)),
        'tail_pos_count': float(sum(1 for delta in deltas if delta > 0.0)),
        'tail_signed_sum': sum(deltas),
    }


def query_row(
    *,
    blend_docs: list[str],
    blend_metrics: dict[str, float],
    dataset: str,
    key: str,
    prefix_docs: list[str],
    prefix_metrics: dict[str, float],
    qrels: dict[str, float],
    tail: list[tuple[int, float, float]],
) -> dict[str, Any]:
    delta = diff_metrics(blend_metrics, prefix_metrics)
    move = movement_features(
        blend_docs=blend_docs,
        prefix_docs=prefix_docs,
        qrels=qrels,
    )
    score = score_delta(delta)
    return {
        'blend_minus_prefix': delta,
        'dataset': dataset,
        'movement': move,
        'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
        'query_id': key,
        'score_delta': score,
        'tail_atom_ids': [int(atom_id) for atom_id, _score, _delta in tail],
        'tail_stats': tail_stats(tail),
    }


def mean_delta(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: (
            sum(float(row['blend_minus_prefix'][key]) for row in rows)
            / len(rows)
        )
        for key in METRIC_KEYS
    }


def mean_feature(rows: list[dict[str, Any]], group: str, key: str) -> float:
    if not rows:
        return 0.0
    return sum(float(row[group][key]) for row in rows) / len(rows)


def bucket_tail_count(row: dict[str, Any]) -> str:
    count = int(row['tail_stats']['tail_count'])
    if count <= 1:
        return str(count)
    if count <= 3:
        return '2-3'
    return '4+'


def bucket_rel_balance(row: dict[str, Any]) -> str:
    value = int(row['movement']['top100_relevant_balance'])
    if value < 0:
        return 'rel_dropped'
    if value > 0:
        return 'rel_added'
    return 'rel_flat'


def bucket_score(row: dict[str, Any]) -> str:
    if row['score_delta'] < -1e-12:
        return 'harm'
    if row['score_delta'] > 1e-12:
        return 'help'
    return 'flat'


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            'mean_delta': {key: 0.0 for key in METRIC_KEYS},
            'mean_score_delta': 0.0,
            'mean_tail_count': 0.0,
            'query_count': 0,
            'score_buckets': {},
        }
    bucket_counts = Counter(bucket_score(row) for row in rows)
    return {
        'mean_delta': mean_delta(rows),
        'mean_score_delta': sum(row['score_delta'] for row in rows) / len(rows),
        'mean_tail_count': mean_feature(rows, 'tail_stats', 'tail_count'),
        'mean_top100_new': mean_feature(rows, 'movement', 'top100_new'),
        'mean_top100_new_relevant': mean_feature(
            rows,
            'movement',
            'top100_new_relevant',
        ),
        'mean_top100_dropped_relevant': mean_feature(
            rows,
            'movement',
            'top100_dropped_relevant',
        ),
        'query_count': len(rows),
        'score_buckets': dict(sorted(bucket_counts.items())),
    }


def bucket_summary(
    rows: list[dict[str, Any]],
    *,
    bucket_name: str,
) -> dict[str, dict[str, Any]]:
    if bucket_name == 'tail_count':
        key_fn = bucket_tail_count
    elif bucket_name == 'relevant_balance':
        key_fn = bucket_rel_balance
    elif bucket_name == 'score':
        key_fn = bucket_score
    else:
        raise ValueError(f'unknown bucket: {bucket_name}')
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[key_fn(row)].append(row)
    return {
        key: summarize_query_rows(value)
        for key, value in sorted(grouped.items())
    }


def dataset_query_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row['dataset']].append(row)
    return {
        dataset: summarize_query_rows(dataset_rows)
        for dataset, dataset_rows in sorted(grouped.items())
    }


def atom_concentration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    harm_rows = [row for row in rows if row['score_delta'] < -1e-12]
    help_rows = [row for row in rows if row['score_delta'] > 1e-12]
    harm_query_ids = {row['query_id'] for row in harm_rows}
    harm_atoms: Counter[int] = Counter()
    help_atoms: Counter[int] = Counter()
    atom_to_harm_queries: dict[int, set[str]] = defaultdict(set)
    for row in harm_rows:
        for atom_id in row['tail_atom_ids']:
            harm_atoms[atom_id] += 1
            atom_to_harm_queries[atom_id].add(row['query_id'])
    for row in help_rows:
        for atom_id in row['tail_atom_ids']:
            help_atoms[atom_id] += 1
    top_atoms = []
    for atom_id, harm_count in harm_atoms.most_common(20):
        help_count = help_atoms.get(atom_id, 0)
        total = harm_count + help_count
        top_atoms.append({
            'atom_id': atom_id,
            'harm_count': harm_count,
            'harm_precision': harm_count / total if total else 0.0,
            'help_count': help_count,
            'total_count': total,
        })
    coverages = {}
    for top_n in (5, 10, 20):
        selected_atoms = [row['atom_id'] for row in top_atoms[:top_n]]
        covered = set()
        for atom_id in selected_atoms:
            covered.update(atom_to_harm_queries.get(atom_id, set()))
        coverages[f'top{top_n}_harm_query_coverage'] = (
            len(covered) / len(harm_query_ids) if harm_query_ids else 0.0
        )
    return {
        'harm_query_count': len(harm_rows),
        'help_query_count': len(help_rows),
        'top_atoms': top_atoms,
        **coverages,
    }


def render_metric_row(delta: dict[str, float]) -> str:
    return fmt_delta(delta)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    variants = payload['variants']
    lines = [
        '# M1337 Prefix Tail Row Anatomy',
        '',
        'M1337 expands M1336 candidate-tail blend into query, document, and',
        'tail-atom movement.  It asks whether the row harm is localized enough',
        'to justify a constrained blend objective.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["baseline"]["query_count"]}`',
        f'- Tail scale: `{payload["tail_scale"]}`',
        '',
        '## Variant Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for variant in ('rank_prefix', 'm1337_candidate_tail_s0p5'):
        row = variants[variant]
        lines.append(
            f'| `{variant}` | '
            f'{row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{render_metric_row(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Blend Minus Prefix by Dataset',
        '',
        '| Dataset | Queries | MeanTail | ScoreDelta | dRecall | dMAP | dNDCG | dMRR | dCUB | Buckets |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for dataset, row in payload['dataset_query_summary'].items():
        lines.append(
            f'| `{dataset}` | {row["query_count"]} | '
            f'{row["mean_tail_count"]:.3f} | '
            f'{row["mean_score_delta"]:.6f} | '
            f'{render_metric_row(row["mean_delta"])} | '
            f'`{row["score_buckets"]}` |'
        )
    lines.extend([
        '',
        '## Score Buckets',
        '',
        '| Bucket | Queries | MeanTail | ScoreDelta | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for bucket, row in payload['buckets']['score'].items():
        lines.append(
            f'| `{bucket}` | {row["query_count"]} | '
            f'{row["mean_tail_count"]:.3f} | '
            f'{row["mean_score_delta"]:.6f} | '
            f'{render_metric_row(row["mean_delta"])} |'
        )
    lines.extend([
        '',
        '## Relevant Movement Buckets',
        '',
        '| Bucket | Queries | NewRel@100 | DropRel@100 | ScoreDelta | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for bucket, row in payload['buckets']['relevant_balance'].items():
        lines.append(
            f'| `{bucket}` | {row["query_count"]} | '
            f'{row["mean_top100_new_relevant"]:.3f} | '
            f'{row["mean_top100_dropped_relevant"]:.3f} | '
            f'{row["mean_score_delta"]:.6f} | '
            f'{render_metric_row(row["mean_delta"])} |'
        )
    lines.extend([
        '',
        '## Tail Atom Harm Concentration',
        '',
        f'- Harm queries: `{payload["atom_concentration"]["harm_query_count"]}`',
        f'- Help queries: `{payload["atom_concentration"]["help_query_count"]}`',
        '- Top-5 harm query coverage: '
        f'`{payload["atom_concentration"]["top5_harm_query_coverage"]:.4f}`',
        '- Top-10 harm query coverage: '
        f'`{payload["atom_concentration"]["top10_harm_query_coverage"]:.4f}`',
        '',
        '| Atom | HarmCount | HelpCount | HarmPrecision | Total |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['atom_concentration']['top_atoms'][:10]:
        lines.append(
            f'| {row["atom_id"]} | {row["harm_count"]} | '
            f'{row["help_count"]} | {row["harm_precision"]:.4f} | '
            f'{row["total_count"]} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    concentration = payload['atom_concentration']
    top10_coverage = concentration['top10_harm_query_coverage']
    dataset_rows = payload['dataset_query_summary']
    harmed_datasets = [
        dataset
        for dataset, row in dataset_rows.items()
        if row['mean_score_delta'] < 0.0
    ]
    if top10_coverage >= 0.6 and len(harmed_datasets) <= 1:
        return (
            'Tail harm is relatively localized. A constrained blend that '
            'downweights the identified tail atoms or harmed row is worth one '
            'bounded smoke test before stopping.'
        )
    if top10_coverage >= 0.6:
        return (
            'Tail harm has identifiable atoms but spans multiple rows. Only a '
            'source/objective-level penalty is justified; avoid post-hoc '
            'query selectors.'
        )
    return (
        'Tail harm is diffuse under this anatomy. Do not continue scale sweeps '
        'or simple tail filters; either redesign the generated tail source or '
        'stop this local branch.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variant_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    query_rows: list[dict[str, Any]] = []
    folds = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        for heldout in datasets:
            train_dataset_rows = [
                row for row in dataset_rows if row['dataset'] != heldout
            ]
            test_dataset_rows = [
                row for row in dataset_rows if row['dataset'] == heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in test_dataset_rows
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            train_rows = candidate_rows(train_examples, fold_allowed, contrast)
            test_rows = candidate_rows(test_examples, fold_allowed, contrast)
            names = feature_names(train_rows)
            model = train_model(train_rows, names)
            train_targets, train_harms = target_harm_by_rows(train_rows)
            train_probs = predict_prob(model, train_rows, names)
            threshold, train_summary = choose_threshold(
                train_rows,
                train_probs,
                harms=train_harms,
                max_per_query=3,
                targets=train_targets,
            )
            test_probs = predict_prob(model, test_rows, names)
            test_prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            prefix_predictions = prefix_only_predictions(
                test_prefix,
                geometry='uniform_l1',
            )
            fill_predictions = build_two_tier_predictions(
                test_prefix,
                test_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=test_examples,
                fill_predictions=fill_predictions,
                prefix_predictions=prefix_predictions,
            )
            fold_query_rows = []
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                per_sources = sources[key]
                prefix = prefix_predictions.get(key, [])
                blend = blend_predictions(
                    prefix=prefix,
                    source_name='candidate_tail',
                    sources=per_sources,
                    tail_scale=args.tail_scale,
                )
                prefix_atoms = {int(atom_id) for atom_id, _score, _delta in prefix}
                tail = [
                    row for row in blend
                    if int(row[0]) not in prefix_atoms
                ]
                prefix_feature_rows, prefix_metrics = evaluate_query(
                    conn,
                    example=example,
                    predictions=prefix,
                )
                blend_feature_rows, blend_metrics = evaluate_query(
                    conn,
                    example=example,
                    predictions=blend,
                )
                for variant, metrics, selected in (
                    ('rank_prefix', prefix_metrics, prefix),
                    ('m1337_candidate_tail_s0p5', blend_metrics, blend),
                ):
                    variant_rows[variant].append({
                        'baseline_metrics': example['baseline_metrics'],
                        'dataset': example['dataset'],
                        'delta_vs_baseline': metric_delta(
                            metrics,
                            example['baseline_metrics'],
                        ),
                        'metrics': metrics,
                        'query_id': key,
                        'selected_count': len(selected),
                        'variant': variant,
                    })
                row = query_row(
                    blend_docs=ranked_docs(blend_feature_rows),
                    blend_metrics=blend_metrics,
                    dataset=example['dataset'],
                    key=key,
                    prefix_docs=ranked_docs(prefix_feature_rows),
                    prefix_metrics=prefix_metrics,
                    qrels=example['context']['qrels'],
                    tail=tail,
                )
                query_rows.append(row)
                fold_query_rows.append(row)
            folds.append({
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'query_summary': summarize_query_rows(fold_query_rows),
                'threshold': threshold,
                'train_summary': train_summary,
            })
    variants = {
        name: summarize_variant(
            baseline=baseline,
            rows=rows,
            variant=name,
        )
        for name, rows in variant_rows.items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1337_prefix_tail_row_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1337_prefix_tail_row_anatomy.md'
    )
    payload = {
        'atom_concentration': atom_concentration(query_rows),
        'baseline': baseline,
        'buckets': {
            'relevant_balance': bucket_summary(
                query_rows,
                bucket_name='relevant_balance',
            ),
            'score': bucket_summary(query_rows, bucket_name='score'),
            'tail_count': bucket_summary(query_rows, bucket_name='tail_count'),
        },
        'created_at_unix': time.time(),
        'dataset_query_summary': dataset_query_summary(query_rows),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_rows': query_rows,
        'schema': 'm1337_prefix_tail_row_anatomy_v1',
        'tail_scale': args.tail_scale,
        'variants': variants,
    }
    payload['interpretation'] = interpret(payload)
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
