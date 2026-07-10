#!/usr/bin/env python3
"""M1254 support-safe signed-sum native replay.

M1253 showed that signed_sum_s1 is macro-positive but cannot be protected by
simple qrels-free buckets.  M1254 changes the proposal/source construction
instead of adding another guard:

* all_actions_signed: M1251 reference source.
* source_abs_signed: M1224 CUB-specific source_abs atoms, using query-local
  signed deltas instead of the M1225 mean teacher.
* intersection_signed: atoms selected by both all_actions_signed and
  source_abs_signed.

The question is whether support-aware source construction can retain the
signed_sum gain while reducing row/dataset harm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1251_query_delta_transfer_ablation import action_values
from replay_m1251_query_delta_transfer_ablation import top8_atoms
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1254_support_safe_signed_sum_native_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay support-aware signed_sum proposal sources.',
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


def signed_delta_map(
    example: dict[str, Any],
    allowed: set[int],
) -> dict[int, tuple[float, float]]:
    out = {}
    for atom_id, rows in action_values(example, allowed).items():
        score = sum(float(score) for score, _delta in rows)
        delta = sum(float(delta) for _score, delta in rows)
        if delta != 0.0:
            out[int(atom_id)] = (score, delta)
    return out


def all_action_predictions(
    examples: list[dict[str, Any]],
    allowed: set[int],
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        selected = []
        for atom_id, score, rows in top8_atoms(example, allowed):
            delta = sum(float(delta) for _score, delta in rows)
            selected.append((int(atom_id), float(score), delta))
        out[query_key(example)] = selected
    return out


def source_abs_predictions(
    examples: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    allowed: set[int],
    *,
    rank_mode: str,
    top_n: int,
) -> dict[str, list[tuple[int, float, float]]]:
    examples_by_key = {query_key(example): example for example in examples}
    deltas = {
        key: signed_delta_map(example, allowed)
        for key, example in examples_by_key.items()
    }
    by_query: dict[str, list[tuple[float, int, float, float]]] = defaultdict(list)
    for row in rows:
        key = f'{row["dataset"]}:{row["query_id"]}'
        atom_id = int(row['atom_id'])
        atom_deltas = deltas.get(key, {})
        if atom_id not in atom_deltas:
            continue
        signed_score, delta = atom_deltas[atom_id]
        source_score = float(score_rule(row, 'source_abs'))
        if rank_mode == 'source_abs':
            rank_score = source_score
        elif rank_mode == 'source_x_delta':
            rank_score = source_score * abs(delta)
        else:
            raise ValueError(f'unknown rank_mode: {rank_mode}')
        by_query[key].append((rank_score, atom_id, source_score, delta))
    out = {}
    for key, values in by_query.items():
        ranked = sorted(values, key=lambda item: (-item[0], item[1]))[:top_n]
        out[key] = [
            (atom_id, source_score, delta)
            for _rank_score, atom_id, source_score, delta in ranked
        ]
    return out


def intersection_predictions(
    left: dict[str, list[tuple[int, float, float]]],
    right: dict[str, list[tuple[int, float, float]]],
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for key, left_rows in left.items():
        right_atoms = {atom_id for atom_id, _score, _delta in right.get(key, [])}
        out[key] = [
            row for row in left_rows
            if row[0] in right_atoms
        ]
    return out


def prediction_relation(
    reference: dict[str, list[tuple[int, float, float]]],
    candidate: dict[str, list[tuple[int, float, float]]],
) -> dict[str, float]:
    keys = sorted(set(reference) | set(candidate))
    if not keys:
        return {
            'exact_match_rate': 0.0,
            'mean_candidate_count': 0.0,
            'mean_candidate_only': 0.0,
            'mean_intersection_count': 0.0,
            'mean_reference_count': 0.0,
            'mean_reference_only': 0.0,
            'query_count': 0.0,
        }
    exact = 0
    candidate_count = 0
    candidate_only = 0
    intersection_count = 0
    reference_count = 0
    reference_only = 0
    for key in keys:
        ref_atoms = {atom_id for atom_id, _score, _delta in reference.get(key, [])}
        cand_atoms = {atom_id for atom_id, _score, _delta in candidate.get(key, [])}
        exact += int(ref_atoms == cand_atoms)
        candidate_count += len(cand_atoms)
        reference_count += len(ref_atoms)
        intersection_count += len(ref_atoms & cand_atoms)
        candidate_only += len(cand_atoms - ref_atoms)
        reference_only += len(ref_atoms - cand_atoms)
    count = len(keys)
    return {
        'exact_match_rate': exact / count,
        'mean_candidate_count': candidate_count / count,
        'mean_candidate_only': candidate_only / count,
        'mean_intersection_count': intersection_count / count,
        'mean_reference_count': reference_count / count,
        'mean_reference_only': reference_only / count,
        'query_count': float(count),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def summarize_by_dataset(
    rows: list[dict[str, Any]],
    baseline_by_dataset: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row['dataset']].append(row)
    out = {}
    for dataset, dataset_rows in grouped.items():
        summary = summarize_rows(dataset_rows)
        delta = metric_delta(baseline_by_dataset[dataset], summary)
        out[dataset] = {
            'delta_vs_baseline': delta,
            'negative_metric_count': sum(
                1 for key in METRIC_KEYS
                if float(delta[key]) < 0.0
            ),
            'score': score_delta(delta),
            'summary': summary,
        }
    return dict(sorted(out.items()))


def evaluate_predictions(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    predictions: dict[str, list[tuple[int, float, float]]],
    scale: float,
) -> dict[str, Any]:
    rows = []
    for example in examples:
        key = query_key(example)
        selected = predictions.get(key, [])
        if selected:
            query = generated_query(
                example['context']['query'],
                selected,
                scale=scale,
            )
            feature_rows = query_native_hybrid_feature_rows(
                conn,
                args=example['context']['eval_args'],
                doc_ord_map_table=example['doc_ord_map_table'],
                query=query,
            )
            docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
            metrics = metrics_for_query(
                docs,
                example['context']['qrels'],
                candidate_k=1000,
            )
        else:
            metrics = example['baseline_metrics']
        rows.append({
            'dataset': example['dataset'],
            'metrics': metrics,
            'query_id': key,
            'selected_count': len(selected),
        })
    return {
        'rows': rows,
        'summary': summarize_rows(rows),
    }


def baseline_by_dataset(
    examples: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        grouped[example['dataset']].append({
            'dataset': example['dataset'],
            'metrics': example['baseline_metrics'],
            'query_id': query_key(example),
            'selected_count': 0,
        })
    return {
        dataset: summarize_rows(rows)
        for dataset, rows in grouped.items()
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        [
            row for name, row in payload['surface']['sources'].items()
            if name != 'baseline'
        ],
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1254 Support-Safe Signed-Sum Native Replay',
        '',
        'M1254 tests whether changing proposal/source construction can make',
        '`signed_sum` safer without another threshold guard.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    sources = [
        row for name, row in payload['surface']['sources'].items()
        if name != 'baseline'
    ]
    if not sources:
        return 'No variants were evaluated.'
    best = max(sources, key=lambda row: row['score'])
    reference = payload['surface']['sources'].get('m1254_all_actions_s1')
    if reference and best['variant'] != 'm1254_all_actions_s1':
        if best['score'] > reference['score']:
            return (
                f'{best["variant"]} improves over all-actions signed_sum.  '
                'This source construction is worth a row-stability audit.'
            )
    if best['score'] > 0.0 and best['negative_metric_count'] == 0:
        return (
            f'{best["variant"]} is macro-safe, but it does not beat the '
            'all-actions signed_sum reference.  Keep it only if row stability '
            'is materially better.'
        )
    return (
        'Support-aware source construction did not create a better safe '
        'frontier.  Do not continue this branch without a new teacher/source.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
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
        dataset_baseline = baseline_by_dataset(all_examples)
        variant_rows: dict[str, list[dict[str, Any]]] = {}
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
            test_candidates = candidate_rows(test_examples, allowed, contrast)
            all_actions = all_action_predictions(test_examples, allowed)
            source_abs = source_abs_predictions(
                test_examples,
                test_candidates,
                allowed,
                rank_mode='source_abs',
                top_n=8,
            )
            source_x_delta = source_abs_predictions(
                test_examples,
                test_candidates,
                allowed,
                rank_mode='source_x_delta',
                top_n=8,
            )
            intersection = intersection_predictions(all_actions, source_abs)
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'source_abs_query_count': len(source_abs),
                'source_x_delta_query_count': len(source_x_delta),
                'test_candidate_count': len(test_candidates),
            }
            prediction_sets = {
                'all_actions': all_actions,
                'source_abs': source_abs,
                'source_x_delta': source_x_delta,
                'intersection': intersection,
            }
            fold['source_relations'] = {
                name: prediction_relation(all_actions, predictions)
                for name, predictions in prediction_sets.items()
                if name != 'all_actions'
            }
            for source_name, predictions in prediction_sets.items():
                for scale in (0.5, 1.0):
                    name = f'm1254_{source_name}_s{scale:g}'
                    result = evaluate_predictions(
                        conn,
                        examples=test_examples,
                        predictions=predictions,
                        scale=scale,
                    )
                    variant_rows.setdefault(name, []).extend(result['rows'])
                    fold[name] = result['summary']
            folds.append(fold)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    per_dataset = {}
    for name, rows in variant_rows.items():
        summary = summarize_rows(rows)
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
        per_dataset[name] = summarize_by_dataset(rows, dataset_baseline)
    output_json = args.output_json or (
        args.output_root / 'm1254_support_safe_signed_sum_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1254_support_safe_signed_sum_native.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'per_dataset': per_dataset,
        'schema': 'm1254_support_safe_signed_sum_native_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
