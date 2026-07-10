#!/usr/bin/env python3
"""M1247 native replay for M1246 action-atom prior evidence.

M1246 showed that consensus/action-prior atoms are clean evidence but not a
better candidate-set source.  M1247 tests the only remaining small hypothesis:
can that clean evidence transfer as native query impact calibration?

This is a bounded native smoke, not a threshold sweep.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1246_action_atom_prior_source import action_atom_priors
from audit_m1246_action_atom_prior_source import candidate_rows as action_rows
from audit_m1246_action_atom_prior_source import score_row
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from replay_m1225_cub_specific_atom_native import select_source_abs
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1247_action_atom_prior_native_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1246 action-atom prior evidence natively.',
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


def select_action_prior_predictions(
    rows: list[dict[str, Any]],
    mean_delta: dict[int, float],
    *,
    policy: str,
    top_n: int,
) -> dict[str, list[tuple[int, float, float]]]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row in rows:
        atom_id = int(row['atom_id'])
        if atom_id not in mean_delta:
            continue
        score = score_row(row, policy)
        if not math.isfinite(score) or score <= -1.0e8:
            continue
        by_query.setdefault(row['query_key'], []).append((score, atom_id))
    out = {}
    for key, values in by_query.items():
        atoms = []
        seen = set()
        for score, atom_id in sorted(values, key=lambda item: (-item[0], item[1])):
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append((atom_id, score, mean_delta[atom_id]))
            if len(atoms) >= top_n:
                break
        out[key] = atoms
    return out


def evaluate_predictions(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    predictions_by_query: dict[str, list[tuple[int, float, float]]],
    scale: float,
) -> dict[str, Any]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        predictions = predictions_by_query.get(key, [])
        if not predictions:
            metrics = example['baseline_metrics']
        else:
            query = generated_query(
                example['context']['query'],
                predictions,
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
        rows.append({
            'dataset': example['dataset'],
            'metrics': metrics,
            'query_id': key,
            'selected_count': len(predictions),
        })
    return {
        'rows': rows,
        'summary': summarize_rows(rows),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1247 Action-Atom Prior Native Replay',
        '',
        'M1247 tests whether M1246 clean evidence transfers as native query',
        'impact calibration.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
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
    candidates = [
        row for name, row in payload['surface']['sources'].items()
        if name != 'baseline'
    ]
    best = max(candidates, key=lambda row: row['score'], default=None)
    if best and best['score'] > 0.0 and best['negative_metric_count'] <= 1:
        return (
            'Clean action-atom evidence has native transfer signal.  Expand '
            'only this best variant to a full shared15 replay.'
        )
    return (
        'Clean action-atom evidence does not transfer safely as native impact '
        'calibration on this smoke surface.  Stop before larger replay.'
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
        variant_rows: dict[str, list[dict[str, Any]]] = {}
        folds = []
        for heldout in datasets:
            train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
            train_atoms = [
                row
                for dataset_row in train_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            mean_delta = mean_cub_delta(train_examples, allowed, top_n=8)
            cub_rows = candidate_rows(test_examples, allowed, contrast)
            priors = action_atom_priors(train_atoms)
            prior_rows = action_rows(test_examples, allowed, priors)
            variants = {
                'source_abs_top8': select_source_abs(
                    cub_rows,
                    mean_delta,
                    top_n=8,
                ),
                'consensus_delta_top4': select_action_prior_predictions(
                    prior_rows,
                    mean_delta,
                    policy='consensus_delta',
                    top_n=4,
                ),
                'consensus_delta_top8': select_action_prior_predictions(
                    prior_rows,
                    mean_delta,
                    policy='consensus_delta',
                    top_n=8,
                ),
                'action_clean_delta_top4': select_action_prior_predictions(
                    prior_rows,
                    mean_delta,
                    policy='action_clean_delta',
                    top_n=4,
                ),
            }
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'mean_delta_count': len(mean_delta),
                'query_count': len(test_examples),
            }
            for variant, predictions in variants.items():
                fold[f'{variant}_query_count'] = len(predictions)
                for scale in (0.5, 1.0):
                    name = f'm1247_{variant}_s{scale:g}'
                    result = evaluate_predictions(
                        conn,
                        examples=test_examples,
                        predictions_by_query=predictions,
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
    for name, rows in variant_rows.items():
        summary = summarize_rows(rows)
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
    output_json = args.output_json or (
        args.output_root / 'm1247_action_atom_prior_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1247_action_atom_prior_native.md'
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
        'schema': 'm1247_action_atom_prior_native_v1',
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
