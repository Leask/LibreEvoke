#!/usr/bin/env python3
"""M1231 directional atom-to-boundary movement observability.

M1230 showed static atom-doc overlap/fanout is not enough.  M1231 adds a
directional estimate: if this atom is boosted by the candidate query delta,
which native boundary documents receive score lift?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_model
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_rules
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1231_directional_atom_boundary_movement_v1',
)
WINDOWS = (
    'top10',
    'top50',
    'top95',
    'edge95_100',
    'boundary96_110',
    'tail101_128',
    'tail101_256',
    'p1_only_tail101_256',
    'bm25_only_tail101_256',
    'both_tail101_256',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit directional atom-to-boundary movement features.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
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
    parser.add_argument('--doc-context-k', type=int, default=256)
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return 0.0
    return sum(values) / len(values)


def as_atom_map(row: dict[str, Any]) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            row.get('atom_ids', []),
            row.get('atom_impacts', []),
        )
    }


def build_native_contexts(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[int, float]]]]:
    contexts = {}
    doc_ids_by_dataset: dict[str, set[str]] = {}
    for dataset_row in dataset_rows:
        dataset = dataset_row['dataset']
        doc_ids_by_dataset.setdefault(dataset, set())
        for example in dataset_row['examples']:
            rows = baseline_order(query_native_hybrid_feature_rows(
                conn,
                args=example['context']['eval_args'],
                doc_ord_map_table=example['doc_ord_map_table'],
                query=example['context']['query'],
            ))
            top_rows = rows[:args.doc_context_k]
            doc_ids_by_dataset[dataset].update(
                str(row['doc_id']) for row in top_rows
            )
            contexts[f'{dataset}:{example["query_id"]}'] = {
                'feature_rows': top_rows,
                'query': example['context']['query'],
            }
    doc_atoms_by_dataset = {}
    for dataset_row in dataset_rows:
        dataset = dataset_row['dataset']
        relation = dataset_row['examples'][0]['context']['eval_args'].doc_atom_table
        loaded = load_doc_atoms(
            conn,
            relation=relation,
            doc_ids=doc_ids_by_dataset.get(dataset, set()),
        )
        doc_atoms_by_dataset[dataset] = {
            doc_id: as_atom_map(row)
            for doc_id, row in loaded.items()
        }
    return contexts, doc_atoms_by_dataset


def rows_for_window(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    if name == 'top10':
        return rows[:10]
    if name == 'top50':
        return rows[:50]
    if name == 'top95':
        return rows[:95]
    if name == 'edge95_100':
        return rows[94:100]
    if name == 'boundary96_110':
        return rows[95:110]
    if name == 'tail101_128':
        return rows[100:128]
    if name == 'tail101_256':
        return rows[100:256]
    if name == 'p1_only_tail101_256':
        return [
            row for row in rows[100:256]
            if row.get('p1_rank') is not None and row.get('bm25_rank') is None
        ]
    if name == 'bm25_only_tail101_256':
        return [
            row for row in rows[100:256]
            if row.get('bm25_rank') is not None and row.get('p1_rank') is None
        ]
    if name == 'both_tail101_256':
        return [
            row for row in rows[100:256]
            if row.get('bm25_rank') is not None and row.get('p1_rank') is not None
        ]
    raise ValueError(f'unknown window: {name}')


def source_delta(features: dict[str, Any]) -> tuple[float, float]:
    signed = finite(features.get('signed_sum'))
    abs_sum = finite(features.get('abs_sum'))
    if not math.isfinite(signed):
        signed = 0.0
    if not math.isfinite(abs_sum):
        abs_sum = abs(signed)
    return signed, abs_sum


def movement_window_features(
    *,
    abs_delta: float,
    atom_id: int,
    atom_maps: dict[str, dict[int, float]],
    rows: list[dict[str, Any]],
    signed_delta: float,
    prefix: str,
) -> dict[str, float]:
    if not rows:
        return {
            f'{prefix}_count': 0.0,
            f'{prefix}_hit_share': 0.0,
            f'{prefix}_signed_lift_sum': 0.0,
            f'{prefix}_abs_lift_sum': 0.0,
            f'{prefix}_pos_lift_sum': 0.0,
        }
    hits = []
    signed_lifts = []
    abs_lifts = []
    pos_lifts = []
    neg_lifts = []
    reciprocal_pos = []
    score_weighted_pos = []
    for row in rows:
        doc_id = str(row['doc_id'])
        impact = float(atom_maps.get(doc_id, {}).get(atom_id, 0.0))
        signed_lift = signed_delta * impact
        abs_lift = abs_delta * abs(impact)
        pos_lift = max(0.0, signed_lift)
        neg_lift = max(0.0, -signed_lift)
        rank = max(1.0, finite(row.get('fused_rank')))
        score = finite(row.get('fused_score'))
        hits.append(float(impact != 0.0))
        signed_lifts.append(signed_lift)
        abs_lifts.append(abs_lift)
        pos_lifts.append(pos_lift)
        neg_lifts.append(neg_lift)
        reciprocal_pos.append(pos_lift / rank)
        score_weighted_pos.append(pos_lift * score if math.isfinite(score) else 0.0)
    return {
        f'{prefix}_abs_lift_max': max(abs_lifts) if abs_lifts else 0.0,
        f'{prefix}_abs_lift_mean': mean(abs_lifts),
        f'{prefix}_abs_lift_sum': sum(abs_lifts),
        f'{prefix}_count': float(len(rows)),
        f'{prefix}_hit_share': mean(hits),
        f'{prefix}_neg_lift_sum': sum(neg_lifts),
        f'{prefix}_pos_lift_mean': mean(pos_lifts),
        f'{prefix}_pos_lift_sum': sum(pos_lifts),
        f'{prefix}_reciprocal_pos_lift_sum': sum(reciprocal_pos),
        f'{prefix}_score_weighted_pos_lift_sum': sum(score_weighted_pos),
        f'{prefix}_signed_lift_mean': mean(signed_lifts),
        f'{prefix}_signed_lift_sum': sum(signed_lifts),
    }


def movement_features(
    *,
    atom_id: int,
    atom_maps: dict[str, dict[int, float]],
    context: dict[str, Any],
    source_features: dict[str, Any],
) -> dict[str, float]:
    rows = context.get('feature_rows', [])
    signed_delta, abs_delta = source_delta(source_features)
    features = {
        'move_abs_delta': abs_delta,
        'move_signed_delta': signed_delta,
    }
    for name in WINDOWS:
        features.update(movement_window_features(
            abs_delta=abs_delta,
            atom_id=atom_id,
            atom_maps=atom_maps,
            rows=rows_for_window(rows, name),
            signed_delta=signed_delta,
            prefix=f'move_{name}',
        ))
    features.update({
        'move_tail_vs_top95_abs_lift': (
            features['move_tail101_256_abs_lift_sum']
            - features['move_top95_abs_lift_sum']
        ),
        'move_tail_vs_top95_pos_lift': (
            features['move_tail101_256_pos_lift_sum']
            - features['move_top95_pos_lift_sum']
        ),
        'move_boundary_vs_top95_pos_lift': (
            features['move_boundary96_110_pos_lift_sum']
            - features['move_top95_pos_lift_sum']
        ),
        'move_bm25_tail_vs_p1_tail_pos_lift': (
            features['move_bm25_only_tail101_256_pos_lift_sum']
            - features['move_p1_only_tail101_256_pos_lift_sum']
        ),
        'move_boundary_hit_minus_top95_hit': (
            features['move_boundary96_110_hit_share']
            - features['move_top95_hit_share']
        ),
    })
    return features


def enrich_candidate_rows(
    rows: list[dict[str, Any]],
    *,
    contexts: dict[str, dict[str, Any]],
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        context = contexts.get(query_key)
        atom_maps = doc_atoms_by_dataset.get(row['dataset'], {})
        features = dict(row.get('features', {}))
        if context is not None:
            features.update(movement_features(
                atom_id=int(row['atom_id']),
                atom_maps=atom_maps,
                context=context,
                source_features=row.get('features', {}),
            ))
        out.append({**row, 'features': features})
    return out


def movement_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        out.append({
            **row,
            'features': {
                key: value
                for key, value in row.get('features', {}).items()
                if key.startswith('move_')
            },
        })
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1231 Directional Atom Boundary Movement',
        '',
        'M1231 estimates directional score lift from each candidate atom to',
        'native boundary documents.  It is an observability audit only.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- doc_context_k: `{payload["doc_context_k"]}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    source = payload['summary'].get('source_model_logistic_top8', {})
    movement = payload['summary'].get('movement_model_logistic_top8', {})
    source_gap = (
        float(source.get('precision', 0.0))
        - float(source.get('harm_precision', 0.0))
    )
    movement_gap = (
        float(movement.get('precision', 0.0))
        - float(movement.get('harm_precision', 0.0))
    )
    if (
        movement.get('target_recall', 0.0)
        >= source.get('target_recall', 0.0)
        and movement_gap > source_gap + 0.02
    ):
        return (
            'Directional atom-boundary movement improves atom separation.  '
            'The next step can test a bounded atom selector replay.'
        )
    if movement_gap > source_gap:
        return (
            'Directional movement improves harm separation but not target '
            'coverage enough.  Refine candidate source before replay.'
        )
    return (
        'Directional movement does not improve atom target/harm separation.  '
        'Stop this feature shape before replay.'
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
        contexts, doc_atoms_by_dataset = build_native_contexts(
            conn,
            args=args,
            dataset_rows=dataset_rows,
        )
    stats: dict[str, dict[str, float]] = {}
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
        train_candidates = candidate_rows(train_examples, allowed, contrast)
        test_candidates = candidate_rows(test_examples, allowed, contrast)
        train_enriched = enrich_candidate_rows(
            train_candidates,
            contexts=contexts,
            doc_atoms_by_dataset=doc_atoms_by_dataset,
        )
        test_enriched = enrich_candidate_rows(
            test_candidates,
            contexts=contexts,
            doc_atoms_by_dataset=doc_atoms_by_dataset,
        )
        targets, harms = target_harm_by_examples(test_examples, allowed)
        evaluate_rules(
            test_candidates,
            prefix='source_rule',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        source_model = evaluate_model(
            train_candidates,
            test_candidates,
            prefix='source_model',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        movement_only_model = evaluate_model(
            movement_only(train_enriched),
            movement_only(test_enriched),
            prefix='movement_only_model',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        movement_model = evaluate_model(
            train_enriched,
            test_enriched,
            prefix='movement_model',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        folds.append({
            'allowed_atom_count': len(allowed),
            'heldout_dataset': heldout,
            'movement_model': movement_model,
            'movement_only_model': movement_only_model,
            'query_count': len(test_examples),
            'source_model': source_model,
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
    output_json = args.output_json or (
        args.output_root / 'm1231_directional_atom_boundary_movement.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1231_directional_atom_boundary_movement.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'doc_context_k': args.doc_context_k,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1231_directional_atom_boundary_movement_v1',
        'summary': finalize_stats(stats),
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
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
