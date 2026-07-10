#!/usr/bin/env python3
"""M1232 harm-separated proposal source audit.

M1231 showed that adding directional movement features to the same candidate
rows does not improve target/harm separation.  M1232 changes the proposal pool
itself: use train-fold CUB contrast to admit atoms whose positive evidence is
less contaminated by harm evidence.

The label universe stays fixed to the base CUB-specific allowed atoms.  This
prevents a strict proposal filter from looking good merely by removing harmful
labels from the denominator.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import candidate_atom_ids
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_model
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_rules
from audit_m1220_retrieval_conditioned_atom_observability import feature_row
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1232_harm_separated_proposal_source_v1')
PROPOSAL_VARIANTS = (
    'base',
    'ratio3',
    'zero_harm',
    'zero_harm_pos3',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit harm-separated atom proposal sources.',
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


def proposal_allowed(
    contrast: dict[int, dict[str, float]],
    variant: str,
) -> set[int]:
    if variant == 'base':
        return allowed_atoms(contrast)
    out = set()
    for atom_id, row in contrast.items():
        positive_count = float(row.get('positive_count', 0.0))
        negative_count = float(row.get('negative_count', 0.0))
        contrast_abs = float(row.get('contrast_abs', 0.0))
        ratio = float(row.get('contrast_ratio', 0.0))
        if contrast_abs <= 0.0:
            continue
        if variant == 'ratio3':
            if positive_count >= 2.0 and ratio >= 3.0:
                out.add(atom_id)
        elif variant == 'zero_harm':
            if positive_count >= 2.0 and negative_count == 0.0:
                out.add(atom_id)
        elif variant == 'zero_harm_pos3':
            if positive_count >= 3.0 and negative_count == 0.0:
                out.add(atom_id)
        else:
            raise ValueError(f'unknown proposal variant: {variant}')
    return out


def candidate_rows_for_proposal(
    examples: list[dict[str, Any]],
    *,
    contrast: dict[int, dict[str, float]],
    label_allowed: set[int],
    proposal: set[int],
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        target = {
            int(row['atom_id'])
            for row in top_cub_target_rows(example, label_allowed, top_n=8)
        }
        harm = cub_harm_atoms(example, label_allowed)
        for atom_id in sorted(candidate_atom_ids(example, proposal)):
            rows.append({
                'atom_id': atom_id,
                'dataset': example['dataset'],
                'features': feature_row(example, atom_id, contrast),
                'harm': atom_id in harm,
                'query_id': example['query_id'],
                'target': atom_id in target,
            })
    return rows


def proposal_sets_by_query(
    examples: list[dict[str, Any]],
    proposal: set[int],
) -> dict[str, set[int]]:
    out = {}
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        out[query_key] = candidate_atom_ids(example, proposal)
    return out


def update_pool_stats(
    stats: dict[str, dict[str, float]],
    *,
    name: str,
    proposal_by_query: dict[str, set[int]],
    targets: dict[str, set[int]],
    harms: dict[str, set[int]],
) -> None:
    for query_key, target in targets.items():
        pred = sorted(proposal_by_query.get(query_key, set()))
        update_stats(
            stats,
            name=name,
            pred=pred,
            target=target,
            harm=harms.get(query_key, set()),
        )


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    base = summary.get('base_model_logistic_top8', {})
    base_gap = (
        float(base.get('precision', 0.0))
        - float(base.get('harm_precision', 0.0))
    )
    best_name = ''
    best_gap_gain = 0.0
    best_recall_gain = 0.0
    for name, row in summary.items():
        if not name.endswith('_model_logistic_top8') or name.startswith('base_'):
            continue
        gap = float(row.get('precision', 0.0)) - float(row.get(
            'harm_precision',
            0.0,
        ))
        gap_gain = gap - base_gap
        recall_gain = (
            float(row.get('target_recall', 0.0))
            - float(base.get('target_recall', 0.0))
        )
        if gap_gain > best_gap_gain:
            best_gap_gain = gap_gain
            best_recall_gain = recall_gain
            best_name = name
    if best_gap_gain > 0.02 and best_recall_gain >= -0.02:
        return (
            f'{best_name} improves proposal separation enough to justify a '
            'bounded native replay audit.'
        )
    return (
        'No harm-separated proposal source improves target/harm separation '
        'without sacrificing too much target coverage.  Do not train/replay '
        'from this proposal shape.'
    )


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
        '# M1232 Harm-Separated Proposal Source',
        '',
        'M1232 changes the atom proposal pool before training/replay.  The',
        'target and harm label universe stays fixed to the base CUB-specific',
        'train-fold allowed atoms, so stricter proposal filters cannot win by',
        'shrinking the evaluation denominator.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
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
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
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
        label_allowed = allowed_atoms(contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        fold_info = {
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
            'variants': {},
        }
        for variant in PROPOSAL_VARIANTS:
            proposal = proposal_allowed(contrast, variant)
            train_candidates = candidate_rows_for_proposal(
                train_examples,
                contrast=contrast,
                label_allowed=label_allowed,
                proposal=proposal,
            )
            test_candidates = candidate_rows_for_proposal(
                test_examples,
                contrast=contrast,
                label_allowed=label_allowed,
                proposal=proposal,
            )
            update_pool_stats(
                stats,
                name=f'{variant}_pool_all',
                proposal_by_query=proposal_sets_by_query(test_examples, proposal),
                targets=targets,
                harms=harms,
            )
            evaluate_rules(
                test_candidates,
                prefix=f'{variant}_rule',
                stats=stats,
                targets=targets,
                harms=harms,
            )
            model_info = evaluate_model(
                train_candidates,
                test_candidates,
                prefix=f'{variant}_model',
                stats=stats,
                targets=targets,
                harms=harms,
            )
            fold_info['variants'][variant] = {
                'model': model_info,
                'proposal_atom_count': len(proposal),
                'test_candidate_count': len(test_candidates),
                'train_candidate_count': len(train_candidates),
            }
        folds.append(fold_info)
    output_json = args.output_json or (
        args.output_root / 'm1232_harm_separated_proposal_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1232_harm_separated_proposal_source.md'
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
        'schema': 'm1232_harm_separated_proposal_source_v1',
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
