#!/usr/bin/env python3
"""M1219 proposal observability audit.

M1218 showed that a tiny atom proposal model harms native metrics.  M1219
checks whether the failure is already visible before replay: do predicted atoms
overlap the LODO contrastive teacher atoms?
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
from audit_m1216_contrastive_atom_teacher_replay import allowed_atoms
from audit_m1216_contrastive_atom_teacher_replay import atom_contrast
from audit_m1216_contrastive_atom_teacher_replay import collect_examples
from audit_m1218_contrastive_atom_proposal_model import predict_atoms
from audit_m1218_contrastive_atom_proposal_model import query_atom_map
from audit_m1218_contrastive_atom_proposal_model import top_teacher_rows
from audit_m1218_contrastive_atom_proposal_model import train_model
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1219_proposal_observability_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit observability of M1217 teacher atoms.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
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


def prediction_sets(
    model: Any,
    example: dict[str, Any],
) -> dict[str, list[int]]:
    base_atoms = query_atom_map(example['context']['query'])
    prior_ranked = [
        atom_id
        for atom_id, _score in model.pos_prior.most_common()
        if atom_id not in base_atoms
    ]
    out = {
        'prior_top8': prior_ranked[:8],
    }
    for harm_lambda in (0.0, 0.5, 1.0):
        for top_n in (3, 8):
            atoms = predict_atoms(
                model,
                example['context']['query'],
                harm_lambda=harm_lambda,
                prior_weight=0.05,
                top_n=top_n,
            )
            out[f'cooc_h{harm_lambda:g}_top{top_n}'] = [
                int(atom_id) for atom_id, _score, _delta in atoms
            ]
    return out


def harm_atoms(example: dict[str, Any], allowed: set[int]) -> set[int]:
    atoms = set()
    for rows in example['query_delta_rows'].values():
        for row in rows:
            if row['label'] != 'negative_harm':
                continue
            atom_id = int(row['atom_id'])
            if atom_id in allowed:
                atoms.add(atom_id)
    return atoms


def update_stats(
    stats: dict[str, dict[str, float]],
    *,
    name: str,
    pred: list[int],
    target: set[int],
    harm: set[int],
) -> None:
    row = stats.setdefault(name, {
        'any_hit_count': 0.0,
        'harm_hit_count': 0.0,
        'harm_overlap_count': 0.0,
        'hit_count': 0.0,
        'pred_count': 0.0,
        'query_count': 0.0,
        'target_count': 0.0,
        'target_query_count': 0.0,
    })
    pred_set = set(pred)
    hits = pred_set & target
    harm_hits = pred_set & harm
    row['query_count'] += 1.0
    row['pred_count'] += float(len(pred_set))
    row['target_count'] += float(len(target))
    row['target_query_count'] += float(bool(target))
    row['hit_count'] += float(len(hits))
    row['harm_overlap_count'] += float(len(harm_hits))
    row['any_hit_count'] += float(bool(hits))
    row['harm_hit_count'] += float(bool(harm_hits))


def finalize_stats(stats: dict[str, dict[str, float]]) -> dict[str, Any]:
    out = {}
    for name, row in stats.items():
        query_count = max(row['query_count'], 1.0)
        pred_count = max(row['pred_count'], 1.0)
        target_count = max(row['target_count'], 1.0)
        out[name] = {
            'any_hit_rate': row['any_hit_count'] / query_count,
            'harm_query_rate': row['harm_hit_count'] / query_count,
            'mean_pred_count': row['pred_count'] / query_count,
            'mean_target_count': row['target_count'] / query_count,
            'precision': row['hit_count'] / pred_count,
            'query_count': int(row['query_count']),
            'target_query_rate': row['target_query_count'] / query_count,
            'target_recall': row['hit_count'] / target_count,
            'harm_precision': row['harm_overlap_count'] / pred_count,
        }
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: item[1]['target_recall'],
        reverse=True,
    )
    lines = [
        '# M1219 Proposal Observability',
        '',
        'M1219 measures whether qrels-free atom proposal models can recover',
        'LODO contrastive teacher atoms before native replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        '| Variant | TargetRecall | Precision | AnyHit | HarmPrecision | HarmQuery | TargetQuery | PredCount | TargetCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        lines.append(
            f'| `{name}` | '
            f'{row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | '
            f'{row["any_hit_rate"]:.4f} | '
            f'{row["harm_precision"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | '
            f'{row["target_query_rate"]:.4f} | '
            f'{row["mean_pred_count"]:.3f} | '
            f'{row["mean_target_count"]:.3f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    best = max(
        payload['summary'].values(),
        key=lambda row: row['target_recall'],
        default=None,
    )
    if best is None:
        return 'No observability rows were generated.'
    if best['target_recall'] >= 0.20 and best['precision'] > best['harm_precision']:
        return (
            'Teacher atoms are partially observable from baseline query atoms. '
            'The next step can try a richer supervised proposal model.'
        )
    return (
        'Teacher atoms are weakly observable from baseline query atoms.  The '
        'next model needs retrieval-conditioned/native boundary features, not '
        'only query atom cooccurrence.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_examples(conn, args=args, dataset=dataset))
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
        allowed = allowed_atoms(
            contrast,
            min_positive_count=2,
            min_ratio=1.5,
        )
        model = train_model(train_examples, allowed, top_n=8)
        fold_stats: dict[str, dict[str, float]] = {}
        for example in test_examples:
            target = {
                int(row['atom_id'])
                for row in top_teacher_rows(example, allowed, top_n=8)
            }
            harm = harm_atoms(example, allowed)
            for name, pred in prediction_sets(model, example).items():
                update_stats(stats, name=name, pred=pred, target=target, harm=harm)
                update_stats(
                    fold_stats,
                    name=name,
                    pred=pred,
                    target=target,
                    harm=harm,
                )
        folds.append({
            'allowed_atom_count': len(allowed),
            'heldout_dataset': heldout,
            'model_target_atom_count': model.target_atom_count,
            'query_count': len(test_examples),
            'summary': finalize_stats(fold_stats),
            'train_query_count': model.train_query_count,
        })
    output_json = args.output_json or (
        args.output_root / 'm1219_proposal_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1219_proposal_observability.md'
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
        'schema': 'm1219_proposal_observability_v1',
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
