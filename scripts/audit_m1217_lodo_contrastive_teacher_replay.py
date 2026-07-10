#!/usr/bin/env python3
"""M1217 leave-one-dataset-out contrastive teacher replay.

M1216 proved that full-surface contrastive atom filtering can make M1213
oracle deltas safe.  M1217 checks whether the atom filter itself generalizes:
estimate positive-vs-harm atom contrast on train datasets, then replay on the
held-out dataset.

This remains a teacher audit, not a deployable policy, because held-out replay
still uses oracle-winning action identity.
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
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1216_contrastive_atom_teacher_replay import allowed_atoms
from audit_m1216_contrastive_atom_teacher_replay import atom_contrast
from audit_m1216_contrastive_atom_teacher_replay import collect_examples
from audit_m1216_contrastive_atom_teacher_replay import evaluate_variant
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m676_generated_posting_delta_feasibility import metric_delta
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1217_lodo_contrastive_teacher_replay_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='LODO contrastive atom teacher replay.',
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


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1217 LODO Contrastive Teacher Replay',
        '',
        'M1217 estimates contrastive atom filters on train datasets and',
        'replays oracle-winning deltas on the held-out dataset.',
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
    candidates = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('lodo_')
    ]
    if not candidates:
        return 'No LODO replay variants were evaluated.'
    best = max(candidates, key=lambda row: row['score'])
    if best['negative_metric_count'] == 0 and best['score'] > 0.0:
        return (
            'LODO contrastive filtering remains safe and positive.  This '
            'supports training a small atom proposal model against the '
            'contrastive teacher.'
        )
    return (
        'LODO contrastive filtering does not remain safe.  Treat M1216 as an '
        'in-surface teacher artifact and stop this branch.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_examples(conn, args=args, dataset=dataset))
        all_examples = [
            row
            for dataset_row in dataset_rows
            for row in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        variant_rows: dict[str, list[dict[str, Any]]] = {}
        folds = []
        for heldout in datasets:
            train_atoms = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] != heldout
                for row in dataset_row['atom_rows']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_info = {
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'variants': {},
            }
            for ratio in (1.5, 2.0, 3.0):
                allowed = allowed_atoms(
                    contrast,
                    min_positive_count=2,
                    min_ratio=ratio,
                )
                for top_n in (3, 8):
                    for scale in (0.5, 1.0):
                        name = f'lodo_r{ratio:g}_top{top_n}_s{scale:g}'
                        result = evaluate_variant(
                            conn,
                            allowed=allowed,
                            examples=test_examples,
                            name=name,
                            scale=scale,
                            top_n=top_n,
                        )
                        variant_rows.setdefault(name, []).extend(result['rows'])
                        fold_info['variants'][name] = {
                            'allowed_atom_count': len(allowed),
                            'summary': result['summary'],
                        }
            folds.append(fold_info)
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
        args.output_root / 'm1217_lodo_contrastive_teacher_replay.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1217_lodo_contrastive_teacher_replay.md'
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
        'schema': 'm1217_lodo_contrastive_teacher_replay_v1',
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
