#!/usr/bin/env python3
"""M1221 harm-aware retrieval-conditioned atom selector audit.

M1220 showed that retrieval-conditioned candidate atoms expose most teacher
targets, but target-only selection also selects many harm atoms.  M1221 keeps
the same inference-time features and trains separate held-out target and harm
models, then audits fixed harm-aware selectors before any native replay.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1216_contrastive_atom_teacher_replay import allowed_atoms
from audit_m1216_contrastive_atom_teacher_replay import atom_contrast
from audit_m1216_contrastive_atom_teacher_replay import collect_examples
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import candidate_rows
from audit_m1220_retrieval_conditioned_atom_observability import feature_matrix
from audit_m1220_retrieval_conditioned_atom_observability import feature_names
from audit_m1220_retrieval_conditioned_atom_observability import make_model
from audit_m1220_retrieval_conditioned_atom_observability import target_harm_by_examples
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1221_harm_aware_atom_selector_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit harm-aware retrieval-conditioned atom selection.',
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


def predict_binary(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels = np.array([int(row[label]) for row in train_rows], dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        return np.zeros(len(test_rows), dtype=np.float64), {
            'label': label,
            'reason': 'single_class_train',
            'share': float(labels.mean()) if len(labels) else 0.0,
        }
    names = feature_names(train_rows)
    model = make_model()
    model.fit(feature_matrix(train_rows, names), labels)
    return model.predict_proba(feature_matrix(test_rows, names))[:, 1], {
        'feature_count': len(names),
        'label': label,
        'reason': 'fit',
        'share': float(labels.mean()) if len(labels) else 0.0,
        'train_row_count': len(train_rows),
    }


def select_by_query(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    top_n: int,
    positive_only: bool = False,
) -> dict[str, list[int]]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row, score_value in zip(rows, scores, strict=True):
        score = float(score_value)
        if positive_only and score <= 0.0:
            continue
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append((score, int(row['atom_id'])))
    out = {}
    for query_key, values in by_query.items():
        ranked = sorted(values, key=lambda item: (-item[0], item[1]))
        out[query_key] = [atom_id for _score, atom_id in ranked[:top_n]]
    return out


def update_selection_stats(
    stats: dict[str, dict[str, float]],
    *,
    name: str,
    selected: dict[str, list[int]],
    targets: dict[str, set[int]],
    harms: dict[str, set[int]],
) -> None:
    for query_key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(query_key, []),
            target=target,
            harm=harms.get(query_key, set()),
        )


def evaluate_scores(
    rows: list[dict[str, Any]],
    target_scores: np.ndarray,
    harm_scores: np.ndarray,
    *,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
    harms: dict[str, set[int]],
) -> None:
    score_specs = {
        'target_only': target_scores,
    }
    for harm_lambda in (0.25, 0.5, 1.0, 2.0):
        score_specs[f'target_minus_harm{harm_lambda:g}'] = (
            target_scores - harm_lambda * harm_scores
        )
    for score_name, scores in score_specs.items():
        for top_n in (1, 2, 3, 8):
            selected = select_by_query(rows, scores, top_n=top_n)
            update_selection_stats(
                stats,
                name=f'{score_name}_top{top_n}',
                selected=selected,
                targets=targets,
                harms=harms,
            )
        for top_n in (1, 2, 3, 8):
            selected = select_by_query(
                rows,
                scores,
                top_n=top_n,
                positive_only=True,
            )
            update_selection_stats(
                stats,
                name=f'{score_name}_pos_top{top_n}',
                selected=selected,
                targets=targets,
                harms=harms,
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
        '# M1221 Harm-Aware Atom Selector',
        '',
        'M1221 keeps M1220 retrieval-conditioned candidate atoms but trains',
        'separate target and harm models on LODO folds.  It audits fixed',
        'target-minus-harm selectors before any native replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Precision-Harm | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows[:40]:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | '
            f'{row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | '
            f'{gap:.4f} | '
            f'{row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | '
            f'{row["mean_pred_count"]:.3f} |'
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
        key=lambda row: (
            row['precision'] - row['harm_precision'],
            row['target_recall'],
        ),
        default=None,
    )
    if best is None:
        return 'No selector rows were generated.'
    gap = best['precision'] - best['harm_precision']
    if best['target_recall'] >= 0.20 and gap >= 0.02:
        return (
            'Harm-aware selection separates target atoms from harm atoms enough '
            'to justify a bounded native replay.'
        )
    return (
        'Harm-aware selection does not create a sufficient safety margin.  The '
        'candidate atoms are visible, but target and harm remain entangled.'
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
        train_candidates = candidate_rows(train_examples, allowed, contrast)
        test_candidates = candidate_rows(test_examples, allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, allowed)
        target_scores, target_info = predict_binary(
            train_candidates,
            test_candidates,
            label='target',
        )
        harm_scores, harm_info = predict_binary(
            train_candidates,
            test_candidates,
            label='harm',
        )
        evaluate_scores(
            test_candidates,
            target_scores,
            harm_scores,
            stats=stats,
            targets=targets,
            harms=harms,
        )
        folds.append({
            'allowed_atom_count': len(allowed),
            'harm_model': harm_info,
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
            'target_model': target_info,
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
    output_json = args.output_json or (
        args.output_root / 'm1221_harm_aware_atom_selector.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1221_harm_aware_atom_selector.md'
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
        'schema': 'm1221_harm_aware_atom_selector_v1',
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
