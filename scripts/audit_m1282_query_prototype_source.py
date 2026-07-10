#!/usr/bin/env python3
"""M1282 query-prototype source audit.

M1280/M1281 showed that scalar compositions over the current atom rows do not
create a new target/harm frontier.  M1282 changes the source interface:
instead of scoring each atom independently, it proposes atoms from similar
training-query prototypes and intersects them with the current query candidate
rows.

The hypothesis follows M1235/M1238:

* target atoms are added atoms and mostly query-locally safe
* global atom filters fail because target/harm overlap is high
* single-row features do not expose enough query context

This audit checks whether query-level prototype memory creates a cleaner
source before any native replay.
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
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1220_retrieval_conditioned_atom_observability import (
    select_top_by_query,
)
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1282_query_prototype_source_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query-prototype atom source construction.',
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
    return parser.parse_args()


def finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def query_key(row: dict[str, Any]) -> str:
    return f'{row["dataset"]}:{row["query_id"]}'


def rows_by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(query_key(row), []).append(row)
    return out


def source_score(row: dict[str, Any]) -> float:
    return score_rule(row, 'source_abs')


def profile_feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features']
    })


def query_profile(rows: list[dict[str, Any]], names: list[str]) -> list[float]:
    ranked = sorted(rows, key=lambda row: (-source_score(row), int(row['atom_id'])))
    top8 = ranked[:8]
    top16 = ranked[:16]
    values = [
        float(len(rows)),
        sum(source_score(row) for row in top8),
        sum(source_score(row) for row in top16),
        source_score(top8[0]) if top8 else 0.0,
    ]
    for group in (top8, top16):
        denom = max(len(group), 1)
        for name in names:
            vals = [finite(row['features'].get(name)) for row in group]
            values.append(sum(vals) / denom)
            values.append(max(vals) if vals else 0.0)
    return values


def build_profiles(
    by_query: dict[str, list[dict[str, Any]]],
    names: list[str],
) -> tuple[list[str], np.ndarray]:
    keys = sorted(by_query)
    matrix = np.array([
        query_profile(by_query[key], names)
        for key in keys
    ], dtype=np.float64)
    return keys, matrix


def fit_neighbors(matrix: np.ndarray) -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        NearestNeighbors(metric='cosine', n_neighbors=min(20, len(matrix))),
    ).fit(matrix)


def prototype_scores(
    *,
    candidate_atoms: set[int],
    distances: np.ndarray,
    indices: np.ndarray,
    train_keys: list[str],
    train_targets: dict[str, set[int]],
) -> dict[int, float]:
    scores = {atom_id: 0.0 for atom_id in candidate_atoms}
    for distance, index in zip(distances.tolist(), indices.tolist(), strict=True):
        key = train_keys[index]
        weight = 1.0 / (0.05 + max(float(distance), 0.0))
        for atom_id in train_targets.get(key, set()):
            if atom_id in scores:
                scores[atom_id] += weight
    return scores


def select_prototype_atoms(
    *,
    mode: str,
    proto_scores: dict[int, float],
    rows: list[dict[str, Any]],
    top_n: int,
) -> list[int]:
    scored = []
    row_by_atom = {int(row['atom_id']): row for row in rows}
    for atom_id, proto_score in proto_scores.items():
        if proto_score <= 0.0:
            continue
        source = source_score(row_by_atom[atom_id])
        if mode == 'proto':
            score = proto_score
        elif mode == 'proto_x_source':
            score = proto_score * source
        elif mode == 'proto_plus_source':
            score = proto_score + source
        else:
            raise ValueError(f'unknown prototype mode: {mode}')
        scored.append((score, atom_id))
    return [
        atom_id
        for _score, atom_id in sorted(scored, key=lambda item: (-item[0], item[1]))[:top_n]
    ]


def selected_source_abs(
    rows: list[dict[str, Any]],
    *,
    top_n: int,
) -> dict[str, list[int]]:
    scores = [source_score(row) for row in rows]
    return select_top_by_query(rows, scores, top_n=top_n)


def summarize_selection(
    name: str,
    selected: dict[str, list[int]],
    *,
    harms: dict[str, set[int]],
    targets: dict[str, set[int]],
) -> dict[str, Any]:
    stats: dict[str, dict[str, float]] = {}
    for key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(key, []),
            target=target,
            harm=harms.get(key, set()),
        )
    return finalize_stats(stats)[name]


def evaluate_fold(
    *,
    heldout: str,
    names: list[str],
    test_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    train_by_query = rows_by_query(train_rows)
    test_by_query = rows_by_query(test_rows)
    train_targets, _train_harms = target_harm_by_rows(train_rows)
    test_targets, test_harms = target_harm_by_rows(test_rows)
    train_keys, train_matrix = build_profiles(train_by_query, names)
    test_keys, test_matrix = build_profiles(test_by_query, names)
    neighbor_model = fit_neighbors(train_matrix)
    max_neighbors = min(20, len(train_keys))
    distances, indices = neighbor_model[-1].kneighbors(
        neighbor_model[:-1].transform(test_matrix),
        n_neighbors=max_neighbors,
    )
    summaries = {}
    for top_n in (1, 3, 8):
        summaries[f'source_abs_top{top_n}'] = summarize_selection(
            f'source_abs_top{top_n}',
            selected_source_abs(test_rows, top_n=top_n),
            harms=test_harms,
            targets=test_targets,
        )
    for neighbor_count in (3, 5, 10, 20):
        if neighbor_count > max_neighbors:
            continue
        for mode in ('proto', 'proto_x_source', 'proto_plus_source'):
            for top_n in (1, 3, 8):
                selected = {}
                for row_index, key in enumerate(test_keys):
                    rows = test_by_query[key]
                    candidate_atoms = {int(row['atom_id']) for row in rows}
                    scores = prototype_scores(
                        candidate_atoms=candidate_atoms,
                        distances=distances[row_index, :neighbor_count],
                        indices=indices[row_index, :neighbor_count],
                        train_keys=train_keys,
                        train_targets=train_targets,
                    )
                    selected[key] = select_prototype_atoms(
                        mode=mode,
                        proto_scores=scores,
                        rows=rows,
                        top_n=top_n,
                    )
                name = f'{mode}_k{neighbor_count}_top{top_n}'
                summaries[name] = summarize_selection(
                    name,
                    selected,
                    harms=test_harms,
                    targets=test_targets,
                )
    return {
        'heldout_dataset': heldout,
        'query_count': len(test_targets),
        'summaries': summaries,
    }


def merge_summary(folds: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, dict[str, float]] = {}
    for fold in folds:
        for name, summary in fold['summaries'].items():
            row = totals.setdefault(name, {
                'any_hit_count': 0.0,
                'harm_hit_count': 0.0,
                'harm_overlap_count': 0.0,
                'hit_count': 0.0,
                'pred_count': 0.0,
                'query_count': 0.0,
                'target_count': 0.0,
                'target_query_count': 0.0,
            })
            query_count = finite(summary['query_count'])
            pred_count = finite(summary['mean_pred_count']) * query_count
            target_count = finite(summary['mean_target_count']) * query_count
            row['any_hit_count'] += finite(summary['any_hit_rate']) * query_count
            row['harm_hit_count'] += finite(summary['harm_query_rate']) * query_count
            row['harm_overlap_count'] += (
                finite(summary['harm_precision']) * pred_count
            )
            row['hit_count'] += finite(summary['target_recall']) * target_count
            row['pred_count'] += pred_count
            row['query_count'] += query_count
            row['target_count'] += target_count
            row['target_query_count'] += (
                finite(summary['target_query_rate']) * query_count
            )
    return finalize_stats(totals)


def objective_score(row: dict[str, Any]) -> float:
    gap = finite(row['precision']) - finite(row['harm_precision'])
    return finite(row['target_recall']) * max(gap, 0.0)


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    baseline = summary.get('source_abs_top3')
    if baseline is None:
        return 'Missing source_abs_top3 baseline.'
    baseline_score = objective_score(baseline)
    best_name, best = max(
        summary.items(),
        key=lambda item: objective_score(item[1]),
    )
    if best_name.startswith('source_abs'):
        return (
            'Prototype source does not beat source_abs.  Do not replay this '
            'interface.'
        )
    score_gain = objective_score(best) - baseline_score
    if score_gain < 0.005:
        return (
            'Prototype source has only a tiny objective gain.  Treat as weak '
            'diagnostic signal, not replay-ready.'
        )
    if finite(best['target_recall']) < finite(baseline['target_recall']):
        return (
            'Prototype source improves precision/gap only by losing target '
            'recall.  Do not replay.'
        )
    return (
        f'{best_name} improves the prototype source frontier enough for a '
        'bounded hard-row native replay.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: objective_score(item[1]),
        reverse=True,
    )
    lines = [
        '# M1282 Query-Prototype Source Audit',
        '',
        'M1282 proposes atoms from nearest training-query prototypes, then',
        'intersects those atoms with the current query candidate rows.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Top Frontier',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows[:30]:
        gap = finite(row['precision']) - finite(row['harm_precision'])
        lines.append(
            f'| `{name}` | '
            f'{row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | '
            f'{gap:.4f} | '
            f'{row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | '
            f'{row["mean_pred_count"]:.3f} | '
            f'{objective_score(row):.4f} |'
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
    folds = []
    for heldout in datasets:
        train_sets = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_sets
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_sets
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
        names = profile_feature_names(train_candidates + test_candidates)
        fold = evaluate_fold(
            heldout=heldout,
            names=names,
            test_rows=test_candidates,
            train_rows=train_candidates,
        )
        fold.update({
            'allowed_atom_count': len(allowed),
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1282_query_prototype_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1282_query_prototype_source.md'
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
        'schema': 'm1282_query_prototype_source_v1',
        'summary': merge_summary(folds),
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
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'top_summary': dict(sorted(
            payload['summary'].items(),
            key=lambda item: objective_score(item[1]),
            reverse=True,
        )[:8]),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
