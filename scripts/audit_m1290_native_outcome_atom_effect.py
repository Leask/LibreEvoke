#!/usr/bin/env python3
"""Audit native-outcome labels for deployable candidate atoms.

M1288 proved that pair/witness-selected atoms can move dense-boundary pairs
through the native scorer. M1289 showed that directly imitating that teacher
from query-time features fails. M1290 changes the supervision target: label
candidate atoms by their own single-atom native replay outcome, then test
whether deployable features can separate rank-effective atoms from harmful or
neutral atoms.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1287_pair_witness_selector import collect_entries
from audit_m1287_pair_witness_selector import finite
from audit_m1287_pair_witness_selector import raw_feature_names
from audit_m1287_pair_witness_selector import row_features
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from audit_m704_budgeted_set_selection_feasibility import row_abs_vote
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m686_atom_delta_compiler import query_atom_map
from replay_m1289_pseudo_witness_student_native import PSEUDO_FEATURES
from replay_m1289_pseudo_witness_student_native import load_context_doc_atoms
from replay_m1289_pseudo_witness_student_native import pseudo_features_by_entry


DEFAULT_OUTPUT_ROOT = Path('runs/m1290_native_outcome_atom_effect_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit single-atom native outcome separability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int,
                        default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--pseudo-doc-atom-head', type=int, default=48)
    parser.add_argument('--doc-context-k', type=int, default=512)
    parser.add_argument('--atom-candidates', type=int, default=16)
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--feature-groups', default='raw,pseudo,raw_pseudo')
    parser.add_argument('--safe-top95-floor', type=float, default=0.98)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=20)
    return parser.parse_args()


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def apply_single_atom(
    *,
    args: argparse.Namespace,
    impact: float,
    query: QueryAtoms,
    scale: float,
    atom_id: int,
) -> QueryAtoms:
    weights = dict(query_atom_map(query))
    original_atoms = set(weights)
    weights[atom_id] = weights.get(atom_id, 0.0) + scale * impact
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    if args.max_query_atoms > 0:
        ordered = ordered[:args.max_query_atoms]
    return QueryAtoms(
        atom_ids=[atom for atom, _value in ordered],
        atom_impacts=[value for _atom, value in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def candidate_rows(entry: Any, *, count: int) -> list[dict[str, Any]]:
    rows = list(entry.candidate_rows)
    rows.sort(key=lambda row: (-row_abs_vote(row), int(row['atom_id'])))
    return rows[:count]


def feature_vector(
    row: dict[str, Any],
    *,
    group: str,
    pseudo: dict[str, float],
    raw_names: list[str],
) -> list[float]:
    values = []
    if group in {'raw', 'raw_pseudo'}:
        values.extend(row_features(row, names=raw_names, pair=None))
    if group in {'pseudo', 'raw_pseudo'}:
        values.extend(finite(pseudo.get(name)) for name in PSEUDO_FEATURES)
    return values


def collect_atom_outcomes(args: argparse.Namespace) -> tuple[list[Any], list[dict[str, Any]]]:
    ensure_eval_compat_args(args)
    entries = collect_entries(args)
    with psycopg.connect(args.dsn) as conn:
        context_atoms = load_context_doc_atoms(conn, args=args, entries=entries)
    rows = []
    processed = 0
    entries_by_dataset: dict[str, list[Any]] = defaultdict(list)
    for entry in entries:
        entries_by_dataset[entry.dataset].append(entry)
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_entries in sorted(entries_by_dataset.items()):
            eval_args = build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            doc_ord_map = load_doc_ord_map(conn, eval_args.doc_atom_table)
            for entry in dataset_entries:
                pseudo_by_atom = pseudo_features_by_entry(
                    context_atoms=context_atoms,
                    entry=entry,
                )
                baseline_docs = entry.baseline_docs
                for atom_row in candidate_rows(entry, count=args.atom_candidates):
                    atom_id = int(atom_row['atom_id'])
                    for scale in parse_floats(args.scales):
                        generated = apply_single_atom(
                            args=args,
                            atom_id=atom_id,
                            impact=float(atom_row.get('impact') or 0.0),
                            query=entry.query,
                            scale=scale,
                        )
                        native_rows = native_ranked_rows(
                            conn,
                            doc_ord_map=doc_ord_map,
                            eval_args=eval_args,
                            query=generated,
                        )
                        variant_ranks, variant_scores = ranking_maps(native_rows)
                        pair_counts = pair_counts_for_rows(
                            baseline_ranks=entry.baseline_ranks,
                            baseline_scores=entry.baseline_scores,
                            rows=entry.dense_rows,
                            variant_ranks=variant_ranks,
                            variant_scores=variant_scores,
                        )
                        variant_docs = [doc_id for doc_id, _score in native_rows]
                        top95 = top_overlap(baseline_docs, variant_docs, 95)
                        fixed = int(pair_counts['fixed_pairs'])
                        regressed = int(pair_counts['regressed_pairs'])
                        rows.append({
                            'atom_id': atom_id,
                            'dataset': entry.dataset,
                            'fixed_pairs': fixed,
                            'is_effective': int(
                                fixed > 0
                                and regressed == 0
                                and top95 >= args.safe_top95_floor
                            ),
                            'is_harmful': int(
                                regressed > 0
                                or top95 < args.safe_top95_floor
                            ),
                            'pair_count': int(pair_counts['pairs']),
                            'positive_rank_delta': share(
                                pair_counts['positive_rank_delta_sum'],
                                pair_counts['pairs'],
                            ),
                            'query_id': entry.query.query_id,
                            'regressed_pairs': regressed,
                            'scale': scale,
                            'split': entry.split,
                            'top95': top95,
                            'top100': top_overlap(baseline_docs, variant_docs, 100),
                            'top256': top_overlap(baseline_docs, variant_docs, 256),
                            'raw_row': atom_row,
                            'pseudo_features': pseudo_by_atom[atom_id],
                        })
                processed += 1
                if (
                    args.progress_every > 0
                    and processed % args.progress_every == 0
                ):
                    print(json.dumps({
                        'atom_outcome_rows': len(rows),
                        'dataset': dataset,
                        'processed_queries': processed,
                    }, sort_keys=True), flush=True)
    return entries, rows


def matrix_for_rows(
    rows: list[dict[str, Any]],
    *,
    group: str,
    label: str,
    raw_names: list[str],
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = []
    labels = []
    for row in rows:
        if split == 'train' and row['split'] != 'train':
            continue
        if split == 'eval' and row['split'] == 'train':
            continue
        matrix.append(feature_vector(
            row['raw_row'],
            group=group,
            pseudo=row['pseudo_features'],
            raw_names=raw_names,
        ))
        labels.append(int(row[label]))
    x = np.nan_to_num(
        np.asarray(matrix, dtype=np.float64),
        neginf=-1.0e6,
        posinf=1.0e6,
    )
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def fit_and_eval(
    rows: list[dict[str, Any]],
    *,
    feature_groups: list[str],
    raw_names: list[str],
) -> dict[str, Any]:
    results = {}
    for label in ('is_effective', 'is_harmful'):
        for group in feature_groups:
            x_train, y_train = matrix_for_rows(
                rows,
                group=group,
                label=label,
                raw_names=raw_names,
                split='train',
            )
            x_eval, y_eval = matrix_for_rows(
                rows,
                group=group,
                label=label,
                raw_names=raw_names,
                split='eval',
            )
            if x_train.size == 0 or x_eval.size == 0 or len(set(y_train)) < 2:
                results[f'{group}:{label}'] = {
                    'eval_auc': math.nan,
                    'eval_positive_share': share(int(y_eval.sum()), len(y_eval)),
                    'feature_count': int(x_train.shape[1]) if x_train.ndim == 2 else 0,
                    'train_auc': math.nan,
                    'train_positive_share': share(int(y_train.sum()), len(y_train)),
                }
                continue
            weights = np.where(
                y_train == 1,
                share(int((y_train == 0).sum()), max(1, int((y_train == 1).sum()))),
                1.0,
            )
            model = HistGradientBoostingClassifier(
                l2_regularization=0.03,
                learning_rate=0.05,
                max_iter=120,
                max_leaf_nodes=15,
                random_state=12901,
            )
            model.fit(x_train, y_train, sample_weight=weights)
            train_scores = model.predict_proba(x_train)[:, 1]
            eval_scores = model.predict_proba(x_eval)[:, 1]
            results[f'{group}:{label}'] = {
                'eval_auc': safe_auc(y_eval, eval_scores),
                'eval_positive_share': share(int(y_eval.sum()), len(y_eval)),
                'eval_rows': int(y_eval.shape[0]),
                'feature_count': int(x_train.shape[1]),
                'train_auc': safe_auc(y_train, train_scores),
                'train_positive_share': share(int(y_train.sum()), len(y_train)),
                'train_rows': int(y_train.shape[0]),
            }
    return results


def summarize_outcomes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    surfaces = {'all': rows}
    for split in ('train', 'eval'):
        surfaces[split] = [
            row for row in rows
            if (row['split'] == 'train') == (split == 'train')
        ]
    for dataset in sorted({row['dataset'] for row in rows}):
        surfaces[f'dataset:{dataset}'] = [
            row for row in rows
            if row['dataset'] == dataset
        ]
    result = {}
    for name, surface_rows in surfaces.items():
        fixed = sum(row['fixed_pairs'] for row in surface_rows)
        regressed = sum(row['regressed_pairs'] for row in surface_rows)
        result[name] = {
            'effective_share': share(
                sum(row['is_effective'] for row in surface_rows),
                len(surface_rows),
            ),
            'fixed_pairs': fixed,
            'harmful_share': share(
                sum(row['is_harmful'] for row in surface_rows),
                len(surface_rows),
            ),
            'mean_top95': share(
                sum(row['top95'] for row in surface_rows),
                len(surface_rows),
            ),
            'regressed_pairs': regressed,
            'rows': len(surface_rows),
        }
    return result


def interpret(payload: dict[str, Any]) -> str:
    models = payload['model_stats']
    effective = [
        row for name, row in models.items()
        if name.endswith(':is_effective')
    ]
    best = max(effective, key=lambda row: float(row.get('eval_auc') or 0.0))
    eval_auc = float(best.get('eval_auc') or 0.0)
    eval_share = payload['outcome_summary']['eval']['effective_share']
    if eval_auc >= 0.70 and eval_share >= 0.01:
        return (
            f'M1290 finds separable native-effective atom labels: best eval '
            f'AUC {eval_auc:.6f}, effective share {eval_share:.6f}. Proceed '
            'to a small predicted-selector native replay.'
        )
    if eval_share < 0.005:
        return (
            f'M1290 finds too few safe effective single atoms '
            f'({eval_share:.6f} eval share). Change candidate source before '
            'training a selector.'
        )
    return (
        f'M1290 does not make safe effective atom labels separable enough '
        f'(best eval AUC {eval_auc:.6f}, effective share {eval_share:.6f}). '
        'Do not train a selector from this feature view.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1290 Native Outcome Atom Effect Audit',
        '',
        'M1290 labels deployable candidate atoms by single-atom native replay',
        'outcomes, then tests whether query-time features can separate safe',
        'rank-effective atoms from harmful or neutral atoms.',
        '',
        '## Outcome Summary',
        '',
        '| Surface | Rows | EffectiveShare | HarmfulShare | Fixed | Regressed | Top95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['outcome_summary'].items():
        lines.append(
            f"| `{name}` | {row['rows']} | {row['effective_share']:.6f} | "
            f"{row['harmful_share']:.6f} | {row['fixed_pairs']} | "
            f"{row['regressed_pairs']} | {row['mean_top95']:.6f} |"
        )
    lines.extend([
        '',
        '## Model Stats',
        '',
        '| Model | TrainAUC | EvalAUC | TrainPos | EvalPos | Features |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in sorted(payload['model_stats'].items()):
        lines.append(
            f"| `{name}` | {row['train_auc']:.6f} | "
            f"{row['eval_auc']:.6f} | "
            f"{row['train_positive_share']:.6f} | "
            f"{row['eval_positive_share']:.6f} | "
            f"{row['feature_count']} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries, rows = collect_atom_outcomes(args)
    raw_names = raw_feature_names(entries)
    model_stats = fit_and_eval(
        rows,
        feature_groups=parse_csv(args.feature_groups),
        raw_names=raw_names,
    )
    output_json = args.output_json or args.output_root / 'm1290_atom_effect.json'
    output_md = args.output_md or args.output_root / 'm1290_atom_effect.md'
    payload = {
        'config': {
            'atom_candidates': args.atom_candidates,
            'datasets': sorted({entry.dataset for entry in entries}),
            'feature_groups': parse_csv(args.feature_groups),
            'limit_queries': args.limit_queries,
            'safe_top95_floor': args.safe_top95_floor,
            'scales': list(parse_floats(args.scales)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'outcome_summary': summarize_outcomes(rows),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1290_native_outcome_atom_effect_v1',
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
