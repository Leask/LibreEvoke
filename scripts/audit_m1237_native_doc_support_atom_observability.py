#!/usr/bin/env python3
"""M1237 native document-support atom observability.

M1235 showed the CUB target is an added-atom problem.  M1236 showed that
action identity does not safely separate target from harm.  M1237 tests a
structural input that was missing from those audits: how each candidate atom is
supported by the current query's native candidate documents.

This is observability only.  It does not replay generated postings.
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1237_native_doc_support_atom_observability_v1')
WINDOWS = {
    'top10': (0, 10),
    'top50': (0, 50),
    'top100': (0, 100),
    'boundary95_100': (95, 100),
    'tail100_256': (100, 256),
    'top256': (0, 256),
}
FEATURE_GROUPS = ('support_only', 'support_prior')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit native doc-support atom observability.',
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


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def as_atom_map(row: dict[str, Any] | None) -> dict[int, float]:
    if not row:
        return {}
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            row.get('atom_ids', []),
            row.get('atom_impacts', []),
        )
    }


def present(value: Any) -> bool:
    return value is not None and not (
        isinstance(value, float) and math.isnan(value)
    )


def empty_support() -> dict[str, float]:
    features: dict[str, float] = {}
    for name in WINDOWS:
        features[f'{name}_doc_count'] = 0.0
        features[f'{name}_impact_sum'] = 0.0
        features[f'{name}_impact_max'] = 0.0
        features[f'{name}_rank_inv_sum'] = 0.0
        features[f'{name}_p1_doc_count'] = 0.0
        features[f'{name}_bm25_doc_count'] = 0.0
        features[f'{name}_both_doc_count'] = 0.0
    return features


def update_window_support(
    support: dict[int, dict[str, float]],
    *,
    atom_map: dict[int, float],
    name: str,
    row: dict[str, Any],
) -> None:
    rank = int(row.get('fused_rank') or 10_000)
    rank_inv = 1.0 / max(rank, 1)
    p1 = float(present(row.get('p1_rank')))
    bm25 = float(present(row.get('bm25_rank')))
    both = float(bool(p1 and bm25))
    for atom_id, impact in atom_map.items():
        item = support.setdefault(atom_id, empty_support())
        abs_impact = abs(float(impact))
        item[f'{name}_doc_count'] += 1.0
        item[f'{name}_impact_sum'] += abs_impact
        item[f'{name}_impact_max'] = max(
            item[f'{name}_impact_max'],
            abs_impact,
        )
        item[f'{name}_rank_inv_sum'] += rank_inv * abs_impact
        item[f'{name}_p1_doc_count'] += p1
        item[f'{name}_bm25_doc_count'] += bm25
        item[f'{name}_both_doc_count'] += both


def query_support_features(
    rows: list[dict[str, Any]],
    doc_atoms: dict[str, dict[int, float]],
) -> dict[int, dict[str, float]]:
    ranked = baseline_order(rows)[:256]
    support: dict[int, dict[str, float]] = {}
    for name, (start, end) in WINDOWS.items():
        for row in ranked[start:end]:
            atom_map = doc_atoms.get(str(row['doc_id']), {})
            update_window_support(
                support,
                atom_map=atom_map,
                name=name,
                row=row,
            )
    for features in support.values():
        for name, (start, end) in WINDOWS.items():
            width = max(end - start, 1)
            count = features[f'{name}_doc_count']
            features[f'{name}_doc_share'] = count / width
            features[f'{name}_p1_doc_share'] = (
                features[f'{name}_p1_doc_count'] / count if count else 0.0
            )
            features[f'{name}_bm25_doc_share'] = (
                features[f'{name}_bm25_doc_count'] / count if count else 0.0
            )
            features[f'{name}_both_doc_share'] = (
                features[f'{name}_both_doc_count'] / count if count else 0.0
            )
    return support


def build_support_maps(
    conn: psycopg.Connection[Any],
    *,
    dataset_rows: list[dict[str, Any]],
) -> dict[str, dict[int, dict[str, float]]]:
    context_rows: dict[str, list[dict[str, Any]]] = {}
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
            query_key = f'{dataset}:{example["query_id"]}'
            context_rows[query_key] = rows[:256]
            for row in rows[:256]:
                doc_ids_by_dataset[dataset].add(str(row['doc_id']))
    support_maps: dict[str, dict[int, dict[str, float]]] = {}
    for dataset_row in dataset_rows:
        dataset = dataset_row['dataset']
        if not dataset_row['examples']:
            continue
        relation = dataset_row['examples'][0]['context']['eval_args'].doc_atom_table
        loaded = load_doc_atoms(
            conn,
            relation=relation,
            doc_ids=doc_ids_by_dataset.get(dataset, set()),
        )
        doc_atoms = {
            doc_id: as_atom_map(row)
            for doc_id, row in loaded.items()
        }
        for example in dataset_row['examples']:
            query_key = f'{dataset}:{example["query_id"]}'
            support_maps[query_key] = query_support_features(
                context_rows.get(query_key, []),
                doc_atoms,
            )
    return support_maps


def support_feature_row(
    example: dict[str, Any],
    atom_id: int,
    contrast: dict[int, dict[str, float]],
    support_maps: dict[str, dict[int, dict[str, float]]],
    *,
    group: str,
) -> dict[str, float]:
    query_key = f'{example["dataset"]}:{example["query_id"]}'
    support = support_maps.get(query_key, {}).get(atom_id, empty_support())
    features = {
        f'support_{key}': float(value)
        for key, value in support.items()
    }
    if group == 'support_prior':
        prior = feature_row(example, atom_id, contrast)
        features.update({
            f'prior_{key}': float(value)
            for key, value in prior.items()
        })
    features['bias'] = 1.0
    return features


def support_candidate_rows(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    support_maps: dict[str, dict[int, dict[str, float]]],
    *,
    group: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        target = {
            int(row['atom_id'])
            for row in top_cub_target_rows(example, allowed, top_n=8)
        }
        harms = target_harm_by_examples([example], allowed)[1]
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        harm = harms.get(query_key, set())
        for atom_id in sorted(candidate_atom_ids(example, allowed)):
            rows.append({
                'atom_id': atom_id,
                'dataset': example['dataset'],
                'features': support_feature_row(
                    example,
                    atom_id,
                    contrast,
                    support_maps,
                    group=group,
                ),
                'harm': atom_id in harm,
                'query_id': example['query_id'],
                'target': atom_id in target,
            })
    return rows


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features']
    })


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1237,
        ),
    )


def select_top_by_query(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    top_n: int,
) -> dict[str, list[int]]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row, score in zip(rows, scores, strict=True):
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append((float(score), int(row['atom_id'])))
    return {
        query_key: [
            atom_id for _score, atom_id in sorted(
                values,
                key=lambda item: (-item[0], item[1]),
            )[:top_n]
        ]
        for query_key, values in by_query.items()
    }


def update_selected_stats(
    selected: dict[str, list[int]],
    *,
    harms: dict[str, set[int]],
    name: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    for query_key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(query_key, []),
            target=target,
            harm=harms.get(query_key, set()),
        )


def evaluate_support_rules(
    rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    prefix: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    rules = {
        'top100_impact': [
            row['features'].get('support_top100_impact_sum', 0.0)
            for row in rows
        ],
        'tail100_256_impact': [
            row['features'].get('support_tail100_256_impact_sum', 0.0)
            for row in rows
        ],
        'boundary_x_tail': [
            row['features'].get('support_boundary95_100_impact_sum', 0.0)
            + row['features'].get('support_tail100_256_impact_sum', 0.0)
            for row in rows
        ],
    }
    for rule, scores in rules.items():
        for top_n in (8, 12):
            selected = select_top_by_query(rows, scores, top_n=top_n)
            update_selected_stats(
                selected,
                harms=harms,
                name=f'{prefix}_rule_{rule}_top{top_n}',
                stats=stats,
                targets=targets,
            )


def evaluate_support_model(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    prefix: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> dict[str, Any]:
    labels = np.array([int(row['target']) for row in train_rows])
    if len(set(labels.tolist())) < 2:
        scores = [0.0 for _row in test_rows]
        info = {
            'reason': 'single_class_train',
            'target_share': float(labels.mean()) if len(labels) else 0.0,
        }
    else:
        names = feature_names(train_rows)
        model = make_model()
        model.fit(feature_matrix(train_rows, names), labels)
        scores = model.predict_proba(feature_matrix(test_rows, names))[:, 1]
        info = {
            'feature_count': len(names),
            'reason': 'fit',
            'target_share': float(labels.mean()) if len(labels) else 0.0,
            'train_row_count': len(train_rows),
        }
    for top_n in (8, 12):
        selected = select_top_by_query(test_rows, scores, top_n=top_n)
        update_selected_stats(
            selected,
            harms=harms,
            name=f'{prefix}_model_logistic_top{top_n}',
            stats=stats,
            targets=targets,
        )
    return info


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
        '# M1237 Native Doc-Support Atom Observability',
        '',
        'M1237 adds query-time native candidate document support features to',
        'the CUB-specific added-atom target/harm surface.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Source Atom Baseline',
        '',
        json.dumps(payload['source_baseline'], indent=2, sort_keys=True),
        '',
        '## Support Variants',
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


def interpret(payload: dict[str, Any]) -> str:
    source = payload.get('source_baseline', {})
    source_gap = (
        float(source.get('precision', 0.0))
        - float(source.get('harm_precision', 0.0))
    )
    source_recall = float(source.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    best_recall_gain = 0.0
    for name, row in payload['summary'].items():
        gap = float(row['precision']) - float(row['harm_precision'])
        gap_gain = gap - source_gap
        recall_gain = float(row['target_recall']) - source_recall
        if gap_gain > best_gap_gain:
            best_gap_gain = gap_gain
            best_recall_gain = recall_gain
            best_name = name
    if best_gap_gain > 0.01 and best_recall_gain >= -0.01:
        return (
            f'{best_name} improves support-conditioned separation enough to '
            'justify a bounded native replay smoke.'
        )
    return (
        'Native doc-support features do not improve separation enough.  Do '
        'not replay this proposal source without changing the teacher/source.'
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
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
    stats: dict[str, dict[str, float]] = {}
    source_stats: dict[str, dict[str, float]] = {}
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
        atom_targets, atom_harms = target_harm_by_examples(
            test_examples,
            label_allowed,
        )
        test_atom_rows = candidate_rows(test_examples, label_allowed, contrast)
        evaluate_rules(
            test_atom_rows,
            prefix='source',
            stats=source_stats,
            targets=atom_targets,
            harms=atom_harms,
        )
        evaluate_model(
            candidate_rows(train_examples, label_allowed, contrast),
            test_atom_rows,
            prefix='source_model',
            stats=source_stats,
            targets=atom_targets,
            harms=atom_harms,
        )
        fold = {
            'groups': {},
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        }
        for group in FEATURE_GROUPS:
            train_group = support_candidate_rows(
                train_examples,
                label_allowed,
                contrast,
                support_maps,
                group=group,
            )
            test_group = support_candidate_rows(
                test_examples,
                label_allowed,
                contrast,
                support_maps,
                group=group,
            )
            evaluate_support_rules(
                test_group,
                harms=atom_harms,
                prefix=group,
                stats=stats,
                targets=atom_targets,
            )
            info = evaluate_support_model(
                train_group,
                test_group,
                harms=atom_harms,
                prefix=group,
                stats=stats,
                targets=atom_targets,
            )
            fold['groups'][group] = {
                **info,
                'test_row_count': len(test_group),
                'train_row_count': len(train_group),
            }
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1237_native_doc_support_atom_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1237_native_doc_support_atom_observability.md'
    )
    source_summary = finalize_stats(source_stats)
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1237_native_doc_support_atom_observability_v1',
        'source_baseline': source_summary.get('source_source_abs_top8', {}),
        'source_summary': source_summary,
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
        'source_baseline': payload['source_baseline'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
