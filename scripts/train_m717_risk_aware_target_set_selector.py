#!/usr/bin/env python3
"""Train a risk-aware target-set selector for M715's oracle regime.

M715 showed that a small target-like atom set can safely move dense-boundary
pairs. M716 showed the existing selector cannot recover that set on eval.
M717 adds query-normalized features and an explicit negative-only risk model,
then checks whether target-set recovery improves before any deeper training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import summarize
from audit_m703_expanded_budget_native_feasibility import top_overlap
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m686_atom_delta_compiler import ATOM_FEATURES
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m717_risk_aware_target_set_selector_v1')
EXTRA_FEATURES = (
    'candidate_abs_impact',
    'candidate_rank_frac',
    'candidate_rank_log',
    'candidate_rank_recip',
    'candidate_signed_impact',
)
RAW_FEATURES = (*ATOM_FEATURES, *EXTRA_FEATURES)


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    risk_penalty: float
    scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M717 risk-aware target-set selector.',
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
    parser.add_argument('--budgets', default='16,32,64')
    parser.add_argument('--risk-penalties', default='0,0.5,1,2')
    parser.add_argument('--scales', default='0.05,0.1')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for budget in parse_ints(args.budgets):
        for scale in parse_floats(args.scales):
            for risk_penalty in parse_floats(args.risk_penalties):
                result.append(Variant(
                    budget=budget,
                    name=(
                        f'riskaware_b{budget}_s{scale:g}_'
                        f'rp{risk_penalty:g}'
                    ),
                    risk_penalty=risk_penalty,
                    scale=scale,
                ))
    return result


def collect_entries(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    for dataset in sorted(rows_by_dataset):
        entries.extend(collect_dataset(
            conn,
            args=args,
            dataset=dataset,
            rows_by_query=rows_by_dataset[dataset],
        ))
    return entries


def raw_feature_vector(
    row: dict[str, Any],
    *,
    rank: int,
    total: int,
) -> list[float]:
    features = row['features']
    impact = float(row.get('impact') or 0.0)
    values = [float(features[name]) for name in ATOM_FEATURES]
    values.extend([
        abs(impact),
        share(rank, total),
        math.log1p(max(0, rank)),
        1.0 / max(1.0, float(rank)),
        impact,
    ])
    return values


def entry_feature_matrix(entry: QueryEntry) -> np.ndarray:
    total = max(1, len(entry.candidate_rows))
    raw = np.asarray([
        raw_feature_vector(row, rank=rank, total=total)
        for rank, row in enumerate(entry.candidate_rows, start=1)
    ], dtype=np.float64)
    raw = np.nan_to_num(raw, neginf=-1.0e6, posinf=1.0e6)
    mean = raw.mean(axis=0, keepdims=True)
    std = raw.std(axis=0, keepdims=True)
    zscore = (raw - mean) / np.maximum(std, 1.0e-9)
    max_abs = np.max(np.abs(raw), axis=0, keepdims=True)
    rel = raw / np.maximum(max_abs, 1.0e-9)
    return np.concatenate([raw, zscore, rel], axis=1)


def training_rows(
    entries: list[QueryEntry],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrices = []
    target_labels = []
    risk_labels = []
    sample_weights = []
    for entry in entries:
        if entry.split != 'train':
            continue
        matrix = entry_feature_matrix(entry)
        target_atoms = set(entry.target_atoms)
        negative_only = set(entry.negative_only_atoms)
        for row, vector in zip(entry.candidate_rows, matrix, strict=False):
            atom_id = int(row['atom_id'])
            is_target = atom_id in target_atoms
            is_risk = atom_id in negative_only
            matrices.append(vector)
            target_labels.append(int(is_target))
            risk_labels.append(int(is_risk))
            sample_weights.append(3.0 if is_risk else 1.0)
    matrix = np.asarray(matrices, dtype=np.float64)
    target = np.asarray(target_labels, dtype=np.int64)
    risk = np.asarray(risk_labels, dtype=np.int64)
    weights = np.asarray(sample_weights, dtype=np.float64)
    return matrix, target, risk, weights


def fit_classifier(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    base_weights: np.ndarray | None = None,
    random_state: int,
) -> tuple[HistGradientBoostingClassifier, dict[str, Any]]:
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    positive_weight = share(negatives, max(1, positives))
    weights = np.where(labels == 1, positive_weight, 1.0)
    if base_weights is not None:
        weights = weights * base_weights
    model = HistGradientBoostingClassifier(
        l2_regularization=0.03,
        learning_rate=0.05,
        max_iter=160,
        max_leaf_nodes=15,
        random_state=random_state,
    )
    model.fit(matrix, labels, sample_weight=weights)
    scores = model.predict_proba(matrix)[:, 1]
    return model, {
        'auc': safe_auc(labels, scores),
        'negative_rows': negatives,
        'positive_rows': positives,
        'positive_share': share(positives, labels.shape[0]),
    }


def train_models(entries: list[QueryEntry]) -> tuple[Any, Any, dict[str, Any]]:
    matrix, target, risk, weights = training_rows(entries)
    target_model, target_stats = fit_classifier(
        matrix,
        target,
        base_weights=weights,
        random_state=7171,
    )
    risk_model, risk_stats = fit_classifier(
        matrix,
        risk,
        random_state=7172,
    )
    return target_model, risk_model, {
        'feature_count': int(matrix.shape[1]),
        'row_count': int(matrix.shape[0]),
        'risk': risk_stats,
        'target': target_stats,
    }


def score_rows(
    *,
    entry: QueryEntry,
    risk_model: Any,
    target_model: Any,
    variant: Variant,
) -> list[dict[str, Any]]:
    matrix = entry_feature_matrix(entry)
    target_prob = target_model.predict_proba(matrix)[:, 1]
    risk_prob = risk_model.predict_proba(matrix)[:, 1]
    scored = []
    for rank, (row, target_score, risk_score) in enumerate(
        zip(entry.candidate_rows, target_prob, risk_prob, strict=False),
        start=1,
    ):
        current = dict(row)
        current['rank'] = rank
        current['risk_probability'] = float(risk_score)
        current['target_probability'] = float(target_score)
        current['selector_score'] = (
            float(target_score) - variant.risk_penalty * float(risk_score)
        )
        scored.append(current)
    scored.sort(
        key=lambda row: (
            -float(row['selector_score']),
            -float(row['target_probability']),
            float(row['risk_probability']),
            int(row['atom_id']),
        ),
    )
    return scored


def apply_selected_atoms(
    *,
    query: QueryAtoms,
    selected: list[dict[str, Any]],
    variant: Variant,
    max_query_atoms: int,
) -> QueryAtoms:
    weights = {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    }
    original_atoms = set(weights)
    for row in selected:
        atom_id = int(row['atom_id'])
        impact = float(row.get('impact') or 0.0)
        weights[atom_id] = weights.get(atom_id, 0.0) + variant.scale * impact
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    if max_query_atoms > 0:
        ordered = ordered[:max_query_atoms]
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _impact in ordered],
        atom_impacts=[impact for _atom_id, impact in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def add_counts(
    counter: Counter[str],
    *,
    entry: QueryEntry,
    pair_counts: Counter[str],
    selected: list[dict[str, Any]],
    top95: float,
    top100: float,
    top256: float,
) -> None:
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    counter['queries'] += 1
    counter['selected_atoms'] += len(selected)
    counter['selected_target_atoms'] += sum(
        int(row['atom_id']) in target_atoms
        for row in selected
    )
    counter['selected_negative_only_atoms'] += sum(
        int(row['atom_id']) in negative_only
        for row in selected
    )
    counter['target_atoms'] += len(target_atoms)
    counter['top95_overlap_sum'] += top95
    counter['top100_overlap_sum'] += top100
    counter['top256_overlap_sum'] += top256
    for key, value in pair_counts.items():
        counter[key] += value


def summarize_with_labels(counter: Counter[str], mode: str) -> dict[str, Any]:
    row = summarize(counter, mode)
    prefix = f'{mode}.'
    selected = int(counter[prefix + 'selected_atoms'])
    target_atoms = int(counter[prefix + 'target_atoms'])
    row['selected_negative_only_share'] = share(
        counter[prefix + 'selected_negative_only_atoms'],
        selected,
    )
    row['selected_target_share'] = share(
        counter[prefix + 'selected_target_atoms'],
        selected,
    )
    row['target_visibility_share'] = share(
        counter[prefix + 'selected_target_atoms'],
        target_atoms,
    )
    return row


def evaluate_entries(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[QueryEntry],
    risk_model: Any,
    target_model: Any,
    variant_rows: list[Variant],
) -> dict[str, Any]:
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    eval_args_by_dataset: dict[str, argparse.Namespace] = {}
    doc_ord_by_dataset: dict[str, list[str]] = {}
    for entry in entries:
        if entry.dataset not in eval_args_by_dataset:
            eval_args = build_eval_args(
                args,
                dataset=entry.dataset,
                preserve_top_k=args.preserve_top_k,
            )
            eval_args_by_dataset[entry.dataset] = eval_args
            doc_ord_by_dataset[entry.dataset] = load_doc_ord_map(
                conn,
                eval_args.doc_atom_table,
            )
        eval_args = eval_args_by_dataset[entry.dataset]
        doc_ord_map = doc_ord_by_dataset[entry.dataset]
        for variant in variant_rows:
            scored = score_rows(
                entry=entry,
                risk_model=risk_model,
                target_model=target_model,
                variant=variant,
            )
            selected = scored[:variant.budget]
            generated = apply_selected_atoms(
                max_query_atoms=args.max_query_atoms,
                query=entry.query,
                selected=selected,
                variant=variant,
            )
            variant_rows_native = native_ranked_rows(
                conn,
                doc_ord_map=doc_ord_map,
                eval_args=eval_args,
                query=generated,
            )
            variant_docs = [doc_id for doc_id, _score in variant_rows_native]
            variant_ranks, variant_scores = ranking_maps(variant_rows_native)
            pair_counts = pair_counts_for_rows(
                baseline_ranks=entry.baseline_ranks,
                baseline_scores=entry.baseline_scores,
                rows=entry.dense_rows,
                variant_ranks=variant_ranks,
                variant_scores=variant_scores,
            )
            surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
            surfaces.append('dataset:' + entry.dataset)
            for surface in surfaces:
                add_counts(
                    counters[surface],
                    entry=entry,
                    pair_counts=pair_counts,
                    selected=selected,
                    top95=top_overlap(entry.baseline_docs, variant_docs, 95),
                    top100=top_overlap(entry.baseline_docs, variant_docs, 100),
                    top256=top_overlap(entry.baseline_docs, variant_docs, 256),
                )
                for key, value in pair_counts.items():
                    # `summarize` expects variant-prefixed counters.
                    counters[f'{surface}:{variant.name}'][f'{variant.name}.{key}'] += value
                prefixed = counters[f'{surface}:{variant.name}']
                prefix = f'{variant.name}.'
                prefixed[prefix + 'queries'] += 1
                prefixed[prefix + 'query_atom_count_sum'] += len(
                    generated.atom_ids,
                )
                prefixed[prefix + 'selected_atoms'] += len(selected)
                prefixed[prefix + 'selected_target_atoms'] += sum(
                    int(row['atom_id']) in set(entry.target_atoms)
                    for row in selected
                )
                prefixed[prefix + 'selected_negative_only_atoms'] += sum(
                    int(row['atom_id']) in set(entry.negative_only_atoms)
                    for row in selected
                )
                prefixed[prefix + 'target_atoms'] += len(entry.target_atoms)
                prefixed[prefix + 'top95_overlap_sum'] += top_overlap(
                    entry.baseline_docs,
                    variant_docs,
                    95,
                )
                prefixed[prefix + 'top100_overlap_sum'] += top_overlap(
                    entry.baseline_docs,
                    variant_docs,
                    100,
                )
                prefixed[prefix + 'top256_overlap_sum'] += top_overlap(
                    entry.baseline_docs,
                    variant_docs,
                    256,
                )

    surface_names = [
        key
        for key in counters
        if ':' in key and not key.startswith('dataset:')
    ]
    grouped: dict[str, dict[str, Any]] = defaultdict(dict)
    for key in surface_names:
        surface, variant_name = key.split(':', 1)
        grouped[surface][variant_name] = summarize_with_labels(
            counters[key],
            variant_name,
        )
    for key in counters:
        if key.startswith('dataset:') and key.count(':') == 2:
            _dataset_prefix, dataset, variant_name = key.split(':', 2)
            grouped['dataset:' + dataset][variant_name] = summarize_with_labels(
                counters[key],
                variant_name,
            )
    return dict(grouped)


def best_rows(rows: dict[str, Any], limit: int = 10) -> list[tuple[str, Any]]:
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -float(item[1]['variant_pair_success_share']),
            float(item[1]['regressed_pair_share']),
            -float(item[1]['mean_top95_overlap']),
            -float(item[1]['target_visibility_share']),
            item[0],
        ),
    )
    return ranked[:limit]


def interpret(payload: dict[str, Any]) -> str:
    name, row = best_rows(payload['surfaces']['eval'], limit=1)[0]
    baseline = float(row['baseline_pair_success_share'])
    variant = float(row['variant_pair_success_share'])
    fixed = int(row['fixed_pairs'])
    regressed = int(row['regressed_pairs'])
    top95 = float(row['mean_top95_overlap'])
    target_recall = float(row['target_visibility_share'])
    negative = float(row['selected_negative_only_share'])
    if variant > baseline and fixed > regressed and top95 >= 0.97:
        return (
            f'M717 passes the canary gate: {name} improves eval pair success '
            f'{baseline:.6f}->{variant:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}, target recall '
            f'{target_recall:.6f}, negative-only {negative:.6f}. Run a '
            'broader replay before promotion.'
        )
    return (
        f'M717 does not pass the canary gate. Best {name} has pair success '
        f'{variant:.6f} vs baseline {baseline:.6f}, fixed/regressed '
        f'{fixed}/{regressed}, top95 {top95:.6f}, target recall '
        f'{target_recall:.6f}, negative-only {negative:.6f}.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    variant_rows = variants(args)
    with psycopg.connect(args.dsn) as conn:
        entries = collect_entries(conn, args)
        target_model, risk_model, training = train_models(entries)
        surfaces = evaluate_entries(
            conn,
            args=args,
            entries=entries,
            risk_model=risk_model,
            target_model=target_model,
            variant_rows=variant_rows,
        )
    datasets = {
        key[8:]: value
        for key, value in surfaces.items()
        if key.startswith('dataset:')
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': parse_csv(args.datasets),
            'limit_queries': args.limit_queries,
            'risk_penalties': list(parse_floats(args.risk_penalties)),
            'scales': list(parse_floats(args.scales)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm717_risk_aware_target_set_selector_v1',
        'surfaces': {
            key: value
            for key, value in surfaces.items()
            if key in {'eval', 'train', 'all'}
        },
        'training': training,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def render_variant_table(lines: list[str], rows: dict[str, Any]) -> None:
    lines.extend([
        '| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | '
        'Target recall | Target selected | Negative-only |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in best_rows(rows, limit=12):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_target_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M717 Risk-Aware Target-Set Selector',
        '',
        (
            'M717 adds query-normalized features and a negative-only risk '
            'penalty to the target-set recovery selector. It tests whether '
            'M716 failed because the selector lacked query-relative and risk '
            'information.'
        ),
        '',
        '## Training',
        '',
        f"- Feature count: {payload['training']['feature_count']}",
        f"- Train rows: {payload['training']['row_count']}",
        (
            f"- Target positive share: "
            f"{payload['training']['target']['positive_share']:.6f}"
        ),
        f"- Target AUC: {payload['training']['target']['auc']:.6f}",
        (
            f"- Risk positive share: "
            f"{payload['training']['risk']['positive_share']:.6f}"
        ),
        f"- Risk AUC: {payload['training']['risk']['auc']:.6f}",
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
        ])
        render_variant_table(lines, payload['surfaces'][surface])
        lines.append('')
    lines.extend([
        '## Dataset Surfaces',
        '',
    ])
    for dataset, rows in sorted(payload['datasets'].items()):
        lines.extend([
            f'### {dataset}',
            '',
        ])
        render_variant_table(lines, rows)
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm717_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm717_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
