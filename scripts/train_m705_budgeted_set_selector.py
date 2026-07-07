#!/usr/bin/env python3
"""Train a budgeted atom selector to approximate M704.

M704 proved that label-aware budgeted set selection can move M653
dense-boundary pairs while preserving the baseline head. M705 trains a global
qrels-free selector/impact model on the M653 train split and evaluates it
through the native semantic scorer on dev/test rows.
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
from sklearn.ensemble import HistGradientBoostingRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m700_dense_boundary_atom_admission import target_and_risk_atoms
from audit_m704_budgeted_set_selection_feasibility import add_label_counts
from audit_m704_budgeted_set_selection_feasibility import target_atom_impacts
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m695_corpus_positive_source import corpus_source_pools
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import ATOM_FEATURES
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_map_for_dataset
from audit_m703_expanded_budget_native_feasibility import add_variant_counts
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import native_rows_to_feature_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import summarize
from audit_m703_expanded_budget_native_feasibility import top_overlap


DEFAULT_OUTPUT_ROOT = Path('runs/m705_budgeted_set_selector_v1')
EXTRA_FEATURES = (
    'candidate_abs_impact',
    'candidate_rank_log',
    'candidate_rank_recip',
    'candidate_signed_impact',
)
FEATURE_NAMES = (*ATOM_FEATURES, *EXTRA_FEATURES)


@dataclass(frozen=True)
class Variant:
    budget: int
    impact_source: str
    name: str
    scale: float


@dataclass
class QueryEntry:
    baseline_docs: list[str]
    baseline_ranks: dict[str, int]
    baseline_rows: list[tuple[str, float]]
    baseline_scores: dict[str, float]
    candidate_rows: list[dict[str, Any]]
    dataset: str
    dense_rows: list[dict[str, Any]]
    negative_only_atoms: set[int]
    query: QueryAtoms
    split: str
    target_atoms: set[int]
    target_impacts: dict[int, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M705 budgeted atom selector.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='')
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
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--budgets', default='48,96,192')
    parser.add_argument('--scales', default='0.05,0.1')
    parser.add_argument('--impact-sources', default='candidate,predicted')
    parser.add_argument('--max-atom-train-rows', type=int, default=0)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for impact_source in parse_csv(args.impact_sources):
        for budget in parse_ints(args.budgets):
            for scale in parse_floats(args.scales):
                result.append(Variant(
                    budget=budget,
                    impact_source=impact_source,
                    name=f'learned_{impact_source}_b{budget}_s{scale:g}',
                    scale=scale,
                ))
    return result


def atom_feature_vector(row: dict[str, Any], rank: int) -> list[float]:
    features = row['features']
    values = [float(features[name]) for name in ATOM_FEATURES]
    impact = float(row.get('impact') or 0.0)
    values.extend([
        abs(impact),
        math.log1p(max(0, rank)),
        1.0 / max(1.0, float(rank)),
        impact,
    ])
    return values


def atom_training_rows(entries: list[QueryEntry]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = []
    labels = []
    impacts = []
    for entry in entries:
        if entry.split != 'train':
            continue
        for rank, row in enumerate(entry.candidate_rows, start=1):
            atom_id = int(row['atom_id'])
            matrix.append(atom_feature_vector(row, rank))
            labels.append(1 if atom_id in entry.target_atoms else 0)
            impacts.append(float(entry.target_impacts.get(atom_id, 0.0)))
    return (
        np.asarray(matrix, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(impacts, dtype=np.float64),
    )


def train_models(
    entries: list[QueryEntry],
    *,
    max_rows: int,
) -> tuple[Any, Any, dict[str, Any]]:
    matrix, labels, impacts = atom_training_rows(entries)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    if max_rows > 0 and matrix.shape[0] > max_rows:
        rng = np.random.default_rng(7051)
        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
        negative_budget = max(0, max_rows - positive.shape[0])
        negative = rng.choice(
            negative,
            size=min(negative_budget, negative.shape[0]),
            replace=False,
        )
        selected = np.concatenate([positive, negative])
        rng.shuffle(selected)
        matrix = matrix[selected]
        labels = labels[selected]
        impacts = impacts[selected]
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    positive_weight = share(negative_count, max(1, positive_count))
    sample_weight = np.where(labels == 1, positive_weight, 1.0)
    classifier = HistGradientBoostingClassifier(
        l2_regularization=0.01,
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=31,
        random_state=7051,
    )
    classifier.fit(matrix, labels, sample_weight=sample_weight)
    class_scores = classifier.predict_proba(matrix)[:, 1]
    impact_weight = np.where(labels == 1, positive_weight, 0.25)
    regressor = HistGradientBoostingRegressor(
        l2_regularization=0.01,
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=31,
        random_state=7052,
    )
    regressor.fit(matrix, impacts, sample_weight=impact_weight)
    predicted = regressor.predict(matrix)
    return classifier, regressor, {
        'auc': safe_auc(labels, class_scores),
        'impact_mae': float(np.mean(np.abs(predicted - impacts))),
        'negative_rows': negative_count,
        'positive_rows': positive_count,
        'positive_share': share(positive_count, labels.shape[0]),
        'row_count': int(labels.shape[0]),
    }


def collect_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    rows_by_query: dict[str, list[dict[str, Any]]],
) -> list[QueryEntry]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    query_ids = sorted(rows_by_query)
    if args.limit_queries > 0:
        query_ids = query_ids[:args.limit_queries]
    doc_ord_map = load_doc_ord_map(conn, eval_args.doc_atom_table)
    doc_ids_to_load = set()
    payloads = {}
    for query_id in query_ids:
        query = queries.get(query_id)
        if query is None:
            continue
        baseline_rows = native_ranked_rows(
            conn,
            doc_ord_map=doc_ord_map,
            eval_args=eval_args,
            query=query,
        )
        feature_rows = native_rows_to_feature_rows(baseline_rows)
        current = proposal_pool(
            feature_rows,
            bm25_tail_size=args.bm25_tail_size,
            native_tail_size=args.native_tail_size,
            p1_tail_size=args.p1_tail_size,
            pool_size=args.proposal_pool_size,
            preserve_top_k=args.preserve_top_k,
        )
        base_pools = source_pools(
            args=args,
            current=current,
            events=[],
            feature_rows=feature_rows,
        )
        dense_rows = rows_by_query[query_id][:args.max_pairs_per_query]
        payloads[query_id] = (
            base_pools,
            boundary_row(feature_rows),
            baseline_rows,
            dense_rows,
            feature_rows,
            query,
        )
        doc_ids_to_load.update(str(row['doc_id']) for row in feature_rows)
        doc_ids_to_load.update(str(row['positive_doc_id']) for row in dense_rows)
        doc_ids_to_load.update(str(row['negative_doc_id']) for row in dense_rows)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    entries = []
    for query_id, (
        base_pools,
        boundary,
        baseline_rows,
        dense_rows,
        feature_rows,
        query,
    ) in payloads.items():
        target_atoms, negative_only_atoms, _shared = target_and_risk_atoms(
            args=args,
            doc_atoms=doc_atoms,
            rows=dense_rows,
        )
        if not target_atoms:
            continue
        pools = corpus_source_pools(
            args=args,
            base_pools=base_pools,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        candidate_rows = atom_candidate_rows(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pools['corpus_support_tail'],
            query=query,
        )
        baseline_ranks, baseline_scores = ranking_maps(baseline_rows)
        entries.append(QueryEntry(
            baseline_docs=[doc_id for doc_id, _score in baseline_rows],
            baseline_ranks=baseline_ranks,
            baseline_rows=baseline_rows,
            baseline_scores=baseline_scores,
            candidate_rows=candidate_rows,
            dataset=dataset,
            dense_rows=dense_rows,
            negative_only_atoms=negative_only_atoms,
            query=query,
            split=str(dense_rows[0].get('split') or 'train'),
            target_atoms=target_atoms,
            target_impacts=target_atom_impacts(
                args=args,
                doc_atoms=doc_atoms,
                rows=dense_rows,
            ),
        ))
    return entries


def score_candidate_rows(
    *,
    classifier: Any,
    entry: QueryEntry,
    regressor: Any,
) -> list[dict[str, Any]]:
    if not entry.candidate_rows:
        return []
    matrix = np.asarray([
        atom_feature_vector(row, rank)
        for rank, row in enumerate(entry.candidate_rows, start=1)
    ], dtype=np.float64)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    probabilities = classifier.predict_proba(matrix)[:, 1]
    predicted_impacts = regressor.predict(matrix)
    scored = []
    for row, probability, predicted_impact in zip(
        entry.candidate_rows,
        probabilities,
        predicted_impacts,
        strict=False,
    ):
        current = dict(row)
        current['learned_probability'] = float(probability)
        current['predicted_impact'] = float(predicted_impact)
        scored.append(current)
    scored.sort(
        key=lambda row: (
            -float(row['learned_probability']),
            -abs(float(row['predicted_impact'])),
            int(row['atom_id']),
        ),
    )
    return scored


def select_rows(
    *,
    scored_rows: list[dict[str, Any]],
    variant: Variant,
) -> list[dict[str, Any]]:
    return scored_rows[:variant.budget]


def apply_learned_atoms(
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    selected_rows: list[dict[str, Any]],
    variant: Variant,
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
    for row in selected_rows:
        if variant.impact_source == 'predicted':
            impact = float(row.get('predicted_impact') or 0.0)
        elif variant.impact_source == 'candidate':
            impact = float(row.get('impact') or 0.0)
        else:
            raise ValueError(f'unknown impact source: {variant.impact_source}')
        atom_id = int(row['atom_id'])
        weights[atom_id] = weights.get(atom_id, 0.0) + variant.scale * impact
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
        atom_ids=[atom_id for atom_id, _impact in ordered],
        atom_impacts=[impact for _atom_id, impact in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def add_bucket_counts(
    counters: dict[str, Counter[str]],
    *,
    bucket: str,
    entry: QueryEntry,
    query_atom_count: int,
    selected_rows: list[dict[str, Any]],
    variant: Variant,
    variant_docs: list[str],
    variant_ranks: dict[str, int],
    variant_scores: dict[str, float],
) -> None:
    pair_counts = pair_counts_for_rows(
        baseline_ranks=entry.baseline_ranks,
        baseline_scores=entry.baseline_scores,
        rows=entry.dense_rows,
        variant_ranks=variant_ranks,
        variant_scores=variant_scores,
    )
    add_variant_counts(
        counters[bucket],
        mode=variant.name,
        pair_counts=pair_counts,
        query_atom_count=query_atom_count,
        top95_overlap=top_overlap(entry.baseline_docs, variant_docs, 95),
        top100_overlap=top_overlap(entry.baseline_docs, variant_docs, 100),
        top256_overlap=top_overlap(entry.baseline_docs, variant_docs, 256),
    )
    add_label_counts(
        counters[bucket],
        mode=variant.name,
        negative_only_atoms=entry.negative_only_atoms,
        selected_rows=selected_rows,
        target_atoms=entry.target_atoms,
    )


def summarize_with_labels(counter: Counter[str], mode: str) -> dict[str, Any]:
    row = summarize(counter, mode)
    prefix = f'{mode}.'
    selected = int(counter[prefix + 'selected_atoms'])
    row['selected_negative_only_share'] = share(
        counter[prefix + 'selected_negative_only'],
        selected,
    )
    row['selected_target_share'] = share(
        counter[prefix + 'selected_target_atoms'],
        selected,
    )
    row['target_visibility_share'] = share(
        counter[prefix + 'selected_target_atoms'],
        counter[prefix + 'target_atoms'],
    )
    return row


def evaluate_entries(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    classifier: Any,
    entries: list[QueryEntry],
    regressor: Any,
    variant_rows: list[Variant],
) -> dict[str, Any]:
    counters: dict[str, Counter[str]] = {
        'all': Counter(),
        'eval': Counter(),
        'train': Counter(),
    }
    eval_args_by_dataset: dict[str, Any] = {}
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
        scored_rows = score_candidate_rows(
            classifier=classifier,
            entry=entry,
            regressor=regressor,
        )
        split_bucket = 'train' if entry.split == 'train' else 'eval'
        for variant in variant_rows:
            selected_rows = select_rows(scored_rows=scored_rows, variant=variant)
            generated = apply_learned_atoms(
                args=args,
                query=entry.query,
                selected_rows=selected_rows,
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
            for bucket in ('all', split_bucket):
                add_bucket_counts(
                    counters,
                    bucket=bucket,
                    entry=entry,
                    query_atom_count=len(generated.atom_ids),
                    selected_rows=selected_rows,
                    variant=variant,
                    variant_docs=variant_docs,
                    variant_ranks=variant_ranks,
                    variant_scores=variant_scores,
                )
    return {
        bucket: {
            variant.name: summarize_with_labels(counter, variant.name)
            for variant in variant_rows
        }
        for bucket, counter in counters.items()
    }


def gate_passing_variants(rows: dict[str, Any]) -> list[tuple[str, Any]]:
    passed = []
    for name, row in best_variants(rows, limit=len(rows)):
        lift = (
            float(row['variant_pair_success_share'])
            - float(row['baseline_pair_success_share'])
        )
        fixed = int(row['fixed_pairs'])
        regressed = int(row['regressed_pairs'])
        top95 = float(row['mean_top95_overlap'])
        if lift >= 0.01 and fixed >= 2 * max(1, regressed) and top95 >= 0.95:
            passed.append((name, row))
    return passed


def interpretation(payload: dict[str, Any]) -> str:
    eval_rows = payload['surfaces']['eval']
    ranked = best_variants(eval_rows, limit=len(eval_rows))
    gated = gate_passing_variants(eval_rows)
    if gated:
        name, row = gated[0]
        return (
            f'M705 validates a trainable selector on eval: {name} raises pair '
            f"success {row['baseline_pair_success_share']:.6f}->"
            f"{row['variant_pair_success_share']:.6f}, fixed/regressed "
            f"{row['fixed_pairs']}/{row['regressed_pairs']}, top95 "
            f"{row['mean_top95_overlap']:.6f}. Proceed to broader native "
            'dense-equivalence replay.'
        )
    name, row = ranked[0]
    return (
        f'M705 does not pass the eval gate. Best {name} has pair success '
        f"{row['variant_pair_success_share']:.6f} vs baseline "
        f"{row['baseline_pair_success_share']:.6f}, fixed/regressed "
        f"{row['fixed_pairs']}/{row['regressed_pairs']}, top95 "
        f"{row['mean_top95_overlap']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M705 Budgeted Set Selector',
        '',
        (
            'M705 trains a qrels-free selector and impact model to approximate '
            'the M704 budgeted set-selection oracle. The eval surface is dev '
            'plus test split only.'
        ),
        '',
        '## Model Stats',
        '',
        '| Rows | Positives | Positive share | AUC | Impact MAE |',
        '| ---: | ---: | ---: | ---: | ---: |',
        (
            f"| {payload['model_stats']['row_count']} | "
            f"{payload['model_stats']['positive_rows']} | "
            f"{payload['model_stats']['positive_share']:.6f} | "
            f"{payload['model_stats']['auc']:.6f} | "
            f"{payload['model_stats']['impact_mae']:.6f} |"
        ),
        '',
    ]
    for surface_name in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface_name.title()} Surface',
            '',
            '| Variant | Pair success | Baseline success | Fixed | Regressed | '
            'Top95 | Target visibility | Negative-only selected |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in best_variants(payload['surfaces'][surface_name], limit=12):
            lines.append(
                f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
                f"{row['baseline_pair_success_share']:.6f} | "
                f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
                f"{row['mean_top95_overlap']:.6f} | "
                f"{row['target_visibility_share']:.6f} | "
                f"{row['selected_negative_only_share']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            entries.extend(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            ))
        classifier, regressor, model_stats = train_models(
            entries,
            max_rows=args.max_atom_train_rows,
        )
        variant_rows = variants(args)
        surfaces = evaluate_entries(
            conn,
            args=args,
            classifier=classifier,
            entries=entries,
            regressor=regressor,
            variant_rows=variant_rows,
        )
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'corpus_source_size': args.corpus_source_size,
            'doc_atom_head': args.doc_atom_head,
            'impact_sources': parse_csv(args.impact_sources),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_pairs_per_query': args.max_pairs_per_query,
            'scales': list(parse_floats(args.scales)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm705_budgeted_set_selector_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm705_summary.json'
    output_md = args.output_md or args.output_root / 'm705_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'model_stats': payload['model_stats'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
