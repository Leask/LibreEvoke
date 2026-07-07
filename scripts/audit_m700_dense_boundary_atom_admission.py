#!/usr/bin/env python3
"""Audit dense-boundary atom admission for M700.

M698/M699 showed that expanded source-specific atom quotas improve visibility
for M653 dense-boundary targets, but not enough to launch deep training. M700
tests whether a qrels-free atom admission model can separate dense-positive
boundary atoms from false-P1 boundary atoms inside the expanded source pool.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m695_corpus_positive_source import corpus_source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m653_dense_boundary_training_rows import iter_jsonl
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import ATOM_FEATURES
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_atom_map
from train_m686_atom_delta_compiler import query_map_for_dataset


DEFAULT_ROWS = (
    Path('runs/m653_dense_boundary_training_rows_canary_v1')
    / 'm653_dense_boundary_training_rows.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m700_dense_boundary_atom_admission_v1')

RAW_BUDGETS = (48, 96, 192, 384)
MODEL_BUDGETS = (48, 96, 192, 384)


@dataclass(frozen=True)
class AtomAdmissionModel:
    classifier: Any
    feature_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


@dataclass(frozen=True)
class ConstantClassifier:
    probability: float

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        probabilities = np.zeros((matrix.shape[0], 2), dtype=np.float64)
        probabilities[:, 0] = 1.0 - self.probability
        probabilities[:, 1] = self.probability
        return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit dense-boundary atom admission for M700.',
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
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='sum')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=384)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def share(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def load_boundary_rows(
    path: Path,
    *,
    datasets: set[str] | None,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row in iter_jsonl(path):
        dataset = str(row['dataset'])
        if datasets is not None and dataset not in datasets:
            continue
        grouped[dataset][str(row['query_id'])].append(row)
    return {
        dataset: {
            query_id: sorted(
                rows,
                key=lambda row: (
                    -float(row['target_dense_margin']),
                    int(row['positive_dense_rank']),
                    str(row['positive_doc_id']),
                ),
            )
            for query_id, rows in by_query.items()
        }
        for dataset, by_query in grouped.items()
    }


def atom_counts_for_docs(
    *,
    doc_atoms: dict[str, dict[str, Any]],
    doc_ids: list[str],
    head: int,
) -> Counter[int]:
    counter: Counter[int] = Counter()
    for doc_id in doc_ids:
        atom_row = doc_atoms.get(str(doc_id))
        if not atom_row:
            continue
        for atom_id, _impact in top_doc_pairs(atom_row, append_count=head):
            counter[int(atom_id)] += 1
    return counter


def target_and_risk_atoms(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> tuple[set[int], set[int], set[int]]:
    selected = rows[:args.max_pairs_per_query]
    positive_counts = atom_counts_for_docs(
        doc_atoms=doc_atoms,
        doc_ids=[str(row['positive_doc_id']) for row in selected],
        head=args.target_doc_atom_head,
    )
    negative_counts = atom_counts_for_docs(
        doc_atoms=doc_atoms,
        doc_ids=[str(row['negative_doc_id']) for row in selected],
        head=args.target_doc_atom_head,
    )
    target_atoms = {
        atom_id
        for atom_id, count in positive_counts.items()
        if count > negative_counts.get(atom_id, 0)
    }
    negative_only_atoms = set(negative_counts) - set(positive_counts)
    shared_ambiguous_atoms = set(positive_counts) & set(negative_counts)
    return target_atoms, negative_only_atoms, shared_ambiguous_atoms


def train_model(rows: list[dict[str, Any]]) -> tuple[AtomAdmissionModel, dict[str, Any]]:
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    matrix = np.asarray([
        [float(row['features'][name]) for name in ATOM_FEATURES]
        for row in rows
    ], dtype=np.float64)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    if len(set(labels.tolist())) == 1:
        classifier: Any = ConstantClassifier(float(labels[0]))
    else:
        classifier = LogisticRegression(
            C=0.5,
            class_weight='balanced',
            max_iter=1000,
            random_state=7001,
        )
        classifier.fit(scaled, labels)
    scores = classifier.predict_proba(scaled)[:, 1]
    auc = safe_auc(labels, scores)
    return AtomAdmissionModel(
        classifier=classifier,
        feature_names=ATOM_FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), {
        'auc': auc,
        'negative_rows': int((labels == 0).sum()),
        'positive_rows': int((labels == 1).sum()),
        'positive_share': share(int((labels == 1).sum()), len(labels)),
        'row_count': len(rows),
    }


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0 or len(set(labels.tolist())) <= 1:
        return 0.5
    positives = labels == 1
    negatives = labels == 0
    positive_count = int(positives.sum())
    negative_count = int(negatives.sum())
    if positive_count == 0 or negative_count == 0:
        return 0.5

    order = np.argsort(scores, kind='mergesort')
    sorted_scores = scores[order]
    ranks = np.zeros(scores.shape[0], dtype=np.float64)
    start = 0
    while start < sorted_scores.shape[0]:
        end = start + 1
        while (
            end < sorted_scores.shape[0]
            and sorted_scores[end] == sorted_scores[start]
        ):
            end += 1
        average_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = float(ranks[positives].sum())
    u_stat = positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    return float(u_stat / (positive_count * negative_count))


def atom_score(model: AtomAdmissionModel, features: dict[str, float]) -> float:
    row = np.asarray(
        [[float(features[name]) for name in model.feature_names]],
        dtype=np.float64,
    )
    row = np.nan_to_num(row, neginf=-1.0e6, posinf=1.0e6)
    scale = np.where(model.scaler_scale == 0.0, 1.0, model.scaler_scale)
    scaled = (row - model.scaler_mean) / scale
    return float(model.classifier.predict_proba(scaled)[0, 1])


def eval_rows(rows: list[dict[str, Any]], model: AtomAdmissionModel) -> dict[str, Any]:
    if not rows:
        return {
            'auc': 0.5,
            'negative_rows': 0,
            'positive_rows': 0,
            'positive_share': 0.0,
            'row_count': 0,
        }
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    scores = np.asarray([
        atom_score(model, row['features'])
        for row in rows
    ], dtype=np.float64)
    return {
        'auc': safe_auc(labels, scores),
        'negative_rows': int((labels == 0).sum()),
        'positive_rows': int((labels == 1).sum()),
        'positive_share': share(int((labels == 1).sum()), len(labels)),
        'row_count': len(rows),
    }


def add_selection_counts(
    counter: Counter[str],
    *,
    mode: str,
    negative_only_atoms: set[int],
    query_atoms: set[int],
    selected_atoms: list[int],
    shared_ambiguous_atoms: set[int],
    target_atoms: set[int],
) -> None:
    selected = set(selected_atoms)
    hits = len(target_atoms & selected)
    counter[f'{mode}.rows'] += 1
    counter[f'{mode}.target_atoms'] += len(target_atoms)
    counter[f'{mode}.visible_target_atoms'] += hits
    counter[f'{mode}.any_hit_rows'] += int(hits > 0)
    counter[f'{mode}.full_hit_rows'] += int(hits == len(target_atoms))
    counter[f'{mode}.selected_atoms'] += len(selected)
    counter[f'{mode}.negative_only_selected'] += len(negative_only_atoms & selected)
    counter[f'{mode}.query_atom_selected'] += len(query_atoms & selected)
    counter[f'{mode}.shared_ambiguous_selected'] += len(
        shared_ambiguous_atoms & selected
    )


def summarize(counter: Counter[str], mode: str) -> dict[str, Any]:
    rows = int(counter[f'{mode}.rows'])
    target_atoms = int(counter[f'{mode}.target_atoms'])
    visible_atoms = int(counter[f'{mode}.visible_target_atoms'])
    selected_atoms = int(counter[f'{mode}.selected_atoms'])
    return {
        'any_hit_rows': int(counter[f'{mode}.any_hit_rows']),
        'any_hit_share': share(counter[f'{mode}.any_hit_rows'], rows),
        'atom_visibility_share': share(visible_atoms, target_atoms),
        'full_hit_rows': int(counter[f'{mode}.full_hit_rows']),
        'full_hit_share': share(counter[f'{mode}.full_hit_rows'], rows),
        'negative_only_selected': int(counter[f'{mode}.negative_only_selected']),
        'negative_only_selected_share': share(
            counter[f'{mode}.negative_only_selected'],
            selected_atoms,
        ),
        'query_atom_selected': int(counter[f'{mode}.query_atom_selected']),
        'query_atom_selected_share': share(
            counter[f'{mode}.query_atom_selected'],
            selected_atoms,
        ),
        'rows': rows,
        'selected_atoms': selected_atoms,
        'shared_ambiguous_selected': int(
            counter[f'{mode}.shared_ambiguous_selected']
        ),
        'target_atoms': target_atoms,
        'visible_target_atoms': visible_atoms,
    }


def collect_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    rows_by_query: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    payloads = {}
    doc_ids = set()
    for query_id in query_ids:
        query = queries.get(query_id)
        if query is None:
            continue
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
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
        boundary = boundary_row(feature_rows)
        dense_rows = rows_by_query[query_id]
        payloads[query_id] = (
            boundary,
            base_pools,
            dense_rows,
            feature_rows,
            query,
        )
        for pool in base_pools.values():
            doc_ids.update(str(row['doc_id']) for row in pool)
        doc_ids.update(str(row['doc_id']) for row in feature_rows)
        doc_ids.update(str(row['positive_doc_id']) for row in dense_rows)
        doc_ids.update(str(row['negative_doc_id']) for row in dense_rows)
        if boundary:
            doc_ids.add(str(boundary['doc_id']))
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids,
    )
    atom_rows = []
    query_entries = []
    for query_id, (
        boundary,
        base_pools,
        dense_rows,
        feature_rows,
        query,
    ) in payloads.items():
        target_atoms, negative_only_atoms, shared_atoms = target_and_risk_atoms(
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
        local_args = copy.copy(args)
        local_args.max_atom_candidates_per_query = args.max_atom_candidates_per_query
        candidate_rows = atom_candidate_rows(
            args=local_args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pools['corpus_support_tail'],
            query=query,
        )
        split = str(dense_rows[0].get('split') or 'train')
        query_atom_ids = set(query_atom_map(query))
        query_entries.append({
            'atom_rows': candidate_rows,
            'dataset': dataset,
            'negative_only_atoms': negative_only_atoms,
            'query_atom_ids': query_atom_ids,
            'query_id': query_id,
            'shared_ambiguous_atoms': shared_atoms,
            'split': split,
            'target_atoms': target_atoms,
        })
        for row in candidate_rows:
            atom_id = int(row['atom_id'])
            atom_rows.append({
                'atom_id': atom_id,
                'dataset': dataset,
                'features': row['features'],
                'label': 1 if atom_id in target_atoms else 0,
                'negative_only': 1 if atom_id in negative_only_atoms else 0,
                'query_id': query_id,
                'split': split,
            })
    return atom_rows, query_entries


def selection_modes(
    *,
    model: AtomAdmissionModel,
    query_entry: dict[str, Any],
) -> dict[str, list[int]]:
    rows = list(query_entry['atom_rows'])
    scored = [
        (atom_score(model, row['features']), row)
        for row in rows
    ]
    scored.sort(key=lambda item: (-item[0], int(item[1]['atom_id'])))
    modes = {}
    for budget in RAW_BUDGETS:
        modes[f'raw_top{budget}'] = [
            int(row['atom_id'])
            for row in rows[:budget]
        ]
    for budget in MODEL_BUDGETS:
        modes[f'model_top{budget}'] = [
            int(row['atom_id'])
            for _score, row in scored[:budget]
        ]
    modes['label_visible_all'] = [
        int(row['atom_id'])
        for row in rows
        if int(row['atom_id']) in query_entry['target_atoms']
    ]
    return modes


def evaluate_selections(
    query_entries: list[dict[str, Any]],
    model: AtomAdmissionModel,
) -> dict[str, Any]:
    counters: dict[str, Counter[str]] = {
        'all': Counter(),
        'train': Counter(),
        'eval': Counter(),
    }
    for entry in query_entries:
        split = 'train' if entry['split'] == 'train' else 'eval'
        modes = selection_modes(model=model, query_entry=entry)
        for mode, selected_atoms in modes.items():
            for bucket in ('all', split):
                add_selection_counts(
                    counters[bucket],
                    mode=mode,
                    negative_only_atoms=entry['negative_only_atoms'],
                    query_atoms=entry['query_atom_ids'],
                    selected_atoms=selected_atoms,
                    shared_ambiguous_atoms=entry['shared_ambiguous_atoms'],
                    target_atoms=entry['target_atoms'],
                )
    mode_names = [
        *(f'raw_top{budget}' for budget in RAW_BUDGETS),
        *(f'model_top{budget}' for budget in MODEL_BUDGETS),
        'label_visible_all',
    ]
    return {
        bucket: {
            mode: summarize(counter, mode)
            for mode in mode_names
        }
        for bucket, counter in counters.items()
    }


def interpretation(payload: dict[str, Any]) -> str:
    eval_surface = payload['selection_surfaces']['eval']
    raw = eval_surface['raw_top384']['atom_visibility_share']
    model = eval_surface['model_top384']['atom_visibility_share']
    raw_mid = eval_surface['raw_top192']['atom_visibility_share']
    model_mid = eval_surface['model_top192']['atom_visibility_share']
    label = eval_surface['label_visible_all']['atom_visibility_share']
    model_risk = eval_surface['model_top384']['negative_only_selected_share']
    raw_risk = eval_surface['raw_top384']['negative_only_selected_share']
    model_mid_risk = eval_surface['model_top192']['negative_only_selected_share']
    raw_mid_risk = eval_surface['raw_top192']['negative_only_selected_share']
    if label < 0.80:
        return (
            'M700 finds a candidate-interface ceiling: label-visible eval '
            f'visibility is only {label:.6f}, below the 0.80 compiler gate. '
            f'The atom model gives top192 visibility {model_mid:.6f} vs raw '
            f'{raw_mid:.6f}, but risk rises from {raw_mid_risk:.6f} to '
            f'{model_mid_risk:.6f}. Do not launch compiler training; change '
            'target construction or atom features first.'
        )
    if model >= 0.80 and model_risk <= raw_risk:
        return (
            'M700 validates dense-boundary atom admission: model_top384 reaches '
            f'{model:.6f} eval visibility with no higher negative-only risk. '
            'Proceed to a dense-equivalence compiler.'
        )
    if label >= 0.80 and model < 0.80:
        return (
            'M700 shows candidate visibility is sufficient, but the current '
            'linear atom admission model does not recover it. Improve atom '
            'features/model before compiler training.'
        )
    if model > raw + 0.05:
        return (
            'M700 gives a partial atom-admission signal, but not enough for '
            'compiler training. Improve features and protected-head modeling.'
        )
    return (
        'M700 does not improve dense-boundary atom admission over raw quota. '
        'The next design must change atom features or target construction.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M700 Dense-Boundary Atom Admission',
        '',
        (
            'M700 trains only an atom-admission diagnostic model from M653 '
            'qrels-free dense-boundary labels. It does not optimize qrels, BM25, '
            'or a reranker.'
        ),
        '',
        '## Atom Model',
        '',
        '| Split | Rows | Positives | Positive share | AUC |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for split in ('train', 'eval'):
        stats = payload['atom_stats'][split]
        lines.append(
            f"| {split} | {stats['row_count']} | {stats['positive_rows']} | "
            f"{stats['positive_share']:.6f} | {stats['auc']:.6f} |"
        )
    lines.extend([
        '',
        '## Eval Selection Surface',
        '',
        '| Mode | Rows | Visibility | Full-hit rows | Negative-only share | '
        'Visible atoms | Target atoms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for mode, summary in payload['selection_surfaces']['eval'].items():
        lines.append(
            f"| `{mode}` | {summary['rows']} | "
            f"{summary['atom_visibility_share']:.6f} | "
            f"{summary['full_hit_rows']} | "
            f"{summary['negative_only_selected_share']:.6f} | "
            f"{summary['visible_target_atoms']} | {summary['target_atoms']} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Decision',
        '',
    ])
    if 'Proceed' in payload['interpretation']:
        lines.append(
            'Proceed to native dense-equivalence compiler training using the '
            'expanded atom admission interface.'
        )
    else:
        lines.append(
            'Do not launch compiler training yet. Improve atom features, target '
            'construction, or protected-head modeling first.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    all_atom_rows = []
    query_entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            atom_rows, entries = collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            )
            all_atom_rows.extend(atom_rows)
            query_entries.extend(entries)
    train_rows = [row for row in all_atom_rows if row['split'] == 'train']
    eval_rows_payload = [
        row for row in all_atom_rows
        if row['split'] != 'train'
    ]
    model, train_stats = train_model(train_rows)
    eval_stats = eval_rows(eval_rows_payload, model)
    surfaces = evaluate_selections(query_entries, model)
    output_json = args.output_json or args.output_root / 'm700_summary.json'
    output_md = args.output_md or args.output_root / 'm700_report.md'
    payload = {
        'atom_stats': {
            'eval': eval_stats,
            'train': train_stats,
        },
        'config': {
            'corpus_source_size': args.corpus_source_size,
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_pairs_per_query': args.max_pairs_per_query,
            'target_doc_atom_head': args.target_doc_atom_head,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm700_dense_boundary_atom_admission_v1',
        'selection_surfaces': surfaces,
    }
    payload['interpretation'] = interpretation(payload)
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
        'atom_stats': payload['atom_stats'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
