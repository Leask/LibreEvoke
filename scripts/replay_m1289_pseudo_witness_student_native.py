#!/usr/bin/env python3
"""Train a deployable pseudo-witness student for the M1288 source.

M1288 proves that dense-boundary pair/witness atoms transfer strongly through
the native scorer, but those witness features are not query-time deployable.
M1289 trains a student to imitate the M1288 teacher using only query-time
native context: baseline ranked documents, their posting atoms, and raw
candidate-atom features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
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
from audit_m1287_pair_witness_selector import fit_models
from audit_m1287_pair_witness_selector import load_pair_doc_atoms
from audit_m1287_pair_witness_selector import parse_floats
from audit_m1287_pair_witness_selector import parse_ints
from audit_m1287_pair_witness_selector import raw_feature_names
from audit_m1287_pair_witness_selector import row_features
from audit_m1287_pair_witness_selector import score_entry_rows
from audit_m1287_pair_witness_selector import select_model
from audit_m1287_pair_witness_selector import top_atom_map
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import add_variant_counts
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import summarize
from audit_m703_expanded_budget_native_feasibility import top_overlap
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m686_atom_delta_compiler import query_atom_map


DEFAULT_OUTPUT_ROOT = Path('runs/m1289_pseudo_witness_student_native_v1')
PSEUDO_WINDOWS = (
    ('head10', 0, 10),
    ('head50', 0, 50),
    ('protected95', 0, 95),
    ('boundary95_128', 95, 128),
    ('tail100_256', 100, 256),
    ('tail256_512', 256, 512),
)
PSEUDO_FEATURES = tuple(
    f'pseudo_{window}_{name}'
    for window, _start, _end in PSEUDO_WINDOWS
    for name in (
        'abs_sum',
        'hit_share',
        'max_abs',
        'rank_recip_abs_sum',
        'signed_sum',
    )
) + (
    'pseudo_tail_minus_head_abs',
    'pseudo_tail_minus_head_hit',
    'pseudo_boundary_minus_head_abs',
    'pseudo_boundary_minus_head_hit',
    'pseudo_query_present',
    'pseudo_query_abs_impact',
)
PRIOR_FEATURES = (
    'prior_candidate_count_log',
    'prior_lift',
    'prior_selected_count_log',
    'prior_selected_rate',
    'prior_seen',
)


@dataclass(frozen=True)
class TeacherSpec:
    budget: int
    name: str
    risk_penalty: float


@dataclass(frozen=True)
class StudentSpec:
    budget: int
    feature_group: str
    name: str
    scale: float
    teacher: TeacherSpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay deployable pseudo-witness student natively.',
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
    parser.add_argument('--teacher-budgets', default='192')
    parser.add_argument('--teacher-risk-penalties', default='0.5,1')
    parser.add_argument('--student-budgets', default='96,192')
    parser.add_argument('--student-feature-groups', default='pseudo,raw_pseudo')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def teacher_specs(args: argparse.Namespace) -> list[TeacherSpec]:
    specs = []
    for penalty in parse_floats(args.teacher_risk_penalties):
        for budget in parse_ints(args.teacher_budgets):
            specs.append(TeacherSpec(
                budget=budget,
                name=f'teacher_risk{penalty:g}_b{budget}',
                risk_penalty=penalty,
            ))
    return specs


def student_specs(args: argparse.Namespace) -> list[StudentSpec]:
    specs = []
    for teacher in teacher_specs(args):
        for group in parse_csv(args.student_feature_groups):
            for budget in parse_ints(args.student_budgets):
                for scale in parse_floats(args.scales):
                    specs.append(StudentSpec(
                        budget=budget,
                        feature_group=group,
                        name=(
                            f'{group}_{teacher.name}_b{budget}_s{scale:g}'
                        ),
                        scale=scale,
                        teacher=teacher,
                    ))
    return specs


def load_context_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[Any],
) -> dict[str, dict[str, dict[int, float]]]:
    ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        for doc_id, _score in entry.baseline_rows[:args.doc_context_k]:
            ids_by_dataset[entry.dataset].add(str(doc_id))
    result = {}
    for dataset, doc_ids in ids_by_dataset.items():
        eval_args = build_eval_args(
            args,
            dataset=dataset,
            preserve_top_k=args.preserve_top_k,
        )
        loaded = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids,
        )
        result[dataset] = {
            doc_id: top_atom_map(row, head=args.pseudo_doc_atom_head)
            for doc_id, row in loaded.items()
        }
    return result


def window_feature_values(
    *,
    atom_id: int,
    atom_maps: dict[str, dict[int, float]],
    rows: list[tuple[str, float]],
    window: str,
) -> dict[str, float]:
    if not rows:
        return {
            f'pseudo_{window}_abs_sum': 0.0,
            f'pseudo_{window}_hit_share': 0.0,
            f'pseudo_{window}_max_abs': 0.0,
            f'pseudo_{window}_rank_recip_abs_sum': 0.0,
            f'pseudo_{window}_signed_sum': 0.0,
        }
    abs_values = []
    signed_sum = 0.0
    recip_abs = 0.0
    hits = 0
    for offset, (doc_id, _score) in enumerate(rows, start=1):
        impact = float(atom_maps.get(str(doc_id), {}).get(atom_id, 0.0))
        abs_impact = abs(impact)
        abs_values.append(abs_impact)
        signed_sum += impact
        recip_abs += abs_impact / float(offset)
        hits += int(abs_impact > 0.0)
    return {
        f'pseudo_{window}_abs_sum': sum(abs_values),
        f'pseudo_{window}_hit_share': share(hits, len(rows)),
        f'pseudo_{window}_max_abs': max(abs_values) if abs_values else 0.0,
        f'pseudo_{window}_rank_recip_abs_sum': recip_abs,
        f'pseudo_{window}_signed_sum': signed_sum,
    }


def pseudo_features_for_atom(
    *,
    atom_id: int,
    atom_maps: dict[str, dict[int, float]],
    entry: Any,
) -> dict[str, float]:
    features: dict[str, float] = {}
    rows = entry.baseline_rows
    for window, start, end in PSEUDO_WINDOWS:
        features.update(window_feature_values(
            atom_id=atom_id,
            atom_maps=atom_maps,
            rows=rows[start:end],
            window=window,
        ))
    tail_abs = features['pseudo_tail100_256_abs_sum']
    head_abs = features['pseudo_head50_abs_sum']
    tail_hit = features['pseudo_tail100_256_hit_share']
    head_hit = features['pseudo_head50_hit_share']
    boundary_abs = features['pseudo_boundary95_128_abs_sum']
    boundary_hit = features['pseudo_boundary95_128_hit_share']
    query_map = query_atom_map(entry.query)
    features.update({
        'pseudo_boundary_minus_head_abs': boundary_abs - head_abs,
        'pseudo_boundary_minus_head_hit': boundary_hit - head_hit,
        'pseudo_query_abs_impact': abs(float(query_map.get(atom_id, 0.0))),
        'pseudo_query_present': float(atom_id in query_map),
        'pseudo_tail_minus_head_abs': tail_abs - head_abs,
        'pseudo_tail_minus_head_hit': tail_hit - head_hit,
    })
    return features


def pseudo_features_by_entry(
    *,
    context_atoms: dict[str, dict[str, dict[int, float]]],
    entry: Any,
) -> dict[int, dict[str, float]]:
    atom_maps = context_atoms.get(entry.dataset, {})
    return {
        int(row['atom_id']): pseudo_features_for_atom(
            atom_id=int(row['atom_id']),
            atom_maps=atom_maps,
            entry=entry,
        )
        for row in entry.candidate_rows
    }


def feature_vector(
    row: dict[str, Any],
    *,
    feature_group: str,
    prior: dict[str, float],
    pseudo: dict[str, float],
    raw_names: list[str],
) -> list[float]:
    values = []
    if feature_group in {
        'raw',
        'raw_prior',
        'raw_pseudo',
        'raw_pseudo_prior',
    }:
        values.extend(row_features(row, names=raw_names, pair=None))
    if feature_group in {
        'pseudo',
        'pseudo_prior',
        'raw_pseudo',
        'raw_pseudo_prior',
    }:
        values.extend(finite(pseudo.get(name)) for name in PSEUDO_FEATURES)
    if feature_group in {
        'prior',
        'pseudo_prior',
        'raw_prior',
        'raw_pseudo_prior',
    }:
        values.extend(finite(prior.get(name)) for name in PRIOR_FEATURES)
    return values


def atom_prior_features(
    *,
    atom_id: int,
    global_rate: float,
    prior: dict[int, Counter[str]],
) -> dict[str, float]:
    row = prior.get(atom_id, Counter())
    candidates = int(row['candidate_count'])
    selected = int(row['selected_count'])
    rate = (selected + 1.0) / (candidates + 8.0)
    return {
        'prior_candidate_count_log': math.log1p(candidates),
        'prior_lift': rate / max(global_rate, 1.0e-9),
        'prior_selected_count_log': math.log1p(selected),
        'prior_selected_rate': rate,
        'prior_seen': float(candidates > 0),
    }


def build_atom_prior(
    entries: list[Any],
    *,
    selected: dict[tuple[str, str, str], set[int]],
    teacher: TeacherSpec,
) -> tuple[dict[int, Counter[str]], float]:
    prior: dict[int, Counter[str]] = defaultdict(Counter)
    total_candidates = 0
    total_selected = 0
    for entry in entries:
        if entry.split != 'train':
            continue
        selected_ids = selected[(entry.dataset, entry.query.query_id, teacher.name)]
        for row in entry.candidate_rows:
            atom_id = int(row['atom_id'])
            is_selected = int(atom_id in selected_ids)
            prior[atom_id]['candidate_count'] += 1
            prior[atom_id]['selected_count'] += is_selected
            total_candidates += 1
            total_selected += is_selected
    global_rate = (total_selected + 1.0) / (total_candidates + 8.0)
    return prior, global_rate


def teacher_selected_by_entry(
    *,
    entries: list[Any],
    pair_doc_atoms: dict[str, dict[str, dict[int, float]]],
    raw_names: list[str],
    teacher_models: tuple[Any, Any],
    teachers: list[TeacherSpec],
) -> dict[tuple[str, str, str], set[int]]:
    target_model, risk_model = teacher_models
    selected: dict[tuple[str, str, str], set[int]] = {}
    for entry in entries:
        scored = score_entry_rows(
            doc_atoms_by_dataset=pair_doc_atoms,
            entry=entry,
            feature_group='pair',
            names=raw_names,
            risk_model=risk_model,
            target_model=target_model,
        )
        for teacher in teachers:
            rows = select_model(
                scored,
                budget=teacher.budget,
                risk_penalty=teacher.risk_penalty,
            )
            selected[(entry.dataset, entry.query.query_id, teacher.name)] = {
                int(row['atom_id']) for row in rows
            }
    return selected


def fit_student(
    entries: list[Any],
    *,
    context_atoms: dict[str, dict[str, dict[int, float]]],
    feature_group: str,
    global_rate: float,
    prior: dict[int, Counter[str]],
    raw_names: list[str],
    selected: dict[tuple[str, str, str], set[int]],
    teacher: TeacherSpec,
) -> tuple[Any, dict[str, Any]]:
    matrix = []
    labels = []
    for entry in entries:
        if entry.split != 'train':
            continue
        selected_ids = selected[(entry.dataset, entry.query.query_id, teacher.name)]
        pseudo_by_atom = pseudo_features_by_entry(
            context_atoms=context_atoms,
            entry=entry,
        )
        for row in entry.candidate_rows:
            atom_id = int(row['atom_id'])
            matrix.append(feature_vector(
                row,
                feature_group=feature_group,
                prior=atom_prior_features(
                    atom_id=atom_id,
                    global_rate=global_rate,
                    prior=prior,
                ),
                pseudo=pseudo_by_atom[atom_id],
                raw_names=raw_names,
            ))
            labels.append(int(atom_id in selected_ids))
    x = np.nan_to_num(
        np.asarray(matrix, dtype=np.float64),
        neginf=-1.0e6,
        posinf=1.0e6,
    )
    y = np.asarray(labels, dtype=np.int64)
    weights = np.where(
        y == 1,
        share(int((y == 0).sum()), max(1, int((y == 1).sum()))),
        1.0,
    )
    model = HistGradientBoostingClassifier(
        l2_regularization=0.03,
        learning_rate=0.05,
        max_iter=120,
        max_leaf_nodes=15,
        random_state=12891,
    )
    model.fit(x, y, sample_weight=weights)
    scores = model.predict_proba(x)[:, 1]
    return model, {
        'feature_count': int(x.shape[1]),
        'positive_share': share(int((y == 1).sum()), int(y.shape[0])),
        'row_count': int(y.shape[0]),
        'train_auc': safe_auc(y, scores),
    }


def score_student_rows(
    *,
    context_atoms: dict[str, dict[str, dict[int, float]]],
    entry: Any,
    feature_group: str,
    global_rate: float,
    model: Any,
    prior: dict[int, Counter[str]],
    raw_names: list[str],
) -> list[dict[str, Any]]:
    pseudo_by_atom = pseudo_features_by_entry(
        context_atoms=context_atoms,
        entry=entry,
    )
    rows = []
    matrix = []
    for row in entry.candidate_rows:
        atom_id = int(row['atom_id'])
        rows.append(dict(row))
        matrix.append(feature_vector(
            row,
            feature_group=feature_group,
            prior=atom_prior_features(
                atom_id=atom_id,
                global_rate=global_rate,
                prior=prior,
            ),
            pseudo=pseudo_by_atom[atom_id],
            raw_names=raw_names,
        ))
    if not matrix:
        return []
    x = np.nan_to_num(
        np.asarray(matrix, dtype=np.float64),
        neginf=-1.0e6,
        posinf=1.0e6,
    )
    scores = model.predict_proba(x)[:, 1]
    for row, score in zip(rows, scores, strict=False):
        row['m1289_student_score'] = float(score)
    return rows


def select_student(rows: list[dict[str, Any]], *, budget: int) -> list[dict[str, Any]]:
    ranked = sorted(
        rows,
        key=lambda row: (-finite(row.get('m1289_student_score')), int(row['atom_id'])),
    )
    return ranked[:budget]


def apply_selected_atoms(
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    selected_rows: list[dict[str, Any]],
    spec: StudentSpec,
) -> QueryAtoms:
    weights = dict(query_atom_map(query))
    original_atoms = set(weights)
    for row in selected_rows:
        atom_id = int(row['atom_id'])
        impact = float(row.get('impact') or 0.0)
        weights[atom_id] = weights.get(atom_id, 0.0) + spec.scale * impact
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


def add_label_counts(
    counter: Counter[str],
    *,
    entry: Any,
    mode: str,
    selected_rows: list[dict[str, Any]],
    teacher_selected: set[int],
) -> None:
    selected = {int(row['atom_id']) for row in selected_rows}
    target = set(entry.target_atoms)
    risk = set(entry.negative_only_atoms)
    prefix = f'{mode}.'
    counter[prefix + 'selected_atoms'] += len(selected)
    counter[prefix + 'selected_negative_only'] += len(selected & risk)
    counter[prefix + 'selected_target'] += len(selected & target)
    counter[prefix + 'teacher_overlap'] += len(selected & teacher_selected)
    counter[prefix + 'teacher_selected'] += len(teacher_selected)
    counter[prefix + 'target_atoms'] += len(target)


def summarize_with_labels(counter: Counter[str], mode: str) -> dict[str, Any]:
    row = summarize(counter, mode)
    prefix = f'{mode}.'
    selected = int(counter[prefix + 'selected_atoms'])
    teacher_selected = int(counter[prefix + 'teacher_selected'])
    target = int(counter[prefix + 'target_atoms'])
    row['selected_negative_only_share'] = share(
        counter[prefix + 'selected_negative_only'],
        selected,
    )
    row['selected_target_share'] = share(
        counter[prefix + 'selected_target'],
        selected,
    )
    row['target_recall'] = share(counter[prefix + 'selected_target'], target)
    row['teacher_overlap_recall'] = share(
        counter[prefix + 'teacher_overlap'],
        teacher_selected,
    )
    return row


def add_counts_for_surface(
    counter: Counter[str],
    *,
    entry: Any,
    generated: QueryAtoms,
    mode: str,
    selected_rows: list[dict[str, Any]],
    teacher_selected: set[int],
    variant_rows: list[tuple[str, float]],
) -> None:
    variant_docs = [doc_id for doc_id, _score in variant_rows]
    variant_ranks, variant_scores = ranking_maps(variant_rows)
    pair_counts = pair_counts_for_rows(
        baseline_ranks=entry.baseline_ranks,
        baseline_scores=entry.baseline_scores,
        rows=entry.dense_rows,
        variant_ranks=variant_ranks,
        variant_scores=variant_scores,
    )
    add_variant_counts(
        counter,
        mode=mode,
        pair_counts=pair_counts,
        query_atom_count=len(generated.atom_ids),
        top95_overlap=top_overlap(entry.baseline_docs, variant_docs, 95),
        top100_overlap=top_overlap(entry.baseline_docs, variant_docs, 100),
        top256_overlap=top_overlap(entry.baseline_docs, variant_docs, 256),
    )
    add_label_counts(
        counter,
        entry=entry,
        mode=mode,
        selected_rows=selected_rows,
        teacher_selected=teacher_selected,
    )


def summarize_surface(
    counter: Counter[str],
    *,
    specs: list[StudentSpec],
    surface: str,
) -> dict[str, Any]:
    rows = {}
    for spec in specs:
        mode = f'{surface}:{spec.name}'
        if counter[f'{mode}.queries'] > 0:
            rows[spec.name] = summarize_with_labels(counter, mode)
    return rows


def gate_passing_variants(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    rows = payload['surfaces'].get('eval', {})
    passed = []
    for name, row in best_variants(rows, limit=len(rows)):
        lift = (
            float(row['variant_pair_success_share'])
            - float(row['baseline_pair_success_share'])
        )
        fixed = int(row['fixed_pairs'])
        regressed = int(row['regressed_pairs'])
        top95 = float(row['mean_top95_overlap'])
        if (
            lift >= 0.005
            and fixed >= 2 * max(1, regressed)
            and top95 >= 0.95
        ):
            passed.append((name, row))
    return passed


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1289 produced no eval rows.'
    ranked = best_variants(rows, limit=len(rows))
    passed = gate_passing_variants(payload)
    best_name, best = (passed or ranked)[0]
    baseline = float(best['baseline_pair_success_share'])
    variant = float(best['variant_pair_success_share'])
    lift = variant - baseline
    fixed = int(best['fixed_pairs'])
    regressed = int(best['regressed_pairs'])
    top95 = float(best['mean_top95_overlap'])
    teacher_overlap = float(best['teacher_overlap_recall'])
    if passed:
        return (
            f'M1289 finds a deployable pseudo-witness student signal: '
            f'{best_name} raises pair success {baseline:.6f}->{variant:.6f}, '
            f'fixed/regressed {fixed}/{regressed}, top95 {top95:.6f}, '
            f'teacher-overlap {teacher_overlap:.6f}. Expand cautiously.'
        )
    if lift > 0.0:
        return (
            f'M1289 has weak deployable movement but fails the gate: '
            f'{best_name} raises pair success {baseline:.6f}->{variant:.6f}, '
            f'fixed/regressed {fixed}/{regressed}, top95 {top95:.6f}, '
            f'teacher-overlap {teacher_overlap:.6f}. Do not expand yet.'
        )
    return (
        f'M1289 fails to approximate M1288 with deployable pseudo-witness '
        f'features. Best {best_name} has {variant:.6f} vs baseline '
        f'{baseline:.6f}.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1289 Pseudo-Witness Student Native Replay',
        '',
        'M1289 trains a deployable student to imitate the M1288 pair/witness',
        'teacher using only native query-time context and raw atom features.',
        '',
        '## Student Model Stats',
        '',
        '| Student | Rows | Features | PositiveShare | TrainAUC |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, stats in payload['student_stats'].items():
        lines.append(
            f"| `{name}` | {stats['row_count']} | {stats['feature_count']} | "
            f"{stats['positive_share']:.6f} | {stats['train_auc']:.6f} |"
        )
    lines.extend([
        '',
        '## Eval Best Variants',
        '',
        '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 | '
        'Top100 | TeacherOverlap | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in best_variants(
        payload['surfaces'].get('eval', {}),
        limit=16,
    ):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['mean_top100_overlap']:.6f} | "
            f"{row['teacher_overlap_recall']:.6f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    lines.extend([
        '',
        '## Gate-Passing Variants',
        '',
        '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 | TeacherOverlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    gated = gate_passing_variants(payload)
    for name, row in gated[:16]:
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['teacher_overlap_recall']:.6f} |"
        )
    if not gated:
        lines.append('| _none_ | - | - | - | - | - | - |')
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
    ensure_eval_compat_args(args)
    entries = collect_entries(args)
    raw_names = raw_feature_names(entries)
    teachers = teacher_specs(args)
    students = student_specs(args)
    with psycopg.connect(args.dsn) as conn:
        pair_doc_atoms = load_pair_doc_atoms(conn, args=args, entries=entries)
        context_atoms = load_context_doc_atoms(conn, args=args, entries=entries)
    target_model, risk_model, teacher_stats = fit_models(
        entries,
        doc_atoms_by_dataset=pair_doc_atoms,
        feature_group='pair',
        names=raw_names,
    )
    selected_by_entry = teacher_selected_by_entry(
        entries=entries,
        pair_doc_atoms=pair_doc_atoms,
        raw_names=raw_names,
        teacher_models=(target_model, risk_model),
        teachers=teachers,
    )
    priors = {
        teacher.name: build_atom_prior(
            entries,
            selected=selected_by_entry,
            teacher=teacher,
        )
        for teacher in teachers
    }
    student_models = {}
    student_stats = {}
    for spec in students:
        key = f'{spec.feature_group}:{spec.teacher.name}'
        if key in student_models:
            continue
        prior, global_rate = priors[spec.teacher.name]
        model, stats = fit_student(
            entries,
            context_atoms=context_atoms,
            feature_group=spec.feature_group,
            global_rate=global_rate,
            prior=prior,
            raw_names=raw_names,
            selected=selected_by_entry,
            teacher=spec.teacher,
        )
        student_models[key] = model
        student_stats[key] = stats

    entries_by_dataset: dict[str, list[Any]] = defaultdict(list)
    for entry in entries:
        entries_by_dataset[entry.dataset].append(entry)

    counter: Counter[str] = Counter()
    query_counter = 0
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_entries in sorted(entries_by_dataset.items()):
            eval_args = build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            doc_ord_map = load_doc_ord_map(conn, eval_args.doc_atom_table)
            for entry in dataset_entries:
                scored_cache = {}
                for spec in students:
                    key = f'{spec.feature_group}:{spec.teacher.name}'
                    if key not in scored_cache:
                        prior, global_rate = priors[spec.teacher.name]
                        scored_cache[key] = score_student_rows(
                            context_atoms=context_atoms,
                            entry=entry,
                            feature_group=spec.feature_group,
                            global_rate=global_rate,
                            model=student_models[key],
                            prior=prior,
                            raw_names=raw_names,
                        )
                    selected_rows = select_student(
                        scored_cache[key],
                        budget=spec.budget,
                    )
                    generated = apply_selected_atoms(
                        args=args,
                        query=entry.query,
                        selected_rows=selected_rows,
                        spec=spec,
                    )
                    native_rows = native_ranked_rows(
                        conn,
                        doc_ord_map=doc_ord_map,
                        eval_args=eval_args,
                        query=generated,
                    )
                    teacher_selected = selected_by_entry[
                        (entry.dataset, entry.query.query_id, spec.teacher.name)
                    ]
                    surfaces = [
                        'all',
                        entry.split,
                        f'{entry.split}:dataset:{dataset}',
                    ]
                    if entry.split != 'train':
                        surfaces.extend([
                            'eval',
                            f'eval:dataset:{dataset}',
                        ])
                    for surface in surfaces:
                        add_counts_for_surface(
                            counter,
                            entry=entry,
                            generated=generated,
                            mode=f'{surface}:{spec.name}',
                            selected_rows=selected_rows,
                            teacher_selected=teacher_selected,
                            variant_rows=native_rows,
                        )
                query_counter += 1
                if (
                    args.progress_every > 0
                    and query_counter % args.progress_every == 0
                ):
                    print(json.dumps({
                        'dataset': dataset,
                        'processed_queries': query_counter,
                        'variants': len(students),
                    }, sort_keys=True), flush=True)

    surface_names = {
        key.rsplit('.', 1)[0].rsplit(':', 1)[0]
        for key in counter
        if key.endswith('.queries')
    }
    surfaces = {
        surface: summarize_surface(counter, specs=students, surface=surface)
        for surface in sorted(surface_names)
    }
    output_json = args.output_json or args.output_root / 'm1289_native.json'
    output_md = args.output_md or args.output_root / 'm1289_native.md'
    payload = {
        'config': {
            'datasets': sorted(entries_by_dataset),
            'doc_context_k': args.doc_context_k,
            'limit_queries': args.limit_queries,
            'pseudo_doc_atom_head': args.pseudo_doc_atom_head,
            'student_budgets': list(parse_ints(args.student_budgets)),
            'student_feature_groups': parse_csv(args.student_feature_groups),
            'teacher_budgets': list(parse_ints(args.teacher_budgets)),
            'teacher_risk_penalties': list(parse_floats(args.teacher_risk_penalties)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1289_pseudo_witness_student_native_v1',
        'student_stats': student_stats,
        'surfaces': surfaces,
        'teacher_stats': teacher_stats,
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
