#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any


BASELINE_SOURCE = 'bm25_sparse_dot_score_fusion'
DOMAIN_GATE_SOURCES = {
    'nfcorpus': 'bm25_sparse_dot_score_fusion',
    'scifact': 'bm25_latent_bm25_sqrt_score_fusion',
    'trec-covid': 'bm25_latent_bm25_raw_head_prune_0p01_score_fusion',
}
DATASETS = ('nfcorpus', 'scifact', 'trec-covid')
TOP_K = 100
DEFAULT_QRELS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/'
    'all-test',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate qrel-oracle noharm frontiers for fixed-b2 domain-gated latent BM25.',
    )
    parser.add_argument(
        '--ranking-root',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/bm25-latent-plan-experiments-v1/'
            'stage13_lt/b2_recall020_broad_step12000',
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/_macro_reports/'
            'fixed_b2_noharm_frontier_20260617',
        ),
    )
    parser.add_argument('--qrels-root', type=Path, default=DEFAULT_QRELS_ROOT)
    return parser.parse_args()


def load_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for dataset in DATASETS:
        path = root / dataset / 'm160_latent_bm25_rankings.jsonl'
        rows: list[dict[str, Any]] = []
        with path.open('r', encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row['dataset'] = dataset
                rows.append(row)
        by_dataset[dataset] = rows
    return by_dataset


def load_qrels(root: Path) -> dict[str, dict[str, dict[str, float]]]:
    by_dataset: dict[str, dict[str, dict[str, float]]] = {}
    for dataset in DATASETS:
        path = root / dataset / 'quality_qrels.json'
        raw = json.loads(path.read_text(encoding='utf-8'))
        by_dataset[dataset] = {
            str(query_id): {
                str(doc_id): float(grade)
                for doc_id, grade in doc_grades.items()
            }
            for query_id, doc_grades in raw.items()
        }
    return by_dataset


def attach_qrels(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
) -> None:
    for dataset, rows in rows_by_dataset.items():
        qrels = qrels_by_dataset.get(dataset, {})
        for row in rows:
            row['_qrel_grades'] = qrels.get(str(row['query_id']), {})


def qrel_grades(row: dict[str, Any]) -> dict[str, float]:
    grades = row.get('_qrel_grades')
    if isinstance(grades, dict):
        return {
            str(doc_id): float(grade)
            for doc_id, grade in grades.items()
        }
    return {
        str(doc_id): 1.0
        for doc_id in row.get('relevant', [])
    }


def relevant_docs(row: dict[str, Any]) -> set[str]:
    grades = qrel_grades(row)
    positives = {doc_id for doc_id, grade in grades.items() if grade > 0.0}
    if positives:
        return positives
    return {str(doc_id) for doc_id in row.get('relevant', [])}


def source_ids(row: dict[str, Any], source: str) -> list[str]:
    return [str(doc_id) for doc_id, _score in row[source][:TOP_K]]


def source_scores(row: dict[str, Any], source: str) -> dict[str, float]:
    return {str(doc_id): float(score) for doc_id, score in row[source][:TOP_K]}


def source_rank_map(row: dict[str, Any], source: str) -> dict[str, int]:
    if source not in row:
        return {}
    return {
        str(doc_id): rank
        for rank, (doc_id, _score) in enumerate(row[source][:TOP_K], start=1)
    }


def dedup(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(doc_id)
    return out


def pad_from_baseline(result: list[str], baseline: list[str]) -> list[str]:
    out = dedup(result)
    for doc_id in baseline:
        if len(out) >= TOP_K:
            break
        if doc_id not in out:
            out.append(doc_id)
    return out[:TOP_K]


def apply_band_membership(
    *,
    baseline: list[str],
    candidate: list[str],
    protect_predicate: Callable[[str], bool],
) -> list[str]:
    result = pad_from_baseline(candidate, baseline)
    for cutoff in (10, 20, 100):
        protected = [
            doc_id
            for doc_id in baseline[:cutoff]
            if protect_predicate(doc_id)
        ]
        protected_set = set(protected)
        missing = [doc_id for doc_id in protected if doc_id not in set(result[:cutoff])]
        if not missing:
            continue
        result = [doc_id for doc_id in result if doc_id not in set(missing)]
        segment = result[:cutoff]
        suffix = result[cutoff:]
        removable_positions = [
            index
            for index, doc_id in enumerate(segment)
            if doc_id not in protected_set
        ]
        displaced: list[str] = []
        for index in reversed(removable_positions[-len(missing):]):
            displaced.append(segment.pop(index))
        displaced.reverse()
        segment.extend(missing)
        result = pad_from_baseline(segment + displaced + suffix, baseline)
    return result


def apply_lost_positive_veto(
    *,
    baseline: list[str],
    candidate: list[str],
    grades: dict[str, float],
    mode: str,
) -> list[str]:
    baseline_ranks = {doc_id: rank for rank, doc_id in enumerate(baseline, start=1)}
    result = pad_from_baseline(candidate, baseline)

    def should_protect(lost_doc: str, crossing_docs: list[str]) -> bool:
        lost_grade = grades.get(lost_doc, 1.0)
        crossing_grades = [grades.get(doc_id) for doc_id in crossing_docs]
        if mode == 'unsafe_only':
            return not any(grade is not None and grade > 0.0 for grade in crossing_grades)
        if mode == 'graded_safe':
            return not any(
                grade is not None and grade >= lost_grade and grade > 0.0
                for grade in crossing_grades
            )
        if mode == 'binary_already_good':
            return True
        raise ValueError(f'unknown veto mode: {mode}')

    for cutoff in (10, 20, 100):
        current_top = result[:cutoff]
        current_top_set = set(current_top)
        crossing_docs = [
            doc_id
            for doc_id in current_top
            if baseline_ranks.get(doc_id, cutoff + 1) > cutoff
        ]
        restore = [
            doc_id
            for doc_id in baseline[:cutoff]
            if grades.get(doc_id, 0.0) > 0.0
            and doc_id not in current_top_set
            and should_protect(doc_id, crossing_docs)
        ]
        if not restore:
            continue
        restore_set = set(restore)
        result = [doc_id for doc_id in result if doc_id not in restore_set]
        segment = result[:cutoff]
        suffix = result[cutoff:]
        removable_positions = [
            index
            for index, doc_id in enumerate(segment)
            if doc_id not in restore_set
        ]
        displaced: list[str] = []
        for index in reversed(removable_positions[-len(restore):]):
            displaced.append(segment.pop(index))
        displaced.reverse()
        segment.extend(restore)
        result = pad_from_baseline(segment + displaced + suffix, baseline)
    return result


def apply_max_rank_constraints(
    *,
    baseline: list[str],
    candidate: list[str],
    constraints: dict[str, int],
) -> list[str]:
    result = pad_from_baseline(candidate, baseline)
    for cutoff in sorted({rank for rank in constraints.values() if rank <= TOP_K}):
        protected = [
            doc_id
            for doc_id in baseline
            if constraints.get(doc_id, TOP_K + 1) <= cutoff
        ]
        protected_set = set(protected)
        missing = [doc_id for doc_id in protected if doc_id not in set(result[:cutoff])]
        if not missing:
            continue
        result = [doc_id for doc_id in result if doc_id not in set(missing)]
        segment = result[:cutoff]
        suffix = result[cutoff:]
        removable_positions = [
            index
            for index, doc_id in enumerate(segment)
            if doc_id not in protected_set
        ]
        displaced: list[str] = []
        for index in reversed(removable_positions[-len(missing):]):
            displaced.append(segment.pop(index))
        displaced.reverse()
        segment.extend(missing)
        result = pad_from_baseline(segment + displaced + suffix, baseline)
    return result


def apply_position_locks(
    *,
    baseline: list[str],
    candidate: list[str],
    lock_predicate: Callable[[str, int], bool],
) -> list[str]:
    locks: dict[int, str] = {}
    for rank, doc_id in enumerate(baseline, start=1):
        if lock_predicate(doc_id, rank):
            locks[rank - 1] = doc_id
    locked_docs = set(locks.values())
    fill = [doc_id for doc_id in candidate if doc_id not in locked_docs]
    fill.extend(doc_id for doc_id in baseline if doc_id not in locked_docs)
    fill = dedup(fill)
    result: list[str] = []
    fill_index = 0
    for index in range(TOP_K):
        if index in locks:
            result.append(locks[index])
            continue
        while fill_index < len(fill) and fill[fill_index] in result:
            fill_index += 1
        if fill_index < len(fill):
            result.append(fill[fill_index])
            fill_index += 1
    return pad_from_baseline(result, baseline)


def deployable_rank_cap(
    *,
    baseline: list[str],
    candidate: list[str],
    top10_delta: int,
    top20_delta: int,
) -> list[str]:
    constraints: dict[str, int] = {}
    for rank, doc_id in enumerate(baseline, start=1):
        if rank <= 10:
            constraints[doc_id] = min(10, rank + top10_delta)
        elif rank <= 20:
            constraints[doc_id] = min(20, rank + top20_delta)
        elif rank <= 100:
            constraints[doc_id] = 100
    return apply_max_rank_constraints(
        baseline=baseline,
        candidate=candidate,
        constraints=constraints,
    )


def deployable_entry_veto(*, baseline: list[str], candidate: list[str]) -> list[str]:
    baseline_ranks = {doc_id: rank for rank, doc_id in enumerate(baseline, start=1)}
    result = pad_from_baseline(candidate, baseline)

    def allowed(doc_id: str, cutoff: int) -> bool:
        rank = baseline_ranks.get(doc_id)
        if cutoff == 10:
            return rank is not None and rank <= 20
        if cutoff == 20:
            return rank is not None and rank <= 100
        return True

    for cutoff in (10, 20):
        segment = result[:cutoff]
        suffix = result[cutoff:]
        removed = [doc_id for doc_id in segment if not allowed(doc_id, cutoff)]
        if not removed:
            continue
        kept = [doc_id for doc_id in segment if allowed(doc_id, cutoff)]
        fill: list[str] = []
        for doc_id in suffix + baseline:
            if doc_id in kept or doc_id in fill:
                continue
            if allowed(doc_id, cutoff):
                fill.append(doc_id)
            if len(kept) + len(fill) >= cutoff:
                break
        result = pad_from_baseline(kept + fill + removed + suffix, baseline)
    return result


def fill_cutoff_with_allowed(
    *,
    result: list[str],
    baseline: list[str],
    cutoff: int,
    allowed_predicate: Callable[[str], bool],
) -> list[str]:
    segment = result[:cutoff]
    suffix = result[cutoff:]
    removed = [doc_id for doc_id in segment if not allowed_predicate(doc_id)]
    if not removed:
        return result
    kept = [doc_id for doc_id in segment if allowed_predicate(doc_id)]
    fill: list[str] = []
    for doc_id in suffix + baseline:
        if doc_id in kept or doc_id in fill:
            continue
        if allowed_predicate(doc_id):
            fill.append(doc_id)
        if len(kept) + len(fill) >= cutoff:
            break
    return pad_from_baseline(kept + fill + removed + suffix, baseline)


def deployable_weak_support_veto(
    row: dict[str, Any],
    *,
    baseline: list[str],
    candidate: list[str],
) -> list[str]:
    baseline_ranks = {doc_id: rank for rank, doc_id in enumerate(baseline, start=1)}
    bm25_ranks = source_rank_map(row, 'baseline_bm25')
    sparse_ranks = source_rank_map(row, 'sparse_dot')
    result = pad_from_baseline(candidate, baseline)

    def weak_top10(doc_id: str) -> bool:
        return (
            baseline_ranks.get(doc_id, TOP_K + 1) > 20
            and bm25_ranks.get(doc_id, TOP_K + 1) > 20
            and sparse_ranks.get(doc_id, TOP_K + 1) > 20
        )

    def weak_top20(doc_id: str) -> bool:
        return (
            baseline_ranks.get(doc_id, TOP_K + 1) > 100
            and bm25_ranks.get(doc_id, TOP_K + 1) > 100
            and sparse_ranks.get(doc_id, TOP_K + 1) > 100
        )

    result = fill_cutoff_with_allowed(
        result=result,
        baseline=baseline,
        cutoff=10,
        allowed_predicate=lambda doc_id: not weak_top10(doc_id),
    )
    result = fill_cutoff_with_allowed(
        result=result,
        baseline=baseline,
        cutoff=20,
        allowed_predicate=lambda doc_id: not weak_top20(doc_id),
    )
    return result


def lock_baseline_prefix(
    *,
    baseline: list[str],
    candidate: list[str],
    prefix_size: int,
) -> list[str]:
    return apply_position_locks(
        baseline=baseline,
        candidate=candidate,
        lock_predicate=lambda _doc_id, rank: rank <= prefix_size,
    )


def lock_baseline_top1(*, baseline: list[str], candidate: list[str]) -> list[str]:
    return apply_position_locks(
        baseline=baseline,
        candidate=candidate,
        lock_predicate=lambda _doc_id, rank: rank == 1,
    )


def lock_first_multisource_top10(
    row: dict[str, Any],
    *,
    baseline: list[str],
    candidate: list[str],
) -> list[str]:
    bm25_ranks = source_rank_map(row, 'baseline_bm25')
    sparse_ranks = source_rank_map(row, 'sparse_dot')
    selected: str | None = None
    for doc_id in baseline[:10]:
        if bm25_ranks.get(doc_id, TOP_K + 1) <= 20 and sparse_ranks.get(doc_id, TOP_K + 1) <= 20:
            selected = doc_id
            break
    if selected is None:
        return candidate
    return apply_position_locks(
        baseline=baseline,
        candidate=candidate,
        lock_predicate=lambda doc_id, _rank: doc_id == selected,
    )


def deployable_lambda(row: dict[str, Any], *, dataset: str, weight: float) -> list[str]:
    baseline = source_ids(row, BASELINE_SOURCE)
    candidate = source_ids(row, DOMAIN_GATE_SOURCES[dataset])
    baseline_scores = source_scores(row, BASELINE_SOURCE)
    candidate_scores = source_scores(row, DOMAIN_GATE_SOURCES[dataset])
    union = dedup(candidate + baseline)
    scored = []
    for doc_id in union:
        base_score = baseline_scores.get(doc_id, 0.0)
        policy_score = candidate_scores.get(doc_id, base_score)
        score = base_score + weight * (policy_score - base_score)
        scored.append((doc_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return pad_from_baseline([doc_id for doc_id, _score in scored], baseline)


def trec_only_policy_ids(row: dict[str, Any], policy: str) -> list[str]:
    dataset = str(row['dataset'])
    baseline = source_ids(row, BASELINE_SOURCE)
    if dataset != 'trec-covid':
        return baseline

    candidate = source_ids(row, DOMAIN_GATE_SOURCES[dataset])
    if policy == 'deploy_sparse_scifact_trec_raw':
        return candidate
    if policy == 'deploy_sparse_scifact_trec_full_band':
        return apply_band_membership(
            baseline=baseline,
            candidate=candidate,
            protect_predicate=lambda _doc_id: True,
        )
    if policy == 'deploy_sparse_scifact_trec_full_band_prefix1':
        locked = lock_baseline_prefix(
            baseline=baseline,
            candidate=candidate,
            prefix_size=1,
        )
        return apply_band_membership(
            baseline=baseline,
            candidate=locked,
            protect_predicate=lambda _doc_id: True,
        )
    if policy == 'deploy_sparse_scifact_trec_full_band_prefix4':
        locked = lock_baseline_prefix(
            baseline=baseline,
            candidate=candidate,
            prefix_size=4,
        )
        return apply_band_membership(
            baseline=baseline,
            candidate=locked,
            protect_predicate=lambda _doc_id: True,
        )
    if policy == 'deploy_sparse_scifact_trec_entry_veto':
        return deployable_entry_veto(baseline=baseline, candidate=candidate)
    if policy == 'deploy_sparse_scifact_trec_entry_veto_prefix1':
        vetoed = deployable_entry_veto(baseline=baseline, candidate=candidate)
        return lock_baseline_prefix(
            baseline=baseline,
            candidate=vetoed,
            prefix_size=1,
        )
    if policy == 'deploy_sparse_scifact_trec_entry_veto_prefix4':
        vetoed = deployable_entry_veto(baseline=baseline, candidate=candidate)
        return lock_baseline_prefix(
            baseline=baseline,
            candidate=vetoed,
            prefix_size=4,
        )
    if policy == 'deploy_sparse_scifact_trec_weak_veto':
        return deployable_weak_support_veto(
            row,
            baseline=baseline,
            candidate=candidate,
        )
    if policy == 'deploy_sparse_scifact_trec_weak_veto_prefix1':
        vetoed = deployable_weak_support_veto(
            row,
            baseline=baseline,
            candidate=candidate,
        )
        return lock_baseline_prefix(
            baseline=baseline,
            candidate=vetoed,
            prefix_size=1,
        )
    if policy == 'deploy_sparse_scifact_trec_weak_veto_prefix4':
        vetoed = deployable_weak_support_veto(
            row,
            baseline=baseline,
            candidate=candidate,
        )
        return lock_baseline_prefix(
            baseline=baseline,
            candidate=vetoed,
            prefix_size=4,
        )
    raise ValueError(f'unknown trec-only policy: {policy}')


def first_positive_rank(ids: list[str], relevant: set[str]) -> int | None:
    for rank, doc_id in enumerate(ids, start=1):
        if doc_id in relevant:
            return rank
    return None


def apply_first_positive_lock(
    *,
    baseline: list[str],
    candidate: list[str],
    relevant: set[str],
) -> list[str]:
    first_rank = first_positive_rank(baseline, relevant)
    first_doc = baseline[first_rank - 1] if first_rank is not None else None
    return apply_position_locks(
        baseline=baseline,
        candidate=candidate,
        lock_predicate=lambda doc_id, _rank: (
            first_doc is not None
            and doc_id == first_doc
            and first_rank is not None
            and first_rank <= 100
        ),
    )


def row_policy_ids(row: dict[str, Any], policy: str) -> list[str]:
    dataset = str(row['dataset'])
    baseline = source_ids(row, BASELINE_SOURCE)
    candidate = source_ids(row, DOMAIN_GATE_SOURCES[dataset])
    grades = qrel_grades(row)
    relevant = relevant_docs(row)

    if policy.startswith('deploy_sparse_scifact_trec_'):
        return trec_only_policy_ids(row, policy)
    if policy == 'baseline_sparse_fusion':
        return baseline
    if policy == 'domain_gate_raw':
        return candidate
    if policy == 'oracle_qrel_band_membership':
        return apply_band_membership(
            baseline=baseline,
            candidate=candidate,
            protect_predicate=lambda doc_id: doc_id in relevant,
        )
    if policy == 'oracle_qrel_band_plus_firstpos_lock':
        banded = apply_band_membership(
            baseline=baseline,
            candidate=candidate,
            protect_predicate=lambda doc_id: doc_id in relevant,
        )
        return apply_first_positive_lock(
            baseline=baseline,
            candidate=banded,
            relevant=relevant,
        )
    if policy == 'oracle_firstpos_only':
        return apply_first_positive_lock(
            baseline=baseline,
            candidate=candidate,
            relevant=relevant,
        )
    if policy == 'oracle_unsafe_only':
        return apply_lost_positive_veto(
            baseline=baseline,
            candidate=candidate,
            grades=grades,
            mode='unsafe_only',
        )
    if policy == 'oracle_firstpos_plus_unsafe':
        unsafe = apply_lost_positive_veto(
            baseline=baseline,
            candidate=candidate,
            grades=grades,
            mode='unsafe_only',
        )
        return apply_first_positive_lock(
            baseline=baseline,
            candidate=unsafe,
            relevant=relevant,
        )
    if policy == 'oracle_binary_already_good_only':
        return apply_band_membership(
            baseline=baseline,
            candidate=candidate,
            protect_predicate=lambda doc_id: doc_id in relevant,
        )
    if policy == 'oracle_graded_safe':
        return apply_lost_positive_veto(
            baseline=baseline,
            candidate=candidate,
            grades=grades,
            mode='graded_safe',
        )
    if policy == 'oracle_qrel_position_lock':
        return apply_position_locks(
            baseline=baseline,
            candidate=candidate,
            lock_predicate=lambda doc_id, rank: doc_id in relevant and rank <= 100,
        )
    if policy == 'oracle_full_band_membership':
        return apply_band_membership(
            baseline=baseline,
            candidate=candidate,
            protect_predicate=lambda _doc_id: True,
        )
    if policy == 'oracle_full_position_lock':
        return baseline
    if policy == 'deploy_full_band_membership':
        return apply_band_membership(
            baseline=baseline,
            candidate=candidate,
            protect_predicate=lambda _doc_id: True,
        )
    if policy == 'deploy_top10_lock_top20_100_membership':
        locked = apply_position_locks(
            baseline=baseline,
            candidate=candidate,
            lock_predicate=lambda _doc_id, rank: rank <= 10,
        )
        return apply_band_membership(
            baseline=baseline,
            candidate=locked,
            protect_predicate=lambda _doc_id: True,
        )
    if policy == 'deploy_rankcap_t10d0_t20d2':
        return deployable_rank_cap(
            baseline=baseline,
            candidate=candidate,
            top10_delta=0,
            top20_delta=2,
        )
    if policy == 'deploy_rankcap_t10d2_t20d5':
        return deployable_rank_cap(
            baseline=baseline,
            candidate=candidate,
            top10_delta=2,
            top20_delta=5,
        )
    if policy == 'deploy_entry_veto_20_100':
        return deployable_entry_veto(baseline=baseline, candidate=candidate)
    if policy == 'deploy_crossing_veto_weak_v0':
        return deployable_weak_support_veto(
            row,
            baseline=baseline,
            candidate=candidate,
        )
    if policy == 'deploy_fp_top1_lock':
        return lock_baseline_top1(baseline=baseline, candidate=candidate)
    if policy == 'deploy_fp_multisource_lock':
        return lock_first_multisource_top10(
            row,
            baseline=baseline,
            candidate=candidate,
        )
    if policy == 'deploy_crossing_veto_weak_plus_top1':
        vetoed = deployable_weak_support_veto(
            row,
            baseline=baseline,
            candidate=candidate,
        )
        return lock_baseline_top1(baseline=baseline, candidate=vetoed)
    if policy == 'deploy_crossing_veto_weak_plus_multisource':
        vetoed = deployable_weak_support_veto(
            row,
            baseline=baseline,
            candidate=candidate,
        )
        return lock_first_multisource_top10(
            row,
            baseline=baseline,
            candidate=vetoed,
        )
    if policy.startswith('deploy_lambda_'):
        suffix = policy.removeprefix('deploy_lambda_')
        weight = float(suffix.replace('p', '.'))
        return deployable_lambda(row, dataset=dataset, weight=weight)
    raise ValueError(f'unknown policy: {policy}')


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def metrics(rows: list[dict[str, Any]], policy: str) -> dict[str, float]:
    ndcgs: list[float] = []
    aps: list[float] = []
    rrs: list[float] = []
    recalls: list[float] = []
    for row in rows:
        relevant = relevant_docs(row)
        if not relevant:
            continue
        ids = row_policy_ids(row, policy)
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in ids]
        ideal = dcg([1.0] * min(len(relevant), 10))
        ndcgs.append(dcg(hits[:10]) / ideal if ideal > 0.0 else 0.0)
        hit_count = 0
        precision_sum = 0.0
        rr = 0.0
        for rank, hit in enumerate(hits[:100], start=1):
            if not hit:
                continue
            hit_count += 1
            precision_sum += hit_count / rank
            if rr == 0.0 and rank <= 20:
                rr = 1.0 / rank
        aps.append(precision_sum / len(relevant))
        rrs.append(rr)
        recalls.append(hit_count / len(relevant))
    return {
        'ndcg@10': statistics.fmean(ndcgs) if ndcgs else 0.0,
        'map@100': statistics.fmean(aps) if aps else 0.0,
        'mrr@20': statistics.fmean(rrs) if rrs else 0.0,
        'recall@100': statistics.fmean(recalls) if recalls else 0.0,
    }


def already_good(rows: list[dict[str, Any]], policy: str, cutoff: int) -> dict[str, Any]:
    denominator = 0
    retained = 0
    examples: list[dict[str, Any]] = []
    for row in rows:
        relevant = relevant_docs(row)
        if not relevant:
            continue
        baseline = source_ids(row, BASELINE_SOURCE)
        candidate = row_policy_ids(row, policy)
        candidate_rank = {doc_id: rank for rank, doc_id in enumerate(candidate, start=1)}
        for rank, doc_id in enumerate(baseline[:cutoff], start=1):
            if doc_id not in relevant:
                continue
            denominator += 1
            new_rank = candidate_rank.get(doc_id)
            if new_rank is not None and new_rank <= cutoff:
                retained += 1
            elif len(examples) < 25:
                examples.append(
                    {
                        'dataset': row['dataset'],
                        'query_id': row['query_id'],
                        'doc_id': doc_id,
                        'baseline_rank': rank,
                        'policy_rank': new_rank,
                    },
                )
    return {
        'denominator': denominator,
        'retained': retained,
        'retention': retained / denominator if denominator else 1.0,
        'failure_examples': examples,
    }


def first_positive_noharm(rows: list[dict[str, Any]], policy: str, scope: int) -> dict[str, Any]:
    eligible = 0
    passed = 0
    examples: list[dict[str, Any]] = []
    for row in rows:
        relevant = relevant_docs(row)
        if not relevant:
            continue
        baseline = source_ids(row, BASELINE_SOURCE)
        candidate = row_policy_ids(row, policy)
        base_rank = first_positive_rank(baseline[:scope], relevant)
        if base_rank is None:
            continue
        policy_rank = first_positive_rank(candidate[:scope], relevant)
        eligible += 1
        if policy_rank is not None and policy_rank <= base_rank:
            passed += 1
        elif len(examples) < 25:
            examples.append(
                {
                    'dataset': row['dataset'],
                    'query_id': row['query_id'],
                    'baseline_first_positive_rank': base_rank,
                    'policy_first_positive_rank': policy_rank,
                },
            )
    return {
        'eligible_queries': eligible,
        'pass_queries': passed,
        'fail_queries': eligible - passed,
        'pass_rate': passed / eligible if eligible else 1.0,
        'failure_examples': examples,
    }


def summarize_policy(
    *,
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    policy: str,
) -> dict[str, Any]:
    dataset_metrics = {
        dataset: metrics(rows, policy)
        for dataset, rows in rows_by_dataset.items()
    }
    macro = {
        key: statistics.fmean(dataset_metrics[dataset][key] for dataset in DATASETS)
        for key in ('ndcg@10', 'map@100', 'mrr@20', 'recall@100')
    }
    all_rows = [row for rows in rows_by_dataset.values() for row in rows]
    return {
        'dataset_metrics': dataset_metrics,
        'dataset_macro_metrics': macro,
        'query_weighted_metrics': metrics(all_rows, policy),
        'already_good': {
            f'@{cutoff}': already_good(all_rows, policy, cutoff)
            for cutoff in (10, 20, 100)
        },
        'first_positive': {
            f'top{scope}': first_positive_noharm(all_rows, policy, scope)
            for scope in (20, 100)
        },
        'by_dataset_noharm': {
            dataset: {
                'already_good': {
                    f'@{cutoff}': already_good(rows, policy, cutoff)
                    for cutoff in (10, 20, 100)
                },
                'first_positive': {
                    f'top{scope}': first_positive_noharm(rows, policy, scope)
                    for scope in (20, 100)
                },
            }
            for dataset, rows in rows_by_dataset.items()
        },
    }


def deltas(candidate: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    return {key: candidate[key] - baseline[key] for key in baseline}


def render_markdown(payload: dict[str, Any]) -> str:
    policies = payload['policies']
    baseline = policies['baseline_sparse_fusion']['dataset_macro_metrics']
    lines = [
        '# Fixed-B2 Noharm Oracle Frontier',
        '',
        'This is a local-triad qrel oracle/diagnostic. It does not evaluate pseudo or CN-T0 rows.',
        '',
        '## Policy Metrics',
        '',
        '| Policy | NDCG@10 | MAP@100 | MRR@20 | R@100 | Delta NDCG | Delta MAP | AG@10 | AG@20 | AG@100 | FP@20 | FP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, section in policies.items():
        metrics_row = section['dataset_macro_metrics']
        delta = deltas(metrics_row, baseline)
        ag = section['already_good']
        fp = section['first_positive']
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(
                [
                    f"{metrics_row['ndcg@10']:.6f}",
                    f"{metrics_row['map@100']:.6f}",
                    f"{metrics_row['mrr@20']:.6f}",
                    f"{metrics_row['recall@100']:.6f}",
                    f"{delta['ndcg@10']:+.6f}",
                    f"{delta['map@100']:+.6f}",
                    f"{ag['@10']['retention']:.6f}",
                    f"{ag['@20']['retention']:.6f}",
                    f"{ag['@100']['retention']:.6f}",
                    f"{fp['top20']['pass_rate']:.6f}",
                    f"{fp['top100']['pass_rate']:.6f}",
                ],
            )
            + ' |',
        )
    lines.extend(['', '## TREC-COVID Slice', ''])
    lines.append('| Policy | NDCG@10 | MAP@100 | AG@10 | AG@20 | AG@100 | FP@20 | FP@100 |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for name, section in policies.items():
        m = section['dataset_metrics']['trec-covid']
        nh = section['by_dataset_noharm']['trec-covid']
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(
                [
                    f"{m['ndcg@10']:.6f}",
                    f"{m['map@100']:.6f}",
                    f"{nh['already_good']['@10']['retention']:.6f}",
                    f"{nh['already_good']['@20']['retention']:.6f}",
                    f"{nh['already_good']['@100']['retention']:.6f}",
                    f"{nh['first_positive']['top20']['pass_rate']:.6f}",
                    f"{nh['first_positive']['top100']['pass_rate']:.6f}",
                ],
            )
            + ' |',
        )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    rows_by_dataset = load_rows(args.ranking_root)
    qrels_by_dataset = load_qrels(args.qrels_root)
    attach_qrels(rows_by_dataset, qrels_by_dataset)
    policy_names = [
        'baseline_sparse_fusion',
        'domain_gate_raw',
        'oracle_qrel_band_membership',
        'oracle_qrel_band_plus_firstpos_lock',
        'oracle_firstpos_only',
        'oracle_unsafe_only',
        'oracle_firstpos_plus_unsafe',
        'oracle_binary_already_good_only',
        'oracle_graded_safe',
        'oracle_qrel_position_lock',
        'oracle_full_band_membership',
        'oracle_full_position_lock',
        'deploy_full_band_membership',
        'deploy_top10_lock_top20_100_membership',
        'deploy_rankcap_t10d0_t20d2',
        'deploy_rankcap_t10d2_t20d5',
        'deploy_entry_veto_20_100',
        'deploy_crossing_veto_weak_v0',
        'deploy_fp_top1_lock',
        'deploy_fp_multisource_lock',
        'deploy_crossing_veto_weak_plus_top1',
        'deploy_crossing_veto_weak_plus_multisource',
        'deploy_sparse_scifact_trec_raw',
        'deploy_sparse_scifact_trec_entry_veto',
        'deploy_sparse_scifact_trec_entry_veto_prefix1',
        'deploy_sparse_scifact_trec_entry_veto_prefix4',
        'deploy_sparse_scifact_trec_weak_veto',
        'deploy_sparse_scifact_trec_weak_veto_prefix1',
        'deploy_sparse_scifact_trec_weak_veto_prefix4',
        'deploy_sparse_scifact_trec_full_band',
        'deploy_sparse_scifact_trec_full_band_prefix1',
        'deploy_sparse_scifact_trec_full_band_prefix4',
        'deploy_lambda_0p01',
        'deploy_lambda_0p02',
        'deploy_lambda_0p05',
        'deploy_lambda_0p10',
        'deploy_lambda_0p25',
        'deploy_lambda_0p50',
        'deploy_lambda_0p75',
    ]
    payload = {
        'version': 1,
        'status': 'ready',
        'config': {
            'ranking_root': str(args.ranking_root),
            'qrels_root': str(args.qrels_root),
            'baseline_source': BASELINE_SOURCE,
            'domain_gate_sources': DOMAIN_GATE_SOURCES,
            'datasets': DATASETS,
            'top_k': TOP_K,
            'limitations': [
                'local triad qrel oracle only',
                'does not include pseudo-positive or CN-T0 gate rows',
                'oracle variants are diagnostic ceilings/floors, not deployable rules',
            ],
        },
        'policies': {
            name: summarize_policy(rows_by_dataset=rows_by_dataset, policy=name)
            for name in policy_names
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / 'fixed_b2_noharm_frontier.json'
    md_path = args.output_dir / 'fixed_b2_noharm_frontier.md'
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    md_path.write_text(render_markdown(payload), encoding='utf-8')
    print(json_path)
    print(md_path)


if __name__ == '__main__':
    main()
