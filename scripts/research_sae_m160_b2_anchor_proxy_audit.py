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
TREC_POLICY_SOURCE = 'bm25_latent_bm25_raw_head_prune_0p01_score_fusion'
DATASETS = ('nfcorpus', 'scifact', 'trec-covid')
TOP_K = 100
DEFAULT_RANKING_ROOT = Path(
    '/home/huoju/leask/runs/bm25-latent-plan-experiments-v1/'
    'stage13_lt/b2_recall020_broad_step12000',
)
DEFAULT_QRELS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/'
    'all-test',
)
DEFAULT_ANCHOR_SURFACE = Path(
    '/home/huoju/leask/runs/_macro_reports/'
    'fixed_b2_trec_crossing_atom_features_20260617/'
    'fixed_b2_trec_anchor_candidate_atom_features.jsonl',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/_macro_reports/'
    'fixed_b2_trec_crossing_atom_features_20260617',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit deployable positive-anchor proxies on the fixed-b2 TREC-COVID '
            'atom-feature surface.'
        ),
    )
    parser.add_argument('--ranking-root', type=Path, default=DEFAULT_RANKING_ROOT)
    parser.add_argument('--qrels-root', type=Path, default=DEFAULT_QRELS_ROOT)
    parser.add_argument('--anchor-surface', type=Path, default=DEFAULT_ANCHOR_SURFACE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_rankings(root: Path) -> dict[str, list[dict[str, Any]]]:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for dataset in DATASETS:
        path = root / dataset / 'm160_latent_bm25_rankings.jsonl'
        rows = load_jsonl(path)
        for row in rows:
            row['dataset'] = dataset
        by_dataset[dataset] = rows
    return by_dataset


def load_qrels(root: Path) -> dict[str, dict[str, dict[str, float]]]:
    by_dataset: dict[str, dict[str, dict[str, float]]] = {}
    for dataset in DATASETS:
        raw = load_json(root / dataset / 'quality_qrels.json')
        by_dataset[dataset] = {
            str(query_id): {
                str(doc_id): float(grade)
                for doc_id, grade in doc_grades.items()
            }
            for query_id, doc_grades in raw.items()
        }
    return by_dataset


def source_ids(row: dict[str, Any], source: str) -> list[str]:
    return [str(doc_id) for doc_id, _score in row[source][:TOP_K]]


def relevant_docs(
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    dataset: str,
    query_id: str,
) -> set[str]:
    grades = qrels_by_dataset.get(dataset, {}).get(str(query_id), {})
    return {doc_id for doc_id, grade in grades.items() if grade > 0.0}


def qrel_grades(
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    dataset: str,
    query_id: str,
) -> dict[str, float]:
    return qrels_by_dataset.get(dataset, {}).get(str(query_id), {})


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
    if not locks:
        return pad_from_baseline(candidate, baseline)
    locked_docs = set(locks.values())
    fill = dedup(
        [doc_id for doc_id in candidate if doc_id not in locked_docs]
        + [doc_id for doc_id in baseline if doc_id not in locked_docs],
    )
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


def first_positive_rank(ids: list[str], relevant: set[str]) -> int | None:
    for rank, doc_id in enumerate(ids, start=1):
        if doc_id in relevant:
            return rank
    return None


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def ranking_metrics(
    rows: list[dict[str, Any]],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    policy_ids: Callable[[dict[str, Any]], list[str]],
) -> dict[str, float]:
    ndcgs: list[float] = []
    aps: list[float] = []
    rrs: list[float] = []
    recalls: list[float] = []
    for row in rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        relevant = relevant_docs(qrels_by_dataset, dataset, query_id)
        if not relevant:
            continue
        ids = policy_ids(row)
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


def already_good(
    rows: list[dict[str, Any]],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    policy_ids: Callable[[dict[str, Any]], list[str]],
    cutoff: int,
) -> dict[str, Any]:
    denominator = 0
    retained = 0
    for row in rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        relevant = relevant_docs(qrels_by_dataset, dataset, query_id)
        if not relevant:
            continue
        baseline = source_ids(row, BASELINE_SOURCE)
        candidate = policy_ids(row)
        candidate_rank = {doc_id: rank for rank, doc_id in enumerate(candidate, start=1)}
        for doc_id in baseline[:cutoff]:
            if doc_id not in relevant:
                continue
            denominator += 1
            new_rank = candidate_rank.get(doc_id)
            if new_rank is not None and new_rank <= cutoff:
                retained += 1
    return {
        'denominator': denominator,
        'retained': retained,
        'retention': retained / denominator if denominator else 1.0,
    }


def first_positive_noharm(
    rows: list[dict[str, Any]],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    policy_ids: Callable[[dict[str, Any]], list[str]],
    scope: int,
) -> dict[str, Any]:
    eligible = 0
    passed = 0
    for row in rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        relevant = relevant_docs(qrels_by_dataset, dataset, query_id)
        if not relevant:
            continue
        baseline = source_ids(row, BASELINE_SOURCE)
        candidate = policy_ids(row)
        base_rank = first_positive_rank(baseline[:scope], relevant)
        if base_rank is None:
            continue
        policy_rank = first_positive_rank(candidate[:scope], relevant)
        eligible += 1
        if policy_rank is not None and policy_rank <= base_rank:
            passed += 1
    return {
        'eligible_queries': eligible,
        'pass_queries': passed,
        'pass_rate': passed / eligible if eligible else 1.0,
    }


def feature_payload(row: dict[str, Any]) -> dict[str, Any]:
    return row['atom_features']


def latent_summary(row: dict[str, Any]) -> dict[str, Any]:
    return feature_payload(row)['latent_headprune_bm25']['summary']


def support_ranks(row: dict[str, Any]) -> dict[str, int | None]:
    return feature_payload(row)['support']['ranks']


def support_value(row: dict[str, Any], source: str) -> int:
    rank = support_ranks(row).get(source)
    return int(rank) if rank is not None else TOP_K + 1


def proxy_matches(proxy: str, row: dict[str, Any]) -> bool:
    baseline_rank = row.get('baseline_rank')
    if baseline_rank is None:
        return False
    rank = int(baseline_rank)
    if proxy == 'base10':
        return rank <= 10
    if proxy == 'base20':
        return rank <= 20
    if proxy == 'base100':
        return rank <= 100
    ms_count = int(feature_payload(row)['support']['multi_source_top50_count'])
    bm25_rank = support_value(row, 'baseline_bm25')
    sparse_rank = support_value(row, 'sparse_dot')
    summary = latent_summary(row)
    mid_share = float(summary['mid_abs_share'])
    entropy = float(summary['contribution_entropy'])
    top1_share = float(summary['top1_abs_share'])
    if proxy == 'ms2':
        return ms_count >= 2
    if proxy == 'ms1':
        return ms_count >= 1
    if proxy == 'sparse20':
        return sparse_rank <= 20
    if proxy == 'sparse50':
        return sparse_rank <= 50
    if proxy == 'sparse20_or_bm2520':
        return sparse_rank <= 20 or bm25_rank <= 20
    if proxy == 'sparse50_or_bm2550':
        return sparse_rank <= 50 or bm25_rank <= 50
    if proxy == 'ms1_mid20':
        return ms_count >= 1 and mid_share >= 0.20
    if proxy == 'ms1_entropy23':
        return ms_count >= 1 and entropy >= 2.30
    if proxy == 'ms1_top1lt30':
        return ms_count >= 1 and top1_share < 0.30
    if proxy == 'ms1_mid20_entropy23':
        return ms_count >= 1 and mid_share >= 0.20 and entropy >= 2.30
    raise ValueError(f'unknown proxy: {proxy}')


PROXIES = (
    'base10',
    'base20',
    'base100',
    'ms2',
    'ms1',
    'sparse20',
    'sparse50',
    'sparse20_or_bm2520',
    'sparse50_or_bm2550',
    'ms1_mid20',
    'ms1_entropy23',
    'ms1_top1lt30',
    'ms1_mid20_entropy23',
)


MODES = (
    'band',
    'band_prefix4',
    'band_fp_anchor',
)


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    index = (len(ordered) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return float(ordered[lower])
    frac = index - lower
    return float(ordered[lower] * (1.0 - frac) + ordered[upper] * frac)


def load_anchor_features(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    by_query: dict[str, dict[str, dict[str, Any]]] = {}
    for row in load_jsonl(path):
        by_query.setdefault(str(row['query_id']), {})[str(row['doc_id'])] = row
    return by_query


def anchor_set_for_row(
    row: dict[str, Any],
    anchor_features: dict[str, dict[str, dict[str, Any]]],
    proxy: str,
) -> set[str]:
    query_id = str(row['query_id'])
    features = anchor_features.get(query_id, {})
    baseline = source_ids(row, BASELINE_SOURCE)
    anchors: set[str] = set()
    for doc_id in baseline:
        feature_row = features.get(doc_id)
        if feature_row is None:
            if proxy == 'base10' and len(anchors) < 10:
                anchors.add(doc_id)
            elif proxy == 'base20' and len(anchors) < 20:
                anchors.add(doc_id)
            elif proxy == 'base100':
                anchors.add(doc_id)
            continue
        if proxy_matches(proxy, feature_row):
            anchors.add(doc_id)
    return anchors


def apply_anchor_policy(
    row: dict[str, Any],
    anchor_features: dict[str, dict[str, dict[str, Any]]],
    *,
    proxy: str,
    mode: str,
) -> list[str]:
    baseline = source_ids(row, BASELINE_SOURCE)
    candidate = source_ids(row, TREC_POLICY_SOURCE)
    anchors = anchor_set_for_row(row, anchor_features, proxy)
    result = apply_band_membership(
        baseline=baseline,
        candidate=candidate,
        protect_predicate=lambda doc_id: doc_id in anchors,
    )
    if mode == 'band':
        return result
    if mode == 'band_prefix4':
        locked = apply_position_locks(
            baseline=baseline,
            candidate=result,
            lock_predicate=lambda _doc_id, rank: rank <= 4,
        )
        return apply_band_membership(
            baseline=baseline,
            candidate=locked,
            protect_predicate=lambda doc_id: doc_id in anchors,
        )
    if mode == 'band_fp_anchor':
        selected: str | None = None
        for doc_id in baseline[:10]:
            if doc_id in anchors:
                selected = doc_id
                break
        if selected is None:
            return result
        locked = apply_position_locks(
            baseline=baseline,
            candidate=result,
            lock_predicate=lambda doc_id, _rank: doc_id == selected,
        )
        return apply_band_membership(
            baseline=baseline,
            candidate=locked,
            protect_predicate=lambda doc_id: doc_id in anchors,
        )
    raise ValueError(f'unknown mode: {mode}')


def anchor_recall_summary(
    rows: list[dict[str, Any]],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    anchor_features: dict[str, dict[str, dict[str, Any]]],
    proxy: str,
) -> dict[str, Any]:
    loads: list[int] = []
    positive_denominators = {10: 0, 20: 0, 100: 0}
    positive_hits = {10: 0, 20: 0, 100: 0}
    first_positive_denominator = 0
    first_positive_hits = 0
    for row in rows:
        query_id = str(row['query_id'])
        relevant = relevant_docs(qrels_by_dataset, 'trec-covid', query_id)
        baseline = source_ids(row, BASELINE_SOURCE)
        anchors = anchor_set_for_row(row, anchor_features, proxy)
        loads.append(sum(1 for doc_id in baseline if doc_id in anchors))
        for cutoff in (10, 20, 100):
            positives = [doc_id for doc_id in baseline[:cutoff] if doc_id in relevant]
            positive_denominators[cutoff] += len(positives)
            positive_hits[cutoff] += sum(1 for doc_id in positives if doc_id in anchors)
        first_rank = first_positive_rank(baseline[:100], relevant)
        if first_rank is not None:
            first_positive_denominator += 1
            if baseline[first_rank - 1] in anchors:
                first_positive_hits += 1
    return {
        'anchor_load_mean': statistics.fmean(loads) if loads else 0.0,
        'anchor_load_p95': percentile(loads, 0.95),
        'anchor_count_total': int(sum(loads)),
        'positive_recall': {
            f'@{cutoff}': (
                positive_hits[cutoff] / positive_denominators[cutoff]
                if positive_denominators[cutoff]
                else 1.0
            )
            for cutoff in (10, 20, 100)
        },
        'first_positive_recall': (
            first_positive_hits / first_positive_denominator
            if first_positive_denominator
            else 1.0
        ),
        'first_positive_denominator': first_positive_denominator,
    }


def separability_probe(
    rows: list[dict[str, Any]],
    anchor_features: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    feature_rows = [
        row
        for query_rows in anchor_features.values()
        for row in query_rows.values()
        if row.get('in_baseline_top100')
    ]
    positives = [row for row in feature_rows if row.get('is_qrel_positive')]
    positive_ids = {id(row) for row in positives}

    def rank_value(row: dict[str, Any], source: str) -> int:
        return support_value(row, source)

    def summary_value(row: dict[str, Any], key: str) -> float:
        return float(latent_summary(row)[key])

    def baseline_rank(row: dict[str, Any]) -> int:
        value = row.get('baseline_rank')
        return int(value) if value is not None else TOP_K + 1

    missed: dict[str, dict[str, Any]] = {}
    for name, predicate in {
        'ms1': lambda row: int(feature_payload(row)['support']['multi_source_top50_count']) >= 1,
        'ms2': lambda row: int(feature_payload(row)['support']['multi_source_top50_count']) >= 2,
    }.items():
        rows_missed = [row for row in positives if not predicate(row)]
        ranks = [baseline_rank(row) for row in rows_missed]
        statuses = sorted({str(row.get('qrel_status')) for row in rows_missed})
        missed[name] = {
            'count': len(rows_missed),
            'rank_min': min(ranks) if ranks else None,
            'rank_median': statistics.median(ranks) if ranks else None,
            'rank_p90': percentile(ranks, 0.90) if ranks else None,
            'rank_max': max(ranks) if ranks else None,
            'status_counts': {
                status: sum(1 for row in rows_missed if str(row.get('qrel_status')) == status)
                for status in statuses
            },
            'bm25_rank_le_100': sum(
                1
                for row in rows_missed
                if rank_value(row, 'baseline_bm25') <= 100
            ),
            'sparse_rank_le_100': sum(
                1
                for row in rows_missed
                if rank_value(row, 'sparse_dot') <= 100
            ),
            'latent_rank_le_100': sum(
                1
                for row in rows_missed
                if rank_value(row, 'latent_bm25_raw_head_prune_0p01') <= 100
            ),
        }

    base_predicates: list[tuple[str, Callable[[dict[str, Any]], bool]]] = []
    for cutoff in (10, 20, 30, 40, 50, 60, 80, 100):
        base_predicates.append((f'b{cutoff}', lambda row, cutoff=cutoff: baseline_rank(row) <= cutoff))
    for source, label in (
        ('baseline_bm25', 'bm25'),
        ('sparse_dot', 'sparse'),
        ('latent_bm25_raw_head_prune_0p01', 'latent'),
    ):
        for cutoff in (10, 20, 50, 100):
            base_predicates.append(
                (
                    f'{label}{cutoff}',
                    lambda row, source=source, cutoff=cutoff: rank_value(row, source) <= cutoff,
                ),
            )
    for count in (1, 2, 3):
        base_predicates.append(
            (
                f'ms{count}',
                lambda row, count=count: int(
                    feature_payload(row)['support']['multi_source_top50_count'],
                ) >= count,
            ),
        )
    for threshold in (0.10, 0.20, 0.30, 0.40):
        base_predicates.append(
            (
                f'mid{int(threshold * 100)}',
                lambda row, threshold=threshold: summary_value(row, 'mid_abs_share') >= threshold,
            ),
        )
    for threshold in (2.0, 2.3, 2.6, 3.0):
        label = str(threshold).replace('.', '')
        base_predicates.append(
            (
                f'ent{label}',
                lambda row, threshold=threshold: summary_value(row, 'contribution_entropy') >= threshold,
            ),
        )
    for threshold in (0.20, 0.30, 0.40, 0.50):
        base_predicates.append(
            (
                f'top1lt{int(threshold * 100)}',
                lambda row, threshold=threshold: summary_value(row, 'top1_abs_share') < threshold,
            ),
        )
    for threshold in (0.50, 1.0, 1.5, 2.0, 3.0):
        label = str(threshold).replace('.', '')
        base_predicates.append(
            (
                f'abs{label}',
                lambda row, threshold=threshold: summary_value(row, 'abs_contribution') >= threshold,
            ),
        )

    terms: list[tuple[str, set[int], int, int]] = []
    for name, predicate in base_predicates:
        selected = {id(row) for row in feature_rows if predicate(row)}
        positive_hits = len(selected & positive_ids)
        if positive_hits:
            terms.append((name, selected, positive_hits, len(selected)))
    for index, (name_a, predicate_a) in enumerate(base_predicates):
        for name_b, predicate_b in base_predicates[index + 1:]:
            selected = {
                id(row)
                for row in feature_rows
                if predicate_a(row) and predicate_b(row)
            }
            positive_hits = len(selected & positive_ids)
            if positive_hits:
                terms.append((f'{name_a}&{name_b}', selected, positive_hits, len(selected)))

    unique_terms: dict[frozenset[int], tuple[str, set[int], int, int]] = {}
    for name, selected, positive_hits, load in terms:
        key = frozenset(selected)
        old = unique_terms.get(key)
        if old is None or len(name) < len(old[0]):
            unique_terms[key] = (name, selected, positive_hits, load)
    terms = list(unique_terms.values())
    top_terms = sorted(terms, key=lambda item: (-item[2], item[3], item[0]))[:120]

    best_full_recall: dict[str, dict[str, Any] | None] = {}
    for size in (1, 2, 3):
        best: tuple[int, str] | None = None
        if size == 1:
            combos = ((term,) for term in top_terms)
        elif size == 2:
            combos = (
                (top_terms[i], top_terms[j])
                for i in range(len(top_terms))
                for j in range(i + 1, len(top_terms))
            )
        else:
            combos = (
                (top_terms[i], top_terms[j], top_terms[k])
                for i in range(len(top_terms))
                for j in range(i + 1, len(top_terms))
                for k in range(j + 1, len(top_terms))
            )
        for combo in combos:
            selected_union: set[int] = set()
            for _name, selected, _positive_hits, _load in combo:
                selected_union |= selected
            if not positive_ids <= selected_union:
                continue
            names = ' OR '.join(item[0] for item in combo)
            candidate = (len(selected_union), names)
            if best is None or candidate < best:
                best = candidate
        best_full_recall[str(size)] = (
            {
                'load': best[0],
                'load_mean_per_query': best[0] / max(1, len(rows)),
                'rule': best[1],
            }
            if best is not None
            else None
        )

    return {
        'query_count': len(rows),
        'baseline_top100_docs': len(feature_rows),
        'baseline_top100_positive_docs': len(positives),
        'missed_positive_stats': missed,
        'candidate_term_count': len(terms),
        'exact_best_full_positive_recall_over_top120_terms': best_full_recall,
        'note': (
            'Search terms include single feature predicates and pairwise conjunctions; '
            'the final rule is an OR of up to three such terms. This is diagnostic, '
            'not a deployable trained gate.'
        ),
    }


def policy_summary(
    *,
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    qrels_by_dataset: dict[str, dict[str, dict[str, float]]],
    trec_policy_ids: Callable[[dict[str, Any]], list[str]],
) -> dict[str, Any]:
    dataset_metrics: dict[str, dict[str, float]] = {}
    by_dataset_noharm: dict[str, Any] = {}
    for dataset, rows in rows_by_dataset.items():
        if dataset == 'trec-covid':
            ids_fn = trec_policy_ids
        else:
            ids_fn = lambda row: source_ids(row, BASELINE_SOURCE)
        dataset_metrics[dataset] = ranking_metrics(rows, qrels_by_dataset, ids_fn)
        by_dataset_noharm[dataset] = {
            'already_good': {
                f'@{cutoff}': already_good(rows, qrels_by_dataset, ids_fn, cutoff)
                for cutoff in (10, 20, 100)
            },
            'first_positive': {
                f'top{scope}': first_positive_noharm(rows, qrels_by_dataset, ids_fn, scope)
                for scope in (20, 100)
            },
        }
    macro = {
        metric: statistics.fmean(dataset_metrics[dataset][metric] for dataset in DATASETS)
        for metric in ('ndcg@10', 'map@100', 'mrr@20', 'recall@100')
    }
    all_rows = [row for rows in rows_by_dataset.values() for row in rows]

    def ids_fn_all(row: dict[str, Any]) -> list[str]:
        if str(row['dataset']) == 'trec-covid':
            return trec_policy_ids(row)
        return source_ids(row, BASELINE_SOURCE)

    return {
        'dataset_metrics': dataset_metrics,
        'dataset_macro_metrics': macro,
        'already_good': {
            f'@{cutoff}': already_good(all_rows, qrels_by_dataset, ids_fn_all, cutoff)
            for cutoff in (10, 20, 100)
        },
        'first_positive': {
            f'top{scope}': first_positive_noharm(all_rows, qrels_by_dataset, ids_fn_all, scope)
            for scope in (20, 100)
        },
        'by_dataset_noharm': by_dataset_noharm,
    }


def compact_row(name: str, section: dict[str, Any]) -> dict[str, Any]:
    macro = section['dataset_macro_metrics']
    trec = section['dataset_metrics']['trec-covid']
    ag = section['already_good']
    fp = section['first_positive']
    trec_nh = section['by_dataset_noharm']['trec-covid']
    return {
        'policy': name,
        'macro_ndcg@10': macro['ndcg@10'],
        'macro_map@100': macro['map@100'],
        'trec_ndcg@10': trec['ndcg@10'],
        'trec_map@100': trec['map@100'],
        'ag@10': ag['@10']['retention'],
        'ag@20': ag['@20']['retention'],
        'ag@100': ag['@100']['retention'],
        'fp@20': fp['top20']['pass_rate'],
        'fp@100': fp['top100']['pass_rate'],
        'trec_ag@10': trec_nh['already_good']['@10']['retention'],
        'trec_ag@20': trec_nh['already_good']['@20']['retention'],
        'trec_ag@100': trec_nh['already_good']['@100']['retention'],
        'trec_fp@20': trec_nh['first_positive']['top20']['pass_rate'],
        'trec_fp@100': trec_nh['first_positive']['top100']['pass_rate'],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# Fixed-B2 TREC Anchor Proxy Audit',
        '',
        'This is a local-triad qrel diagnostic. Scifact and nfcorpus use sparse fallback; only TREC-COVID is changed.',
        '',
        '## Baselines',
        '',
        '| Policy | Macro NDCG@10 | Macro MAP@100 | TREC NDCG@10 | TREC MAP@100 | AG@10 | AG@20 | AG@100 | FP@20 | FP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in ('baseline_sparse_fusion', 'trec_raw_latent'):
        row = compact_row(name, payload['baselines'][name])
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(
                [
                    f"{row['macro_ndcg@10']:.6f}",
                    f"{row['macro_map@100']:.6f}",
                    f"{row['trec_ndcg@10']:.6f}",
                    f"{row['trec_map@100']:.6f}",
                    f"{row['ag@10']:.6f}",
                    f"{row['ag@20']:.6f}",
                    f"{row['ag@100']:.6f}",
                    f"{row['fp@20']:.6f}",
                    f"{row['fp@100']:.6f}",
                ],
            )
            + ' |',
        )

    lines.extend([
        '',
        '## Anchor Load And Recall',
        '',
        '| Proxy | Load Mean | Load P95 | Pos Recall@10 | Pos Recall@20 | Pos Recall@100 | First-Positive Recall |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for proxy in PROXIES:
        row = payload['anchor_recall'][proxy]
        lines.append(
            '| '
            + proxy
            + ' | '
            + ' | '.join(
                [
                    f"{row['anchor_load_mean']:.1f}",
                    f"{row['anchor_load_p95']:.1f}",
                    f"{row['positive_recall']['@10']:.3f}",
                    f"{row['positive_recall']['@20']:.3f}",
                    f"{row['positive_recall']['@100']:.3f}",
                    f"{row['first_positive_recall']:.3f}",
                ],
            )
            + ' |',
        )

    lines.extend([
        '',
        '## Policy Frontier',
        '',
        '| Policy | Macro NDCG@10 | Macro MAP@100 | TREC NDCG@10 | TREC MAP@100 | AG@10 | AG@20 | AG@100 | FP@20 | FP@100 | Hard Pass |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for item in payload['policy_frontier']:
        lines.append(
            '| '
            + item['policy']
            + ' | '
            + ' | '.join(
                [
                    f"{item['macro_ndcg@10']:.6f}",
                    f"{item['macro_map@100']:.6f}",
                    f"{item['trec_ndcg@10']:.6f}",
                    f"{item['trec_map@100']:.6f}",
                    f"{item['ag@10']:.6f}",
                    f"{item['ag@20']:.6f}",
                    f"{item['ag@100']:.6f}",
                    f"{item['fp@20']:.6f}",
                    f"{item['fp@100']:.6f}",
                    'yes' if item['hard_pass'] else 'no',
                ],
            )
            + ' |',
        )

    probe = payload['separability_probe']
    lines.extend([
        '',
        '## Separability Probe',
        '',
        f"- `baseline_top100_docs`: `{probe['baseline_top100_docs']}`",
        f"- `baseline_top100_positive_docs`: `{probe['baseline_top100_positive_docs']}`",
        f"- `candidate_term_count`: `{probe['candidate_term_count']}`",
        '',
        '| Missed By | Count | Rank Min | Rank Median | Rank P90 | Rank Max | Grade1 | Grade2 | BM25<=100 | Sparse<=100 | Latent<=100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, stats in probe['missed_positive_stats'].items():
        status_counts = stats['status_counts']
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(
                [
                    str(stats['count']),
                    str(stats['rank_min']),
                    f"{stats['rank_median']:.1f}" if stats['rank_median'] is not None else 'n/a',
                    f"{stats['rank_p90']:.1f}" if stats['rank_p90'] is not None else 'n/a',
                    str(stats['rank_max']),
                    str(status_counts.get('qrel_grade1', 0)),
                    str(status_counts.get('qrel_grade2', 0)),
                    str(stats['bm25_rank_le_100']),
                    str(stats['sparse_rank_le_100']),
                    str(stats['latent_rank_le_100']),
                ],
            )
            + ' |',
        )
    lines.extend([
        '',
        '| OR Terms | Best Full-Recall Load | Mean Load / Query | Rule |',
        '| ---: | ---: | ---: | --- |',
    ])
    for size, result in probe['exact_best_full_positive_recall_over_top120_terms'].items():
        if result is None:
            lines.append(f'| {size} | n/a | n/a | n/a |')
            continue
        lines.append(
            f"| {size} | {result['load']} | {result['load_mean_per_query']:.1f} | `{result['rule']}` |",
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Full TREC raw latent lift is large but unsafe on binary AG/FP.',
        '- Base100-style full-band protection can pass AG but collapses most lift and still needs a first-position guard.',
        '- Multi-source and atom-share proxies are useful diagnostics, but no simple proxy in this sweep reaches hard pass with useful lift.',
        '- Next rule needs richer crossing-level veto / learned positive-anchor proxy, or a formal graded-safe gate discussion for TREC-COVID.',
    ])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_dataset = load_rankings(args.ranking_root)
    qrels_by_dataset = load_qrels(args.qrels_root)
    anchor_features = load_anchor_features(args.anchor_surface)
    trec_rows = rows_by_dataset['trec-covid']

    baseline_summary = policy_summary(
        rows_by_dataset=rows_by_dataset,
        qrels_by_dataset=qrels_by_dataset,
        trec_policy_ids=lambda row: source_ids(row, BASELINE_SOURCE),
    )
    raw_summary = policy_summary(
        rows_by_dataset=rows_by_dataset,
        qrels_by_dataset=qrels_by_dataset,
        trec_policy_ids=lambda row: source_ids(row, TREC_POLICY_SOURCE),
    )

    anchor_recall = {
        proxy: anchor_recall_summary(
            trec_rows,
            qrels_by_dataset,
            anchor_features,
            proxy,
        )
        for proxy in PROXIES
    }
    separability = separability_probe(trec_rows, anchor_features)

    policies: dict[str, dict[str, Any]] = {}
    policy_frontier: list[dict[str, Any]] = []
    for proxy in PROXIES:
        for mode in MODES:
            name = f'{proxy}_{mode}'
            summary = policy_summary(
                rows_by_dataset=rows_by_dataset,
                qrels_by_dataset=qrels_by_dataset,
                trec_policy_ids=lambda row, proxy=proxy, mode=mode: apply_anchor_policy(
                    row,
                    anchor_features,
                    proxy=proxy,
                    mode=mode,
                ),
            )
            policies[name] = summary
            compact = compact_row(name, summary)
            compact['hard_pass'] = (
                compact['ag@10'] == 1.0
                and compact['ag@20'] == 1.0
                and compact['ag@100'] == 1.0
                and compact['fp@20'] == 1.0
                and compact['fp@100'] == 1.0
            )
            policy_frontier.append(compact)

    policy_frontier.sort(
        key=lambda row: (
            not row['hard_pass'],
            -row['macro_ndcg@10'],
            -row['macro_map@100'],
            row['policy'],
        ),
    )

    payload = {
        'version': 1,
        'status': 'ready',
        'config': {
            'ranking_root': str(args.ranking_root),
            'qrels_root': str(args.qrels_root),
            'anchor_surface': str(args.anchor_surface),
            'baseline_source': BASELINE_SOURCE,
            'trec_policy_source': TREC_POLICY_SOURCE,
            'datasets': DATASETS,
            'proxies': PROXIES,
            'modes': MODES,
        },
        'baselines': {
            'baseline_sparse_fusion': baseline_summary,
            'trec_raw_latent': raw_summary,
        },
        'anchor_recall': anchor_recall,
        'separability_probe': separability,
        'policies': policies,
        'policy_frontier': policy_frontier,
    }

    json_path = args.output_dir / 'fixed_b2_trec_anchor_proxy_audit.json'
    md_path = args.output_dir / 'fixed_b2_trec_anchor_proxy_audit.md'
    write_json(json_path, payload)
    md_path.write_text(render_markdown(payload), encoding='utf-8')
    print(json_path)
    print(md_path)


if __name__ == '__main__':
    main()
