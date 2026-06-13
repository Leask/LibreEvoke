#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence


METRIC_KEYS = (
    'recall@20',
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
)
TOKEN_RE = re.compile(r'[a-z0-9]+')


@dataclass(frozen=True)
class Profile:
    name: str
    bm25_weight: float
    bm25_candidate_limit: int
    mode: str = 'additive'


@dataclass(frozen=True)
class GateRule:
    name: str
    base_profile: str
    boost_profile: str
    overlap_k: int
    overlap_threshold: float
    bm25_gap_threshold: float
    sae_gap_threshold: float
    min_query_tokens: int
    max_query_tokens: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'C7 runtime-safe BM25+SAE fusion-policy search over existing '
            'M110 rankings.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--folds', type=int, default=5)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def dataset_from_query_id(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 4 and parts[0] == 'beir15':
        return parts[1]
    if len(parts) >= 4 and parts[0] in {'m39', 'm60'}:
        if parts[1] == 'm39-trec-covid-broad-neighborhood':
            return 'trec-covid'
        return parts[1]
    return 'unknown'


def fold_from_query_id(query_id: str, folds: int) -> int:
    digest = hashlib.sha1(query_id.encode('utf-8')).hexdigest()
    return int(digest[:8], 16) % max(1, folds)


def normalized(values: Sequence[Sequence[Any]]) -> dict[str, float]:
    if not values:
        return {}
    pairs = [(str(doc_id), float(score)) for doc_id, score in values]
    raw = [score for _doc_id, score in pairs]
    lo = min(raw)
    hi = max(raw)
    if abs(hi - lo) < 1.0e-8:
        return {doc_id: 1.0 for doc_id, _score in pairs}
    return {doc_id: (score - lo) / (hi - lo) for doc_id, score in pairs}


def score_fusion(
    sae: Sequence[Sequence[Any]],
    bm25: Sequence[Sequence[Any]],
    *,
    bm25_weight: float,
    bm25_candidate_limit: int,
    mode: str = 'additive',
    top_k: int,
) -> list[tuple[str, float]]:
    sae_scores = normalized(sae)
    bm25_scores = normalized(bm25[:bm25_candidate_limit])
    candidates = set(sae_scores)
    if bm25_candidate_limit > 0:
        candidates.update(bm25_scores)
    scores = {}
    for doc_id in candidates:
        sae_score = sae_scores.get(doc_id, 0.0)
        bm25_score = bm25_scores.get(doc_id, 0.0)
        if mode == 'additive':
            bm25_part = bm25_score
        elif mode == 'residual':
            bm25_part = bm25_score * max(0.0, 1.0 - sae_score)
        elif mode == 'excess':
            bm25_part = max(0.0, bm25_score - sae_score)
        else:
            raise ValueError(f'unsupported fusion mode: {mode}')
        scores[doc_id] = sae_score + bm25_weight * bm25_part
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
    *,
    ks: Sequence[int] = (10, 20, 100),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rel_count = max(1, len(relevant))
    for k in ks:
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k in (10, 20):
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics[f'mrr@{k}'] = rr
    top10 = list(ranked_doc_ids[:10])
    dcg = 0.0
    for index, doc_id in enumerate(top10, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    precision_sum = 0.0
    hits_so_far = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }


def token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text.lower()))


def top_gap(values: Sequence[Sequence[Any]]) -> float:
    scores = list(normalized(values).values())
    if len(scores) < 2:
        return 1.0
    first, second = sorted(scores, reverse=True)[:2]
    return first - second


def overlap_fraction(
    a: Sequence[Sequence[Any]],
    b: Sequence[Sequence[Any]],
    *,
    k: int,
) -> float:
    if k <= 0:
        return 0.0
    a_ids = {str(doc_id) for doc_id, _score in a[:k]}
    b_ids = {str(doc_id) for doc_id, _score in b[:k]}
    return len(a_ids & b_ids) / float(k)


def profile_rows(
    rows: Sequence[dict[str, Any]],
    profiles: Sequence[Profile],
    *,
    top_k: int,
) -> dict[str, list[dict[str, float]]]:
    output: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        for profile in profiles:
            ranking = score_fusion(
                row.get('sae') or [],
                row.get('bm25') or [],
                bm25_weight=profile.bm25_weight,
                bm25_candidate_limit=profile.bm25_candidate_limit,
                mode=profile.mode,
                top_k=top_k,
            )
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranking],
                relevant,
            )
            output[profile.name].append(metrics)
        for source in ('bm25', 'dense', 'sae', 'bm25_sae_score_fusion'):
            metrics = ranking_metrics(
                [str(doc_id) for doc_id, _score in row.get(source) or []],
                relevant,
            )
            output[source].append(metrics)
    return output


def metrics_by_dataset(
    rows: Sequence[dict[str, Any]],
    profiles: Sequence[Profile],
    *,
    top_k: int,
) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[dataset_from_query_id(str(row['query_id']))].append(row)
    return {
        dataset: {
            source: average(metrics)
            for source, metrics in profile_rows(
                subset,
                profiles,
                top_k=top_k,
            ).items()
        }
        for dataset, subset in sorted(grouped.items())
    }


def utility(metrics: dict[str, float]) -> float:
    # Recall is primary for the current blocker; ranking metrics break ties.
    return (
        4.0 * metrics.get('recall@100', 0.0)
        + 1.5 * metrics.get('recall@20', 0.0)
        + 1.0 * metrics.get('mrr@20', 0.0)
        + 1.0 * metrics.get('ndcg@10', 0.0)
        + 1.0 * metrics.get('map@100', 0.0)
    )


def build_rules(profiles: Sequence[Profile]) -> list[GateRule]:
    candidate_boosts = [profile.name for profile in profiles]
    rules = []
    for base in ('sae',):
        for boost in candidate_boosts:
            if boost == base:
                continue
            for overlap_k in (10, 20):
                for overlap_threshold in (0.0, 0.2, 0.4):
                    for bm25_gap in (0.0, 0.1, 0.25):
                        # Keep C7 low-cost and interpretable. SAE confidence
                        # should not gate BM25 admission until a fixed policy
                        # proves it is insufficient.
                        for sae_gap in (0.0,):
                            for min_tokens, max_tokens in (
                                (0, 10_000),
                                (0, 8),
                                (9, 24),
                                (25, 10_000),
                            ):
                                rules.append(
                                    GateRule(
                                        name=(
                                            f'{base}->{boost}:o{overlap_k}'
                                            f'>={overlap_threshold:g}:'
                                            f'b{bm25_gap:g}:s{sae_gap:g}:'
                                            f't{min_tokens}-{max_tokens}'
                                        ),
                                        base_profile=base,
                                        boost_profile=boost,
                                        overlap_k=overlap_k,
                                        overlap_threshold=overlap_threshold,
                                        bm25_gap_threshold=bm25_gap,
                                        sae_gap_threshold=sae_gap,
                                        min_query_tokens=min_tokens,
                                        max_query_tokens=max_tokens,
                                    ),
                                )
    return rules


def choose_profile(row: dict[str, Any], rule: GateRule) -> str:
    tokens = token_count(str(row.get('query_text') or ''))
    if tokens < rule.min_query_tokens or tokens > rule.max_query_tokens:
        return rule.base_profile
    overlap = overlap_fraction(
        row.get('bm25') or [],
        row.get('sae') or [],
        k=rule.overlap_k,
    )
    if overlap < rule.overlap_threshold:
        return rule.base_profile
    if top_gap(row.get('bm25') or []) < rule.bm25_gap_threshold:
        return rule.base_profile
    if top_gap(row.get('sae') or []) < rule.sae_gap_threshold:
        return rule.base_profile
    return rule.boost_profile


def profile_metric_by_query(
    rows: Sequence[dict[str, Any]],
    profiles: Sequence[Profile],
    *,
    top_k: int,
) -> dict[str, list[dict[str, float]]]:
    return profile_rows(rows, profiles, top_k=top_k)


def evaluate_rule(
    rows: Sequence[dict[str, Any]],
    profile_metrics: dict[str, list[dict[str, float]]],
    rule: GateRule,
) -> dict[str, float]:
    selected = []
    for index, row in enumerate(rows):
        source = choose_profile(row, rule)
        selected.append(profile_metrics[source][index])
    return average(selected)


def cross_validate_rules(
    rows: Sequence[dict[str, Any]],
    profiles: Sequence[Profile],
    *,
    folds: int,
    top_k: int,
) -> dict[str, Any]:
    profile_metrics = profile_metric_by_query(rows, profiles, top_k=top_k)
    rules = build_rules(profiles)
    fold_rows = [
        [i for i, row in enumerate(rows) if fold_from_query_id(str(row['query_id']), folds) == fold]
        for fold in range(folds)
    ]
    fold_results = []
    selected_metrics = []
    for fold, test_indices in enumerate(fold_rows):
        test_index_set = set(test_indices)
        train_indices = [
            index for index in range(len(rows))
            if index not in test_index_set
        ]
        train_rows = [rows[index] for index in train_indices]
        test_rows = [rows[index] for index in test_indices]
        train_profile_metrics = {
            source: [metrics[index] for index in train_indices]
            for source, metrics in profile_metrics.items()
        }
        test_profile_metrics = {
            source: [metrics[index] for index in test_indices]
            for source, metrics in profile_metrics.items()
        }
        best_rule = max(
            rules,
            key=lambda rule: utility(
                evaluate_rule(train_rows, train_profile_metrics, rule),
            ),
        )
        train_metrics = evaluate_rule(
            train_rows,
            train_profile_metrics,
            best_rule,
        )
        test_metrics = evaluate_rule(test_rows, test_profile_metrics, best_rule)
        selected_metrics.append(test_metrics)
        fold_results.append({
            'fold': fold,
            'rule': best_rule.name,
            'test_metrics': test_metrics,
            'test_queries': len(test_indices),
            'train_metrics': train_metrics,
            'train_queries': len(train_indices),
        })
    return {
        'folds': fold_results,
        'mean_test': average(selected_metrics),
    }


def oracle_metrics(
    profile_metrics: dict[str, list[dict[str, float]]],
    sources: Sequence[str],
    *,
    metric: str,
) -> dict[str, float]:
    if not sources:
        return {}
    rows = []
    count = len(profile_metrics[sources[0]])
    for index in range(count):
        best = max(
            sources,
            key=lambda source: profile_metrics[source][index].get(metric, 0.0),
        )
        rows.append(profile_metrics[best][index])
    return average(rows)


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def markdown_table(rows: Sequence[tuple[str, dict[str, float]]]) -> list[str]:
    lines = [
        '| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics in rows:
        lines.append(
            f"| `{name}` | {format_float(metrics.get('recall@20'))} | "
            f"{format_float(metrics.get('recall@100'))} | "
            f"{format_float(metrics.get('mrr@20'))} | "
            f"{format_float(metrics.get('ndcg@10'))} | "
            f"{format_float(metrics.get('map@100'))} |"
        )
    return lines


def build_report(payload: dict[str, Any]) -> str:
    overall = payload['overall']
    selected_sources = [
        'bm25',
        'dense',
        'sae',
        'bm25_sae_score_fusion',
        'rank_boost',
        'ndcg_boost',
        'recall_boost',
        'recall20_boost',
    ]
    rows = [(source, overall[source]) for source in selected_sources]
    lines = [
        '# M150 C7 Fusion Policy Diagnostic',
        '',
        'This report evaluates runtime-safe BM25+SAE fusion policies over C6 '
        'full-corpus rankings. It does not retrain the model.',
        '',
        '## Fixed Profiles',
        '',
        *markdown_table(rows),
        '',
        '## Cross-Validated Runtime Gate',
        '',
        *markdown_table([
            ('cv_runtime_gate', payload['cross_validation']['mean_test']),
        ]),
        '',
        '## Per-Query Oracle Upper Bounds',
        '',
        *markdown_table([
            (f'oracle_{metric}', values)
            for metric, values in payload['oracle'].items()
        ]),
        '',
        'Fold-selected rules:',
        '',
    ]
    for row in payload['cross_validation']['folds']:
        lines.append(
            f"- fold {row['fold']}: `{row['rule']}` "
            f"({row['test_queries']} test queries)"
        )
    lines.extend(['', '## By Dataset: Key Fixed Profiles', ''])
    dataset_rows = []
    for dataset, values in payload['by_dataset'].items():
        for source in ('dense', 'sae', 'bm25_sae_score_fusion', 'recall_boost', 'rank_boost'):
            dataset_rows.append((f'{dataset}/{source}', values[source]))
    lines.extend(markdown_table(dataset_rows))
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    rows = list(read_jsonl(args.rankings))
    profiles = [
        Profile('rank_boost', 0.05, 100),
        Profile('ndcg_boost', 0.1, 100),
        Profile('recall_boost', 0.2, 20),
        Profile('recall20_boost', 0.35, 10),
    ]
    overall = {
        source: average(metrics)
        for source, metrics in profile_rows(
            rows,
            profiles,
            top_k=args.top_k,
        ).items()
    }
    profile_metrics = profile_metric_by_query(rows, profiles, top_k=args.top_k)
    oracle_sources = [
        'sae',
        'rank_boost',
        'ndcg_boost',
        'recall_boost',
        'recall20_boost',
    ]
    oracle = {
        metric: oracle_metrics(
            profile_metrics,
            oracle_sources,
            metric=metric,
        )
        for metric in METRIC_KEYS
    }
    by_dataset = metrics_by_dataset(rows, profiles, top_k=args.top_k)
    cv = cross_validate_rules(
        rows,
        profiles,
        folds=args.folds,
        top_k=args.top_k,
    )
    payload = {
        'by_dataset': by_dataset,
        'config': {
            'folds': args.folds,
            'rankings': str(args.rankings),
            'top_k': args.top_k,
        },
        'cross_validation': cv,
        'overall': overall,
        'oracle': oracle,
        'profiles': [profile.__dict__ for profile in profiles],
        'query_count': len(rows),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm150_c7_fusion_policy.json', payload)
    (args.output_dir / 'm150_c7_fusion_policy.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'cv_mean_test': cv['mean_test'],
        'oracle_recall100': oracle['recall@100'],
        'oracle_map100': oracle['map@100'],
        'output_dir': str(args.output_dir),
        'query_count': len(rows),
        'selected_fixed': {
            key: overall[key]
            for key in ('sae', 'sae_primary', 'rank_boost', 'recall_boost')
            if key in overall
        },
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
