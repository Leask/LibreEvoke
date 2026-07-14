#!/usr/bin/env python3
"""Train and replay M738 query-internal atom ranker.

M737 showed that independent atom classifiers rank productive holdout atoms too
low.  M738 changes the learning problem to within-query pairwise ranking:
productive atoms should score above other candidate atoms from the same query.

The model is still shallow and auditable.  Native replay is used only after a
fixed top-k atom policy is selected.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_m734_teacher_interface as m734
import audit_m736_positive_enriched_bundle_replay as m736
import train_m733a_source_aware_fixed_delta_canary as m733a
import train_m735_conservative_utility as m735c


DEFAULT_INPUT_ROWS = Path(
    'runs/m736b_positive_enriched_atom_replay_v1/m735a_rows.jsonl',
)
DEFAULT_SELECTOR_JSON = Path(
    'runs/m736b_causal_signal_separability_v1/m735b_summary.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m738_query_internal_atom_ranker_v1')
DEFAULT_ROOT_JSON = Path('ii42-m738-query-internal-atom-ranker.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m738-query-internal-atom-ranker-report.md')
DEFAULT_ROOT_ROWS = Path('ii42-m738-query-internal-atom-ranker-rows.jsonl')

POLICIES = (
    'pairwise_top1',
    'pairwise_top2',
    'pairwise_damage_penalty_top1',
    'pairwise_damage_penalty_top2',
)

CORE_FEATURES = (
    'atom_abs_max',
    'atom_abs_mean',
    'atom_abs_sum_log',
    'atom_abs_vote_mean',
    'atom_abs_vote_sum',
    'atom_bm25_visible_share',
    'atom_boundary_abs_impact',
    'atom_boundary_atom',
    'atom_count_log',
    'atom_head_risk_score',
    'atom_in_query',
    'atom_negative_vote_share',
    'atom_opposite_sign_vote_sum',
    'atom_p1_visible_share',
    'atom_positive_vote_share',
    'atom_same_sign_vote_sum',
    'atom_score_weight_sum',
    'atom_support_alignment',
    'delta_scale',
    'fanout_proxy',
    'idf_proxy',
    'm734_risk_score',
    'policy_head_risk',
    'policy_source',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train and replay M738 query-internal atom ranker.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=m733a.DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=m733a.CANARY_DATASETS)
    parser.add_argument('--dense-root', type=Path, default=m733a.DEFAULT_DENSE_ROOT)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=m733a.DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--input-rows', type=Path, default=DEFAULT_INPUT_ROWS)
    parser.add_argument(
        '--selector-json',
        type=Path,
        default=DEFAULT_SELECTOR_JSON,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--output-rows', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--root-rows', type=Path, default=DEFAULT_ROOT_ROWS)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='sum')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=512)
    parser.add_argument('--selected-atom-count', type=int, default=8)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--delta-scale', type=float, default=0.005)
    parser.add_argument('--max-pairs-per-query', type=int, default=128)
    parser.add_argument('--policies', default=','.join(POLICIES))
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = mean(values)
    variance = mean([(value - center) ** 2 for value in values])
    return math.sqrt(max(variance, 0.0))


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def split_name(row: dict[str, Any]) -> str:
    return 'holdout' if bool(row['holdout']) else 'train'


def dedupe_query_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_atom: dict[int, dict[str, Any]] = {}
    for row in rows:
        atom_id = int(row['atom_id'])
        current = best_by_atom.get(atom_id)
        if current is None:
            best_by_atom[atom_id] = row
            continue
        left = (
            int(row['labels']['productive_atom']),
            int(row['labels']['safe_atom']),
            float(row['metric_delta']['recall_at_100']),
            float(row['metric_delta']['map_at_100']),
            -int(row['labels']['danger_atom']),
        )
        right = (
            int(current['labels']['productive_atom']),
            int(current['labels']['safe_atom']),
            float(current['metric_delta']['recall_at_100']),
            float(current['metric_delta']['map_at_100']),
            -int(current['labels']['danger_atom']),
        )
        if left > right:
            best_by_atom[atom_id] = row
    return list(best_by_atom.values())


def model_scores(
    row: dict[str, Any],
    models: dict[str, Any],
) -> dict[str, float]:
    safe = m735c.model_score(models['safe_atom']['model'], row['features'])
    productive = m735c.model_score(
        models['productive_atom']['model'],
        row['features'],
    )
    danger = m735c.model_score(models['danger_atom']['model'], row['features'])
    return {
        'danger_score': danger,
        'productive_score': productive,
        'safe_score': safe,
        'utility': productive + 0.25 * safe - danger,
    }


def base_features(
    row: dict[str, Any],
    *,
    models: dict[str, Any],
) -> dict[str, float]:
    features = {
        name: float(row.get('features', {}).get(name, 0.0))
        for name in CORE_FEATURES
    }
    features['atom_id_log'] = math.log1p(float(row['atom_id']))
    for name, value in model_scores(row, models).items():
        features[f'm735_{name}'] = float(value)
    return features


def enrich_query_features(
    rows: list[dict[str, Any]],
    *,
    models: dict[str, Any],
) -> list[dict[str, Any]]:
    base = [base_features(row, models=models) for row in rows]
    names = sorted({name for item in base for name in item})
    stats = {}
    for name in names:
        values = [float(item.get(name, 0.0)) for item in base]
        stats[name] = (mean(values), std(values))
    enriched = []
    for row, item in zip(rows, base, strict=True):
        values = dict(item)
        for name in names:
            avg, sigma = stats[name]
            raw = float(item.get(name, 0.0))
            values[f'rel_{name}'] = (raw - avg) / sigma if sigma > 0.0 else 0.0
        enriched.append({
            'features': values,
            'row': row,
        })
    return enriched


def feature_names(items: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted({
        name
        for item in items
        for name in item['features']
    }))


def vector(item: dict[str, Any], names: tuple[str, ...]) -> np.ndarray:
    return np.asarray([
        float(item['features'].get(name, 0.0))
        for name in names
    ], dtype=np.float64)


def build_pairwise_training(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    max_pairs_per_query: int,
    models: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], list[dict[str, Any]]]:
    all_items = []
    query_items = {}
    for key, rows in grouped.items():
        if not rows or bool(rows[0]['holdout']):
            continue
        deduped = dedupe_query_rows(rows)
        items = enrich_query_features(deduped, models=models)
        query_items[key] = items
        all_items.extend(items)
    names = feature_names(all_items)
    diffs = []
    labels = []
    pair_meta = []
    for key, items in query_items.items():
        positives = [
            item for item in items
            if item['row']['labels']['productive_atom']
        ]
        negatives = [
            item for item in items
            if not item['row']['labels']['productive_atom']
        ]
        negatives.sort(
            key=lambda item: (
                int(item['row']['labels']['danger_atom']),
                item['row']['metric_delta']['map_at_100'],
                item['row']['metric_delta']['recall_at_100'],
            ),
            reverse=True,
        )
        pair_count = 0
        for positive in positives:
            for negative in negatives:
                if pair_count >= max_pairs_per_query:
                    break
                pos_vec = vector(positive, names)
                neg_vec = vector(negative, names)
                diffs.append(pos_vec - neg_vec)
                labels.append(1)
                diffs.append(neg_vec - pos_vec)
                labels.append(0)
                pair_meta.append({
                    'negative_atom': int(negative['row']['atom_id']),
                    'positive_atom': int(positive['row']['atom_id']),
                    'query': key,
                })
                pair_count += 1
    if not diffs:
        raise RuntimeError('M738 requires at least one training pair')
    return (
        np.nan_to_num(np.vstack(diffs), neginf=-1.0e6, posinf=1.0e6),
        np.asarray(labels, dtype=np.int64),
        names,
        pair_meta,
    )


def train_ranker(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    args: argparse.Namespace,
    models: dict[str, Any],
) -> dict[str, Any]:
    x_pair, y_pair, names, pair_meta = build_pairwise_training(
        grouped,
        max_pairs_per_query=args.max_pairs_per_query,
        models=models,
    )
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_pair)
    classifier = LogisticRegression(
        C=0.5,
        max_iter=1000,
        random_state=738,
    )
    classifier.fit(x_scaled, y_pair)
    scores = classifier.predict_proba(x_scaled)[:, 1]
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    item_weights = classifier.coef_[0] / scale
    return {
        'feature_names': names,
        'item_weights': [float(value) for value in item_weights],
        'pair_auc': safe_auc(y_pair, scores),
        'pair_count': int(y_pair.shape[0]),
        'pair_meta_count': len(pair_meta),
        'positive_pair_count': int((y_pair == 1).sum()),
        'scaler_mean': [float(value) for value in scaler.mean_],
        'scaler_scale': [float(value) for value in scaler.scale_],
        'weights': [float(value) for value in classifier.coef_[0]],
    }


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def item_score(item: dict[str, Any], ranker: dict[str, Any]) -> float:
    values = vector(item, tuple(ranker['feature_names']))
    weights = np.asarray(ranker['item_weights'], dtype=np.float64)
    return float(np.dot(values, weights))


def policy_config(policy: str) -> tuple[int, float]:
    if policy == 'pairwise_top1':
        return 1, 0.0
    if policy == 'pairwise_top2':
        return 2, 0.0
    if policy == 'pairwise_damage_penalty_top1':
        return 1, 1.0
    if policy == 'pairwise_damage_penalty_top2':
        return 2, 1.0
    raise ValueError(f'unknown M738 policy: {policy}')


def atom_scores_for_query(
    rows: list[dict[str, Any]],
    *,
    models: dict[str, Any],
    ranker: dict[str, Any],
) -> list[dict[str, Any]]:
    deduped = dedupe_query_rows(rows)
    items = enrich_query_features(deduped, models=models)
    scored = []
    for item in items:
        row = item['row']
        scores = model_scores(row, models)
        rank_score = item_score(item, ranker)
        scored.append({
            'atom_id': int(row['atom_id']),
            'rank_score': rank_score,
            'scores': scores,
            'source_row': row,
        })
    return scored


def select_atoms(
    scored: list[dict[str, Any]],
    *,
    damage_penalty: float,
    top_k: int,
) -> list[int]:
    ranked = []
    for item in scored:
        final_score = (
            float(item['rank_score'])
            - damage_penalty * float(item['scores']['danger_score'])
        )
        ranked.append((final_score, item))
    ranked.sort(
        key=lambda pair: (
            -pair[0],
            -float(pair[1]['scores']['productive_score']),
            int(pair[1]['atom_id']),
        ),
    )
    return [int(item['atom_id']) for score, item in ranked[:top_k]]


def rank_audit(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    models: dict[str, Any],
    ranker: dict[str, Any],
) -> dict[str, Any]:
    split_ranks: dict[str, list[int]] = defaultdict(list)
    split_totals: dict[str, list[int]] = defaultdict(list)
    hit_at: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    positive_counts: dict[str, int] = defaultdict(int)
    for rows in grouped.values():
        split = split_name(rows[0])
        scored = atom_scores_for_query(rows, models=models, ranker=ranker)
        scored.sort(key=lambda item: -float(item['rank_score']))
        atom_to_rank = {
            int(item['atom_id']): idx
            for idx, item in enumerate(scored, start=1)
        }
        positives = {
            int(row['atom_id']) for row in dedupe_query_rows(rows)
            if row['labels']['productive_atom']
        }
        for atom_id in positives:
            rank = atom_to_rank.get(atom_id)
            if rank is None:
                continue
            split_ranks[split].append(rank)
            split_totals[split].append(len(scored))
            positive_counts[split] += 1
            for k in (1, 2, 3, 5):
                if rank <= k:
                    hit_at[split][k] += 1
    result = {}
    for split, ranks in split_ranks.items():
        count = max(1, positive_counts[split])
        result[split] = {
            'hit_at_1': hit_at[split][1] / count,
            'hit_at_2': hit_at[split][2] / count,
            'hit_at_3': hit_at[split][3] / count,
            'hit_at_5': hit_at[split][5] / count,
            'mean_rank': mean([float(rank) for rank in ranks]),
            'positive_atoms': positive_counts[split],
        }
    return result


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'rows': 0}
    summary: dict[str, Any] = {
        'bundle_safe_rows': sum(
            int(row['bundle_labels']['bundle_safe']) for row in rows
        ),
        'productive_bundle_rows': sum(
            int(row['bundle_labels']['productive_bundle']) for row in rows
        ),
        'rows': len(rows),
    }
    for key in m733a.METRIC_KEYS:
        summary[f'd_{key}'] = m733a.mean([
            float(row['metric_delta'][key]) for row in rows
        ])
    for key in (
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    ):
        summary[f'd_{key}'] = m733a.mean([
            float(row['dense_delta'][key]) for row in rows
        ])
    summary['bundle_safe_rate'] = summary['bundle_safe_rows'] / len(rows)
    summary['productive_bundle_rate'] = (
        summary['productive_bundle_rows'] / len(rows)
    )
    return summary


def strict_gate(summary: dict[str, Any]) -> bool:
    return (
        summary.get('rows', 0) > 0
        and summary.get('d_recall_at_100', 0.0) >= -1.0e-12
        and summary.get('d_map_at_100', 0.0) >= -1.0e-12
        and summary.get('d_ndcg_at_10', 0.0) >= -1.0e-6
        and summary.get('d_mrr_at_20', 0.0) >= -1.0e-6
        and summary.get('d_candidate_upper_bound', 0.0) >= -1.0e-12
        and summary.get('d_dense_overlap_at_100', 0.0) >= -1.0e-12
        and summary.get('d_dense_overlap_at_256', 0.0) >= -1.0e-6
    )


def grouped_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row in rows:
        surface = f"{row['policy']}_s{float(row['scale']):g}"
        grouped[surface]['full'].append(row)
        if row['holdout']:
            grouped[surface]['holdout'].append(row)
    return {
        surface: {
            split: summarize_rows(split_rows)
            for split, split_rows in by_split.items()
        }
        for surface, by_split in sorted(grouped.items())
    }


def replay_ranker(
    args: argparse.Namespace,
    *,
    evidence: dict[tuple[str, str], list[dict[str, Any]]],
    models: dict[str, Any],
    ranker: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    policies = m733a.parse_csv(args.policies)
    datasets = m733a.parse_csv(args.datasets)
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            m733a.ensure_eval_compat_args(args)
            eval_args = m733a.build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            queries = m733a.query_map_for_dataset(args, dataset)
            qrels = m733a.load_qrels(
                conn,
                schema=eval_args.base_schema,
                dataset=dataset,
            )
            query_ids = sorted({
                query_id
                for ds, query_id in evidence
                if ds == dataset and query_id in queries and query_id in qrels
            })
            if args.limit_queries > 0:
                query_ids = query_ids[:args.limit_queries]
            dense_rankings = m733a.load_dense_rankings(
                args.dense_root / dataset / 'dense_rankings.jsonl',
            )
            eval_args, doc_ord_map_table, contexts = m733a.load_query_contexts(
                conn,
                args=args,
                dataset=dataset,
                query_ids=query_ids,
                queries=queries,
            )
            for query_id in query_ids:
                key = dataset, query_id
                boundary, feature_rows, query, doc_atoms = contexts[query_id]
                atom_rows, source_stats = m736.collect_atom_rows(
                    args=args,
                    boundary=boundary,
                    doc_atoms=doc_atoms,
                    feature_rows=feature_rows,
                    query=query,
                )
                scored = atom_scores_for_query(
                    evidence[key],
                    models=models,
                    ranker=ranker,
                )
                dense_docs = dense_rankings.get(query_id, [])
                for policy in policies:
                    top_k, damage_penalty = policy_config(policy)
                    atom_ids = select_atoms(
                        scored,
                        damage_penalty=damage_penalty,
                        top_k=top_k,
                    )
                    selected = [
                        atom_rows[atom_id]
                        for atom_id in atom_ids
                        if atom_id in atom_rows
                    ]
                    if not selected or len(selected) != len(atom_ids):
                        continue
                    row = m734.evaluate_query_surface(
                        conn,
                        args=args,
                        dataset=dataset,
                        dense_docs=dense_docs,
                        doc_ord_map_table=doc_ord_map_table,
                        eval_args=eval_args,
                        feature_rows=feature_rows,
                        policy=policy,
                        qrels=qrels[query_id],
                        query=query,
                        query_id=query_id,
                        scale=args.delta_scale,
                        selected=selected,
                        source_stats=source_stats,
                    )
                    row['bundle_labels'] = m736.label_bundle(row)
                    row['m738_scores'] = {
                        'damage_penalty': damage_penalty,
                        'top_k': top_k,
                        'selected_atom_ids': atom_ids,
                    }
                    rows.append(row)
    return rows


def interpretation(payload: dict[str, Any]) -> str:
    for surface, by_split in payload['surfaces'].items():
        holdout = by_split.get('holdout', {})
        if (
            holdout.get('productive_bundle_rows', 0) > 0
            and strict_gate(holdout)
        ):
            return (
                f'M738 found a deployable holdout policy: {surface}. Expand '
                'the same fixed policy to a larger shared15 slice.'
            )
    if payload['rank_audit'].get('holdout', {}).get('hit_at_2', 0.0) > 0.0:
        return (
            'M738 improves query-internal productive atom ranking but no '
            'native replay policy clears the strict gate yet. Add stronger '
            'damage-aware ranking or richer within-query features.'
        )
    return (
        'M738 does not recover productive holdout atoms in top-k. The current '
        'feature surface is insufficient; redesign atom source features before '
        'deeper training.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M738 Query-Internal Atom Ranker',
        '',
        'M738 trains a within-query pairwise atom ranker from expanded M736B',
        'single-atom replay rows, then replays fixed top-k policies through',
        'the native unified-posting scorer.',
        '',
        '## Rank Audit',
        '',
        '| Split | Positive atoms | Mean rank | Hit@1 | Hit@2 | Hit@3 | Hit@5 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split in ('train', 'holdout'):
        row = payload['rank_audit'].get(split, {})
        lines.append(
            f"| `{split}` | {row.get('positive_atoms', 0)} | "
            f"{row.get('mean_rank', 0.0):.3f} | "
            f"{row.get('hit_at_1', 0.0):.6f} | "
            f"{row.get('hit_at_2', 0.0):.6f} | "
            f"{row.get('hit_at_3', 0.0):.6f} | "
            f"{row.get('hit_at_5', 0.0):.6f} |"
        )
    lines.extend([
        '',
        '## Native Replay Summary',
        '',
        '| Surface | Split | Rows | Productive | Safe | dRecall | dMAP | '
        'dNDCG | dMRR | dCUB | dO@100 | dO@256 | Gate |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ])
    for surface, by_split in payload['surfaces'].items():
        for split in ('full', 'holdout'):
            row = by_split.get(split)
            if not row:
                continue
            lines.append(
                f"| `{surface}` | `{split}` | {row['rows']} | "
                f"{row['productive_bundle_rate']:.6f} | "
                f"{row['bundle_safe_rate']:.6f} | "
                f"{row['d_recall_at_100']:+.6f} | "
                f"{row['d_map_at_100']:+.6f} | "
                f"{row['d_ndcg_at_10']:+.6f} | "
                f"{row['d_mrr_at_20']:+.6f} | "
                f"{row['d_candidate_upper_bound']:+.6f} | "
                f"{row['d_dense_overlap_at_100']:+.6f} | "
                f"{row['d_dense_overlap_at_256']:+.6f} | "
                f"{int(strict_gate(row))} |"
            )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    input_rows = iter_jsonl(args.input_rows)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in input_rows:
        grouped[group_key(row)].append(row)
    selector = json.loads(args.selector_json.read_text())
    models = selector['selected_models']
    missing = [
        label for label in ('safe_atom', 'productive_atom', 'danger_atom')
        if not models.get(label) or not models[label].get('model')
    ]
    if missing:
        missing_text = ','.join(missing)
        raise RuntimeError(
            'M738 requires selected M735B safe/productive/danger models; '
            f'missing: {missing_text}. Treat this as an upstream '
            'separability gate failure, not as a replayable policy.',
        )
    ranker = train_ranker(grouped, args=args, models=models)
    replay_rows = replay_ranker(
        args,
        evidence=grouped,
        models=models,
        ranker=ranker,
    )
    output_json = args.output_json or args.output_root / 'm738_summary.json'
    output_md = args.output_md or args.output_root / 'm738_report.md'
    output_rows = args.output_rows or args.output_root / 'm738_rows.jsonl'
    payload = {
        'config': {
            'delta_scale': args.delta_scale,
            'input_rows': str(args.input_rows),
            'max_pairs_per_query': args.max_pairs_per_query,
            'policies': m733a.parse_csv(args.policies),
            'selector_json': str(args.selector_json),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
            'root_rows': str(args.root_rows),
            'rows': str(output_rows),
        },
        'rank_audit': rank_audit(grouped, models=models, ranker=ranker),
        'ranker': ranker,
        'schema': 'm738_query_internal_atom_ranker_v1',
        'surfaces': grouped_summary(replay_rows),
    }
    payload['interpretation'] = interpretation(payload)
    write_jsonl(output_rows, replay_rows)
    write_jsonl(args.root_rows, replay_rows)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.root_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    render_markdown(args.root_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
