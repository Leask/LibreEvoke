#!/usr/bin/env python3
"""Train M739 query-internal utility atom ranker.

M738 found a canary signal but failed to expand because the productive-atom
classifier did not clear the broader separability gate.  M739 removes that
dependency: it trains pairwise atom order inside each query directly from
native replay deltas.

This is still a teacher/interface probe.  It does not change P1 generation.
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
import train_m738_query_internal_atom_ranker as m738


DEFAULT_INPUT_ROWS = Path('runs/m738b_shared8_atom_replay_v1/m735a_rows.jsonl')
DEFAULT_OUTPUT_ROOT = Path('runs/m739_query_internal_utility_ranker_v1')
DEFAULT_ROOT_JSON = Path('ii42-m739-query-internal-utility-ranker.json')
DEFAULT_ROOT_MD = Path(
    'docs/research-reports/m0700-m0799/'
    'ii42-m739-query-internal-utility-ranker-report.md'
)
DEFAULT_ROOT_ROWS = Path('ii42-m739-query-internal-utility-ranker-rows.jsonl')

POLICIES = (
    'utility_top1',
    'utility_risk_penalty_top1',
    'utility_top2',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M739 query-internal utility atom ranker.',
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
    parser.add_argument('--min-utility-gap', type=float, default=1.0e-8)
    parser.add_argument('--policies', default=','.join(POLICIES))
    return parser.parse_args()


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def split_name(row: dict[str, Any]) -> str:
    return 'holdout' if bool(row['holdout']) else 'train'


def dense_loss(row: dict[str, Any]) -> float:
    dense = row['dense_delta']
    metric = row['metric_delta']
    loss = 0.0
    loss += 4.0 * max(0.0, -float(dense['dense_overlap_at_100']))
    loss += 2.0 * max(0.0, -float(dense['dense_overlap_at_256']))
    loss += 4.0 * max(0.0, -float(metric['candidate_upper_bound']))
    return loss


def utility(row: dict[str, Any]) -> float:
    metric = row['metric_delta']
    dense = row['dense_delta']
    gain = (
        4.0 * float(metric['recall_at_100'])
        + 3.0 * float(metric['map_at_100'])
        + 2.0 * float(metric['ndcg_at_10'])
        + 2.0 * float(metric['mrr_at_20'])
        + 1.0 * float(metric['candidate_upper_bound'])
    )
    preserve = (
        0.25 * float(dense['dense_overlap_at_100'])
        + 0.10 * float(dense['dense_overlap_at_256'])
    )
    return gain + preserve - dense_loss(row)


def base_features(row: dict[str, Any]) -> dict[str, float]:
    raw = row.get('features', {})
    values = {
        name: float(raw.get(name, 0.0))
        for name in m738.CORE_FEATURES
    }
    values['atom_id_log'] = math.log1p(float(row['atom_id']))
    values['teacher_utility'] = 0.0
    values['teacher_dense_loss'] = 0.0
    return values


def enrich_query_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = [base_features(row) for row in rows]
    names = sorted({name for item in base for name in item})
    stats = {}
    for name in names:
        vals = [float(item.get(name, 0.0)) for item in base]
        stats[name] = (m738.mean(vals), m738.std(vals))
    enriched = []
    for row, item in zip(rows, base, strict=True):
        values = dict(item)
        values['teacher_utility'] = utility(row)
        values['teacher_dense_loss'] = dense_loss(row)
        for name in names:
            avg, sigma = stats[name]
            raw = float(item.get(name, 0.0))
            values[f'rel_{name}'] = (raw - avg) / sigma if sigma > 0.0 else 0.0
        enriched.append({'features': values, 'row': row})
    return enriched


def feature_names(items: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted({
        name
        for item in items
        for name in item['features']
        if not name.startswith('teacher_')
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
    min_gap: float,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    query_items = {}
    all_items = []
    for key, rows in grouped.items():
        if not rows or bool(rows[0]['holdout']):
            continue
        deduped = m738.dedupe_query_rows(rows)
        items = enrich_query_features(deduped)
        query_items[key] = items
        all_items.extend(items)
    names = feature_names(all_items)
    diffs = []
    labels = []
    for items in query_items.values():
        ranked = sorted(
            items,
            key=lambda item: float(item['features']['teacher_utility']),
            reverse=True,
        )
        pair_count = 0
        for i, better in enumerate(ranked):
            if pair_count >= max_pairs_per_query:
                break
            better_u = float(better['features']['teacher_utility'])
            for worse in ranked[i + 1:]:
                worse_u = float(worse['features']['teacher_utility'])
                if better_u - worse_u <= min_gap:
                    continue
                better_vec = vector(better, names)
                worse_vec = vector(worse, names)
                diffs.append(better_vec - worse_vec)
                labels.append(1)
                diffs.append(worse_vec - better_vec)
                labels.append(0)
                pair_count += 1
                if pair_count >= max_pairs_per_query:
                    break
    if not diffs:
        raise RuntimeError('M739 requires at least one utility pair')
    return (
        np.nan_to_num(np.vstack(diffs), neginf=-1.0e6, posinf=1.0e6),
        np.asarray(labels, dtype=np.int64),
        names,
    )


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def train_ranker(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    x_pair, y_pair, names = build_pairwise_training(
        grouped,
        max_pairs_per_query=args.max_pairs_per_query,
        min_gap=args.min_utility_gap,
    )
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_pair)
    classifier = LogisticRegression(
        C=0.5,
        max_iter=1000,
        random_state=739,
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
        'positive_pair_count': int((y_pair == 1).sum()),
        'scaler_mean': [float(value) for value in scaler.mean_],
        'scaler_scale': [float(value) for value in scaler.scale_],
        'weights': [float(value) for value in classifier.coef_[0]],
    }


def item_score(item: dict[str, Any], ranker: dict[str, Any]) -> float:
    values = vector(item, tuple(ranker['feature_names']))
    weights = np.asarray(ranker['item_weights'], dtype=np.float64)
    return float(np.dot(values, weights))


def risk_score(row: dict[str, Any]) -> float:
    features = row.get('features', {})
    return (
        float(features.get('m734_risk_score', 0.0))
        + float(features.get('atom_head_risk_score', 0.0))
        + float(features.get('atom_boundary_abs_impact', 0.0))
    )


def policy_config(policy: str) -> tuple[int, float]:
    if policy == 'utility_top1':
        return 1, 0.0
    if policy == 'utility_risk_penalty_top1':
        return 1, 1.0
    if policy == 'utility_top2':
        return 2, 0.0
    raise ValueError(f'unknown M739 policy: {policy}')


def atom_scores_for_query(
    rows: list[dict[str, Any]],
    *,
    ranker: dict[str, Any],
) -> list[dict[str, Any]]:
    deduped = m738.dedupe_query_rows(rows)
    items = enrich_query_features(deduped)
    scored = []
    for item in items:
        row = item['row']
        scored.append({
            'atom_id': int(row['atom_id']),
            'rank_score': item_score(item, ranker),
            'risk_score': risk_score(row),
            'source_row': row,
            'teacher_utility': utility(row),
        })
    return scored


def select_atoms(
    scored: list[dict[str, Any]],
    *,
    risk_penalty: float,
    top_k: int,
) -> list[int]:
    ranked = []
    for item in scored:
        final = float(item['rank_score']) - risk_penalty * float(item['risk_score'])
        ranked.append((final, item))
    ranked.sort(
        key=lambda pair: (
            -pair[0],
            -float(pair[1]['teacher_utility']),
            int(pair[1]['atom_id']),
        ),
    )
    return [int(item['atom_id']) for score, item in ranked[:top_k]]


def rank_audit(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    ranker: dict[str, Any],
) -> dict[str, Any]:
    split_ranks: dict[str, list[int]] = defaultdict(list)
    hit_at: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    positive_counts: dict[str, int] = defaultdict(int)
    utility_correlations: dict[str, list[float]] = defaultdict(list)
    for rows in grouped.values():
        split = split_name(rows[0])
        scored = atom_scores_for_query(rows, ranker=ranker)
        scored.sort(key=lambda item: -float(item['rank_score']))
        atom_to_rank = {
            int(item['atom_id']): idx
            for idx, item in enumerate(scored, start=1)
        }
        positives = {
            int(row['atom_id']) for row in m738.dedupe_query_rows(rows)
            if row['labels']['productive_atom']
        }
        for atom_id in positives:
            rank = atom_to_rank.get(atom_id)
            if rank is None:
                continue
            split_ranks[split].append(rank)
            positive_counts[split] += 1
            for k in (1, 2, 3, 5):
                if rank <= k:
                    hit_at[split][k] += 1
        if len(scored) >= 2:
            pred = np.asarray([float(item['rank_score']) for item in scored])
            truth = np.asarray([float(item['teacher_utility']) for item in scored])
            if np.std(pred) > 0.0 and np.std(truth) > 0.0:
                corr = float(np.corrcoef(pred, truth)[0, 1])
                utility_correlations[split].append(corr)
    result = {}
    for split, ranks in split_ranks.items():
        count = max(1, positive_counts[split])
        result[split] = {
            'hit_at_1': hit_at[split][1] / count,
            'hit_at_2': hit_at[split][2] / count,
            'hit_at_3': hit_at[split][3] / count,
            'hit_at_5': hit_at[split][5] / count,
            'mean_rank': m738.mean([float(rank) for rank in ranks]),
            'positive_atoms': positive_counts[split],
            'utility_corr': m738.mean(utility_correlations[split]),
        }
    return result


def replay_ranker(
    args: argparse.Namespace,
    *,
    evidence: dict[tuple[str, str], list[dict[str, Any]]],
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
                scored = atom_scores_for_query(evidence[key], ranker=ranker)
                dense_docs = dense_rankings.get(query_id, [])
                for policy in policies:
                    top_k, penalty = policy_config(policy)
                    atom_ids = select_atoms(
                        scored,
                        risk_penalty=penalty,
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
                    row['m739_scores'] = {
                        'risk_penalty': penalty,
                        'selected_atom_ids': atom_ids,
                        'top_k': top_k,
                    }
                    rows.append(row)
    return rows


def interpretation(payload: dict[str, Any]) -> str:
    for surface, by_split in payload['surfaces'].items():
        holdout = by_split.get('holdout', {})
        if (
            holdout.get('productive_bundle_rows', 0) > 0
            and m738.strict_gate(holdout)
        ):
            return (
                f'M739 found a gate-passing holdout policy: {surface}. '
                'Expand this fixed policy carefully before full shared15.'
            )
    if payload['rank_audit'].get('holdout', {}).get('utility_corr', 0.0) > 0:
        return (
            'M739 learned some query-internal utility ordering, but no native '
            'policy passed the strict gate. Redesign utility labels or add '
            'stronger preservation constraints before expanding.'
        )
    return (
        'M739 did not learn a deployable utility atom ordering. Stop this '
        'ranking interface and revisit teacher construction.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M739 Query-Internal Utility Ranker',
        '',
        'M739 removes the M735B productive selector dependency and trains a',
        'pairwise atom ranker directly from native replay utility deltas.',
        '',
        '## Rank Audit',
        '',
        '| Split | Positive atoms | Mean rank | Hit@1 | Hit@2 | Hit@3 | '
        'Hit@5 | Utility corr |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split in ('train', 'holdout'):
        row = payload['rank_audit'].get(split, {})
        lines.append(
            f"| `{split}` | {row.get('positive_atoms', 0)} | "
            f"{row.get('mean_rank', 0.0):.3f} | "
            f"{row.get('hit_at_1', 0.0):.6f} | "
            f"{row.get('hit_at_2', 0.0):.6f} | "
            f"{row.get('hit_at_3', 0.0):.6f} | "
            f"{row.get('hit_at_5', 0.0):.6f} | "
            f"{row.get('utility_corr', 0.0):.6f} |"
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
                f"{int(m738.strict_gate(row))} |"
            )
    lines.extend(['', '## Decision', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    input_rows = m738.iter_jsonl(args.input_rows)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in input_rows:
        grouped[group_key(row)].append(row)
    ranker = train_ranker(grouped, args=args)
    replay_rows = replay_ranker(args, evidence=grouped, ranker=ranker)
    output_json = args.output_json or args.output_root / 'm739_summary.json'
    output_md = args.output_md or args.output_root / 'm739_report.md'
    output_rows = args.output_rows or args.output_root / 'm739_rows.jsonl'
    payload = {
        'config': {
            'delta_scale': args.delta_scale,
            'input_rows': str(args.input_rows),
            'max_pairs_per_query': args.max_pairs_per_query,
            'min_utility_gap': args.min_utility_gap,
            'policies': m733a.parse_csv(args.policies),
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
        'rank_audit': rank_audit(grouped, ranker=ranker),
        'ranker': ranker,
        'schema': 'm739_query_internal_utility_ranker_v1',
        'surfaces': m738.grouped_summary(replay_rows),
    }
    payload['interpretation'] = interpretation(payload)
    m738.write_jsonl(output_rows, replay_rows)
    m738.write_jsonl(args.root_rows, replay_rows)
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
