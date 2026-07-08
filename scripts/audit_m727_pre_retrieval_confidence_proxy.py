#!/usr/bin/env python3
"""Train a pre-retrieval proxy for M726 dense-safe movement.

M726 found a near-pass oracle gate using post-retrieval dense-overlap deltas.
M727 asks whether that oracle can be approximated from features available
before native retrieval.  The proxy is trained to predict dense-only oracle
labels, not qrels.  Qrels-derived metrics are used only for post-hoc reporting
from prior native replay outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m720_pair_interaction_native_replay as m720
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m719_pair_interaction_features import PAIR_FEATURE_NAMES
from evaluate_m722_p1p3_pair_interaction_retrieval_bridge import METRIC_NAMES
from evaluate_m722_p1p3_pair_interaction_retrieval_bridge import metric_delta
from evaluate_m722_p1p3_pair_interaction_retrieval_bridge import support_stats
from run_m674_native_bm25_rescue_sweep import DATASETS
from train_m717_risk_aware_target_set_selector import apply_selected_atoms


DEFAULT_OUTPUT_ROOT = Path('runs/m727_pre_retrieval_confidence_proxy_v1')
DEFAULT_ROOT = Path(
    'runs/m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1',
)
DEFAULT_QUERY_ATOMS_ROOT = Path(
    'runs/m608_p1p3_signed_dot_query_atoms_shared15_v1',
)
DEFAULT_DENSE_RANKING_ROOT = Path(
    'runs/m721_dense_teacher_top256_shared15_v1',
)
DEFAULT_TRAINING_ROWS = Path(
    'runs/m721_dense_boundary_training_rows_shared15_v1/'
    'm653_dense_boundary_training_rows.jsonl',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a pre-retrieval proxy for M726 oracle gates.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_TRAINING_ROWS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--dense-ranking-root', type=Path,
                        default=DEFAULT_DENSE_RANKING_ROOT)
    parser.add_argument('--replay-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--semantic-backend', choices=('model', 'postings', 'table'),
                        default='postings')
    parser.add_argument('--doc-atom-table-template',
                        default='ii42_p1p3.{suffix}_p1_a000_atoms')
    parser.add_argument('--index-regclass-template',
                        default='{base_schema}.docs_{suffix}_p1_a000_idx')
    parser.add_argument('--atom-postings-table-template', default='')
    parser.add_argument('--score-name', default='pair_hgb_rp1')
    parser.add_argument('--budget', type=int, default=64)
    parser.add_argument('--scale', type=float, default=0.005)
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
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(mean([(value - mu) ** 2 for value in values]))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def query_weight_map(query: Any) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(query.atom_ids, query.atom_impacts,
                                   strict=False)
    }


def movement_stats(source_query: Any, candidate_query: Any) -> dict[str, float]:
    source = query_weight_map(source_query)
    candidate = query_weight_map(candidate_query)
    atom_ids = set(source) | set(candidate)
    deltas = [candidate.get(atom_id, 0.0) - source.get(atom_id, 0.0)
              for atom_id in atom_ids]
    abs_deltas = [abs(value) for value in deltas]
    top_source = set(source_query.atom_ids[:32])
    top_candidate = set(candidate_query.atom_ids[:32])
    stats = support_stats(source_query, candidate_query)
    return {
        'added_atom_count': float(len(set(candidate) - set(source))),
        'atom_count_delta': float(len(candidate) - len(source)),
        'max_abs_delta': max(abs_deltas) if abs_deltas else 0.0,
        'mean_abs_delta': mean(abs_deltas),
        'movement_l2': math.sqrt(sum(value * value for value in deltas)),
        'removed_atom_count': float(len(set(source) - set(candidate))),
        'support_cosine': float(stats['query_support_cosine']),
        'support_recall': float(stats['query_support_recall']),
        'top32_added_count': float(len(top_candidate - top_source)),
        'top32_removed_count': float(len(top_source - top_candidate)),
    }


def score_stats(selected: list[dict[str, Any]], score_name: str) -> dict[str, float]:
    if not selected:
        return {
            'selector_score_max': 0.0,
            'selector_score_mean': 0.0,
            'selector_score_min': 0.0,
            'selector_score_std': 0.0,
            'selector_score_top_gap': 0.0,
        }
    scores = [float(row['scores'][score_name]) for row in selected]
    sorted_scores = sorted(scores, reverse=True)
    return {
        'selector_score_max': max(scores),
        'selector_score_mean': mean(scores),
        'selector_score_min': min(scores),
        'selector_score_std': stddev(scores),
        'selector_score_top_gap': (
            sorted_scores[0] - sorted_scores[1]
            if len(sorted_scores) > 1 else 0.0
        ),
    }


def selected_feature_stats(selected: list[dict[str, Any]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in (
        'pair_abs_delta',
        'pair_candidate_align',
        'pair_count_delta',
        'pair_net_impact',
        'pair_positive_share',
    ):
        values = [float(row['features'][name]) for row in selected]
        result[f'{name}_mean'] = mean(values)
        result[f'{name}_max'] = max(values) if values else 0.0
    for score_name in ('pair_hgb_rp0', 'pair_hgb_rp05', 'pair_hgb_rp1'):
        values = [float(row['scores'][score_name]) for row in selected]
        result[f'{score_name}_mean'] = mean(values)
        result[f'{score_name}_max'] = max(values) if values else 0.0
    return result


def variant_from_args(args: argparse.Namespace) -> m720.Variant:
    return m720.Variant(
        budget=args.budget,
        name=f'{args.score_name}_b{args.budget}_s{args.scale:g}',
        scale=args.scale,
        score_name=args.score_name,
    )


def select_records_with_features(
    *,
    entry: Any,
    records: list[dict[str, Any]],
    variant: m720.Variant,
) -> list[dict[str, Any]]:
    candidates = m720.candidate_by_atom(entry)
    ordered = sorted(
        records,
        key=lambda row: (
            -float(row['scores'][variant.score_name]),
            int(row['rank']),
            int(row['atom_id']),
        ),
    )
    selected = []
    seen = set()
    for row in ordered:
        atom_id = int(row['atom_id'])
        if atom_id in seen or atom_id not in candidates:
            continue
        selected_row = dict(candidates[atom_id])
        selected_row['features'] = row['features']
        selected_row['is_negative_only'] = bool(row['is_negative_only'])
        selected_row['is_target'] = bool(row['is_target'])
        selected_row['scores'] = row['scores']
        selected_row['selector_rank'] = int(row['rank'])
        selected_row['selector_score'] = float(
            row['scores'][variant.score_name],
        )
        selected.append(selected_row)
        seen.add(atom_id)
        if len(selected) >= variant.budget:
            break
    return selected


def build_feature_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    variant = variant_from_args(args)
    m720.patch_imported_eval_helpers()
    with psycopg.connect(args.dsn) as conn:
        entries = m720.collect_entries(conn, args)
        doc_atoms = m720.load_pair_doc_atoms(conn, args=args, entries=entries)
        records = m720.build_atom_records(
            args=args,
            doc_atoms_by_dataset=doc_atoms,
            entries=entries,
        )
        target_model, risk_model, training = m720.train_pair_models(records)
        m720.score_records(
            records=records,
            risk_model=risk_model,
            target_model=target_model,
        )
    records_by_entry, _ = m720.group_records_by_entry(records)
    rows = []
    for entry in entries:
        selected = select_records_with_features(
            entry=entry,
            records=records_by_entry[id(entry)],
            variant=variant,
        )
        candidate_query = apply_selected_atoms(
            max_query_atoms=args.max_query_atoms,
            query=entry.query,
            selected=selected,
            variant=variant,
        )
        selected_count = len(selected)
        selected_target = sum(int(row['is_target']) for row in selected)
        selected_negative = sum(
            int(row['is_negative_only']) for row in selected
        )
        features = {
            'negative_only_share': (
                selected_negative / float(selected_count)
                if selected_count else 0.0
            ),
            'selected_count': float(selected_count),
            'target_share': (
                selected_target / float(selected_count)
                if selected_count else 0.0
            ),
        }
        features.update(score_stats(selected, args.score_name))
        features.update(selected_feature_stats(selected))
        features.update(movement_stats(entry.query, candidate_query))
        rows.append({
            'dataset': entry.dataset,
            'features': features,
            'query_id': entry.query.query_id,
            'split': entry.split,
        })
    return rows, training


def rows_by_query(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['query_id']): row for row in rows}


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'query_count': len(rows),
    }
    for name in METRIC_NAMES:
        values = [
            row['metrics'].get(name)
            for row in rows
            if row['metrics'].get(name) is not None
        ]
        summary[name] = mean([float(value) for value in values])
    return summary


def macro_summary(datasets: dict[str, Any]) -> dict[str, Any]:
    rows = list(datasets.values())
    summary: dict[str, Any] = {
        'dataset_count': len(rows),
        'query_count': sum(int(row['query_count']) for row in rows),
    }
    for name in METRIC_NAMES:
        summary[name] = mean([float(row[name]) for row in rows])
    return summary


def oracle_label(delta: dict[str, float]) -> int:
    return int(
        delta['dense_overlap_at_100'] > 0.0
        and delta['dense_overlap_at_10'] >= 0.0
        and delta['dense_overlap_at_50'] >= 0.0
        and delta['dense_overlap_at_256'] >= 0.0
    )


def build_training_table(
    *,
    feature_rows: list[dict[str, Any]],
    replay_root: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    feature_by_key = {
        (row['dataset'], row['query_id']): row
        for row in feature_rows
    }
    rows = []
    for dataset_path in sorted((replay_root / 'datasets').glob('*.json')):
        dataset = dataset_path.stem
        replay = load_json(dataset_path)
        baseline = rows_by_query(replay['query_rows']['P1.3'])
        candidate = rows_by_query(replay['query_rows']['M721b'])
        for query_id, feature_row in [
            (qid, row)
            for (ds, qid), row in feature_by_key.items()
            if ds == dataset
        ]:
            if query_id not in baseline or query_id not in candidate:
                continue
            delta = metric_delta(
                candidate[query_id]['metrics'],
                baseline[query_id]['metrics'],
            )
            rows.append({
                'dataset': dataset,
                'delta': delta,
                'features': feature_row['features'],
                'label': oracle_label(delta),
                'query_id': query_id,
                'split': feature_row['split'],
            })
    feature_names = sorted(rows[0]['features']) if rows else []
    return rows, feature_names


def matrix(rows: list[dict[str, Any]], feature_names: list[str]) -> np.ndarray:
    return np.asarray([
        [float(row['features'][name]) for name in feature_names]
        for row in rows
    ], dtype=np.float64)


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(row['label']) for row in rows], dtype=np.int64)


def f_score(precision: float, recall: float, beta: float = 0.5) -> float:
    denom = beta * beta * precision + recall
    if denom <= 0.0:
        return 0.0
    return (1.0 + beta * beta) * precision * recall / denom


def choose_threshold(
    probabilities: np.ndarray,
    target: np.ndarray,
) -> tuple[float, dict[str, float]]:
    thresholds = sorted(set(float(value) for value in probabilities))
    best_threshold = 1.0
    best_row = {
        'f05': -1.0,
        'precision': 0.0,
        'recall': 0.0,
    }
    positives = int((target == 1).sum())
    for threshold in thresholds:
        pred = probabilities >= threshold
        tp = int(((pred == 1) & (target == 1)).sum())
        fp = int(((pred == 1) & (target == 0)).sum())
        precision = tp / float(tp + fp) if tp + fp else 0.0
        recall = tp / float(positives) if positives else 0.0
        score = f_score(precision, recall)
        if (
            score > best_row['f05']
            or (
                math.isclose(score, best_row['f05'])
                and precision > best_row['precision']
            )
        ):
            best_threshold = threshold
            best_row = {
                'f05': score,
                'precision': precision,
                'recall': recall,
            }
    return best_threshold, best_row


def train_proxy(
    rows: list[dict[str, Any]],
    feature_names: list[str],
) -> tuple[Any, dict[str, Any]]:
    train_rows = [row for row in rows if row['split'] == 'train']
    eval_rows = [row for row in rows if row['split'] != 'train']
    train_x = matrix(train_rows, feature_names)
    train_y = labels(train_rows)
    eval_x = matrix(eval_rows, feature_names)
    eval_y = labels(eval_rows)
    positive_weight = (
        int((train_y == 0).sum()) / float(max(1, int((train_y == 1).sum())))
    )
    sample_weight = np.where(train_y == 1, positive_weight, 1.0)
    model = HistGradientBoostingClassifier(
        l2_regularization=0.05,
        learning_rate=0.04,
        max_iter=80,
        max_leaf_nodes=11,
        random_state=7271,
    )
    model.fit(train_x, train_y, sample_weight=sample_weight)
    train_prob = model.predict_proba(train_x)[:, 1]
    eval_prob = model.predict_proba(eval_x)[:, 1] if len(eval_rows) else np.array([])
    threshold, threshold_meta = choose_threshold(train_prob, train_y)
    return model, {
        'eval_auc': safe_auc(eval_y, eval_prob) if len(eval_rows) else 0.0,
        'eval_positive_share': (
            int((eval_y == 1).sum()) / float(len(eval_y))
            if len(eval_y) else 0.0
        ),
        'feature_names': feature_names,
        'threshold': threshold,
        'threshold_meta': threshold_meta,
        'train_auc': safe_auc(train_y, train_prob),
        'train_positive_share': int((train_y == 1).sum()) / float(len(train_y)),
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
    }


def mix_rows(
    *,
    accept: set[tuple[str, str]],
    replay_root: Path,
) -> dict[str, Any]:
    datasets = {}
    meta = defaultdict(float)
    for dataset_path in sorted((replay_root / 'datasets').glob('*.json')):
        dataset = dataset_path.stem
        replay = load_json(dataset_path)
        baseline_rows = replay['query_rows']['P1.3']
        candidate_by_id = rows_by_query(replay['query_rows']['M721b'])
        mixed = []
        for baseline in baseline_rows:
            query_id = str(baseline['query_id'])
            use_candidate = (dataset, query_id) in accept
            mixed.append(
                candidate_by_id[query_id]
                if use_candidate and query_id in candidate_by_id
                else baseline
            )
            meta['accepted_queries'] += int(use_candidate)
            meta['query_count'] += 1
        datasets[dataset] = summarize_rows(mixed)
    macro = macro_summary(datasets)
    baseline_macro = load_json(replay_root / 'm722_summary.json')['macro']['P1.3']
    return {
        'accepted_share': (
            meta['accepted_queries'] / float(meta['query_count'])
            if meta['query_count'] else 0.0
        ),
        'delta_vs_p1': metric_delta(macro, baseline_macro),
        'macro': macro,
        'meta': dict(meta),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    feature_rows, generation_training = build_feature_rows(args)
    table_rows, feature_names = build_training_table(
        feature_rows=feature_rows,
        replay_root=args.replay_root,
    )
    model, training = train_proxy(table_rows, feature_names)
    probabilities = model.predict_proba(matrix(table_rows, feature_names))[:, 1]
    accept_proxy = {
        (row['dataset'], row['query_id'])
        for row, probability in zip(table_rows, probabilities, strict=False)
        if probability >= training['threshold']
    }
    accept_eval_proxy = {
        (row['dataset'], row['query_id'])
        for row, probability in zip(table_rows, probabilities, strict=False)
        if row['split'] != 'train' and probability >= training['threshold']
    }
    accept_oracle = {
        (row['dataset'], row['query_id'])
        for row in table_rows
        if row['label'] == 1
    }
    payload = {
        'config': {
            'budget': args.budget,
            'datasets': parse_csv(args.datasets),
            'feature_count': len(feature_names),
            'replay_root': str(args.replay_root),
            'scale': args.scale,
            'score_name': args.score_name,
            'training_rows': str(args.training_rows),
        },
        'feature_names': feature_names,
        'generation_training': generation_training,
        'gates': {
            'oracle_o100_dense_all_nonneg': mix_rows(
                accept=accept_oracle,
                replay_root=args.replay_root,
            ),
            'proxy_all': mix_rows(
                accept=accept_proxy,
                replay_root=args.replay_root,
            ),
            'proxy_eval_only': mix_rows(
                accept=accept_eval_proxy,
                replay_root=args.replay_root,
            ),
        },
        'schema': 'm727_pre_retrieval_confidence_proxy_v1',
        'training': training,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def strict_pass(delta: dict[str, float]) -> bool:
    return (
        delta['dense_overlap_at_100'] >= 0.0
        and delta['candidate_upper_bound'] >= 0.0
        and delta['recall_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= 0.0
        and delta['map_at_100'] >= 0.0
        and delta['mrr_at_20'] >= 0.0
    )


def interpret(payload: dict[str, Any]) -> str:
    proxy_delta = payload['gates']['proxy_eval_only']['delta_vs_p1']
    all_delta = payload['gates']['proxy_all']['delta_vs_p1']
    if strict_pass(proxy_delta):
        return (
            'M727 finds a held-out pre-retrieval proxy that passes the strict '
            'promotion gate.  Confirm this with a native replay driven by the '
            'proxy before promotion.'
        )
    if strict_pass(all_delta):
        return (
            'M727 finds an all-split proxy pass, but held-out eval-only replay '
            'does not pass.  Treat this as overfit diagnostic signal, not a '
            'promotion.'
        )
    return (
        'M727 does not find a deployable pre-retrieval proxy for the M726 '
        'oracle gate.  The pair-interaction route remains diagnostic only.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M727 Pre-Retrieval Confidence Proxy',
        '',
        'M727 trains a pre-retrieval model to approximate the M726 dense-only '
        'oracle gate.  The proxy target is dense-overlap safety, not qrels.',
        '',
        '## Training',
        '',
        f"- Train rows: {payload['training']['train_rows']}",
        f"- Eval rows: {payload['training']['eval_rows']}",
        f"- Train positive share: "
        f"{payload['training']['train_positive_share']:.6f}",
        f"- Eval positive share: "
        f"{payload['training']['eval_positive_share']:.6f}",
        f"- Train AUC: {payload['training']['train_auc']:.6f}",
        f"- Eval AUC: {payload['training']['eval_auc']:.6f}",
        f"- Threshold: {payload['training']['threshold']:.6f}",
        '',
        '## Gate Replay',
        '',
        '| Gate | Accepted | dNDCG@10 | dMAP@100 | dR@100 | dMRR@20 | '
        'dO@100 | dO@256 | dCUB | dSupport cos |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for gate_name, gate in payload['gates'].items():
        delta = gate['delta_vs_p1']
        lines.append(
            f"| `{gate_name}` | {gate['accepted_share']:.3f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{delta['dense_overlap_at_256']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} | "
            f"{delta['query_support_cosine']:+.6f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm727_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm727_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
