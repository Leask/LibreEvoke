#!/usr/bin/env python3
"""Replay M736 positive-enriched atom bundles through the native scorer.

M735 showed atom-level causal signal, but productive holdout atoms were too
sparse for a conservative selector.  M736A increases teacher density before any
deep training: it builds small atom bundles from M735 evidence and replays the
bundle itself through the existing native unified-posting scorer.

Two surfaces are intentionally separated:

* oracle_productive_bundle uses M735 labels to test whether productive bundle
  teachers exist at all.  This is not deployable.
* model_productive_bundle uses only M735B model scores to test whether the
  current deployable features can recover those bundles.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_m734_teacher_interface as m734
import audit_m735_causal_atom_replay as m735a
import train_m733a_source_aware_fixed_delta_canary as m733a
import train_m735_conservative_utility as m735c


DEFAULT_INPUT_ROWS = Path('runs/m735a_causal_atom_replay_v1/m735a_rows.jsonl')
DEFAULT_SELECTOR_JSON = Path(
    'runs/m735b_causal_signal_separability_v1/m735b_summary.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m736a_positive_enriched_bundle_replay_v1')
DEFAULT_ROOT_JSON = Path(
    'ii42-m736a-positive-enriched-bundle-replay.json',
)
DEFAULT_ROOT_MD = Path(
    'docs/research-reports/m0700-m0799/ii42-m736a-positive-enriched-bundle-replay-report.md',
)
DEFAULT_ROOT_ROWS = Path(
    'ii42-m736a-positive-enriched-bundle-replay-rows.jsonl',
)

POLICIES = (
    'oracle_productive_bundle',
    'oracle_productive_plus_safe_bundle',
    'model_productive_bundle',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M736 positive-enriched atom bundles.',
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
    parser.add_argument('--policies', default=','.join(POLICIES))
    parser.add_argument('--delta-scale', type=float, default=0.005)
    parser.add_argument('--max-bundle-atoms', type=int, default=2)
    parser.add_argument('--model-safe-floor', type=float, default=0.5)
    parser.add_argument('--model-danger-ceiling', type=float, default=0.5)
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


def copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def evidence_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def group_evidence(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[evidence_key(row)].append(row)
    return grouped


def retrieval_gain_score(row: dict[str, Any]) -> float:
    delta = row['metric_delta']
    return (
        float(delta['recall_at_100']) * 4.0
        + float(delta['map_at_100']) * 2.0
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
    )


def dense_loss_score(row: dict[str, Any]) -> float:
    dense = row['dense_delta']
    metric = row['metric_delta']
    losses = [
        min(0.0, float(dense['dense_overlap_at_100'])),
        min(0.0, float(dense['dense_overlap_at_256'])),
        min(0.0, float(metric['candidate_upper_bound'])),
    ]
    return -sum(losses)


def dedupe_best_evidence(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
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
            retrieval_gain_score(row),
            -dense_loss_score(row),
        )
        right = (
            int(current['labels']['productive_atom']),
            int(current['labels']['safe_atom']),
            retrieval_gain_score(current),
            -dense_loss_score(current),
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


def propose_bundle(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    models: dict[str, Any],
    policy: str,
) -> tuple[list[int], dict[str, Any]]:
    rows = dedupe_best_evidence(rows)
    if policy == 'oracle_productive_bundle':
        candidates = [
            row for row in rows
            if row['labels']['productive_atom']
        ]
        candidates.sort(
            key=lambda row: (
                -retrieval_gain_score(row),
                dense_loss_score(row),
                int(row['atom_id']),
            ),
        )
        selected = candidates[:args.max_bundle_atoms]
        return [int(row['atom_id']) for row in selected], {
            'candidate_rows': len(candidates),
            'teacher_label_used': True,
        }
    if policy == 'oracle_productive_plus_safe_bundle':
        productive = [
            row for row in rows
            if row['labels']['productive_atom']
        ]
        safe = [
            row for row in rows
            if row['labels']['safe_atom']
            and not row['labels']['productive_atom']
        ]
        productive.sort(
            key=lambda row: (
                -retrieval_gain_score(row),
                dense_loss_score(row),
                int(row['atom_id']),
            ),
        )
        safe.sort(
            key=lambda row: (
                dense_loss_score(row),
                -retrieval_gain_score(row),
                int(row['atom_id']),
            ),
        )
        selected = productive[:1]
        selected.extend(safe[:max(0, args.max_bundle_atoms - len(selected))])
        if not productive:
            selected = []
        return [int(row['atom_id']) for row in selected], {
            'candidate_rows': len(productive) + len(safe),
            'teacher_label_used': True,
        }
    if policy == 'model_productive_bundle':
        scored = []
        for row in rows:
            scores = model_scores(row, models)
            if (
                scores['safe_score'] < args.model_safe_floor
                or scores['danger_score'] > args.model_danger_ceiling
            ):
                continue
            scored.append((scores, row))
        scored.sort(
            key=lambda item: (
                -float(item[0]['utility']),
                -float(item[0]['productive_score']),
                int(item[1]['atom_id']),
            ),
        )
        selected = scored[:args.max_bundle_atoms]
        return [int(row['atom_id']) for scores, row in selected], {
            'candidate_rows': len(scored),
            'model_scores': [scores for scores, row in selected],
            'teacher_label_used': False,
        }
    raise ValueError(f'unknown M736 policy: {policy}')


def merge_source_stats(values: list[dict[str, Any]]) -> dict[str, Any]:
    keys = {
        key
        for value in values
        for key in value
        if isinstance(value.get(key), int | float)
    }
    return {
        key: max(float(value.get(key, 0.0)) for value in values)
        for key in keys
    }


def collect_atom_rows(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any],
    doc_atoms: dict[str, Any],
    feature_rows: list[dict[str, Any]],
    query: Any,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    atom_rows: dict[int, dict[str, Any]] = {}
    source_stats = []
    for policy in ('source_atoms', 'head_risk_atoms'):
        selector, selected_count = m735a.policy_selector(policy)
        policy_args = copy_args(args, selected_atom_count=selected_count)
        selected, stats = selector(
            args=policy_args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        source_stats.append(stats)
        for row in selected:
            atom_id = int(row['atom_id'])
            current = atom_rows.get(atom_id)
            if current is None:
                atom_rows[atom_id] = row
                continue
            left = float(row['features'].get('abs_vote_sum', 0.0))
            right = float(current['features'].get('abs_vote_sum', 0.0))
            if left > right:
                atom_rows[atom_id] = row
    return atom_rows, merge_source_stats(source_stats)


def label_bundle(row: dict[str, Any]) -> dict[str, Any]:
    metric = row['metric_delta']
    dense = row['dense_delta']
    dense_safe = (
        dense['dense_overlap_at_100'] >= -1.0e-12
        and dense['dense_overlap_at_256'] >= -1.0e-6
    )
    cub_safe = metric['candidate_upper_bound'] >= -1.0e-12
    retrieval_safe = all(
        metric[key] >= -1.0e-6
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    retrieval_gain = any(
        metric[key] > 1.0e-12
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    return {
        'bundle_safe': dense_safe and cub_safe,
        'cub_safe': cub_safe,
        'dense_safe': dense_safe,
        'productive_bundle': (
            dense_safe and cub_safe and retrieval_safe and retrieval_gain
        ),
        'retrieval_gain': retrieval_gain,
        'retrieval_safe': retrieval_safe,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'rows': 0}
    summary: dict[str, Any] = {
        'bundle_safe_rows': sum(
            int(row['bundle_labels']['bundle_safe']) for row in rows
        ),
        'failure_classes': dict(sorted(Counter(
            row.get('failure_class', 'unknown') for row in rows
        ).items())),
        'holdout_rows': sum(int(row['holdout']) for row in rows),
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


def interpretation(payload: dict[str, Any]) -> str:
    surfaces = payload['surfaces']
    oracle = surfaces.get('oracle_productive_bundle_s0.005', {})
    model = surfaces.get('model_productive_bundle_s0.005', {})
    oracle_holdout = oracle.get('holdout', {})
    model_holdout = model.get('holdout', {})
    if oracle_holdout.get('productive_bundle_rows', 0) <= 0:
        return (
            'M736A did not find productive holdout bundles even with oracle '
            'positive enrichment. Stop this bundle teacher surface or expand '
            'the causal replay sampling before any model training.'
        )
    if not strict_gate(oracle_holdout):
        return (
            'M736A found oracle productive bundles, but the holdout aggregate '
            'does not preserve dense/CUB/retrieval gates. Redesign the bundle '
            'constraints before training a selector.'
        )
    if model_holdout.get('productive_bundle_rows', 0) <= 0:
        return (
            'M736A oracle bundles are viable, but the current M735B model '
            'scores do not recover productive holdout bundles. Next step is a '
            'larger positive-enriched teacher and selector redesign, not deep '
            'compiler training yet.'
        )
    if strict_gate(model_holdout):
        return (
            'M736A model-selected bundles pass the holdout gate. Expand the '
            'same fixed policy to a larger shared15 slice without retuning.'
        )
    return (
        'M736A model-selected bundles found productive rows but failed the '
        'strict holdout gate. Improve selector constraints before expansion.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M736A Positive-Enriched Bundle Replay',
        '',
        'M736A increases teacher density after M735 by replaying small atom',
        'bundles through the native unified-posting scorer.  Oracle surfaces',
        'may use M735 labels and are teacher-only; model surfaces use only',
        'M735B model scores.',
        '',
        '## Outputs',
        '',
        f"- Rows: `{payload['outputs']['rows']}`",
        f"- JSON: `{payload['outputs']['json']}`",
        '',
        '## Surface Summary',
        '',
        '| Surface | Split | Rows | Bundle Safe | Productive | dRecall | '
        'dMAP | dNDCG | dMRR | dCUB | dO@100 | dO@256 | Gate |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for surface, by_split in payload['surfaces'].items():
        for split in ('full', 'holdout'):
            row = by_split.get(split)
            if not row:
                continue
            lines.append(
                f"| `{surface}` | `{split}` | {row['rows']} | "
                f"{row['bundle_safe_rate']:.6f} | "
                f"{row['productive_bundle_rate']:.6f} | "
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


def replay_bundles(args: argparse.Namespace) -> list[dict[str, Any]]:
    evidence_rows = iter_jsonl(args.input_rows)
    evidence = group_evidence(evidence_rows)
    selector = json.loads(args.selector_json.read_text())
    models = selector['selected_models']
    policies = m733a.parse_csv(args.policies)
    datasets = m733a.parse_csv(args.datasets)
    rows = []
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
                atom_rows, source_stats = collect_atom_rows(
                    args=args,
                    boundary=boundary,
                    doc_atoms=doc_atoms,
                    feature_rows=feature_rows,
                    query=query,
                )
                dense_docs = dense_rankings.get(query_id, [])
                for policy in policies:
                    atom_ids, proposal = propose_bundle(
                        evidence[key],
                        args=args,
                        models=models,
                        policy=policy,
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
                    row['bundle_labels'] = label_bundle(row)
                    row['bundle_proposal'] = proposal
                    row['schema'] = 'm736a_positive_enriched_bundle_row_v1'
                    rows.append(row)
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    output_json = args.output_json or args.output_root / 'm736a_summary.json'
    output_md = args.output_md or args.output_root / 'm736a_report.md'
    output_rows = args.output_rows or args.output_root / 'm736a_rows.jsonl'
    rows = replay_bundles(args)
    payload = {
        'config': {
            'datasets': m733a.parse_csv(args.datasets),
            'delta_scale': args.delta_scale,
            'input_rows': str(args.input_rows),
            'max_bundle_atoms': args.max_bundle_atoms,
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
        'schema': 'm736a_positive_enriched_bundle_replay_v1',
        'surfaces': grouped_summary(rows),
    }
    payload['interpretation'] = interpretation(payload)
    write_jsonl(output_rows, rows)
    write_jsonl(args.root_rows, rows)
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
