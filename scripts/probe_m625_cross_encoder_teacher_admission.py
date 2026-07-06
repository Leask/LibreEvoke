#!/usr/bin/env python3
"""Probe M625 cross-encoder teacher admission.

M625 is a bounded strong-teacher smoke.  It does not train a model and does not
change P1 postings.  It uses a text cross-encoder as an external teacher to
rerank/admit candidates in a small, deterministic query sample.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m620_atom_interaction_separability import dataset_from_gap_path
from audit_m620_atom_interaction_separability import gap_paths
from audit_m620_atom_interaction_separability import iter_jsonl
from audit_m620_atom_interaction_separability import rank_value
from audit_m623_auxiliary_teacher_feasibility import load_texts
from train_m617_recovery_ranker import metrics_for_query


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m625_p1p3_cross_encoder_teacher_admission_v1')

METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


class PairScorer(Protocol):
    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int,
    ) -> list[float]:
        ...


@dataclass(frozen=True)
class CrossAdmissionConfig:
    max_rank: int
    preserve_top_k: int

    @property
    def name(self) -> str:
        return f'top{self.preserve_top_k}_max{self.max_rank}'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M625 cross-encoder teacher admission.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument(
        '--model-name',
        default='cross-encoder/ms-marco-MiniLM-L6-v2',
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--preserve-top-k', default='95,98,99')
    parser.add_argument('--max-rank', default='200,500')
    parser.add_argument('--max-queries-per-dataset', type=int, default=12)
    parser.add_argument(
        '--query-selection',
        choices=('first', 'informative'),
        default='informative',
        help='informative uses qrels only for diagnostic sampling.',
    )
    parser.add_argument('--max-pairs', type=int, default=12000)
    parser.add_argument('--min-recall-gain', type=float, default=0.001)
    parser.add_argument('--min-map-gain', type=float, default=1.0e-12)
    parser.add_argument('--max-ndcg-regression', type=float, default=0.0)
    parser.add_argument('--max-mrr-regression', type=float, default=0.0)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one integer')
    if any(item <= 0 for item in result):
        raise ValueError('integer list must be positive')
    return result


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.max_queries_per_dataset <= 0:
        raise ValueError('--max-queries-per-dataset must be positive')
    if args.max_pairs <= 0:
        raise ValueError('--max-pairs must be positive')
    for value in parse_ints(args.preserve_top_k):
        if value < 0 or value > 100:
            raise ValueError('--preserve-top-k values must be in [0, 100]')
    for value in parse_ints(args.max_rank):
        if value <= 100:
            raise ValueError('--max-rank values must exceed 100')


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def baseline_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def positive(row: dict[str, Any]) -> bool:
    try:
        return int(row.get('label') or 0) > 0
    except (TypeError, ValueError):
        return False


def informative_query(rows: list[dict[str, Any]]) -> bool:
    return any(positive(row) and fused_rank(row) > 100 for row in rows)


def selected_query_ids(
    grouped: dict[str, list[dict[str, Any]]],
    *,
    limit: int,
    mode: str,
) -> set[str]:
    if mode == 'first':
        return set(sorted(grouped)[:limit])
    informative = [
        query_id
        for query_id, rows in sorted(grouped.items())
        if informative_query(rows)
    ]
    fallback = [
        query_id
        for query_id in sorted(grouped)
        if query_id not in set(informative)
    ]
    return set((informative + fallback)[:limit])


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get('candidate_present') is False:
            continue
        grouped[str(row['query_id'])].append(row)
    return grouped


def max_requested_rank(args: argparse.Namespace) -> int:
    return max(parse_ints(args.max_rank))


def load_groups(args: argparse.Namespace) -> list[dict[str, Any]]:
    max_rank = max_requested_rank(args)
    groups = []
    for path in gap_paths(args.gap_root):
        dataset = dataset_from_gap_path(path)
        dataset_root = args.atom_root / dataset
        if not dataset_root.exists():
            continue
        rows = [
            row
            for row in iter_jsonl(path)
            if row.get('candidate_present') is not False
        ]
        grouped = group_rows(rows)
        query_ids = selected_query_ids(
            grouped,
            limit=args.max_queries_per_dataset,
            mode=args.query_selection,
        )
        doc_ids = {
            str(row['doc_id'])
            for query_id in query_ids
            for row in grouped[query_id]
            if fused_rank(row) <= max_rank
        }
        query_texts = load_texts(
            dataset_root / 'queries.p1_atoms.jsonl',
            ids=query_ids,
        )
        doc_texts = load_texts(
            dataset_root / 'documents.p1_atoms.jsonl',
            ids=doc_ids,
        )
        for query_id in sorted(query_ids):
            rows_for_query = grouped[query_id]
            qrels = {
                str(row['doc_id']): float(row.get('rel_score') or 0.0)
                for row in rows_for_query
                if positive(row)
            }
            groups.append({
                'candidate_doc_ids': {
                    str(row['doc_id']) for row in rows_for_query
                },
                'dataset': dataset,
                'doc_texts': doc_texts,
                'qrels': qrels,
                'query_id': query_id,
                'query_text': query_texts.get(query_id, ''),
                'rows': rows_for_query,
            })
    return groups


def score_groups(
    groups: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    scorer: PairScorer,
) -> int:
    max_rank = max_requested_rank(args)
    pairs: list[tuple[str, str]] = []
    refs: list[tuple[dict[str, Any], str]] = []
    for group in groups:
        query_text = str(group['query_text'])
        if not query_text:
            continue
        for row in group['rows']:
            if fused_rank(row) > max_rank:
                continue
            doc_id = str(row['doc_id'])
            doc_text = group['doc_texts'].get(doc_id, '')
            if not doc_text:
                continue
            pairs.append((query_text, doc_text))
            refs.append((row, '_m625_cross_score'))
            if len(pairs) >= args.max_pairs:
                break
        if len(pairs) >= args.max_pairs:
            break
    scores = scorer.predict(pairs, batch_size=args.batch_size)
    for (row, key), score in zip(refs, scores, strict=True):
        row[key] = float(score)
    return len(scores)


def admitted_ranked(
    rows: list[dict[str, Any]],
    *,
    config: CrossAdmissionConfig | None,
) -> list[dict[str, Any]]:
    baseline = baseline_ranked(rows)
    if config is None:
        return baseline
    preserve_count = min(config.preserve_top_k, len(baseline))
    slot_count = max(0, 100 - preserve_count)
    if slot_count <= 0:
        return baseline
    head = baseline[:preserve_count]
    head_ids = {str(row['doc_id']) for row in head}
    eligible = [
        row
        for row in baseline[preserve_count:]
        if (
            fused_rank(row) <= config.max_rank
            and '_m625_cross_score' in row
        )
    ]
    admitted = sorted(
        eligible,
        key=lambda row: (
            -float(row['_m625_cross_score']),
            fused_rank(row),
            str(row['doc_id']),
        ),
    )[:slot_count]
    admitted_ids = {str(row['doc_id']) for row in admitted}
    remainder = [
        row
        for row in baseline[preserve_count:]
        if (
            str(row['doc_id']) not in head_ids
            and str(row['doc_id']) not in admitted_ids
        )
    ]
    return head + admitted + remainder


def evaluate(
    groups: list[dict[str, Any]],
    *,
    config: CrossAdmissionConfig | None,
) -> dict[str, Any]:
    per_query = []
    for group in groups:
        ranked = admitted_ranked(group['rows'], config=config)
        metrics = metrics_for_query(
            [str(row['doc_id']) for row in ranked],
            group['qrels'],
            group['candidate_doc_ids'],
        )
        per_query.append({
            'dataset': group['dataset'],
            'metrics': metrics,
            'query_id': group['query_id'],
        })
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in METRICS
    }
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in METRICS
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'macro': macro,
        'query_count': len(per_query),
    }


def delta(candidate: dict[str, Any], baseline: dict[str, Any], key: str) -> float:
    return float(candidate['macro'][key]) - float(baseline['macro'][key])


def accepted(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> bool:
    if delta(candidate, baseline, 'recall_at_100') < args.min_recall_gain:
        return False
    if delta(candidate, baseline, 'map_at_100') < args.min_map_gain:
        return False
    if delta(candidate, baseline, 'ndcg_at_10') < -args.max_ndcg_regression:
        return False
    if delta(candidate, baseline, 'mrr_at_20') < -args.max_mrr_regression:
        return False
    return True


def config_score(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[float, float, float, float]:
    return (
        delta(candidate, baseline, 'recall_at_100'),
        delta(candidate, baseline, 'map_at_100'),
        delta(candidate, baseline, 'ndcg_at_10'),
        delta(candidate, baseline, 'mrr_at_20'),
    )


def configs_from_args(args: argparse.Namespace) -> list[CrossAdmissionConfig]:
    return [
        CrossAdmissionConfig(
            max_rank=max_rank,
            preserve_top_k=preserve_top_k,
        )
        for preserve_top_k in parse_ints(args.preserve_top_k)
        for max_rank in parse_ints(args.max_rank)
        if preserve_top_k < max_rank
    ]


class CrossEncoderScorer:
    def __init__(self, *, device: str, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)

    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int,
    ) -> list[float]:
        scores = self.model.predict(pairs, batch_size=batch_size)
        return [float(score) for score in scores]


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    lines = [
        '# M625 / Cross-Encoder Teacher Admission Smoke',
        '',
        f"- Query count: `{payload['baseline']['query_count']}`",
        f"- Scored pairs: `{payload['scored_pairs']}`",
        f"- Configs tested: `{len(payload['configs'])}`",
        f"- Accepted configs: `{len(payload['accepted_configs'])}`",
        '',
        '## Best Config',
        '',
    ]
    best = payload.get('best')
    if best:
        metrics = best['metrics']['macro']
        lines.extend([
            f"- Name: `{best['name']}`",
            f"- Preserve top-k: `{best['config']['preserve_top_k']}`",
            f"- Max rank: `{best['config']['max_rank']}`",
            '',
            '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            (
                f"| `baseline` | {baseline['ndcg_at_10']:.6f} | "
                f"{baseline['map_at_100']:.6f} | "
                f"{baseline['recall_at_100']:.6f} | "
                f"{baseline['mrr_at_20']:.6f} | "
                f"{baseline['candidate_upper_bound']:.6f} |"
            ),
            (
                f"| `m625` | {metrics['ndcg_at_10']:.6f} | "
                f"{metrics['map_at_100']:.6f} | "
                f"{metrics['recall_at_100']:.6f} | "
                f"{metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} |"
            ),
            '',
            '| Metric | Delta |',
            '| --- | ---: |',
        ])
        for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20'):
            lines.append(
                f"| {key} | {metrics[key] - baseline[key]:+.6f} |"
            )
    else:
        lines.append('No accepted config.')

    lines.extend([
        '',
        '## Accepted Configs',
        '',
        '| Name | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for item in payload['accepted_configs']:
        metrics = item['metrics']['macro']
        lines.append(
            f"| `{item['name']}` | "
            f"{metrics['ndcg_at_10'] - baseline['ndcg_at_10']:+.6f} | "
            f"{metrics['map_at_100'] - baseline['map_at_100']:+.6f} | "
            f"{metrics['recall_at_100'] - baseline['recall_at_100']:+.6f} | "
            f"{metrics['mrr_at_20'] - baseline['mrr_at_20']:+.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_with_scorer(args: argparse.Namespace, scorer: PairScorer) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm625_cross_encoder_teacher_admission.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm625_cross_encoder_teacher_admission.md'
    )
    groups = load_groups(args)
    scored_pairs = score_groups(groups, args=args, scorer=scorer)
    baseline = evaluate(groups, config=None)
    results = []
    accepted_results = []
    for config in configs_from_args(args):
        metrics = evaluate(groups, config=config)
        item = {
            'accepted': accepted(metrics, baseline, args=args),
            'config': {
                'max_rank': config.max_rank,
                'preserve_top_k': config.preserve_top_k,
            },
            'metrics': metrics,
            'name': config.name,
        }
        results.append(item)
        if item['accepted']:
            accepted_results.append(item)

    best = None
    if accepted_results:
        best = max(
            accepted_results,
            key=lambda item: config_score(item['metrics'], baseline),
        )
    payload = {
        'accepted_configs': accepted_results,
        'baseline': baseline,
        'best': best,
        'configs': results,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'input': {
            'atom_root': str(args.atom_root),
            'gap_root': str(args.gap_root),
            'model_name': args.model_name,
            'query_selection': args.query_selection,
        },
        'scored_pairs': scored_pairs,
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    scorer = CrossEncoderScorer(device=args.device, model_name=args.model_name)
    return run_with_scorer(args, scorer)


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'accepted_configs': len(payload['accepted_configs']),
        'best': None if payload['best'] is None else payload['best']['name'],
        'output_root': str(args.output_root),
        'scored_pairs': payload['scored_pairs'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
