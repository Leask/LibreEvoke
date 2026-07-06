#!/usr/bin/env python3
"""Probe M624 consensus-teacher bottom-slot admission.

M624 is a qrels-free teacher proxy.  It does not train a model and does not
change P1 postings.  It asks whether the M623 consensus teachers can recover
more relevant bottom-slot documents than M619/M621 before we spend GPU time on
an auxiliary teacher loss.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m620_atom_interaction_separability import dataset_from_gap_path
from audit_m620_atom_interaction_separability import gap_paths
from audit_m620_atom_interaction_separability import iter_jsonl
from audit_m620_atom_interaction_separability import rank_value
from audit_m623_auxiliary_teacher_feasibility import idf_from_token_sets
from audit_m623_auxiliary_teacher_feasibility import intersect_sets
from audit_m623_auxiliary_teacher_feasibility import lexical_score
from audit_m623_auxiliary_teacher_feasibility import load_texts
from audit_m623_auxiliary_teacher_feasibility import tokenize
from train_m617_recovery_ranker import metrics_for_query


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m624_p1p3_consensus_teacher_admission_v1')

METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)

TEACHERS = (
    'p1_x_lexcov',
    'p1_x_bm25_x_lexcov',
    'bm25_x_p1',
    'bm25_x_lexcov',
)


@dataclass(frozen=True)
class TeacherAdmissionConfig:
    max_rank: int
    preserve_top_k: int
    teacher: str
    teacher_k: int

    @property
    def name(self) -> str:
        return (
            f'top{self.preserve_top_k}_max{self.max_rank}_'
            f'{self.teacher}_k{self.teacher_k}'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M624 consensus teacher admission.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', default='95,98,99')
    parser.add_argument('--max-rank', default='200,500')
    parser.add_argument('--teacher-k', default='200,500')
    parser.add_argument(
        '--teacher',
        default='p1_x_lexcov,p1_x_bm25_x_lexcov',
        help='Comma-separated teacher names.',
    )
    parser.add_argument('--lexical-max-rank', type=int, default=500)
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


def parse_teachers(value: str) -> list[str]:
    result = [item.strip() for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one teacher')
    unknown = sorted(set(result) - set(TEACHERS))
    if unknown:
        raise ValueError(f'unknown teachers: {unknown}')
    return result


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.lexical_max_rank <= 100:
        raise ValueError('--lexical-max-rank must exceed 100')
    for value in parse_ints(args.preserve_top_k):
        if value < 0 or value > 100:
            raise ValueError('--preserve-top-k values must be in [0, 100]')
    for value in parse_ints(args.max_rank):
        if value <= 100:
            raise ValueError('--max-rank values must exceed 100')
    for value in parse_ints(args.teacher_k):
        if value <= 0:
            raise ValueError('--teacher-k values must be positive')
    parse_teachers(args.teacher)


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def baseline_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))


def max_requested_rank(args: argparse.Namespace) -> int:
    return max(max(parse_ints(args.max_rank)), args.lexical_max_rank)


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def top_by_field(
    rows: list[dict[str, Any]],
    *,
    field: str,
    k: int,
) -> set[str]:
    selected = set()
    for row in rows:
        rank = rank_value(row, field)
        if rank is not None and rank <= k:
            selected.add(str(row['doc_id']))
    return selected


def top_by_lexical(
    rows: list[dict[str, Any]],
    *,
    k: int,
) -> set[str]:
    ranked = sorted(
        [
            row
            for row in rows
            if float(row.get('_m624_lexical_coverage') or 0.0) > 0.0
        ],
        key=lambda row: (
            -float(row.get('_m624_lexical_coverage') or 0.0),
            fused_rank(row),
            str(row['doc_id']),
        ),
    )
    return {str(row['doc_id']) for row in ranked[:k]}


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get('candidate_present') is False:
            continue
        grouped[str(row['query_id'])].append(row)
    return grouped


def enrich_lexical_features(
    *,
    atom_root: Path,
    dataset: str,
    grouped: dict[str, list[dict[str, Any]]],
    max_rank: int,
) -> None:
    query_ids = set(grouped)
    doc_ids = {
        str(row['doc_id'])
        for rows in grouped.values()
        for row in rows
        if fused_rank(row) <= max_rank
    }
    dataset_root = atom_root / dataset
    query_texts = load_texts(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=query_ids,
    )
    doc_texts = load_texts(
        dataset_root / 'documents.p1_atoms.jsonl',
        ids=doc_ids,
    )
    query_tokens = {
        query_id: tokenize(text)
        for query_id, text in query_texts.items()
    }
    doc_tokens = {
        doc_id: tokenize(text)
        for doc_id, text in doc_texts.items()
    }
    idf = idf_from_token_sets(doc_tokens.values())
    for query_id, rows in grouped.items():
        q_tokens = query_tokens.get(query_id, set())
        for row in rows:
            doc_id = str(row['doc_id'])
            if doc_id not in doc_tokens or not q_tokens:
                row['_m624_lexical_coverage'] = 0.0
                continue
            coverage, _jaccard = lexical_score(
                doc_tokens=doc_tokens[doc_id],
                idf=idf,
                query_tokens=q_tokens,
            )
            row['_m624_lexical_coverage'] = coverage


def teacher_sets_for_k(
    grouped: dict[str, list[dict[str, Any]]],
    *,
    teacher_k: int,
) -> dict[str, dict[str, set[str]]]:
    p1_top = {
        query_id: top_by_field(rows, field='p1_rank', k=teacher_k)
        for query_id, rows in grouped.items()
    }
    bm25_top = {
        query_id: top_by_field(rows, field='bm25_rank', k=teacher_k)
        for query_id, rows in grouped.items()
    }
    lexcov_top = {
        query_id: top_by_lexical(rows, k=teacher_k)
        for query_id, rows in grouped.items()
    }
    return {
        'bm25_x_lexcov': intersect_sets(bm25_top, lexcov_top),
        'bm25_x_p1': intersect_sets(bm25_top, p1_top),
        'p1_x_bm25_x_lexcov': intersect_sets(
            p1_top,
            bm25_top,
            lexcov_top,
        ),
        'p1_x_lexcov': intersect_sets(p1_top, lexcov_top),
    }


def load_groups(args: argparse.Namespace) -> list[dict[str, Any]]:
    groups = []
    max_rank = max_requested_rank(args)
    teacher_ks = parse_ints(args.teacher_k)
    for path in gap_paths(args.gap_root):
        dataset = dataset_from_gap_path(path)
        if not (args.atom_root / dataset).exists():
            continue
        rows = [
            row
            for row in iter_jsonl(path)
            if row.get('candidate_present') is not False
        ]
        grouped = group_rows(rows)
        enrich_lexical_features(
            atom_root=args.atom_root,
            dataset=dataset,
            grouped=grouped,
            max_rank=max_rank,
        )
        teacher_sets_by_k = {
            teacher_k: teacher_sets_for_k(grouped, teacher_k=teacher_k)
            for teacher_k in teacher_ks
        }
        for query_id, group_rows_for_query in sorted(grouped.items()):
            qrels = {
                str(row['doc_id']): float(row.get('rel_score') or 0.0)
                for row in group_rows_for_query
                if int(row.get('label') or 0) > 0
            }
            groups.append({
                'candidate_doc_ids': {
                    str(row['doc_id']) for row in group_rows_for_query
                },
                'dataset': dataset,
                'qrels': qrels,
                'query_id': query_id,
                'rows': group_rows_for_query,
                'teacher_sets': {
                    teacher_k: {
                        teacher: sets.get(query_id, set())
                        for teacher, sets in teacher_sets.items()
                    }
                    for teacher_k, teacher_sets in teacher_sets_by_k.items()
                },
            })
    return groups


def admitted_ranked(
    rows: list[dict[str, Any]],
    *,
    config: TeacherAdmissionConfig | None,
    teacher_set: set[str] | None,
) -> list[dict[str, Any]]:
    baseline = baseline_ranked(rows)
    if config is None or teacher_set is None:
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
        if fused_rank(row) <= config.max_rank and str(row['doc_id']) in teacher_set
    ]
    admitted = sorted(
        eligible,
        key=lambda row: (
            -float(row.get('_m624_lexical_coverage') or 0.0),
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
    config: TeacherAdmissionConfig | None,
) -> dict[str, Any]:
    per_query = []
    for group in groups:
        teacher_set = None
        if config is not None:
            teacher_set = group['teacher_sets'][config.teacher_k][config.teacher]
        ranked = admitted_ranked(
            group['rows'],
            config=config,
            teacher_set=teacher_set,
        )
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


def configs_from_args(args: argparse.Namespace) -> list[TeacherAdmissionConfig]:
    return [
        TeacherAdmissionConfig(
            max_rank=max_rank,
            preserve_top_k=preserve_top_k,
            teacher=teacher,
            teacher_k=teacher_k,
        )
        for teacher in parse_teachers(args.teacher)
        for teacher_k in parse_ints(args.teacher_k)
        for preserve_top_k in parse_ints(args.preserve_top_k)
        for max_rank in parse_ints(args.max_rank)
        if preserve_top_k < max_rank and teacher_k <= max_rank
    ]


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    lines = [
        '# M624 / Consensus-Teacher Admission Proxy',
        '',
        f"- Query count: `{payload['baseline']['query_count']}`",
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
            f"- Teacher: `{best['config']['teacher']}`",
            f"- Teacher k: `{best['config']['teacher_k']}`",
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
                f"| `m624` | {metrics['ndcg_at_10']:.6f} | "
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
        lines.extend([
            '',
            '## Best Per-Dataset Deltas',
            '',
            '| Dataset | dMAP@100 | dRecall@100 |',
            '| --- | ---: | ---: |',
        ])
        for dataset, metrics in best['metrics']['dataset_macro'].items():
            base = payload['baseline']['dataset_macro'][dataset]
            map_delta = metrics['map_at_100'] - base['map_at_100']
            recall_delta = metrics['recall_at_100'] - base['recall_at_100']
            if abs(map_delta) < 1.0e-12 and abs(recall_delta) < 1.0e-12:
                continue
            lines.append(
                f"| `{dataset}` | {map_delta:+.6f} | {recall_delta:+.6f} |"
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


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm624_consensus_teacher_admission.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm624_consensus_teacher_admission.md'
    )
    groups = load_groups(args)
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
                'teacher': config.teacher,
                'teacher_k': config.teacher_k,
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
        },
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'accepted_configs': len(payload['accepted_configs']),
        'best': None if payload['best'] is None else payload['best']['name'],
        'output_root': str(args.output_root),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
