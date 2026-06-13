#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from typing import Any, Sequence


DEFAULT_HELDOUT = Path(
    '/home/huoju/leask/runs/p4-safe-rerank-v1/'
    'P4a-linear-boost-lambda020/heldout_eval.json',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize Stage-D full-corpus and P4-heldout compression metrics.',
    )
    parser.add_argument('--heldout-eval', type=Path, default=DEFAULT_HELDOUT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--run',
        action='append',
        default=[],
        help=(
            'Run spec label=eval_json=rankings_jsonl=followup_json. '
            'followup_json may be empty.'
        ),
    )
    parser.add_argument(
        '--d0',
        default='',
        help='D0 spec label=eval_json=followup_json using followup per-query ranks.',
    )
    return parser.parse_args()


def parse_spec(raw: str, expected_parts: int) -> list[str]:
    parts = raw.split('=', expected_parts - 1)
    if len(parts) != expected_parts:
        raise ValueError(f'invalid run spec: {raw!r}')
    return parts


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def ranking_ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> list[str]:
    return [str(row[0]) for row in ranking[:top_k]]


def first_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return index
    return None


def median_or_none(values: Sequence[int]) -> float | None:
    return float(statistics.median(values)) if values else None


def load_rankings(raw_paths: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for raw_path in raw_paths.split(','):
        raw_path = raw_path.strip()
        if not raw_path:
            continue
        path = Path(raw_path)
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    output[str(row['query_id'])] = row
    return output


def heldout_manifest(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    details = payload.get('details') or []
    if not details:
        raise ValueError(f'heldout eval has no details: {path}')
    return details


def compression_from_rank_lookup(
    *,
    details: Sequence[dict[str, Any]],
    rank_by_qid: dict[str, int | None],
) -> dict[str, Any]:
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for row in details:
        bucket = str(row['bucket'])
        qid = str(row['qid'])
        rank = rank_by_qid.get(qid)
        by_bucket.setdefault(bucket, []).append(
            {
                'qid': qid,
                'bucket': bucket,
                'before_rank': row.get('first_positive_rank_base1000'),
                'after_rank': rank,
            },
        )

    compressible_rows = [
        row for bucket in ('compressible_200', 'compressible_500', 'compressible_1000')
        for row in by_bucket.get(bucket, [])
    ]
    already_good = by_bucket.get('already_good', [])
    absent = by_bucket.get('absent_1000', [])
    after_compressible = [
        int(row['after_rank']) for row in compressible_rows
        if row.get('after_rank') is not None
    ]

    bucket_summary = {}
    for bucket, rows in sorted(by_bucket.items()):
        ranks = [
            int(row['after_rank']) for row in rows
            if row.get('after_rank') is not None
        ]
        bucket_summary[bucket] = {
            'median_rank': median_or_none(ranks),
            'queries': len(rows),
            'retained_or_hit@20': sum(1 for row in rows if (row.get('after_rank') or 10**9) <= 20),
            'retained_or_hit@100': sum(1 for row in rows if (row.get('after_rank') or 10**9) <= 100),
            'retained_or_hit@1000': sum(1 for row in rows if (row.get('after_rank') or 10**9) <= 1000),
        }

    return {
        'absent_to_1000': sum(
            1 for row in absent if (row.get('after_rank') or 10**9) <= 1000
        ),
        'absent_total': len(absent),
        'already_good_retained@20': sum(
            1 for row in already_good if (row.get('after_rank') or 10**9) <= 20
        ),
        'already_good_retained@100': sum(
            1 for row in already_good if (row.get('after_rank') or 10**9) <= 100
        ),
        'already_good_total': len(already_good),
        'bucket': bucket_summary,
        'compressible_after_rank_median': median_or_none(after_compressible),
        'compressible_before_rank_median': median_or_none(
            [
                int(row['before_rank']) for row in compressible_rows
                if row.get('before_rank') is not None
            ],
        ),
        'compressible_to_20': sum(
            1 for row in compressible_rows if (row.get('after_rank') or 10**9) <= 20
        ),
        'compressible_to_100': sum(
            1 for row in compressible_rows if (row.get('after_rank') or 10**9) <= 100
        ),
        'compressible_total': len(compressible_rows),
    }


def compression_from_rankings(
    *,
    details: Sequence[dict[str, Any]],
    rankings_paths: str,
) -> dict[str, Any]:
    rankings = load_rankings(rankings_paths)
    rank_by_qid: dict[str, int | None] = {}
    for row in details:
        qid = str(row['qid'])
        ranking_row = rankings.get(qid)
        if ranking_row is None:
            rank_by_qid[qid] = None
            continue
        relevant = {str(doc_id) for doc_id in ranking_row.get('relevant', [])}
        ranked = ranking_ids(ranking_row.get('sae') or [], top_k=1000)
        rank_by_qid[qid] = first_rank(ranked, relevant)
    return compression_from_rank_lookup(details=details, rank_by_qid=rank_by_qid)


def compression_from_manifest_base(
    *,
    details: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    rank_by_qid = {
        str(row['qid']): row.get('first_positive_rank_base1000')
        for row in details
    }
    return compression_from_rank_lookup(details=details, rank_by_qid=rank_by_qid)


def extract_eval_metrics(eval_json: Path) -> dict[str, Any]:
    payload = load_json(eval_json)
    metrics = payload.get('metrics', {})
    diagnostics = payload.get('diagnostics', {})
    return {
        'bm25_sae_score_fusion': metrics.get('bm25_sae_score_fusion', {}),
        'config': payload.get('config', {}),
        'data': payload.get('data', {}),
        'diagnostics': diagnostics,
        'sae': metrics.get('sae', {}),
    }


def extract_followup_metrics(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    payload = load_json(path)
    return {
        'deep_coverage': {
            key: value for key, value in payload.get('deep_coverage', {}).items()
            if key != 'per_query'
        },
        'sae_search_diagnostics': payload.get('sae_search_diagnostics', {}),
        'utilization': payload.get('utilization', {}),
    }


def nested_float(payload: dict[str, Any], keys: Sequence[str]) -> float | None:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    if current is None:
        return None
    return float(current)


def selection_summary(
    compression: dict[str, Any],
    eval_metrics: dict[str, Any],
    d0: dict[str, Any] | None,
) -> dict[str, Any]:
    if d0 is None:
        return {'hard_gate': None, 'score': None}

    c100 = int(compression.get('compressible_to_100') or 0)
    absent = int(compression.get('absent_to_1000') or 0)
    retained = int(compression.get('already_good_retained@100') or 0)
    good_total = int(compression.get('already_good_total') or 0)
    good_loss = max(0, good_total - retained)

    postings = nested_float(eval_metrics, ('diagnostics', 'sae', 'postings_touched'))
    d0_postings = nested_float(d0, ('eval', 'diagnostics', 'sae', 'postings_touched'))
    sae_r100 = nested_float(eval_metrics, ('sae', 'recall@100'))
    d0_sae_r100 = nested_float(d0, ('eval', 'sae', 'recall@100'))
    fused_mrr = nested_float(eval_metrics, ('bm25_sae_score_fusion', 'mrr@20'))
    d0_fused_mrr = nested_float(d0, ('eval', 'bm25_sae_score_fusion', 'mrr@20'))

    postings_increase_ratio = None
    postings_ok = False
    if postings is not None and d0_postings:
        postings_increase_ratio = (postings / d0_postings) - 1.0
        postings_ok = postings <= 1.05 * d0_postings

    fused_mrr_delta = None
    fused_mrr_ok = False
    if fused_mrr is not None and d0_fused_mrr is not None:
        fused_mrr_delta = fused_mrr - d0_fused_mrr
        fused_mrr_ok = fused_mrr >= d0_fused_mrr - 0.002

    sae_r100_delta = None
    if sae_r100 is not None and d0_sae_r100 is not None:
        sae_r100_delta = sae_r100 - d0_sae_r100

    hard_gate = retained >= 30 and postings_ok and fused_mrr_ok
    score = (
        2.0 * c100
        + 1.0 * (sae_r100_delta or 0.0)
        + 1.0 * (fused_mrr_delta or 0.0)
        + 0.5 * absent
        - 3.0 * good_loss
        - 1.0 * (postings_increase_ratio or 0.0)
    )
    return {
        'already_good_loss_count': good_loss,
        'bm25_sae_mrr20_delta': fused_mrr_delta,
        'bm25_sae_mrr20_gate': fused_mrr_ok,
        'hard_gate': hard_gate,
        'postings_gate': postings_ok,
        'postings_increase_ratio': postings_increase_ratio,
        'sae_r100_delta': sae_r100_delta,
        'score': score,
    }


def verdict(compression: dict[str, Any], eval_metrics: dict[str, Any], d0: dict[str, Any] | None) -> str:
    if d0 is None:
        return 'unknown'
    c100 = int(compression.get('compressible_to_100') or 0)
    retained = int(compression.get('already_good_retained@100') or 0)
    selection = selection_summary(compression, eval_metrics, d0)
    if not selection.get('hard_gate'):
        return 'fail'
    if c100 >= 12 and retained >= 31:
        return 'strong_pass_candidate'
    if c100 >= 8 and retained >= 30:
        return 'soft_pass_candidate'
    if c100 >= 5:
        return 'stage_d1_candidate'
    return 'inconclusive'


def format_optional(value: Any, *, digits: int = 4) -> str:
    if value is None:
        return ''
    return f'{float(value):.{digits}f}'


def write_markdown(path: Path, results: dict[str, Any]) -> None:
    lines = [
        '# Stage-D Summary',
        '',
        '| run | verdict | compressible->100 | compressible->20 | already_good@100 | absent->1000 | SAE R@100 | SAE MAP@100 | BM25+SAE MRR@20 | postings | top1% postings | doc DF gini |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in results['runs'].items():
        comp = row.get('compression', {})
        eval_metrics = row.get('eval', {})
        sae = eval_metrics.get('sae', {})
        fused = eval_metrics.get('bm25_sae_score_fusion', {})
        postings = (
            eval_metrics.get('diagnostics', {})
            .get('sae', {})
            .get('postings_touched', 0.0)
        )
        utilization = row.get('followup', {}).get('utilization', {})
        lines.append(
            '| {label} | {verdict} | {c100}/{ctotal} | {c20}/{ctotal} | '
            '{good}/{good_total} | {absent}/{absent_total} | {r100:.6f} | '
            '{map100:.6f} | {mrr20:.6f} | {postings:.1f} | {top1} | {gini} |'.format(
                label=label,
                verdict=row.get('verdict', ''),
                c100=int(comp.get('compressible_to_100') or 0),
                c20=int(comp.get('compressible_to_20') or 0),
                ctotal=int(comp.get('compressible_total') or 0),
                good=int(comp.get('already_good_retained@100') or 0),
                good_total=int(comp.get('already_good_total') or 0),
                absent=int(comp.get('absent_to_1000') or 0),
                absent_total=int(comp.get('absent_total') or 0),
                r100=float(sae.get('recall@100') or 0.0),
                map100=float(sae.get('map@100') or 0.0),
                mrr20=float(fused.get('mrr@20') or 0.0),
                postings=float(postings or 0.0),
                top1=format_optional(
                    utilization.get('top_1pct_doc_atoms_postings_share'),
                    digits=4,
                ),
                gini=format_optional(utilization.get('doc_atom_df_gini'), digits=4),
            ),
        )
    lines.append('')
    lines.append('P4 baselines kept for comparison: E2b compressible->100=5/54 noharm=29/32; P4.2 safe compressible->100=5/54 noharm=32/32 R@100=0.216834; P4c-S2 heldout selected@8=3/54.')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details = heldout_manifest(args.heldout_eval)
    bucket_counts = Counter(str(row['bucket']) for row in details)
    results: dict[str, Any] = {
        'heldout': {
            'bucket_counts': dict(bucket_counts),
            'path': str(args.heldout_eval),
            'queries': len(details),
        },
        'p4_baselines': {
            'E2b': {'compressible_to_100': '5/54', 'noharm': '29/32'},
            'P4.2_safe': {
                'compressible_to_100': '5/54',
                'noharm': '32/32',
                'r@100': 0.216834,
            },
            'P4c-S2': {'heldout_selected@8': '3/54'},
        },
        'runs': {},
    }

    d0_result: dict[str, Any] | None = None
    if args.d0:
        label, eval_json, followup_json = parse_spec(args.d0, 3)
        d0_result = {
            'compression': compression_from_manifest_base(
                details=details,
            ),
            'eval': extract_eval_metrics(Path(eval_json)),
            'followup': extract_followup_metrics(Path(followup_json)),
        }
        d0_result['verdict'] = 'baseline'
        results['runs'][label] = d0_result

    for raw in args.run:
        label, eval_json, rankings_jsonl, followup_json = parse_spec(raw, 4)
        followup_path = Path(followup_json) if followup_json else None
        row = {
            'compression': compression_from_rankings(
                details=details,
                rankings_paths=rankings_jsonl,
            ),
            'eval': extract_eval_metrics(Path(eval_json)),
            'followup': extract_followup_metrics(followup_path),
        }
        row['selection'] = selection_summary(row['compression'], row['eval'], d0_result)
        row['verdict'] = verdict(row['compression'], row['eval'], d0_result)
        results['runs'][label] = row

    write_json(args.output_dir / 'stage_d_summary.json', results)
    write_markdown(args.output_dir / 'stage_d_summary.md', results)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
