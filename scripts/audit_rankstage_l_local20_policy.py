#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import read_jsonl, split_for_query, write_json


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit that a RankStage-L score file is a strict local-top20 policy input.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--candidate-scores', type=Path, required=True)
    parser.add_argument('--split', choices=('all', 'train', 'validation', 'test'), default='all')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--expected-depth', type=int, default=20)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--output-prefix', default='rankstage_l_local20_policy_audit')
    parser.add_argument('--fail-on-policy-violation', action='store_true')
    return parser.parse_args()


def load_score_rows(path: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], int]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    duplicates = 0
    for row in read_jsonl(path):
        key = (str(row.get('surface') or ''), str(row.get('query_id') or ''))
        if not key[0] or not key[1]:
            continue
        if key in rows:
            duplicates += 1
            continue
        rows[key] = row
    return rows, duplicates


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def sample_violation(
    samples: list[dict[str, Any]],
    *,
    violation: str,
    surface: str,
    query_id: str,
    expected_doc_ids: Sequence[str],
    actual_doc_ids: Sequence[str],
    extra: dict[str, Any] | None = None,
) -> None:
    if len(samples) >= 20:
        return
    row: dict[str, Any] = {
        'violation': violation,
        'surface': surface,
        'query_id': query_id,
        'expected_doc_ids_head': list(expected_doc_ids[:5]),
        'actual_doc_ids_head': list(actual_doc_ids[:5]),
        'expected_depth': len(expected_doc_ids),
        'actual_depth': len(actual_doc_ids),
    }
    if extra:
        row.update(extra)
    samples.append(row)


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        '# RankStage-L Local20 Policy Audit',
        '',
        f"- Generated at: `{summary['generated_at']}`",
        f"- Split: `{summary['split']}`",
        f"- Expected depth: `{summary['expected_depth']}`",
        f"- Candidate scores: `{summary['candidate_scores']}`",
        f"- Top20 policy valid: `{summary['top20_policy_valid']}`",
        '',
        '## Summary',
        '',
        '| item | value |',
        '|---|---:|',
        f"| selected manifest queries | {summary['selected_manifest_queries']} |",
        f"| score rows | {summary['score_rows']} |",
        f"| audited score rows | {summary['audited_score_rows']} |",
        f"| missing score rows | {summary['missing_score_rows']} |",
        f"| unused score rows | {summary['unused_score_rows']} |",
        f"| duplicate score rows | {summary['duplicate_score_rows']} |",
        f"| policy violations | {summary['policy_violation_count']} |",
        '',
        '## Violations',
        '',
        '```json',
        json.dumps(summary['policy_violations'], indent=2, sort_keys=True),
        '```',
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.expected_depth <= 0:
        raise ValueError('--expected-depth must be positive')

    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    score_rows, duplicate_rows = load_score_rows(args.candidate_scores)
    selected_keys: set[tuple[str, str]] = set()
    violations: Counter[str] = Counter()
    violation_samples: list[dict[str, Any]] = []
    by_surface: dict[str, Counter[str]] = defaultdict(Counter)

    selected_manifest_queries = 0
    audited_score_rows = 0
    missing_score_rows = 0

    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        for manifest_row in read_jsonl(Path(surface_info['candidate_rows'])):
            if not should_include(manifest_row, args.split):
                continue
            query_id = str(manifest_row.get('query_id') or '')
            if not query_id:
                continue
            selected_manifest_queries += 1
            key = (surface, query_id)
            selected_keys.add(key)
            by_surface[surface]['selected_manifest_queries'] += 1

            score_row = score_rows.get(key)
            if score_row is None:
                missing_score_rows += 1
                by_surface[surface]['missing_score_rows'] += 1
                continue

            audited_score_rows += 1
            by_surface[surface]['audited_score_rows'] += 1
            manifest_doc_ids = [str(value) for value in manifest_row.get('candidate_doc_ids') or []]
            expected_doc_ids = manifest_doc_ids[: args.expected_depth]
            actual_doc_ids = [str(value) for value in score_row.get('candidate_doc_ids') or []]
            scores = score_row.get('scores') or []
            rerank_depth = int(score_row.get('rerank_depth') or len(actual_doc_ids))
            calibration = score_row.get('calibration') or {}
            calibration_depth = int(calibration.get('depth') or len(actual_doc_ids))

            if len(actual_doc_ids) != len(expected_doc_ids):
                violations['depth_mismatch'] += 1
                sample_violation(
                    violation_samples,
                    violation='depth_mismatch',
                    surface=surface,
                    query_id=query_id,
                    expected_doc_ids=expected_doc_ids,
                    actual_doc_ids=actual_doc_ids,
                )
            if actual_doc_ids != expected_doc_ids:
                violations['doc_order_or_membership_mismatch'] += 1
                sample_violation(
                    violation_samples,
                    violation='doc_order_or_membership_mismatch',
                    surface=surface,
                    query_id=query_id,
                    expected_doc_ids=expected_doc_ids,
                    actual_doc_ids=actual_doc_ids,
                )
            if len(scores) != len(actual_doc_ids):
                violations['score_length_mismatch'] += 1
                sample_violation(
                    violation_samples,
                    violation='score_length_mismatch',
                    surface=surface,
                    query_id=query_id,
                    expected_doc_ids=expected_doc_ids,
                    actual_doc_ids=actual_doc_ids,
                    extra={'scores_len': len(scores)},
                )
            if rerank_depth > args.expected_depth:
                violations['rerank_depth_above_expected'] += 1
                sample_violation(
                    violation_samples,
                    violation='rerank_depth_above_expected',
                    surface=surface,
                    query_id=query_id,
                    expected_doc_ids=expected_doc_ids,
                    actual_doc_ids=actual_doc_ids,
                    extra={'rerank_depth': rerank_depth},
                )
            if calibration_depth > args.expected_depth:
                violations['calibration_depth_above_expected'] += 1
                sample_violation(
                    violation_samples,
                    violation='calibration_depth_above_expected',
                    surface=surface,
                    query_id=query_id,
                    expected_doc_ids=expected_doc_ids,
                    actual_doc_ids=actual_doc_ids,
                    extra={'calibration_depth': calibration_depth},
                )

    unused_score_rows = len(set(score_rows) - selected_keys)
    policy_violation_count = sum(violations.values())
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'candidate_scores': str(args.candidate_scores),
        'split': args.split,
        'surfaces': sorted(selected_surfaces),
        'expected_depth': args.expected_depth,
        'selected_manifest_queries': selected_manifest_queries,
        'score_rows': len(score_rows),
        'audited_score_rows': audited_score_rows,
        'missing_score_rows': missing_score_rows,
        'unused_score_rows': unused_score_rows,
        'duplicate_score_rows': duplicate_rows,
        'policy_violations': dict(sorted(violations.items())),
        'policy_violation_count': policy_violation_count,
        'top20_policy_valid': policy_violation_count == 0,
        'top20_membership_preserved_by_design': policy_violation_count == 0,
        'violation_samples': violation_samples,
        'by_surface': {
            surface: dict(counter)
            for surface, counter in sorted(by_surface.items())
        },
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / f'{args.output_prefix}_summary.json'
    md_path = args.output_root / f'{args.output_prefix}_report.md'
    write_json(json_path, summary)
    md_path.write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    if args.fail_on_policy_violation and policy_violation_count:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
