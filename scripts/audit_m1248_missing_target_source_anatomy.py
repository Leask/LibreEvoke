#!/usr/bin/env python3
"""M1248 missing-target source anatomy.

M1245-M1247 rejected action routers and clean-evidence native transfer.  M1248
asks a narrower structural question before trying another source:

Where are the CUB target atoms that all-actions top8 misses?

If missed targets are mostly in ranks 9-16, the blocker is safe variable budget.
If they are absent from all action rows, the blocker is candidate-source
coverage.  If they are concentrated in a distinct action or score pattern, a
new source may still be justified.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from audit_m1244_action_source_router_upper_bound import score_action_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1248_missing_target_source_anatomy_v1')
RANK_BANDS = (
    ('top4', 1, 4),
    ('top8', 5, 8),
    ('top12', 9, 12),
    ('top16', 13, 16),
    ('top32', 17, 32),
    ('beyond32', 33, 10_000),
    ('absent', 10_001, 10_001),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit all-actions top8 missing target anatomy.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def all_action_ranked(
    example: dict[str, Any],
    allowed: set[int],
) -> list[dict[str, Any]]:
    by_atom: dict[int, list[tuple[str, float]]] = {}
    for action in ACTION_NAMES:
        for score, atom_id in score_action_rows(example, allowed, action=action):
            by_atom.setdefault(atom_id, []).append((action, score))
    best = {}
    for atom_id, values in by_atom.items():
        action, score = sorted(values, key=lambda item: (-item[1], item[0]))[0]
        best[atom_id] = {
            'action': action,
            'atom_id': atom_id,
            'presence': len(values),
            'score': sum(value for _action, value in values),
        }
    ranked = sorted(
        best.values(),
        key=lambda row: (-float(row['score']), int(row['atom_id'])),
    )
    for idx, row in enumerate(ranked, start=1):
        row['rank'] = idx
    return ranked


def rank_band(rank: int | None) -> str:
    value = rank if rank is not None else 10_001
    for name, start, end in RANK_BANDS:
        if start <= value <= end:
            return name
    return 'absent'


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def summarize(counter: Counter[str]) -> dict[str, int]:
    return {key: int(value) for key, value in sorted(counter.items())}


def audit_examples(
    examples: list[dict[str, Any]],
    allowed: set[int],
) -> dict[str, Any]:
    band_counts: Counter[str] = Counter()
    band_harm_counts: Counter[str] = Counter()
    missing_action_counts: Counter[str] = Counter()
    missing_presence_counts: Counter[str] = Counter()
    target_count = 0
    query_count = 0
    target_query_count = 0
    missing_target_count = 0
    missing_query_count = 0
    rank_values = []
    missing_rows = []
    for example in examples:
        query_count += 1
        targets = top_cub_target_rows(example, allowed, top_n=8)
        if targets:
            target_query_count += 1
        harms = cub_harm_atoms(example, allowed)
        ranked = all_action_ranked(example, allowed)
        by_atom = {int(row['atom_id']): row for row in ranked}
        query_missing = 0
        for target in targets:
            target_count += 1
            atom_id = int(target['atom_id'])
            rank_row = by_atom.get(atom_id)
            rank = int(rank_row['rank']) if rank_row else None
            band = rank_band(rank)
            band_counts[band] += 1
            if atom_id in harms:
                band_harm_counts[band] += 1
            if rank is not None:
                rank_values.append(rank)
            if rank is None or rank > 8:
                missing_target_count += 1
                query_missing += 1
                action = str(target.get('action', ''))
                missing_action_counts[action] += 1
                presence = int(rank_row.get('presence', 0)) if rank_row else 0
                missing_presence_counts[str(presence)] += 1
                if len(missing_rows) < 200:
                    missing_rows.append({
                        'action': action,
                        'atom_id': atom_id,
                        'dataset': example['dataset'],
                        'in_harm': atom_id in harms,
                        'presence': presence,
                        'query_id': example['query_id'],
                        'rank': rank,
                        'score': float(rank_row['score']) if rank_row else 0.0,
                    })
        missing_query_count += int(query_missing > 0)
    sorted_ranks = sorted(rank_values)
    rank_p50 = sorted_ranks[len(sorted_ranks) // 2] if sorted_ranks else 0
    rank_p90 = (
        sorted_ranks[min(len(sorted_ranks) - 1, int(len(sorted_ranks) * 0.9))]
        if sorted_ranks else 0
    )
    return {
        'band_counts': summarize(band_counts),
        'band_harm_counts': summarize(band_harm_counts),
        'coverage_at_8': safe_div(target_count - missing_target_count, target_count),
        'missing_action_counts': summarize(missing_action_counts),
        'missing_presence_counts': summarize(missing_presence_counts),
        'missing_query_count': missing_query_count,
        'missing_query_share': safe_div(missing_query_count, query_count),
        'missing_rows_sample': missing_rows,
        'missing_target_count': missing_target_count,
        'missing_target_share': safe_div(missing_target_count, target_count),
        'query_count': query_count,
        'rank_p50': rank_p50,
        'rank_p90': rank_p90,
        'target_count': target_count,
        'target_query_count': target_query_count,
    }


def merge_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    band_counts: Counter[str] = Counter()
    band_harm_counts: Counter[str] = Counter()
    missing_action_counts: Counter[str] = Counter()
    missing_presence_counts: Counter[str] = Counter()
    out = Counter()
    for row in rows:
        band_counts.update(row['band_counts'])
        band_harm_counts.update(row['band_harm_counts'])
        missing_action_counts.update(row['missing_action_counts'])
        missing_presence_counts.update(row['missing_presence_counts'])
        for key in (
            'missing_query_count',
            'missing_target_count',
            'query_count',
            'target_count',
            'target_query_count',
        ):
            out[key] += int(row[key])
    target_count = int(out['target_count'])
    query_count = int(out['query_count'])
    return {
        'band_counts': summarize(band_counts),
        'band_harm_counts': summarize(band_harm_counts),
        'coverage_at_8': safe_div(
            target_count - int(out['missing_target_count']),
            target_count,
        ),
        'missing_action_counts': summarize(missing_action_counts),
        'missing_presence_counts': summarize(missing_presence_counts),
        'missing_query_count': int(out['missing_query_count']),
        'missing_query_share': safe_div(int(out['missing_query_count']), query_count),
        'missing_target_count': int(out['missing_target_count']),
        'missing_target_share': safe_div(int(out['missing_target_count']), target_count),
        'query_count': query_count,
        'target_count': target_count,
        'target_query_count': int(out['target_query_count']),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['macro']
    lines = [
        '# M1248 Missing Target Source Anatomy',
        '',
        'M1248 audits where all-actions top8 misses CUB-specific target atoms.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        f'- Target atoms: `{macro["target_count"]}`',
        f'- Missing target atoms: `{macro["missing_target_count"]}` '
        f'({macro["missing_target_share"]:.4f})',
        f'- Missing-query share: `{macro["missing_query_share"]:.4f}`',
        f'- Coverage@8: `{macro["coverage_at_8"]:.4f}`',
        '',
        '## Rank Bands',
        '',
        '| Band | Targets | HarmOverlap |',
        '| --- | ---: | ---: |',
    ]
    for name, _start, _end in RANK_BANDS:
        lines.append(
            f'| `{name}` | {macro["band_counts"].get(name, 0)} | '
            f'{macro["band_harm_counts"].get(name, 0)} |'
        )
    lines.extend([
        '',
        '## Missing Target Actions',
        '',
        '| Action | MissingTargets |',
        '| --- | ---: |',
    ])
    for action, count in macro['missing_action_counts'].items():
        lines.append(f'| `{action}` | {count} |')
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpret(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    macro = payload['macro']
    missing = float(macro['missing_target_share'])
    top16_extra = (
        int(macro['band_counts'].get('top12', 0))
        + int(macro['band_counts'].get('top16', 0))
    )
    target_count = max(int(macro['target_count']), 1)
    top16_extra_share = top16_extra / target_count
    absent = int(macro['band_counts'].get('absent', 0))
    if absent / target_count >= 0.10:
        return (
            'A material share of target atoms is absent from action rows.  The '
            'next line must change candidate-source coverage, not budget.'
        )
    if top16_extra_share >= 0.10:
        return (
            'Most missing target mass is near the all-actions rank boundary.  '
            'The next useful problem is support-safe variable budget or '
            'rank-boundary calibration, not a new action router.'
        )
    if missing <= 0.05:
        return (
            'Top8 already covers almost all targets on this surface.  Further '
            'candidate-source work should move to native scoring/impact or a '
            'harder surface.'
        )
    return (
        'Missing targets are not explained cleanly by absence or a near-boundary '
        'tail.  Change teacher/source and rerun separability before replay.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
    dataset_summaries = []
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        allowed = allowed_atoms(contrast)
        summary = audit_examples(test_examples, allowed)
        summary['allowed_atom_count'] = len(allowed)
        summary['heldout_dataset'] = heldout
        dataset_summaries.append(summary)
    output_json = args.output_json or (
        args.output_root / 'm1248_missing_target_source_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1248_missing_target_source_anatomy.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'macro': merge_summaries(dataset_summaries),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1248_missing_target_source_anatomy_v1',
        'summaries': dataset_summaries,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'macro': payload['macro'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
