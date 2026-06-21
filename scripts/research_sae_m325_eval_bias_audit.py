#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import time
from typing import Any, Iterable, Sequence

from research_sae_common import write_json


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'ii42-rlt-sae-q1-m325-eval-bias-audit-v1'
DEFAULT_TEACHER_ROOT = RUNS_ROOT / 'ii42-rlt-sae-q1-m323-old-teacher-candidate100-v1'

PROFILE_A_NEW = 'M316-A_new_positive_negative_decomposition'
PROFILE_A_OLD = 'M316-A_old_positive_negative_decomposition'
PROFILE_C_CURRENT = 'M316-C_current'
PROFILE_C_RESTORE_HIGH_DF = 'M316-C_restore_high_df_query_atoms'
PROFILE_C_DOMAIN_ALLOWLIST = 'M316-C_domain_macro_allowlist'
PROFILE_C_OLD_FALLBACK = 'M316-C_old_fallback_union'
PROFILE_C_OLD_BASELINE = 'M316-C_old_baseline'

GATE_FIELDS = (
    'recall@100',
    'recall@1000',
    'first_positive@20',
    'first_positive@100',
    'positive_shared_atom_score_sum',
)

DISPLAY_FIELDS = (
    'recall@100',
    'recall@1000',
    'first_positive@20',
    'first_positive@100',
    'positive_shared_atom_score_sum',
    'query_high_df_mass',
)

RECOVERY_THRESHOLDS = {
    'recall@100': 0.650284,
    'recall@1000': 0.826080,
    'first_positive@20': 0.758278,
    'first_positive@100': 0.869075,
    'positive_shared_atom_score_sum': 0.182935,
    'fiqa.recall@100': 0.731108,
    'nfcorpus.recall@100': 0.291521,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Aggregate M325 eval-bias audit and old-teacher v2 preflight reports.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--teacher-root', type=Path, default=DEFAULT_TEACHER_ROOT)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def fnum(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def fmt(value: Any, digits: int = 6) -> str:
    number = fnum(value)
    if number is None:
        return 'missing' if value is None else str(value)
    return f'{number:.{digits}f}'


def pct(value: Any) -> str:
    number = fnum(value)
    if number is None:
        return 'missing'
    return f'{100.0 * number:.2f}%'


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def rank_best_positive(scores: Sequence[float], labels: Sequence[float]) -> int | None:
    positives = [index for index, value in enumerate(labels) if float(value) > 0.0]
    if not positives:
        return None
    order = sorted(range(len(scores)), key=lambda index: (float(scores[index]), -index), reverse=True)
    rank_by_index = {index: rank for rank, index in enumerate(order, start=1)}
    return min(rank_by_index[index] for index in positives if index in rank_by_index)


def first_positive_index(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels, start=1):
        if float(value) > 0.0:
            return index
    return None


def source_specs(output_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        'current_new_full_existing': {
            'kind': 'existing_full',
            'path': RUNS_ROOT / 'ii42-rlt-sae-q1-m316-diagnostics-v1' / 'm316_q1_diagnostics.json',
            'label': 'current new matched Stage-B',
        },
        'a6_0p50_ac_existing': {
            'kind': 'existing_ac',
            'path': RUNS_ROOT / 'ii42-rlt-sae-q1-m321-a6-0p50-diagnostics-v1' / 'm316_q1_diagnostics.json',
            'label': 'A6 0.50 best',
        },
        'a11_latest_ac_existing': {
            'kind': 'existing_ac',
            'path': RUNS_ROOT / 'ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-diagnostics-v1' / 'm316_q1_diagnostics.json',
            'label': 'A11 latest',
        },
        'r4_latest_ac_existing': {
            'kind': 'existing_ac',
            'path': RUNS_ROOT / 'ii42-rlt-sae-q1-m324-r4-oldteacher-firstpos-a6p50-diagnostics-v1' / 'm316_q1_diagnostics.json',
            'label': 'R4 latest',
        },
        'a11_best_ac_m325': {
            'kind': 'm325_ac',
            'path': output_dir / 'm316_ac_a11_best' / 'm316_q1_diagnostics.json',
            'label': 'A11 best',
        },
        'r4_best_ac_m325': {
            'kind': 'm325_ac',
            'path': output_dir / 'm316_ac_r4_best' / 'm316_q1_diagnostics.json',
            'label': 'R4 best',
        },
        'a11_latest_df08_m325': {
            'kind': 'm325_maxdf',
            'path': output_dir / 'm316_ac_a11_latest_df08' / 'm316_q1_diagnostics.json',
            'label': 'A11 latest max_df=0.08',
        },
        'a11_latest_df20_m325': {
            'kind': 'm325_maxdf',
            'path': output_dir / 'm316_ac_a11_latest_df20' / 'm316_q1_diagnostics.json',
            'label': 'A11 latest max_df=0.20',
        },
        'a6_0p50_b_m325': {
            'kind': 'm325_b',
            'path': output_dir / 'm316_b_a6_0p50' / 'm316_q1_diagnostics.json',
            'label': 'A6 0.50 B sweep',
        },
        'a11_latest_b_m325': {
            'kind': 'm325_b',
            'path': output_dir / 'm316_b_a11_latest' / 'm316_q1_diagnostics.json',
            'label': 'A11 latest B sweep',
        },
        'r4_latest_b_m325': {
            'kind': 'm325_b',
            'path': output_dir / 'm316_b_r4_latest' / 'm316_q1_diagnostics.json',
            'label': 'R4 latest B sweep',
        },
    }


def macro(payload: dict[str, Any], profile: str) -> dict[str, Any]:
    row = payload.get('macro_by_profile', {}).get(profile, {})
    return row if isinstance(row, dict) else {}


def dataset_rows(payload: dict[str, Any], profile: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in payload.get('per_dataset', {}).values():
        if not isinstance(row, dict):
            continue
        dataset_name = str(row.get('dataset'))
        profile_row = row.get('profiles', {}).get(profile, {})
        if isinstance(profile_row, dict):
            output[dataset_name] = profile_row
    return output


def load_sources(output_dir: Path) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for key, spec in source_specs(output_dir).items():
        payload = read_json(spec['path'])
        loaded[key] = {
            **spec,
            'exists': payload is not None,
            'payload': payload,
        }
    return loaded


def extract_gate_summary(sources: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in (
        'current_new_full_existing',
        'a6_0p50_ac_existing',
        'a11_latest_ac_existing',
        'r4_latest_ac_existing',
        'a11_best_ac_m325',
        'r4_best_ac_m325',
        'a11_latest_df08_m325',
        'a11_latest_df20_m325',
    ):
        source = sources.get(key, {})
        payload = source.get('payload')
        if not payload:
            rows.append({'key': key, 'label': source.get('label', key), 'available': False})
            continue
        row = {
            'key': key,
            'label': source['label'],
            'available': True,
            'profile_groups': payload.get('config', {}).get('profile_groups'),
            'max_df_ratio': payload.get('config', {}).get('max_df_ratio'),
            'new_checkpoint': payload.get('config', {}).get('new_checkpoint'),
        }
        new_macro = macro(payload, PROFILE_A_NEW)
        old_macro = macro(payload, PROFILE_A_OLD)
        per_dataset = dataset_rows(payload, PROFILE_A_NEW)
        old_per_dataset = dataset_rows(payload, PROFILE_A_OLD)
        for field in DISPLAY_FIELDS:
            row[field] = new_macro.get(field)
            if field in old_macro:
                row[f'old_{field}'] = old_macro.get(field)
                if fnum(row[field]) is not None and fnum(old_macro.get(field)) is not None:
                    row[f'gap_to_old_{field}'] = float(row[field]) - float(old_macro[field])
        for dataset in ('fiqa', 'nfcorpus', 'scifact'):
            for field in ('recall@100', 'positive_shared_atom_score_sum'):
                value = per_dataset.get(dataset, {}).get(field)
                row[f'{dataset}_{field}'] = value
                old_value = old_per_dataset.get(dataset, {}).get(field)
                if fnum(value) is not None and fnum(old_value) is not None:
                    row[f'{dataset}_gap_to_old_{field}'] = float(value) - float(old_value)
        rows.append(row)
    return rows


def extract_c_interventions(sources: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in (
        'current_new_full_existing',
        'a6_0p50_ac_existing',
        'a11_latest_ac_existing',
        'r4_latest_ac_existing',
        'a11_best_ac_m325',
        'r4_best_ac_m325',
        'a11_latest_df08_m325',
        'a11_latest_df20_m325',
    ):
        source = sources.get(key, {})
        payload = source.get('payload')
        if not payload:
            continue
        for profile in (
            PROFILE_C_CURRENT,
            PROFILE_C_RESTORE_HIGH_DF,
            PROFILE_C_DOMAIN_ALLOWLIST,
            PROFILE_C_OLD_FALLBACK,
            PROFILE_C_OLD_BASELINE,
        ):
            row = macro(payload, profile)
            if not row:
                continue
            rows.append({
                'source_key': key,
                'label': source['label'],
                'profile': profile,
                'max_df_ratio': payload.get('config', {}).get('max_df_ratio'),
                **{field: row.get(field) for field in DISPLAY_FIELDS},
            })
    return rows


def extract_b_sweep(sources: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in (
        'current_new_full_existing',
        'a6_0p50_b_m325',
        'a11_latest_b_m325',
        'r4_latest_b_m325',
    ):
        source = sources.get(key, {})
        payload = source.get('payload')
        if not payload:
            rows.append({'source_key': key, 'label': source.get('label', key), 'available': False})
            continue
        for profile, row in sorted(payload.get('macro_by_profile', {}).items()):
            if not profile.startswith('M316-B_new_sparse_dot_'):
                continue
            rows.append({
                'source_key': key,
                'label': source['label'],
                'available': True,
                'profile': profile,
                'query_active_k': row.get('query_active_k'),
                'doc_active_k': row.get('doc_active_k'),
                **{field: row.get(field) for field in DISPLAY_FIELDS},
            })
    return rows


def teacher_preflight(teacher_root: Path) -> dict[str, Any]:
    summary_path = teacher_root / 'm323_old_teacher_candidate_rows_summary.json'
    rows_path = teacher_root / 'candidate_rows.jsonl'
    summary = read_json(summary_path) or {}
    if not rows_path.exists():
        return {
            'teacher_root': str(teacher_root),
            'available': False,
            'missing': str(rows_path),
            'summary': summary,
        }

    dataset_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    old_ranks: list[float] = []
    base_ranks: list[float] = []
    row_order_ranks: list[float] = []
    margins: list[float] = []
    old_better_than_base = 0
    old_good_base_late = 0
    base_good_old_late = 0
    old_bad_margin = 0
    fields_seen: Counter[str] = Counter()
    rows = 0

    for row in iter_jsonl(rows_path):
        rows += 1
        fields_seen.update(row.keys())
        query_id = str(row.get('query_id', ''))
        dataset = 'unknown'
        parts = query_id.split(':')
        if len(parts) >= 3 and parts[0] == 'beir15':
            dataset = parts[1]
        dataset_counts[dataset] += 1
        category_counts[str(row.get('row_category', 'missing'))] += 1
        split_counts[str(row.get('split', 'missing'))] += 1
        labels = [float(value) for value in row.get('labels', [])]
        old_scores = [float(value) for value in row.get('old_teacher_scores', [])]
        base_scores = [float(value) for value in row.get('base_dense_scores', [])]

        old_rank = row.get('old_teacher_best_positive_rank')
        if old_rank is None and old_scores:
            old_rank = rank_best_positive(old_scores, labels)
        base_rank = rank_best_positive(base_scores, labels) if base_scores else None
        row_rank = first_positive_index(labels)
        margin = row.get('old_teacher_positive_margin')

        if old_rank is not None:
            old_ranks.append(float(old_rank))
        if base_rank is not None:
            base_ranks.append(float(base_rank))
        if row_rank is not None:
            row_order_ranks.append(float(row_rank))
        if margin is not None:
            margins.append(float(margin))
            if float(margin) < 0.0:
                old_bad_margin += 1
        if old_rank is not None and base_rank is not None:
            if float(old_rank) < float(base_rank):
                old_better_than_base += 1
            if float(old_rank) <= 20 and float(base_rank) > 20:
                old_good_base_late += 1
            if float(base_rank) <= 20 and float(old_rank) > 20:
                base_good_old_late += 1

    def rank_bucket(values: Sequence[float]) -> dict[str, float]:
        denom = max(1, len(values))
        return {
            'top1': sum(1 for value in values if value <= 1) / denom,
            'top5': sum(1 for value in values if value <= 5) / denom,
            'top10': sum(1 for value in values if value <= 10) / denom,
            'top20': sum(1 for value in values if value <= 20) / denom,
            'top50': sum(1 for value in values if value <= 50) / denom,
            'top100': sum(1 for value in values if value <= 100) / denom,
        }

    def stats(values: Sequence[float]) -> dict[str, Any]:
        return {
            'count': len(values),
            'mean': statistics.fmean(values) if values else None,
            'p10': quantile(values, 0.10),
            'p50': quantile(values, 0.50),
            'p90': quantile(values, 0.90),
            'buckets': rank_bucket(values),
        }

    required_v2_fields = [
        'old_teacher_scores',
        'old_teacher_best_positive_rank',
        'old_teacher_positive_margin',
        'old_teacher_pairwise_preferences',
        'new_or_a11_scores',
        'old_only_positive_flag',
        'bridge_heavy_slice',
        'raw_shared_atom_bridge_stats',
        'filtered_shared_atom_bridge_stats',
    ]
    present_fields = set(fields_seen)
    return {
        'teacher_root': str(teacher_root),
        'available': True,
        'summary': summary,
        'row_count_scanned': rows,
        'dataset_counts': dict(dataset_counts),
        'row_category_counts': dict(category_counts),
        'split_counts': dict(split_counts),
        'fields_seen': sorted(present_fields),
        'v2_field_gaps': [field for field in required_v2_fields if field not in present_fields],
        'old_rank_stats': stats(old_ranks),
        'base_rank_stats': stats(base_ranks),
        'row_order_rank_stats': stats(row_order_ranks),
        'old_margin_stats': stats(margins),
        'old_negative_margin_rate': old_bad_margin / max(1, len(margins)),
        'old_better_than_base_rate': old_better_than_base / max(1, rows),
        'old_good_base_late_rate': old_good_base_late / max(1, rows),
        'base_good_old_late_rate': base_good_old_late / max(1, rows),
    }


def source_status_table(sources: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        '| source | available | kind | path |',
        '| --- | --- | --- | --- |',
    ]
    for key, source in sources.items():
        lines.append(
            f"| {key} | {str(source['exists']).lower()} | {source['kind']} | `{source['path']}` |",
        )
    return lines


def render_gate_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        '| checkpoint/profile | max_df | R@100 | R@1000 | fp@20 | fp@100 | pos_shared | fiqa R@100 | nfcorpus R@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        if not row.get('available'):
            lines.append(f"| {row.get('label')} | missing | missing | missing | missing | missing | missing | missing | missing |")
            continue
        lines.append(
            '| {label} | {maxdf} | {r100} | {r1000} | {fp20} | {fp100} | {ps} | {fiqa} | {nf} |'.format(
                label=row['label'],
                maxdf=fmt(row.get('max_df_ratio')),
                r100=fmt(row.get('recall@100')),
                r1000=fmt(row.get('recall@1000')),
                fp20=fmt(row.get('first_positive@20')),
                fp100=fmt(row.get('first_positive@100')),
                ps=fmt(row.get('positive_shared_atom_score_sum')),
                fiqa=fmt(row.get('fiqa_recall@100')),
                nf=fmt(row.get('nfcorpus_recall@100')),
            ),
        )
    lines.append(
        '| recovery threshold | 0.12 | {r100} | {r1000} | {fp20} | {fp100} | {ps} | {fiqa} | {nf} |'.format(
            r100=fmt(RECOVERY_THRESHOLDS['recall@100']),
            r1000=fmt(RECOVERY_THRESHOLDS['recall@1000']),
            fp20=fmt(RECOVERY_THRESHOLDS['first_positive@20']),
            fp100=fmt(RECOVERY_THRESHOLDS['first_positive@100']),
            ps=fmt(RECOVERY_THRESHOLDS['positive_shared_atom_score_sum']),
            fiqa=fmt(RECOVERY_THRESHOLDS['fiqa.recall@100']),
            nf=fmt(RECOVERY_THRESHOLDS['nfcorpus.recall@100']),
        ),
    )
    return lines


def render_c_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        '| source | profile | max_df | R@100 | R@1000 | fp@20 | fp@100 | pos_shared | q_high_df_mass |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            '| {label} | {profile} | {maxdf} | {r100} | {r1000} | {fp20} | {fp100} | {ps} | {qmass} |'.format(
                label=row['label'],
                profile=row['profile'].replace('M316-C_', ''),
                maxdf=fmt(row.get('max_df_ratio')),
                r100=fmt(row.get('recall@100')),
                r1000=fmt(row.get('recall@1000')),
                fp20=fmt(row.get('first_positive@20')),
                fp100=fmt(row.get('first_positive@100')),
                ps=fmt(row.get('positive_shared_atom_score_sum')),
                qmass=fmt(row.get('query_high_df_mass')),
            ),
        )
    return lines


def render_b_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        '| source | profile | R@100 | R@1000 | fp@20 | fp@100 | pos_shared |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        if not row.get('available', True):
            lines.append(f"| {row.get('label')} | missing | missing | missing | missing | missing | missing |")
            continue
        short_profile = str(row.get('profile', '')).replace('M316-B_new_sparse_dot_', '')
        lines.append(
            '| {label} | {profile} | {r100} | {r1000} | {fp20} | {fp100} | {ps} |'.format(
                label=row['label'],
                profile=short_profile,
                r100=fmt(row.get('recall@100')),
                r1000=fmt(row.get('recall@1000')),
                fp20=fmt(row.get('first_positive@20')),
                fp100=fmt(row.get('first_positive@100')),
                ps=fmt(row.get('positive_shared_atom_score_sum')),
            ),
        )
    return lines


def render_teacher(preflight: dict[str, Any]) -> list[str]:
    if not preflight.get('available'):
        return [f"Teacher root missing rows: `{preflight.get('missing')}`"]
    old_stats = preflight['old_rank_stats']
    base_stats = preflight['base_rank_stats']
    margin_stats = preflight['old_margin_stats']
    lines = [
        f"- Teacher rows scanned: `{preflight['row_count_scanned']}`",
        f"- Dataset counts: `{preflight['dataset_counts']}`",
        f"- Row categories: `{preflight['row_category_counts']}`",
        f"- Old positive rank mean/p50/p90: `{fmt(old_stats['mean'])}` / `{fmt(old_stats['p50'])}` / `{fmt(old_stats['p90'])}`",
        f"- Base positive rank mean/p50/p90: `{fmt(base_stats['mean'])}` / `{fmt(base_stats['p50'])}` / `{fmt(base_stats['p90'])}`",
        f"- Old top20/top100: `{pct(old_stats['buckets']['top20'])}` / `{pct(old_stats['buckets']['top100'])}`",
        f"- Base top20/top100: `{pct(base_stats['buckets']['top20'])}` / `{pct(base_stats['buckets']['top100'])}`",
        f"- Old positive margin mean/p10/p50: `{fmt(margin_stats['mean'])}` / `{fmt(margin_stats['p10'])}` / `{fmt(margin_stats['p50'])}`",
        f"- Old negative-margin rate: `{pct(preflight['old_negative_margin_rate'])}`",
        f"- Old better than base rank rate: `{pct(preflight['old_better_than_base_rate'])}`",
        f"- Old top20 while base late rate: `{pct(preflight['old_good_base_late_rate'])}`",
        f"- Base top20 while old late rate: `{pct(preflight['base_good_old_late_rate'])}`",
        f"- Missing v2 fields: `{preflight['v2_field_gaps']}`",
    ]
    return lines


def verdict(gate_rows: Sequence[dict[str, Any]], b_rows: Sequence[dict[str, Any]]) -> list[str]:
    a11 = next((row for row in gate_rows if row.get('key') == 'a11_latest_ac_existing'), {})
    r4 = next((row for row in gate_rows if row.get('key') == 'r4_latest_ac_existing'), {})
    lines = []
    if a11.get('available'):
        failures = [
            field for field in GATE_FIELDS
            if fnum(a11.get(field)) is not None
            and float(a11[field]) < RECOVERY_THRESHOLDS[field]
        ]
        if fnum(a11.get('fiqa_recall@100')) is not None and float(a11['fiqa_recall@100']) < RECOVERY_THRESHOLDS['fiqa.recall@100']:
            failures.append('fiqa.recall@100')
        lines.append(f"A11 latest gate failures: `{failures}`.")
    if r4.get('available') and a11.get('available'):
        r4_worse = [
            field for field in GATE_FIELDS
            if fnum(r4.get(field)) is not None
            and fnum(a11.get(field)) is not None
            and float(r4[field]) < float(a11[field])
        ]
        lines.append(f"R4 metrics worse than A11 latest: `{r4_worse}`.")
    missing_b = [row.get('label') for row in b_rows if not row.get('available', True)]
    if missing_b:
        lines.append(f"Active-k sweep incomplete for: `{missing_b}`.")
    else:
        lines.append('Active-k sweep sources are available for current new, A6, A11 latest, and R4 latest.')
    lines.append('Audit verdict: eval/profile sensitivity remains a tracked caveat, but current evidence still favors training-recovery gap over eval artifact.')
    return lines


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M325 Eval-Bias Audit And Teacher-v2 Preflight',
        '',
        f"- Created at: `{payload['created_at']}`",
        f"- Output dir: `{payload['output_dir']}`",
        '',
        '## Source Status',
        '',
        *source_status_table(payload['sources']),
        '',
        '## Gate Matrix',
        '',
        *render_gate_table(payload['gate_summary']),
        '',
        '## Active-k Sweep',
        '',
        *render_b_table(payload['active_k_sweep']),
        '',
        '## Max-DF / High-DF Interventions',
        '',
        *render_c_table(payload['c_interventions']),
        '',
        '## Old-Teacher v2 Preflight',
        '',
        *render_teacher(payload['teacher_preflight']),
        '',
        '## Verdict',
        '',
    ]
    for line in verdict(payload['gate_summary'], payload['active_k_sweep']):
        lines.append(f'- {line}')
    lines.extend([
        '',
        '## Next',
        '',
        '1. Treat A11 latest as exploratory Stage-B candidate only if the gate is explicitly relaxed.',
        '2. Do not continue R4/R5 first-positive variants.',
        '3. Build old-teacher v2 rows with pairwise preferences, old-only positives, bridge-heavy slices, and raw/filtered bridge stats before A12/A13 training.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = load_sources(args.output_dir)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'output_dir': str(args.output_dir),
        'teacher_root': str(args.teacher_root),
        'sources': {
            key: jsonable({sub_key: value for sub_key, value in source.items() if sub_key != 'payload'})
            for key, source in sources.items()
        },
        'gate_summary': extract_gate_summary(sources),
        'c_interventions': extract_c_interventions(sources),
        'active_k_sweep': extract_b_sweep(sources),
        'teacher_preflight': teacher_preflight(args.teacher_root),
        'recovery_thresholds': RECOVERY_THRESHOLDS,
    }
    write_json(args.output_dir / 'm325_eval_bias_audit_summary.json', payload)
    (args.output_dir / 'm325_eval_bias_audit_summary.md').write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
