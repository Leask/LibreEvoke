#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_REGISTRY = (
    RUNS_ROOT
    / 'rankstage-l2-rootcause-ood-v2'
    / 'ii42-rankstage-l2-s60-rootcause-audit_20260708T1620Z'
    / 'ood_root_cause_registry.jsonl'
)
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-rootcause-ood-v2'
NON_PSEUDO_LABELS = {'human_qrel', 'weak_qrel', 'qrel_unknown', 'unknown'}
POSITIVE_BUCKETS = (
    'positive@0',
    'positive@1-4',
    'positive@5-9',
    'positive@10-19',
    'positive@20+',
    'none',
)


@dataclass(frozen=True)
class PackSpec:
    name: str
    description: str
    selector: Callable[[dict[str, Any]], bool]
    mode: str


def log(message: str) -> None:
    print(f'[rankstage_l2_validation_pack] {message}', flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build V0-V6 RankStage-L2 validation candidate roots from an '
            'OOD root-cause registry.'
        ),
    )
    parser.add_argument('--registry', type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--pack-row-cap', type=int, default=400)
    parser.add_argument('--per-source-cap', type=int, default=80)
    parser.add_argument('--per-bucket-cap', type=int, default=80)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42910)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def slugify(value: str, max_len: int = 96) -> str:
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('_')
    if not text:
        text = 'unknown'
    return text[:max_len]


def source_slug(root: str) -> str:
    path = Path(root)
    parent = path.parent.name
    name = path.name
    return slugify(f'{parent}_{name}', max_len=120)


def prefixed_id(root_slug: str, value: str) -> str:
    return f'{root_slug}::{value}'


def positive_count(row: dict[str, Any]) -> int:
    try:
        return int(row.get('positive_count') or 0)
    except (TypeError, ValueError):
        return 0


def first_rank(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_non_pseudo(row: dict[str, Any]) -> bool:
    return str(row.get('label_source') or 'unknown') in NON_PSEUDO_LABELS


def has_positive(row: dict[str, Any]) -> bool:
    return positive_count(row) > 0


def pack_specs() -> list[PackSpec]:
    return [
        PackSpec(
            name='V0_id_imitation_holdout',
            description='Original synthetic ID holdout; imitation smoke only, not promotion.',
            selector=lambda row: (
                has_positive(row)
                and str(row.get('bank')) == 'mixed7_holdout_balanced'
                and str(row.get('label_source')) == 'qwen_pseudo'
            ),
            mode='cap',
        ),
        PackSpec(
            name='V1_source_balanced_synthetic_holdout',
            description='Qwen pseudo rows capped per source_family to avoid a dominant source.',
            selector=lambda row: (
                has_positive(row)
                and str(row.get('label_source')) == 'qwen_pseudo'
                and str(row.get('surface')) != 'train'
            ),
            mode='source_balanced',
        ),
        PackSpec(
            name='V2_positive_position_stratified',
            description='Non-train rows stratified by original positive-position bucket.',
            selector=lambda row: (
                has_positive(row)
                and str(row.get('surface')) != 'train'
            ),
            mode='positive_position_balanced',
        ),
        PackSpec(
            name='V3_base_teacher_agree_noop',
            description='No-op preservation monitor: base and teacher both already put a qrel positive first.',
            selector=lambda row: (
                has_positive(row)
                and is_non_pseudo(row)
                and first_rank(row, 'base_first_positive_rank') == 1
                and first_rank(row, 'teacher_first_positive_rank') == 1
            ),
            mode='cap',
        ),
        PackSpec(
            name='V4_teacher_base_conflict',
            description='Rows where teacher/base/qrel semantics can disagree.',
            selector=lambda row: (
                has_positive(row)
                and is_non_pseudo(row)
                and (
                    row.get('teacher_top_is_qrel_positive') is False
                    or first_rank(row, 'base_first_positive_rank')
                    != first_rank(row, 'teacher_first_positive_rank')
                )
            ),
            mode='cap',
        ),
        PackSpec(
            name='V5_domain_transfer_qrel',
            description='Domain-transfer human/weak/unknown qrel rows.',
            selector=lambda row: (
                has_positive(row)
                and str(row.get('surface')) == 'domain_transfer'
                and is_non_pseudo(row)
            ),
            mode='source_balanced',
        ),
        PackSpec(
            name='V6_strict_ood_qrel',
            description='Strict-OOD human/weak/unknown qrel rows.',
            selector=lambda row: (
                has_positive(row)
                and str(row.get('surface')) == 'strict_ood'
                and is_non_pseudo(row)
            ),
            mode='source_balanced',
        ),
    ]


def stable_row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get('candidate_root') or ''),
        str(row.get('row_id') or ''),
        str(row.get('query_id') or ''),
    )


def sample_cap(
    rows: Sequence[dict[str, Any]],
    *,
    cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    rows = list(rows)
    rng.shuffle(rows)
    return rows[: max(0, int(cap))]


def sample_source_balanced(
    rows: Sequence[dict[str, Any]],
    *,
    cap: int,
    per_source_cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get('source_family') or 'unknown'), []).append(row)
    selected: list[dict[str, Any]] = []
    for source in sorted(groups):
        group = groups[source]
        rng.shuffle(group)
        selected.extend(group[: max(0, int(per_source_cap))])
    rng.shuffle(selected)
    return selected[: max(0, int(cap))]


def sample_positive_position_balanced(
    rows: Sequence[dict[str, Any]],
    *,
    cap: int,
    per_bucket_cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get('positive_position_bucket') or 'unknown'), []).append(row)
    selected: list[dict[str, Any]] = []
    for bucket in POSITIVE_BUCKETS:
        group = groups.get(bucket, [])
        rng.shuffle(group)
        selected.extend(group[: max(0, int(per_bucket_cap))])
    remaining = [
        row
        for bucket, group in groups.items()
        if bucket not in POSITIVE_BUCKETS
        for row in group
    ]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, int(per_bucket_cap))])
    rng.shuffle(selected)
    return selected[: max(0, int(cap))]


def select_pack_rows(
    registry_rows: Sequence[dict[str, Any]],
    *,
    spec: PackSpec,
    cap: int,
    per_source_cap: int,
    per_bucket_cap: int,
    seed: int,
) -> list[dict[str, Any]]:
    candidates = [row for row in registry_rows if spec.selector(row)]
    rng = random.Random(seed)
    if spec.mode == 'source_balanced':
        selected = sample_source_balanced(
            candidates,
            cap=cap,
            per_source_cap=per_source_cap,
            rng=rng,
        )
    elif spec.mode == 'positive_position_balanced':
        selected = sample_positive_position_balanced(
            candidates,
            cap=cap,
            per_bucket_cap=per_bucket_cap,
            rng=rng,
        )
    else:
        selected = sample_cap(candidates, cap=cap, rng=rng)

    seen: set[tuple[str, str, str]] = set()
    output: list[dict[str, Any]] = []
    for row in selected:
        key = stable_row_key(row)
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
    return output


def registry_counts(rows: Sequence[dict[str, Any]], key: str) -> dict[str, int]:
    output: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key) or 'unknown')
        output[value] = output.get(value, 0) + 1
    return dict(sorted(output.items()))


def index_candidate_rows(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    with (root / 'candidate_rows.jsonl').open(encoding='utf-8') as handle:
        for fallback_index, line in enumerate(handle):
            row = json.loads(line)
            row_id = str(row.get('id') or fallback_index)
            query_id = str(row.get('query_id') or '')
            output[(row_id, query_id)] = row
    return output


def scan_jsonl_by_ids(path: Path, ids: set[str]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    if not ids:
        return output
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            row_id = str(row.get('id') or '')
            if row_id in ids:
                output[row_id] = row
                if len(output) >= len(ids):
                    break
    return output


def materialize_pack(
    *,
    spec: PackSpec,
    rows: Sequence[dict[str, Any]],
    pack_root: Path,
    candidate_k: int,
) -> dict[str, Any]:
    pack_root.mkdir(parents=True, exist_ok=True)
    by_root: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_root.setdefault(str(row['candidate_root']), []).append(row)

    candidate_rows: list[dict[str, Any]] = []
    query_rows_out: list[dict[str, Any]] = []
    doc_rows_out: list[dict[str, Any]] = []
    missing: dict[str, int] = {
        'candidate_rows': 0,
        'queries': 0,
        'documents': 0,
        'short_candidates': 0,
    }
    used_queries: set[str] = set()
    used_docs: set[str] = set()

    for root_text, selected in sorted(by_root.items()):
        root = Path(root_text)
        root_slug = source_slug(root_text)
        raw_by_key = index_candidate_rows(root)
        raw_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
        query_ids: set[str] = set()
        doc_ids: set[str] = set()
        for registry_row in selected:
            key = (str(registry_row.get('row_id') or ''), str(registry_row.get('query_id') or ''))
            raw = raw_by_key.get(key)
            if raw is None:
                missing['candidate_rows'] += 1
                continue
            raw_doc_ids = [str(value) for value in raw.get('candidate_doc_ids') or []]
            if len(raw_doc_ids) < int(candidate_k):
                missing['short_candidates'] += 1
                continue
            raw_rows.append((registry_row, raw))
            query_ids.add(str(raw.get('query_id') or ''))
            doc_ids.update(raw_doc_ids[: int(candidate_k)])

        query_by_id = scan_jsonl_by_ids(root / 'queries.jsonl', query_ids)
        doc_by_id = scan_jsonl_by_ids(root / 'documents.jsonl', doc_ids)

        for registry_row, raw in raw_rows:
            query_id = str(raw.get('query_id') or '')
            raw_doc_ids = [str(value) for value in raw.get('candidate_doc_ids') or []]
            top_doc_ids = raw_doc_ids[: int(candidate_k)]
            if query_id not in query_by_id:
                missing['queries'] += 1
                continue
            missing_docs = [doc_id for doc_id in top_doc_ids if doc_id not in doc_by_id]
            if missing_docs:
                missing['documents'] += len(missing_docs)
                continue

            row_out = dict(raw)
            row_out['id'] = f'{spec.name}:{root_slug}:{raw.get("id") or len(candidate_rows)}'
            row_out['query_id'] = prefixed_id(root_slug, query_id)
            row_out['candidate_doc_ids'] = [prefixed_id(root_slug, doc_id) for doc_id in raw_doc_ids]
            if isinstance(row_out.get('teacher_pseudo_positive_doc_ids'), list):
                row_out['teacher_pseudo_positive_doc_ids'] = [
                    prefixed_id(root_slug, str(doc_id))
                    for doc_id in row_out['teacher_pseudo_positive_doc_ids']
                ]
            row_out['validation_pack'] = spec.name
            row_out['validation_pack_description'] = spec.description
            row_out['source_candidate_root'] = root_text
            row_out['source_row_id'] = str(raw.get('id') or '')
            row_out['source_query_id'] = query_id
            row_out['registry_surface'] = registry_row.get('surface')
            row_out['registry_label_source'] = registry_row.get('label_source')
            row_out['registry_positive_position_bucket'] = registry_row.get('positive_position_bucket')
            row_out['registry_base_first_positive_rank'] = registry_row.get('base_first_positive_rank')
            row_out['registry_teacher_first_positive_rank'] = registry_row.get('teacher_first_positive_rank')
            candidate_rows.append(row_out)

            pref_query_id = prefixed_id(root_slug, query_id)
            if pref_query_id not in used_queries:
                query_out = dict(query_by_id[query_id])
                query_out['id'] = pref_query_id
                metadata = dict(query_out.get('metadata') or {})
                metadata.update(
                    {
                        'source_candidate_root': root_text,
                        'source_query_id': query_id,
                        'validation_pack': spec.name,
                    },
                )
                query_out['metadata'] = metadata
                query_rows_out.append(query_out)
                used_queries.add(pref_query_id)

            for doc_id in top_doc_ids:
                pref_doc_id = prefixed_id(root_slug, doc_id)
                if pref_doc_id in used_docs:
                    continue
                doc_out = dict(doc_by_id[doc_id])
                doc_out['id'] = pref_doc_id
                metadata = dict(doc_out.get('metadata') or {})
                metadata.update(
                    {
                        'source_candidate_root': root_text,
                        'source_doc_id': doc_id,
                        'validation_pack': spec.name,
                    },
                )
                doc_out['metadata'] = metadata
                doc_rows_out.append(doc_out)
                used_docs.add(pref_doc_id)

    write_jsonl(pack_root / 'candidate_rows.jsonl', candidate_rows)
    write_jsonl(pack_root / 'queries.jsonl', query_rows_out)
    write_jsonl(pack_root / 'documents.jsonl', doc_rows_out)
    return {
        'pack': spec.name,
        'description': spec.description,
        'candidate_root': str(pack_root),
        'selected_registry_rows': len(rows),
        'materialized_rows': len(candidate_rows),
        'queries': len(query_rows_out),
        'documents': len(doc_rows_out),
        'source_roots': len(by_root),
        'missing': missing,
        'by_surface': registry_counts(rows, 'surface'),
        'by_label_source': registry_counts(rows, 'label_source'),
        'by_positive_position': registry_counts(rows, 'positive_position_bucket'),
        'by_source_family': registry_counts(rows, 'source_family'),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    run_root = args.output_dir / args.run_name
    candidate_roots_dir = run_root / 'candidate_roots'
    candidate_roots_dir.mkdir(parents=True, exist_ok=True)
    log(f'loading registry: {args.registry}')
    registry_rows = read_jsonl(args.registry)
    log(f'loaded registry rows={len(registry_rows)}')

    selections: dict[str, list[dict[str, Any]]] = {}
    pack_summaries: list[dict[str, Any]] = []
    selected_rows_for_log: list[dict[str, Any]] = []
    for spec_index, spec in enumerate(pack_specs()):
        selected = select_pack_rows(
            registry_rows,
            spec=spec,
            cap=int(args.pack_row_cap),
            per_source_cap=int(args.per_source_cap),
            per_bucket_cap=int(args.per_bucket_cap),
            seed=int(args.seed) + spec_index * 997,
        )
        selections[spec.name] = selected
        log(f'selected {spec.name}: rows={len(selected)}')
        for row in selected:
            selected_rows_for_log.append(
                {
                    'validation_pack': spec.name,
                    'description': spec.description,
                    **row,
                },
            )

    write_jsonl(run_root / 'validation_pack_selection.jsonl', selected_rows_for_log)

    for spec in pack_specs():
        log(f'materializing {spec.name}')
        summary = materialize_pack(
            spec=spec,
            rows=selections[spec.name],
            pack_root=candidate_roots_dir / spec.name,
            candidate_k=int(args.candidate_k),
        )
        pack_summaries.append(summary)
        log(
            f'materialized {spec.name}: rows={summary["materialized_rows"]} '
            f'queries={summary["queries"]} docs={summary["documents"]}',
        )

    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'registry': str(args.registry),
        'output_dir': str(run_root),
        'candidate_roots_dir': str(candidate_roots_dir),
        'candidate_k': int(args.candidate_k),
        'pack_row_cap': int(args.pack_row_cap),
        'per_source_cap': int(args.per_source_cap),
        'per_bucket_cap': int(args.per_bucket_cap),
        'seed': int(args.seed),
        'packs': pack_summaries,
    }
    write_json(run_root / 'validation_pack_summary.json', summary)
    write_markdown(run_root / 'validation_pack_summary.md', summary)
    return summary


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# {summary['run_name']}",
        '',
        '## Inputs',
        '',
        f"- registry: `{summary['registry']}`",
        f"- candidate_roots_dir: `{summary['candidate_roots_dir']}`",
        f"- candidate_k: `{summary['candidate_k']}`",
        f"- pack_row_cap: `{summary['pack_row_cap']}`",
        '',
        '## Packs',
        '',
        '| pack | rows | queries | docs | source roots | missing candidate/query/doc |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for pack in summary['packs']:
        missing = pack['missing']
        lines.append(
            '| {pack} | {materialized_rows} | {queries} | {documents} | {source_roots} | '
            '{candidate_rows}/{queries_missing}/{documents_missing} |'.format(
                pack=pack['pack'],
                materialized_rows=pack['materialized_rows'],
                queries=pack['queries'],
                documents=pack['documents'],
                source_roots=pack['source_roots'],
                candidate_rows=missing.get('candidate_rows', 0),
                queries_missing=missing.get('queries', 0),
                documents_missing=missing.get('documents', 0),
            ),
        )
    lines.extend(['', '## Candidate Roots', ''])
    for pack in summary['packs']:
        lines.append(f"- `{pack['pack']}`: `{pack['candidate_root']}`")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    summary = evaluate(args)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': summary['output_dir'],
                'packs': {
                    pack['pack']: pack['materialized_rows']
                    for pack in summary['packs']
                },
                'summary_json': str(Path(summary['output_dir']) / 'validation_pack_summary.json'),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
