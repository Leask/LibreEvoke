#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-rootcause-ood-v2'
DEFAULT_Q1_TRAIN_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean_regen_20260624'
    / 'q1_train_pplx_candidate_root_h160_clean'
)
DEFAULT_P15_TRAIN_ROOT = (
    RUNS_ROOT
    / 'rankstage-l2-s26-full-data-v1'
    / 'ii42-rankstage-l2-s26a-clean-id-full-data-conservative_20260707T044042Z'
    / 'candidate_roots'
    / 'p15_train_all_local20'
)
DEFAULT_PSEUDO_TRAIN_ROOT = (
    RUNS_ROOT
    / 'rankstage-l2-s34-bm25free-balanced-full-v1'
    / 'data'
    / 'ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z'
    / 'candidate_roots'
    / 'mixed7_train_balanced_full_bm25free'
)


@dataclass(frozen=True)
class SliceSpec:
    name: str
    source_name: str
    label_sources: frozenset[str]
    actions: frozenset[str]
    cap: int
    row_weight: float


@dataclass(frozen=True)
class SelectedRow:
    slice_name: str
    source_name: str
    root: Path
    raw: dict[str, Any]
    label_source: str
    action: str
    position_bucket: str
    row_weight: float


def log(message: str) -> None:
    print(f'[rankstage_l2_semantic_train_mix] {message}', flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a semantically balanced RankStage-L2 train candidate root.',
    )
    parser.add_argument('--q1-train-root', type=Path, default=DEFAULT_Q1_TRAIN_ROOT)
    parser.add_argument('--p15-train-root', type=Path, default=DEFAULT_P15_TRAIN_ROOT)
    parser.add_argument('--pseudo-train-root', type=Path, default=DEFAULT_PSEUDO_TRAIN_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--seed', type=int, default=43310)
    parser.add_argument('--source-prefix', default='rankstage_l2_s66_semantic_mix')
    parser.add_argument('--q1-human-preserve-cap', type=int, default=1800)
    parser.add_argument('--q1-weak-preserve-cap', type=int, default=600)
    parser.add_argument('--q1-human-rescue-cap', type=int, default=800)
    parser.add_argument('--p15-preserve-cap', type=int, default=2000)
    parser.add_argument('--p15-rescue-cap', type=int, default=1000)
    parser.add_argument('--p15-reorder-cap', type=int, default=500)
    parser.add_argument('--pseudo-preserve-cap', type=int, default=1200)
    parser.add_argument('--pseudo-rescue-cap', type=int, default=2500)
    parser.add_argument('--qrel-row-weight', type=float, default=1.25)
    parser.add_argument('--pseudo-row-weight', type=float, default=0.75)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def slugify(value: str, max_len: int = 96) -> str:
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('_')
    return (text or 'unknown')[:max_len]


def source_slug(root: Path) -> str:
    return slugify(f'{root.parent.name}_{root.name}', max_len=120)


def prefixed_id(root_slug: str, value: str) -> str:
    return f'{root_slug}::{value}'


def first_positive_rank(labels: Sequence[Any], candidate_k: int) -> int | None:
    for index, value in enumerate(labels[:candidate_k]):
        try:
            if float(value) > 0.0:
                return index + 1
        except (TypeError, ValueError):
            continue
    return None


def teacher_first_positive_rank(
    labels: Sequence[Any],
    dense_scores: Sequence[Any],
    candidate_k: int,
) -> int | None:
    scored: list[tuple[float, int, bool]] = []
    for index, (label, score) in enumerate(zip(labels[:candidate_k], dense_scores[:candidate_k])):
        try:
            scored.append((float(score), index, float(label) > 0.0))
        except (TypeError, ValueError):
            continue
    for rank, (_, _, is_positive) in enumerate(
        sorted(scored, key=lambda item: (item[0], -item[1]), reverse=True),
        start=1,
    ):
        if is_positive:
            return rank
    return None


def positive_position_bucket(rank: int | None) -> str:
    if rank is None:
        return 'none'
    if rank == 1:
        return 'positive@0'
    if rank <= 5:
        return 'positive@1-4'
    if rank <= 10:
        return 'positive@5-9'
    if rank <= 20:
        return 'positive@10-19'
    return 'positive@20+'


def normalize_action(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    aliases = {
        'noop': 'preserve',
        'no_op': 'preserve',
        'base_teacher_agree_noop': 'preserve',
        'teacher_base_agree': 'preserve',
        'teacher_rescue': 'rescue',
        'rescue_to_teacher': 'rescue',
        'topk_reorder': 'reorder_within_topk',
        'reorder': 'reorder_within_topk',
        'conflict': 'teacher_conflict',
    }
    return aliases.get(text, text or None)


def derive_action(row: dict[str, Any], labels: Sequence[Any], candidate_k: int) -> str:
    explicit = normalize_action(
        row.get('action_semantics')
        or row.get('registry_action_semantics')
        or row.get('teacher_vs_base_action'),
    )
    if explicit is not None:
        return explicit
    base_rank = first_positive_rank(labels, candidate_k)
    teacher_rank = teacher_first_positive_rank(
        labels,
        row.get('dense_scores') or [],
        candidate_k,
    )
    if teacher_rank is None:
        return 'teacher_conflict'
    if base_rank == 1 and teacher_rank == 1:
        return 'preserve'
    if base_rank is not None and teacher_rank < base_rank:
        return 'rescue'
    if base_rank is not None and base_rank <= 3 and teacher_rank <= 3:
        return 'reorder_within_topk'
    return 'unknown'


def normalize_label_source(row: dict[str, Any], source_name: str) -> str:
    raw = str(
        row.get('label_source')
        or row.get('registry_label_source')
        or 'unknown',
    )
    if raw not in {'', 'unknown'}:
        return raw
    category = str(row.get('row_category') or '').strip()
    if category == 'human_qrel':
        return 'human_qrel'
    if category == 'weak_qrel':
        return 'weak_qrel'
    if category.startswith('stackexchange_'):
        return 'weak_qrel'
    if category == 'qa_m7_stage2_budgeted_union':
        return 'qrel_train'
    if source_name == 'q1_train':
        return 'q1_train_unknown'
    if source_name == 'p15_train':
        return 'qrel_train'
    return raw or 'unknown'


def truncate_list(row: dict[str, Any], key: str, candidate_k: int) -> None:
    value = row.get(key)
    if isinstance(value, list):
        row[key] = value[:candidate_k]


def source_family(row: dict[str, Any], root: Path) -> str:
    return str(row.get('source_family') or root.name)


def sample_balanced_by_family(
    rows: list[SelectedRow],
    *,
    cap: int,
    rng: random.Random,
) -> list[SelectedRow]:
    if cap <= 0:
        return []
    groups: dict[str, list[SelectedRow]] = {}
    for row in rows:
        groups.setdefault(source_family(row.raw, row.root), []).append(row)
    for group_rows in groups.values():
        rng.shuffle(group_rows)
    selected: list[SelectedRow] = []
    keys = list(groups)
    while keys and len(selected) < cap:
        rng.shuffle(keys)
        next_keys: list[str] = []
        for key in keys:
            group_rows = groups[key]
            if not group_rows:
                continue
            selected.append(group_rows.pop())
            if group_rows:
                next_keys.append(key)
            if len(selected) >= cap:
                break
        keys = next_keys
    rng.shuffle(selected)
    return selected


def load_source_rows(root: Path, source_name: str, candidate_k: int) -> list[SelectedRow]:
    rows: list[SelectedRow] = []
    for raw in read_jsonl(root / 'candidate_rows.jsonl'):
        labels = raw.get('labels') or []
        base_rank = first_positive_rank(labels, candidate_k)
        if base_rank is None:
            continue
        label_source = normalize_label_source(raw, source_name)
        action = derive_action(raw, labels, candidate_k)
        position = str(
            raw.get('positive_position_bucket')
            or raw.get('registry_positive_position_bucket')
            or positive_position_bucket(base_rank)
        )
        rows.append(
            SelectedRow(
                slice_name='unassigned',
                source_name=source_name,
                root=root,
                raw=raw,
                label_source=label_source,
                action=action,
                position_bucket=position,
                row_weight=1.0,
            ),
        )
    return rows


def slice_specs(args: argparse.Namespace) -> list[SliceSpec]:
    return [
        SliceSpec(
            name='q1_human_preserve',
            source_name='q1_train',
            label_sources=frozenset({'human_qrel'}),
            actions=frozenset({'preserve'}),
            cap=int(args.q1_human_preserve_cap),
            row_weight=float(args.qrel_row_weight),
        ),
        SliceSpec(
            name='q1_weak_preserve',
            source_name='q1_train',
            label_sources=frozenset({'weak_qrel'}),
            actions=frozenset({'preserve'}),
            cap=int(args.q1_weak_preserve_cap),
            row_weight=float(args.qrel_row_weight),
        ),
        SliceSpec(
            name='q1_human_rescue',
            source_name='q1_train',
            label_sources=frozenset({'human_qrel', 'weak_qrel'}),
            actions=frozenset({'rescue', 'reorder_within_topk'}),
            cap=int(args.q1_human_rescue_cap),
            row_weight=float(args.qrel_row_weight),
        ),
        SliceSpec(
            name='p15_qrel_preserve',
            source_name='p15_train',
            label_sources=frozenset({'qrel_train'}),
            actions=frozenset({'preserve'}),
            cap=int(args.p15_preserve_cap),
            row_weight=float(args.qrel_row_weight),
        ),
        SliceSpec(
            name='p15_qrel_rescue',
            source_name='p15_train',
            label_sources=frozenset({'qrel_train'}),
            actions=frozenset({'rescue'}),
            cap=int(args.p15_rescue_cap),
            row_weight=float(args.qrel_row_weight),
        ),
        SliceSpec(
            name='p15_qrel_reorder',
            source_name='p15_train',
            label_sources=frozenset({'qrel_train'}),
            actions=frozenset({'reorder_within_topk'}),
            cap=int(args.p15_reorder_cap),
            row_weight=float(args.qrel_row_weight),
        ),
        SliceSpec(
            name='pseudo_preserve',
            source_name='pseudo_train',
            label_sources=frozenset({'qwen_teacher_pseudo', 'qwen_pseudo'}),
            actions=frozenset({'preserve'}),
            cap=int(args.pseudo_preserve_cap),
            row_weight=float(args.pseudo_row_weight),
        ),
        SliceSpec(
            name='pseudo_rescue',
            source_name='pseudo_train',
            label_sources=frozenset({'qwen_teacher_pseudo', 'qwen_pseudo'}),
            actions=frozenset({'rescue', 'reorder_within_topk'}),
            cap=int(args.pseudo_rescue_cap),
            row_weight=float(args.pseudo_row_weight),
        ),
    ]


def scan_jsonl_by_ids(path: Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    if not wanted:
        return found
    for row in iter_jsonl(path):
        row_id = str(row.get('id') or '')
        if row_id in wanted and row_id not in found:
            found[row_id] = row
            if len(found) >= len(wanted):
                break
    return found


def build_output_rows(
    selected: Sequence[SelectedRow],
    *,
    candidate_k: int,
    source_prefix: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    candidate_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    doc_rows: list[dict[str, Any]] = []
    missing = {
        'queries': 0,
        'documents': 0,
        'short_candidates': 0,
    }
    used_queries: set[str] = set()
    used_docs: set[str] = set()
    by_root: dict[Path, list[SelectedRow]] = {}
    for row in selected:
        by_root.setdefault(row.root, []).append(row)

    for root, rows in sorted(by_root.items(), key=lambda item: str(item[0])):
        root_slug = source_slug(root)
        query_ids = {str(row.raw.get('query_id') or '') for row in rows}
        doc_ids: set[str] = set()
        for row in rows:
            raw_doc_ids = [str(value) for value in row.raw.get('candidate_doc_ids') or []]
            if len(raw_doc_ids) < candidate_k:
                missing['short_candidates'] += 1
                continue
            doc_ids.update(raw_doc_ids[:candidate_k])
        query_by_id = scan_jsonl_by_ids(root / 'queries.jsonl', query_ids)
        doc_by_id = scan_jsonl_by_ids(root / 'documents.jsonl', doc_ids)

        for selected_row in rows:
            raw = selected_row.raw
            query_id = str(raw.get('query_id') or '')
            raw_doc_ids = [str(value) for value in raw.get('candidate_doc_ids') or []]
            if len(raw_doc_ids) < candidate_k:
                continue
            top_doc_ids = raw_doc_ids[:candidate_k]
            if query_id not in query_by_id:
                missing['queries'] += 1
                continue
            missing_docs = [doc_id for doc_id in top_doc_ids if doc_id not in doc_by_id]
            if missing_docs:
                missing['documents'] += len(missing_docs)
                continue

            row_out = dict(raw)
            row_out['id'] = (
                f'{source_prefix}:{selected_row.slice_name}:'
                f'{root_slug}:{raw.get("id") or len(candidate_rows)}'
            )
            row_out['query_id'] = prefixed_id(root_slug, query_id)
            row_out['candidate_doc_ids'] = [
                prefixed_id(root_slug, doc_id)
                for doc_id in top_doc_ids
            ]
            for key in (
                'labels',
                'graded_labels',
                'qrel_grades',
                'dense_scores',
                'bm25_scores',
            ):
                truncate_list(row_out, key, candidate_k)
            if isinstance(row_out.get('teacher_pseudo_positive_doc_ids'), list):
                row_out['teacher_pseudo_positive_doc_ids'] = [
                    prefixed_id(root_slug, str(doc_id))
                    for doc_id in row_out['teacher_pseudo_positive_doc_ids']
                ]
            row_out['split'] = 'train'
            row_out['source_family'] = (
                f'{source_prefix}:{source_family(raw, root)}'
            )
            row_out['label_source'] = selected_row.label_source
            row_out['action_semantics'] = selected_row.action
            row_out['positive_position_bucket'] = selected_row.position_bucket
            row_out['row_weight'] = float(selected_row.row_weight)
            row_out['semantic_train_mix'] = source_prefix
            row_out['semantic_train_slice'] = selected_row.slice_name
            row_out['source_candidate_root'] = str(root)
            row_out['source_row_id'] = str(raw.get('id') or '')
            row_out['source_query_id'] = query_id
            candidate_rows.append(row_out)

            pref_query_id = prefixed_id(root_slug, query_id)
            if pref_query_id not in used_queries:
                query_out = dict(query_by_id[query_id])
                query_out['id'] = pref_query_id
                metadata = dict(query_out.get('metadata') or {})
                metadata.update(
                    {
                        'semantic_train_mix': source_prefix,
                        'source_candidate_root': str(root),
                        'source_query_id': query_id,
                    },
                )
                query_out['metadata'] = metadata
                query_rows.append(query_out)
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
                        'semantic_train_mix': source_prefix,
                        'source_candidate_root': str(root),
                        'source_doc_id': doc_id,
                    },
                )
                doc_out['metadata'] = metadata
                doc_rows.append(doc_out)
                used_docs.add(pref_doc_id)
    return candidate_rows, query_rows, doc_rows, missing


def count_values(rows: Sequence[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key) or 'unknown')
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def main() -> int:
    args = parse_args()
    rng = random.Random(int(args.seed))
    sources = {
        'q1_train': args.q1_train_root,
        'p15_train': args.p15_train_root,
        'pseudo_train': args.pseudo_train_root,
    }
    for name, root in sources.items():
        for filename in ('candidate_rows.jsonl', 'queries.jsonl', 'documents.jsonl'):
            path = root / filename
            if not path.is_file():
                raise FileNotFoundError(f'{name} missing {path}')

    source_rows = {
        name: load_source_rows(root, name, int(args.candidate_k))
        for name, root in sources.items()
    }
    selected: list[SelectedRow] = []
    slice_summaries: list[dict[str, Any]] = []
    for spec in slice_specs(args):
        candidates = [
            row
            for row in source_rows[spec.source_name]
            if row.label_source in spec.label_sources
            and row.action in spec.actions
        ]
        chosen = sample_balanced_by_family(candidates, cap=spec.cap, rng=rng)
        chosen = [
            SelectedRow(
                slice_name=spec.name,
                source_name=row.source_name,
                root=row.root,
                raw=row.raw,
                label_source=row.label_source,
                action=row.action,
                position_bucket=row.position_bucket,
                row_weight=float(spec.row_weight),
            )
            for row in chosen
        ]
        selected.extend(chosen)
        slice_summaries.append(
            {
                'available_rows': len(candidates),
                'cap': int(spec.cap),
                'label_sources': sorted(spec.label_sources),
                'actions': sorted(spec.actions),
                'row_weight': float(spec.row_weight),
                'selected_rows': len(chosen),
                'slice': spec.name,
                'source': spec.source_name,
            },
        )

    rng.shuffle(selected)
    run_root = args.output_dir / str(args.run_name)
    output_root = run_root / 'candidate_roots' / 'semantic_train_mix'
    output_root.mkdir(parents=True, exist_ok=True)
    candidate_rows, query_rows, doc_rows, missing = build_output_rows(
        selected,
        candidate_k=int(args.candidate_k),
        source_prefix=str(args.source_prefix),
    )
    rng.shuffle(candidate_rows)
    candidate_count = write_jsonl(output_root / 'candidate_rows.jsonl', candidate_rows)
    query_count = write_jsonl(output_root / 'queries.jsonl', query_rows)
    doc_count = write_jsonl(output_root / 'documents.jsonl', doc_rows)
    summary = {
        'candidate_k': int(args.candidate_k),
        'candidate_rows': candidate_count,
        'candidate_root': str(output_root),
        'documents': doc_count,
        'missing': missing,
        'queries': query_count,
        'run_root': str(run_root),
        'run_name': str(args.run_name),
        'seed': int(args.seed),
        'slices': slice_summaries,
        'source_prefix': str(args.source_prefix),
        'sources': {name: str(root) for name, root in sources.items()},
        'summary_counts': {
            'action_semantics': count_values(candidate_rows, 'action_semantics'),
            'label_source': count_values(candidate_rows, 'label_source'),
            'positive_position_bucket': count_values(candidate_rows, 'positive_position_bucket'),
            'semantic_train_slice': count_values(candidate_rows, 'semantic_train_slice'),
        },
    }
    write_json(run_root / 'semantic_train_mix_summary.json', summary)
    write_json(output_root / 'semantic_train_mix_summary.json', summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
