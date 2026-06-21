#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_TREC_DL_ROOT = Path('/home/huoju/leask/data/trec_dl')
DEFAULT_MSMARCO_ROOT = Path('/home/huoju/leask/runs/m150-beir-full-pplx-homeai/msmarco')
DEFAULT_Q1_H160_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/'
    'embedded_candidate_roots_h160_clean',
)
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1',
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + '\n')
            count += 1
    return count


def append_file(src: Path, dst_handle: Any) -> int:
    count = 0
    with src.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                dst_handle.write(line)
                count += 1
    return count


ID_FIELD_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')


def fast_jsonl_id(line: str) -> str:
    match = ID_FIELD_RE.search(line)
    if not match:
        return ''
    return match.group(1)


def prefixed_query_id(raw_qid: str) -> str:
    return f'beir15:msmarco:q:{raw_qid}'


def prefixed_doc_id(raw_pid: str) -> str:
    return f'beir15:msmarco:d:{raw_pid}'


def qrels_path(root: Path, year: str) -> Path:
    return root / year / f'{year}qrels-pass.txt'


def top1000_path(root: Path, year: str) -> Path:
    return root / year / f'msmarco-passagetest{year}-top1000.tsv.gz'


def load_passage_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f'bad qrels line in {path}: {line!r}')
            raw_qid, _unused, raw_pid, grade_s = parts
            qrels[str(raw_qid)][str(raw_pid)] = int(grade_s)
    return dict(qrels)


def load_top1000(path: Path) -> dict[str, list[str]]:
    output: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                raise ValueError(f'bad top1000 line in {path}: {line!r}')
            raw_qid, raw_pid = str(parts[0]), str(parts[1])
            if raw_pid in seen[raw_qid]:
                continue
            seen[raw_qid].add(raw_pid)
            output[raw_qid].append(raw_pid)
    return dict(output)


def rank_maps(top1000: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    return {
        qid: {pid: rank for rank, pid in enumerate(pids, start=1)}
        for qid, pids in top1000.items()
    }


def rank_score(rank: int | None, *, candidate_k: int) -> float:
    if rank is None:
        return 0.0
    return float(max(0, candidate_k + 1 - int(rank))) / float(candidate_k)


def select_candidates(
    *,
    raw_qid: str,
    qrels: dict[str, dict[str, int]],
    top1000: dict[str, list[str]],
    candidate_k: int,
    positive_min_grade: int,
    negative_max_grade: int,
    max_positives: int,
    rng: random.Random,
) -> tuple[list[str], list[float], list[float], dict[str, Any]]:
    rels = qrels.get(raw_qid) or {}
    ranks = {pid: rank for rank, pid in enumerate(top1000.get(raw_qid, []), start=1)}

    positives = [
        pid for pid, grade in rels.items()
        if int(grade) >= int(positive_min_grade)
    ]
    positives.sort(
        key=lambda pid: (
            -int(rels[pid]),
            ranks.get(pid, 10**9),
            pid,
        ),
    )
    positives = positives[:max(1, int(max_positives))]

    explicit_negative = [
        pid for pid, grade in rels.items()
        if int(grade) <= int(negative_max_grade)
    ]
    explicit_negative.sort(key=lambda pid: (ranks.get(pid, 10**9), int(rels[pid]), pid))

    positive_set = {
        pid for pid, grade in rels.items()
        if int(grade) >= int(positive_min_grade)
    }
    unjudged_fillers = [
        pid for pid in top1000.get(raw_qid, [])
        if pid not in rels and pid not in positive_set
    ]

    raw_candidates: list[str] = []
    source_counts = Counter()
    for source_name, values in (
        ('positive', positives),
        ('explicit_negative', explicit_negative),
        ('unjudged_filler', unjudged_fillers),
    ):
        for pid in values:
            if len(raw_candidates) >= candidate_k:
                break
            if pid in raw_candidates:
                continue
            raw_candidates.append(pid)
            source_counts[source_name] += 1
        if len(raw_candidates) >= candidate_k:
            break

    if len(raw_candidates) < candidate_k:
        # Last-resort fill from judged same-topic/non-answer or other qrels docs
        # not already selected. This keeps the candidate width stable while the
        # manifest exposes the shortfall.
        for pid in sorted(rels, key=lambda value: (ranks.get(value, 10**9), value)):
            if len(raw_candidates) >= candidate_k:
                break
            if pid in raw_candidates or pid in positive_set:
                continue
            raw_candidates.append(pid)
            source_counts['judged_backfill'] += 1

    if len(raw_candidates) < candidate_k:
        raise ValueError(
            f'query {raw_qid} has only {len(raw_candidates)} candidates '
            f'for candidate_k={candidate_k}',
        )

    shuffled = list(raw_candidates[:candidate_k])
    rng.shuffle(shuffled)
    labels = [
        float(rels.get(pid, 0)) if int(rels.get(pid, 0)) >= int(positive_min_grade) else 0.0
        for pid in shuffled
    ]
    graded_labels = [float(rels.get(pid, -1)) for pid in shuffled]
    if not any(label > 0 for label in labels):
        raise ValueError(f'query {raw_qid} has no selected positives')

    grades = Counter(int(rels.get(pid, -1)) for pid in shuffled)
    meta = {
        'explicit_negative_count': int(source_counts['explicit_negative']),
        'grade_counts': {str(key): int(value) for key, value in sorted(grades.items())},
        'judged_backfill_count': int(source_counts['judged_backfill']),
        'positive_count': int(sum(1 for label in labels if label > 0)),
        'selected_qrel_positives': len(positives),
        'source_counts': dict(source_counts),
        'unjudged_filler_count': int(source_counts['unjudged_filler']),
    }
    return shuffled, labels, graded_labels, meta


def collect_trec_rows(
    *,
    years: Sequence[str],
    trec_dl_root: Path,
    candidate_k: int,
    positive_min_grade: int,
    negative_max_grade: int,
    max_positives: int,
    split: str,
    row_weight: float,
    repeat: int,
    variant: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], set[str], set[str], dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    quality_qrels: dict[str, dict[str, float]] = {}
    query_ids: set[str] = set()
    doc_ids: set[str] = set()
    manifest: dict[str, Any] = {
        'candidate_k': candidate_k,
        'negative_max_grade': negative_max_grade,
        'positive_min_grade': positive_min_grade,
        'repeat': repeat,
        'row_weight': row_weight,
        'split': split,
        'variant': variant,
        'years': list(years),
        'year_stats': {},
    }
    row_index = 0
    for year in years:
        qrels = load_passage_qrels(qrels_path(trec_dl_root, year))
        top1000 = load_top1000(top1000_path(trec_dl_root, year))
        ranks = rank_maps(top1000)
        year_counter = Counter()
        for raw_qid in sorted(qrels):
            positive_rels = {
                prefixed_doc_id(pid): float(grade)
                for pid, grade in qrels[raw_qid].items()
                if int(grade) >= int(positive_min_grade)
            }
            if not positive_rels:
                year_counter['skipped_no_positive'] += 1
                continue
            candidates, labels, graded_labels, meta = select_candidates(
                raw_qid=raw_qid,
                qrels=qrels,
                top1000=top1000,
                candidate_k=candidate_k,
                positive_min_grade=positive_min_grade,
                negative_max_grade=negative_max_grade,
                max_positives=max_positives,
                rng=rng,
            )
            query_id = prefixed_query_id(raw_qid)
            query_ids.add(query_id)
            quality_qrels[query_id] = positive_rels
            candidate_doc_ids = [prefixed_doc_id(pid) for pid in candidates]
            doc_ids.update(candidate_doc_ids)
            bm25_scores = [
                rank_score(ranks.get(raw_qid, {}).get(pid), candidate_k=candidate_k)
                for pid in candidates
            ]
            for repeat_index in range(max(1, int(repeat))):
                row = {
                    'bm25_scores': bm25_scores,
                    'candidate_doc_ids': candidate_doc_ids,
                    'dense_scores': bm25_scores,
                    'embedding_status': 'pplx_embedding_reused',
                    'id': (
                        f'q1-trec-dl-explicit-neg:{variant}:{split}:'
                        f'{year}:{row_index}:r{repeat_index}:{raw_qid}'
                    ),
                    'labels': labels,
                    'graded_labels': graded_labels,
                    'query_id': query_id,
                    'row_category': f'trec_dl_explicit_negative:{variant}',
                    'row_weight': float(row_weight),
                    'source_family': f'trec_dl_explicit_negative:{variant}',
                    'split': split,
                    'trec_dl_explicit_negative': {
                        **meta,
                        'negative_max_grade': int(negative_max_grade),
                        'positive_min_grade': int(positive_min_grade),
                        'raw_query_id': raw_qid,
                        'repeat_index': repeat_index,
                        'trec_year': year,
                    },
                }
                rows.append(row)
            year_counter['queries'] += 1
            year_counter['rows_after_repeat'] += max(1, int(repeat))
            year_counter['explicit_negatives'] += int(meta['explicit_negative_count'])
            year_counter['unjudged_fillers'] += int(meta['unjudged_filler_count'])
            year_counter['judged_backfill'] += int(meta['judged_backfill_count'])
            year_counter['positives'] += int(meta['positive_count'])
            row_index += 1
        manifest['year_stats'][year] = dict(year_counter)
    manifest['rows'] = len(rows)
    manifest['queries'] = len(query_ids)
    manifest['documents_needed'] = len(doc_ids)
    manifest['qrel_positive_entries'] = sum(len(values) for values in quality_qrels.values())
    return rows, quality_qrels, query_ids, doc_ids, manifest


def extract_jsonl_by_id(source: Path, output: Path, wanted_ids: set[str]) -> dict[str, Any]:
    found: set[str] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding='utf-8') as src, output.open('w', encoding='utf-8') as dst:
        for line in src:
            if not line.strip():
                continue
            row_id = fast_jsonl_id(line)
            if row_id not in wanted_ids:
                continue
            dst.write(line if line.endswith('\n') else line + '\n')
            found.add(row_id)
            if len(found) == len(wanted_ids):
                break
    missing = sorted(wanted_ids - found)
    return {
        'found': len(found),
        'missing': len(missing),
        'missing_sample': missing[:20],
        'source': str(source),
        'output': str(output),
    }


def audit_root(root: Path, *, candidate_k: int) -> dict[str, Any]:
    doc_ids = {str(row['id']) for row in iter_jsonl(root / 'documents.jsonl')}
    query_ids = {str(row['id']) for row in iter_jsonl(root / 'queries.jsonl')}
    rows = 0
    bad_len = 0
    no_pos = 0
    missing_doc_rows = 0
    missing_query_rows = 0
    categories = Counter()
    weights: list[float] = []
    for row in iter_jsonl(root / 'candidate_rows.jsonl'):
        rows += 1
        candidates = [str(value) for value in row.get('candidate_doc_ids') or []]
        labels = row.get('labels') or []
        bm25 = row.get('bm25_scores') or []
        dense = row.get('dense_scores') or []
        if (
            len(candidates) < candidate_k
            or len(labels) < candidate_k
            or len(bm25) < candidate_k
            or len(dense) < candidate_k
        ):
            bad_len += 1
        if not any(float(value) > 0.0 for value in labels[:candidate_k]):
            no_pos += 1
        if str(row.get('query_id') or '') not in query_ids:
            missing_query_rows += 1
        if any(doc_id not in doc_ids for doc_id in candidates[:candidate_k]):
            missing_doc_rows += 1
        categories[str(row.get('row_category') or 'unknown')] += 1
        weights.append(float(row.get('row_weight') or 1.0))
    return {
        'bad_candidate_len_rows': bad_len,
        'candidate_rows': rows,
        'categories': dict(categories),
        'documents': len(doc_ids),
        'missing_doc_rows': missing_doc_rows,
        'missing_query_rows': missing_query_rows,
        'no_positive_rows': no_pos,
        'queries': len(query_ids),
        'row_weight_max': max(weights) if weights else None,
        'row_weight_mean': (sum(weights) / len(weights)) if weights else None,
        'row_weight_min': min(weights) if weights else None,
    }


def build_trec_root(
    *,
    output_root: Path,
    msmarco_root: Path,
    query_root: Path,
    rows: list[dict[str, Any]],
    quality_qrels: dict[str, dict[str, float]],
    query_ids: set[str],
    doc_ids: set[str],
    manifest: dict[str, Any],
    candidate_k: int,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_root / 'candidate_rows.jsonl', rows)
    write_json(output_root / 'quality_qrels.json', quality_qrels)
    doc_extract = extract_jsonl_by_id(
        msmarco_root / 'documents.jsonl',
        output_root / 'documents.jsonl',
        doc_ids,
    )
    query_extract = extract_jsonl_by_id(
        query_root / 'queries.jsonl',
        output_root / 'queries.jsonl',
        query_ids,
    )
    root_manifest = {
        **manifest,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'doc_extract': doc_extract,
        'msmarco_root': str(msmarco_root),
        'output_root': str(output_root),
        'query_root': str(query_root),
        'query_extract': query_extract,
        'root_kind': 'trec_dl_standalone',
    }
    if doc_extract['missing'] or query_extract['missing']:
        root_manifest['status'] = 'missing_embedding_ids'
    else:
        root_manifest['status'] = 'ready'
    root_manifest['audit'] = audit_root(output_root, candidate_k=candidate_k)
    write_json(output_root / 'manifest.json', root_manifest)
    if root_manifest['status'] != 'ready':
        raise RuntimeError(f'TREC root has missing ids: {root_manifest}')
    return root_manifest


def merge_qrels(
    base_qrels: dict[str, dict[str, float]],
    extra_qrels: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    merged = {
        str(query_id): {str(doc_id): float(value) for doc_id, value in rels.items()}
        for query_id, rels in base_qrels.items()
    }
    for query_id, rels in extra_qrels.items():
        target = merged.setdefault(str(query_id), {})
        for doc_id, value in rels.items():
            previous = float(target.get(str(doc_id), 0.0))
            target[str(doc_id)] = max(previous, float(value))
    return merged


def build_overlay_root(
    *,
    base_root: Path,
    trec_root: Path,
    output_root: Path,
    candidate_k: int,
    variant: str,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    base_counts: dict[str, int] = {}
    extra_counts: dict[str, int] = {}

    with (output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as dst:
        base_counts['candidate_rows'] = append_file(base_root / 'candidate_rows.jsonl', dst)
        extra_counts['candidate_rows'] = append_file(trec_root / 'candidate_rows.jsonl', dst)

    with (output_root / 'documents.jsonl').open('w', encoding='utf-8') as dst:
        base_counts['documents'] = append_file(base_root / 'documents.jsonl', dst)
        extra_counts['documents'] = append_file(trec_root / 'documents.jsonl', dst)

    with (output_root / 'queries.jsonl').open('w', encoding='utf-8') as dst:
        base_counts['queries'] = append_file(base_root / 'queries.jsonl', dst)
        extra_counts['queries'] = append_file(trec_root / 'queries.jsonl', dst)

    qrels = merge_qrels(
        read_json(base_root / 'quality_qrels.json'),
        read_json(trec_root / 'quality_qrels.json'),
    )
    write_json(output_root / 'quality_qrels.json', qrels)

    manifest = {
        'base_counts': base_counts,
        'base_root': str(base_root),
        'candidate_k': candidate_k,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'extra_counts': extra_counts,
        'output_root': str(output_root),
        'root_kind': 'q1_h160_plus_trec_dl_overlay',
        'trec_manifest': read_json(trec_root / 'manifest.json'),
        'trec_root': str(trec_root),
        'variant': variant,
    }
    manifest['audit'] = audit_root(output_root, candidate_k=candidate_k)
    write_json(output_root / 'manifest.json', manifest)
    return manifest


def build_variant(args: argparse.Namespace) -> int:
    variant_root = args.output_root / args.variant
    standalone_root = variant_root / 'standalone'
    overlay_root = variant_root / 'q1_overlay'

    train_rows, train_qrels, train_queries, train_docs, train_manifest = collect_trec_rows(
        years=args.train_years,
        trec_dl_root=args.trec_dl_root,
        candidate_k=args.candidate_k,
        positive_min_grade=args.positive_min_grade,
        negative_max_grade=args.negative_max_grade,
        max_positives=args.max_positives,
        split='train',
        row_weight=args.row_weight,
        repeat=args.repeat,
        variant=args.variant,
        seed=args.seed,
    )
    eval_rows, eval_qrels, eval_queries, eval_docs, eval_manifest = collect_trec_rows(
        years=args.eval_years,
        trec_dl_root=args.trec_dl_root,
        candidate_k=args.candidate_k,
        positive_min_grade=args.positive_min_grade,
        negative_max_grade=args.negative_max_grade,
        max_positives=args.max_positives,
        split='validation',
        row_weight=1.0,
        repeat=1,
        variant=args.variant,
        seed=args.seed + 1,
    )

    train_trec_manifest = build_trec_root(
        output_root=standalone_root / 'train',
        msmarco_root=args.msmarco_root,
        query_root=args.query_root or args.msmarco_root,
        rows=train_rows,
        quality_qrels=train_qrels,
        query_ids=train_queries,
        doc_ids=train_docs,
        manifest=train_manifest,
        candidate_k=args.candidate_k,
    )
    eval_trec_manifest = build_trec_root(
        output_root=standalone_root / 'eval',
        msmarco_root=args.msmarco_root,
        query_root=args.query_root or args.msmarco_root,
        rows=eval_rows,
        quality_qrels=eval_qrels,
        query_ids=eval_queries,
        doc_ids=eval_docs,
        manifest=eval_manifest,
        candidate_k=args.candidate_k,
    )

    train_overlay_manifest = build_overlay_root(
        base_root=args.q1_train_root,
        trec_root=standalone_root / 'train',
        output_root=overlay_root / 'train',
        candidate_k=args.candidate_k,
        variant=args.variant,
    )

    summary = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'eval_trec_root': str(standalone_root / 'eval'),
        'output_root': str(variant_root),
        'q1_eval_root': str(args.q1_eval_root),
        'status': 'ready',
        'train_overlay_root': str(overlay_root / 'train'),
        'train_overlay_manifest': train_overlay_manifest,
        'train_trec_manifest': train_trec_manifest,
        'eval_trec_manifest': eval_trec_manifest,
        'variant': args.variant,
    }
    write_json(variant_root / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build Q1 + TREC DL explicit negative calibration roots.',
    )
    parser.add_argument('--variant', required=True)
    parser.add_argument('--trec-dl-root', type=Path, default=DEFAULT_TREC_DL_ROOT)
    parser.add_argument('--msmarco-root', type=Path, default=DEFAULT_MSMARCO_ROOT)
    parser.add_argument(
        '--query-root',
        type=Path,
        default=None,
        help=(
            'Optional root containing queries.jsonl for TREC DL test queries. '
            'Documents are still read from --msmarco-root.'
        ),
    )
    parser.add_argument(
        '--q1-train-root',
        type=Path,
        default=DEFAULT_Q1_H160_ROOT / 'q1_train_pplx_candidate_root_h160_clean',
    )
    parser.add_argument(
        '--q1-eval-root',
        type=Path,
        default=DEFAULT_Q1_H160_ROOT / 'q1_gate_dev_pplx_candidate_root_h160_clean',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--train-years', nargs='+', default=['2019'])
    parser.add_argument('--eval-years', nargs='+', default=['2020'])
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--positive-min-grade', type=int, default=2)
    parser.add_argument('--negative-max-grade', type=int, required=True)
    parser.add_argument('--max-positives', type=int, default=16)
    parser.add_argument('--row-weight', type=float, default=0.5)
    parser.add_argument('--repeat', type=int, default=24)
    parser.add_argument('--seed', type=int, default=4209)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (
        args.trec_dl_root,
        args.msmarco_root / 'documents.jsonl',
        (args.query_root or args.msmarco_root) / 'queries.jsonl',
        args.q1_train_root / 'candidate_rows.jsonl',
        args.q1_train_root / 'documents.jsonl',
        args.q1_train_root / 'queries.jsonl',
        args.q1_train_root / 'quality_qrels.json',
        args.q1_eval_root / 'candidate_rows.jsonl',
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    return build_variant(args)


if __name__ == '__main__':
    raise SystemExit(main())
