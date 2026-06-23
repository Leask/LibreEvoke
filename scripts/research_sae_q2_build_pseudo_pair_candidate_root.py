#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_WEAK_PAIRS_JSONL = Path(
    'docs/research-reports/q2-stageb-b16-llm-pseudo-smoke-dataset-v1/weak_pairs.jsonl',
)
DEFAULT_CORPUS_BASE = Path('/home/huoju/leask/runs/ii42-m310b-official-roots-v1')
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/ii42-q2-stageb-b16-pseudo-pair-root-v1',
)
CANDIDATE_K = 2
SPLIT = 'q2_stageb_b16_pseudo_smoke'
SOURCE_FAMILY = 'q2_stageb_b16_llm_pseudo_pair'
ROW_CATEGORY = 'llm_pseudo_pair_smoke'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a CPU-only B16 pseudo pair candidate root smoke artifact.',
    )
    parser.add_argument('--weak-pairs-jsonl', type=Path, default=DEFAULT_WEAK_PAIRS_JSONL)
    parser.add_argument('--corpus-base', type=Path, default=DEFAULT_CORPUS_BASE)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--candidate-k', type=int, default=CANDIDATE_K)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--report-md', type=Path)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: JSONL parse error: {exc}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            row['_source_line_no'] = line_no
            yield row


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def require_str(row: dict[str, Any], field: str, *, pair_id: str | None = None) -> str:
    value = row.get(field)
    if value is None or str(value) == '':
        where = f'pair_id {pair_id!r}' if pair_id is not None else f"line {row.get('_source_line_no')}"
        raise ValueError(f'{where}: missing required field {field}')
    return str(value)


def require_confidence(row: dict[str, Any], *, pair_id: str) -> float:
    try:
        return float(row.get('confidence'))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'pair_id {pair_id!r}: invalid confidence') from exc


def ordered_unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        item = str(item)
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def read_weak_pairs(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    for row in iter_jsonl(path):
        pair_id = require_str(row, 'pair_id')
        if pair_id in seen_pair_ids:
            raise ValueError(f'duplicate pair_id {pair_id!r}')
        seen_pair_ids.add(pair_id)

        dataset = require_str(row, 'dataset', pair_id=pair_id)
        query_id = require_str(row, 'query_id', pair_id=pair_id)
        positive_doc_id = require_str(row, 'positive_doc_id', pair_id=pair_id)
        negative_doc_id = require_str(row, 'negative_doc_id', pair_id=pair_id)
        if positive_doc_id == negative_doc_id:
            raise ValueError(f'pair_id {pair_id!r}: positive_doc_id equals negative_doc_id')
        confidence = require_confidence(row, pair_id=pair_id)
        require_str(row, 'pseudo_label', pair_id=pair_id)
        require_str(row, 'provenance_note', pair_id=pair_id)

        normalized = dict(row)
        normalized['pair_id'] = pair_id
        normalized['dataset'] = dataset
        normalized['query_id'] = query_id
        normalized['positive_doc_id'] = positive_doc_id
        normalized['negative_doc_id'] = negative_doc_id
        normalized['confidence'] = confidence
        rows.append(normalized)
    if not rows:
        raise ValueError(f'{path}: no weak pair rows found')
    return rows


def corpus_paths(corpus_base: Path, dataset: str) -> tuple[Path, Path]:
    dataset_root = corpus_base / dataset
    return dataset_root / 'queries.jsonl', dataset_root / 'documents.jsonl'


def read_records_for_ids(path: Path, wanted: set[str], *, kind: str) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f'{kind} corpus file not found: {path}')
    output: dict[str, dict[str, Any]] = {}
    if not wanted:
        return output
    for row in iter_jsonl(path):
        row_id = str(row.get('id'))
        if row_id not in wanted or row_id in output:
            continue
        if not row.get('embedding'):
            raise ValueError(f'{path}: {kind} id {row_id!r} is missing embedding')
        row.pop('_source_line_no', None)
        output[row_id] = row
        if len(output) >= len(wanted):
            break
    missing = sorted(wanted - set(output))
    if missing:
        sample = ', '.join(missing[:20])
        raise ValueError(f'{path}: missing {kind} records with embeddings: {sample}')
    return output


def build_candidate_row(row: dict[str, Any]) -> dict[str, Any]:
    pair_id = str(row['pair_id'])
    positive_doc_id = str(row['positive_doc_id'])
    negative_doc_id = str(row['negative_doc_id'])
    confidence = float(row['confidence'])
    provenance_note = str(row.get('provenance_note'))
    pseudo_label = row.get('pseudo_label')
    return {
        'id': f'q2-b16-pseudo-pair:{pair_id}',
        'query_id': str(row['query_id']),
        'candidate_doc_ids': [positive_doc_id, negative_doc_id],
        'labels': [1.0, 0.0],
        'graded_labels': [1.0, 0.0],
        'dense_scores': [0.0, 0.0],
        'bm25_scores': [0.0, 0.0],
        'old_teacher_pairwise_preferences': [
            {
                'positive_index': 0,
                'negative_index': 1,
                'pair_id': pair_id,
                'positive_doc_id': positive_doc_id,
                'negative_doc_id': negative_doc_id,
                'confidence': confidence,
                'pseudo_label': pseudo_label,
                'provenance_note': provenance_note,
            },
        ],
        'split': SPLIT,
        'source_family': SOURCE_FAMILY,
        'row_category': ROW_CATEGORY,
        'row_weight': confidence,
        'metadata': {
            'dataset': str(row['dataset']),
            'not_official_qrel': True,
            'not_safe_judged_negative': True,
            'bm25_scores_placeholder_zero': True,
            'dense_scores_placeholder_zero': True,
            'trainable_without_additional_gate': False,
        },
        'provenance': {
            'weak_pair_source': SOURCE_FAMILY,
            'weak_pair_line_no': row.get('_source_line_no'),
            'not_official_qrel': True,
            'not_safe_judged_negative': True,
            'bm25_scores_placeholder_zero': True,
            'dense_scores_placeholder_zero': True,
            'trainable_without_additional_gate': False,
            'provenance_note': provenance_note,
        },
    }


def collect_by_dataset(
    rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    query_ids: dict[str, set[str]] = defaultdict(set)
    doc_ids: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        dataset = str(row['dataset'])
        query_ids[dataset].add(str(row['query_id']))
        doc_ids[dataset].add(str(row['positive_doc_id']))
        doc_ids[dataset].add(str(row['negative_doc_id']))
    return query_ids, doc_ids


def count_by_field(rows: Sequence[dict[str, Any]], field: str) -> dict[str, int]:
    counts: Counter[str] = Counter(str(row.get(field)) for row in rows)
    return dict(sorted(counts.items()))


def build_manifest(
    *,
    args: argparse.Namespace,
    weak_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    query_records: Sequence[dict[str, Any]],
    doc_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    dataset_counts = count_by_field(weak_rows, 'dataset')
    return {
        'weak_pairs_jsonl': str(args.weak_pairs_jsonl),
        'corpus_base': str(args.corpus_base),
        'output_root': str(args.output_root),
        'candidate_k': CANDIDATE_K,
        'ready_for_load_candidate_bank': bool(candidate_rows and query_records and doc_records),
        'trainable_without_additional_gate': False,
        'counts': {
            'weak_pairs': len(weak_rows),
            'candidate_rows': len(candidate_rows),
            'row_pairwise_preferences': sum(
                len(row.get('old_teacher_pairwise_preferences') or [])
                for row in candidate_rows
            ),
            'queries': len(query_records),
            'documents': len(doc_records),
            'datasets': len(dataset_counts),
        },
        'coverage': {
            'query_embedding_coverage': f'{len(query_records)}/{len(set(row["query_id"] for row in weak_rows))}',
            'document_embedding_coverage': (
                f'{len(doc_records)}/'
                f'{len(set(doc_id for row in weak_rows for doc_id in (row["positive_doc_id"], row["negative_doc_id"])))}'
            ),
            'candidate_row_coverage': f'{len(candidate_rows)}/{len(weak_rows)}',
            'by_dataset': dataset_counts,
        },
        'warnings': [
            'bm25_scores are placeholder zero values',
            'dense_scores are placeholder zero values',
            'not official qrel',
            'not safe judged negative',
            'not trainable without an additional gate',
        ],
        'policy': {
            'purpose': 'pairwise_plumbing_root_smoke',
            'not_official_qrel': True,
            'not_safe_judged_negative': True,
            'bm25_scores_placeholder_zero': True,
            'dense_scores_placeholder_zero': True,
            'trainable_without_additional_gate': False,
            'required_candidate_k': CANDIDATE_K,
            'candidate_order': ['positive_doc_id', 'negative_doc_id'],
        },
    }


def write_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        '# Q2 StageB B16 pseudo pair candidate root smoke',
        '',
        '\u672c\u4ea7\u7269\u53ea\u7528\u4e8e pairwise plumbing/root smoke\uff0c\u7528\u6765\u9a8c\u8bc1 weak-label repair \u7684\u5019\u9009\u6839\u76ee\u5f55\u88c5\u8f7d\u94fe\u8def\u3002',
        '\u5b83\u4e0d\u662f\u6b63\u5f0f\u8bad\u7ec3\u96c6\uff0c\u4e0d\u662f official qrel\uff0c\u4e5f\u4e0d\u662f safe judged negative\u3002',
        '',
        '## \u8f93\u5165\u8f93\u51fa',
        '',
        f"- weak-pairs-jsonl: `{manifest['weak_pairs_jsonl']}`",
        f"- corpus-base: `{manifest['corpus_base']}`",
        f"- output-root: `{manifest['output_root']}`",
        f"- candidate-k: `{manifest['candidate_k']}`",
        '',
        '## \u7edf\u8ba1',
        '',
        f"- candidate_rows: {manifest['counts']['candidate_rows']}",
        f"- queries: {manifest['counts']['queries']}",
        f"- documents: {manifest['counts']['documents']}",
        f"- ready_for_load_candidate_bank: {str(manifest['ready_for_load_candidate_bank']).lower()}",
        f"- trainable_without_additional_gate: {str(manifest['trainable_without_additional_gate']).lower()}",
        '',
        '## \u98ce\u9669\u6807\u8bb0',
        '',
        '- bm25_scores \u662f placeholder zero\u3002',
        '- dense_scores \u662f placeholder zero\u3002',
        '- \u5982\u679c\u540e\u7eed\u542f\u52a8\u8bad\u7ec3\uff0c\u5fc5\u987b\u8bbe\u7f6e `BM25_WEIGHT=0`\uff0c\u6216\u660e\u786e\u63a5\u53d7 bm25 placeholder zero \u5bf9\u8bad\u7ec3\u7684\u5f71\u54cd\u3002',
        '- \u672a\u7ecf\u989d\u5916 gate \u4e0d\u5f97\u4f5c\u4e3a\u6b63\u5f0f\u8bad\u7ec3\u6570\u636e\u4f7f\u7528\u3002',
        '',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    if int(args.candidate_k) != CANDIDATE_K:
        raise ValueError(f'only --candidate-k {CANDIDATE_K} is supported')
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'output exists: {args.output_root}; pass --overwrite to replace files',
        )
    args.output_root.mkdir(parents=True, exist_ok=True)

    weak_rows = read_weak_pairs(args.weak_pairs_jsonl)
    wanted_queries_by_dataset, wanted_docs_by_dataset = collect_by_dataset(weak_rows)

    query_records_by_id: dict[str, dict[str, Any]] = {}
    doc_records_by_id: dict[str, dict[str, Any]] = {}
    for dataset in sorted(wanted_queries_by_dataset):
        query_path, doc_path = corpus_paths(args.corpus_base, dataset)
        query_records_by_id.update(
            read_records_for_ids(
                query_path,
                wanted_queries_by_dataset[dataset],
                kind='query',
            ),
        )
        doc_records_by_id.update(
            read_records_for_ids(
                doc_path,
                wanted_docs_by_dataset[dataset],
                kind='document',
            ),
        )

    candidate_rows = [build_candidate_row(row) for row in weak_rows]
    query_order = ordered_unique(str(row['query_id']) for row in weak_rows)
    doc_order = ordered_unique(
        doc_id
        for row in weak_rows
        for doc_id in (str(row['positive_doc_id']), str(row['negative_doc_id']))
    )
    query_records = [query_records_by_id[query_id] for query_id in query_order]
    doc_records = [doc_records_by_id[doc_id] for doc_id in doc_order]

    write_jsonl(args.output_root / 'candidate_rows.jsonl', candidate_rows)
    write_jsonl(args.output_root / 'queries.jsonl', query_records)
    write_jsonl(args.output_root / 'documents.jsonl', doc_records)

    manifest = build_manifest(
        args=args,
        weak_rows=weak_rows,
        candidate_rows=candidate_rows,
        query_records=query_records,
        doc_records=doc_records,
    )
    write_json(args.output_root / 'manifest.json', manifest)
    if args.report_md is not None:
        write_report(args.report_md, manifest)
    return manifest


def main() -> None:
    args = parse_args()
    try:
        manifest = run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(f'error: {exc}') from exc
    print(
        'wrote pseudo pair candidate root: '
        f"rows={manifest['counts']['candidate_rows']} "
        f"queries={manifest['counts']['queries']} "
        f"docs={manifest['counts']['documents']} "
        f"out={manifest['output_root']}"
    )


if __name__ == '__main__':
    main()
