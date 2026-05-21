#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from research_sae_common import ensure_dir, write_json, write_jsonl


STABLE_TMP_ROOT = Path('/Volumes/Betty/Tmp')
DEFAULT_OUTPUT_ROOT = STABLE_TMP_ROOT / 'psql_bm25s_sae_m52_stage_a'
DEFAULT_BEIR_OFFICIAL_ROOT = (
    STABLE_TMP_ROOT / 'psql_bm25s_dataset_cache' / 'beir_official'
)
DEFAULT_REAL_CORPUS_ROOT = STABLE_TMP_ROOT / 'psql_bm25s_sae_real_m20_pilot'
DEFAULT_DATASET_NAME = 'm52-stage-a-smoke-balanced'
DEFAULT_SOURCES = (
    'wikipedia',
    'arxiv',
    'pubmed',
    'beir15_non_heldout_corpus',
)

SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')


@dataclass(frozen=True)
class TextUnit:
    source: str
    source_id: str
    text: str
    title: str
    metadata: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build balanced M52 Stage-A text-to-atoms corpus shards.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--dataset-name', default=DEFAULT_DATASET_NAME)
    parser.add_argument('--target-units', type=int, default=100_000)
    parser.add_argument('--query-share', type=float, default=0.20)
    parser.add_argument('--sources', nargs='+', default=list(DEFAULT_SOURCES))
    parser.add_argument('--beir-official-root', type=Path, default=DEFAULT_BEIR_OFFICIAL_ROOT)
    parser.add_argument('--real-corpus-root', type=Path, default=DEFAULT_REAL_CORPUS_ROOT)
    parser.add_argument('--wikipedia-jsonl', type=Path, default=None)
    parser.add_argument('--allow-hf-wikipedia', action='store_true')
    parser.add_argument('--hf-wikipedia-config', default='20231101.en')
    parser.add_argument('--hf-wikipedia-split', default='train')
    parser.add_argument('--min-text-chars', type=int, default=160)
    parser.add_argument('--max-text-chars', type=int, default=4_000)
    parser.add_argument(
        '--scan-multiplier',
        type=int,
        default=25,
        help=(
            'Approximate source sampling by scanning quota * multiplier rows. '
            'Use 0 for exact full-source reservoir sampling.'
        ),
    )
    parser.add_argument(
        '--max-source-scan',
        type=int,
        default=1_000_000,
        help='Hard cap for rows scanned per source when scan-multiplier is enabled.',
    )
    parser.add_argument('--seed', type=int, default=137)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def clean_text(text: str, *, limit: int) -> str:
    text = ' '.join(str(text or '').replace('\x00', ' ').split())
    return text[:limit].strip()


def first_sentence(text: str) -> str:
    text = clean_text(text, limit=512)
    if not text:
        return ''
    return SENTENCE_RE.split(text, maxsplit=1)[0].strip()


def combine_title_text(title: Any, text: Any, *, limit: int) -> str:
    clean_title = clean_text(str(title or ''), limit=512)
    clean_body = clean_text(str(text or ''), limit=limit)
    if clean_title and clean_body and clean_title.lower() not in clean_body[:512].lower():
        return clean_text(f'{clean_title}\n{clean_body}', limit=limit)
    return clean_body or clean_title


def reservoir_sample(
    rows: Iterable[TextUnit],
    *,
    limit: int,
    seed: int,
    max_seen: int | None,
) -> tuple[list[TextUnit], dict[str, Any]]:
    rng = random.Random(seed)
    sample: list[TextUnit] = []
    seen = 0
    for row in rows:
        seen += 1
        if len(sample) < limit:
            sample.append(row)
            continue
        replacement = rng.randrange(seen)
        if replacement < limit:
            sample[replacement] = row
        if max_seen is not None and seen >= max_seen:
            break
    sample.sort(key=lambda row: (row.source, row.source_id))
    return sample, {
        'seen': seen,
        'selected': len(sample),
        'shortfall': max(0, limit - len(sample)),
        'scan_limited': max_seen is not None and seen >= max_seen,
        'max_seen': max_seen,
    }


def source_scan_limit(args: argparse.Namespace, quota: int) -> int | None:
    if args.scan_multiplier <= 0:
        return None
    return min(args.max_source_scan, max(quota, quota * args.scan_multiplier))


def beir_units(args: argparse.Namespace) -> Iterator[TextUnit]:
    root = args.beir_official_root
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        corpus_path = dataset_dir / 'corpus.jsonl'
        if not corpus_path.exists():
            continue
        for row in read_jsonl(corpus_path):
            record_id = str(row.get('_id') or row.get('id') or '')
            title = str(row.get('title') or '')
            text = combine_title_text(title, row.get('text'), limit=args.max_text_chars)
            if len(text) < args.min_text_chars:
                continue
            yield TextUnit(
                source='beir15_non_heldout_corpus',
                source_id=f'{dataset_dir.name}:{record_id}',
                text=text,
                title=title,
                metadata={'beir_dataset': dataset_dir.name},
            )


def real_corpus_units(args: argparse.Namespace, source: str) -> Iterator[TextUnit]:
    path = args.real_corpus_root / source / 'documents.jsonl'
    if not path.exists():
        return
    for row in read_jsonl(path):
        record_id = str(row.get('id') or row.get('record_id') or '')
        text = clean_text(str(row.get('text') or ''), limit=args.max_text_chars)
        if len(text) < args.min_text_chars:
            continue
        title = str((row.get('metadata') or {}).get('title') or first_sentence(text))
        yield TextUnit(
            source=source,
            source_id=record_id,
            text=text,
            title=title,
            metadata=dict(row.get('metadata') or {}),
        )


def wikipedia_jsonl_units(args: argparse.Namespace) -> Iterator[TextUnit]:
    if args.wikipedia_jsonl is None or not args.wikipedia_jsonl.exists():
        return
    for row in read_jsonl(args.wikipedia_jsonl):
        record_id = str(row.get('_id') or row.get('id') or row.get('page_id') or '')
        title = str(row.get('title') or '')
        text = combine_title_text(title, row.get('text'), limit=args.max_text_chars)
        if len(text) < args.min_text_chars:
            continue
        yield TextUnit(
            source='wikipedia',
            source_id=record_id or title,
            text=text,
            title=title,
            metadata={'wikipedia_jsonl': str(args.wikipedia_jsonl)},
        )


def wikipedia_hf_units(args: argparse.Namespace) -> Iterator[TextUnit]:
    if not args.allow_hf_wikipedia:
        return
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return
    candidates = [
        ('wikimedia/wikipedia', args.hf_wikipedia_config),
        ('wikipedia', '20220301.en'),
    ]
    dataset = None
    loaded_name = ''
    loaded_config = ''
    for name, config in candidates:
        try:
            dataset = load_dataset(
                name,
                config,
                split=args.hf_wikipedia_split,
                streaming=True,
            )
            loaded_name = name
            loaded_config = config
            break
        except Exception:
            continue
    if dataset is None:
        return
    for row in dataset:
        record_id = str(row.get('id') or row.get('_id') or row.get('page_id') or '')
        title = str(row.get('title') or '')
        text = combine_title_text(title, row.get('text'), limit=args.max_text_chars)
        if len(text) < args.min_text_chars:
            continue
        yield TextUnit(
            source='wikipedia',
            source_id=record_id or title,
            text=text,
            title=title,
            metadata={
                'hf_dataset': loaded_name,
                'hf_config': loaded_config,
                'hf_split': args.hf_wikipedia_split,
            },
        )


def source_units(args: argparse.Namespace, source: str) -> Iterable[TextUnit]:
    if source == 'beir15_non_heldout_corpus':
        return beir_units(args)
    if source in {'arxiv', 'pubmed'}:
        return real_corpus_units(args, source)
    if source == 'wikipedia':
        if args.wikipedia_jsonl is not None and args.wikipedia_jsonl.exists():
            return wikipedia_jsonl_units(args)
        return wikipedia_hf_units(args)
    raise ValueError(f'Unsupported source: {source}')


def make_query(unit: TextUnit) -> str:
    phrase = clean_text(unit.title or first_sentence(unit.text), limit=220)
    if not phrase:
        phrase = first_sentence(unit.text)
    phrase = phrase.rstrip('?.:;')
    if unit.source == 'pubmed':
        return f'what biomedical evidence is available about {phrase}?'
    if unit.source == 'arxiv':
        return f'what methods and results are described for {phrase}?'
    if unit.source == 'wikipedia':
        return f'what is known about {phrase}?'
    return f'find relevant information about {phrase}'


def split_docs_queries(
    units: Sequence[TextUnit],
    *,
    source: str,
    query_share: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = list(units)
    rng.shuffle(shuffled)
    query_count = int(round(len(shuffled) * query_share))
    query_units = shuffled[:query_count]
    doc_units = shuffled[query_count:]

    docs = [
        {
            'id': f'm52:{source}:d:{index:08d}',
            'text': unit.text,
            'embedding': [],
            'relevant_ids': [],
            'metadata': {
                **unit.metadata,
                'm52_source': unit.source,
                'source_id': unit.source_id,
                'stage': 'stage_a_teacher_imitation',
            },
        }
        for index, unit in enumerate(doc_units)
    ]
    queries = [
        {
            'id': f'm52:{source}:q:{index:08d}',
            'text': make_query(unit),
            'embedding': [],
            'relevant_ids': [],
            'metadata': {
                **unit.metadata,
                'm52_source': unit.source,
                'source_id': unit.source_id,
                'stage': 'stage_a_teacher_imitation',
            },
        }
        for index, unit in enumerate(query_units)
    ]
    return docs, queries


def build(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.output_root / args.dataset_name
    ensure_dir(dataset_dir)
    if not 0.0 <= args.query_share <= 0.5:
        raise ValueError('--query-share must be between 0.0 and 0.5')

    source_names = list(dict.fromkeys(args.sources))
    quota = args.target_units // max(1, len(source_names))
    remainder = args.target_units % max(1, len(source_names))
    all_docs: list[dict[str, Any]] = []
    all_queries: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []

    for index, source in enumerate(source_names):
        source_quota = quota + (1 if index < remainder else 0)
        units, stats = reservoir_sample(
            source_units(args, source),
            limit=source_quota,
            seed=args.seed + index * 997,
            max_seen=source_scan_limit(args, source_quota),
        )
        docs, queries = split_docs_queries(
            units,
            source=source,
            query_share=args.query_share,
            seed=args.seed + index * 101,
        )
        all_docs.extend(docs)
        all_queries.extend(queries)
        source_stats.append(
            {
                'source': source,
                'quota': source_quota,
                'documents': len(docs),
                'queries': len(queries),
                **stats,
            }
        )

    all_docs.sort(key=lambda row: row['id'])
    all_queries.sort(key=lambda row: row['id'])
    write_jsonl(dataset_dir / 'documents.jsonl', all_docs)
    write_jsonl(dataset_dir / 'queries.jsonl', all_queries)
    write_json(dataset_dir / 'quality_qrels.json', {})
    write_jsonl(dataset_dir / 'qrels.jsonl', [])
    manifest = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_name': args.dataset_name,
        'output_dir': str(dataset_dir),
        'target_units': args.target_units,
        'query_share': args.query_share,
        'documents': len(all_docs),
        'queries': len(all_queries),
        'sources': source_stats,
        'paths': {
            'documents': str(dataset_dir / 'documents.jsonl'),
            'queries': str(dataset_dir / 'queries.jsonl'),
            'quality_qrels': str(dataset_dir / 'quality_qrels.json'),
            'qrels': str(dataset_dir / 'qrels.jsonl'),
        },
    }
    write_json(dataset_dir / 'manifest.json', manifest)
    return manifest


def render_summary(manifest: dict[str, Any], path: Path) -> None:
    by_source = defaultdict(dict)
    for row in manifest['sources']:
        by_source[row['source']] = row
    lines = [
        '# M52 Stage-A Corpus Build',
        '',
        f"- `created_at`: `{manifest['created_at']}`",
        f"- `dataset_name`: `{manifest['dataset_name']}`",
        f"- `documents`: `{manifest['documents']:,}`",
        f"- `queries`: `{manifest['queries']:,}`",
        '',
        '| Source | Quota | Seen | Selected | Docs | Queries | Shortfall |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in sorted(by_source):
        row = by_source[source]
        lines.append(
            f"| `{source}` | {row['quota']:,} | {row['seen']:,} | "
            f"{row['selected']:,} | {row['documents']:,} | "
            f"{row['queries']:,} | {row['shortfall']:,} |"
        )
    lines.append('')
    lines.append('Shortfalls are expected until Wikipedia and larger arXiv/PubMed dumps are staged.')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    manifest = build(args)
    output_dir = Path(manifest['output_dir'])
    render_summary(manifest, output_dir / 'summary.md')
    print(f"wrote M52 Stage-A corpus -> {output_dir}")
    if args.allow_hf_wikipedia:
        # Hugging Face streaming can leave downloader/client threads alive on
        # macOS after the shard is fully written. This CLI is an artifact
        # builder, so force a clean process exit after flushing outputs.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
