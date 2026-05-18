#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Iterable

from research_sae_common import ensure_dir, write_json, write_jsonl


DEFAULT_OFFICIAL_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_dataset_cache' / 'beir_official'
)
DEFAULT_OUTPUT_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_m33_hard_family_splits'
)
WORD_RE = re.compile(r'[A-Za-z0-9]+')
SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M33 hard-family pseudo-query artifacts.',
    )
    parser.add_argument('--official-root', type=Path, default=DEFAULT_OFFICIAL_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--artifact', default='m33-hard-family-pseudo')
    parser.add_argument('--source-dataset', default='trec-covid')
    parser.add_argument('--dataset', default='trec-covid-pseudo')
    parser.add_argument('--max-docs', type=int, default=20_000)
    parser.add_argument('--max-pseudo-queries', type=int, default=300)
    parser.add_argument('--min-title-terms', type=int, default=4)
    parser.add_argument('--max-query-words', type=int, default=32)
    parser.add_argument('--seed', type=int, default=59)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def truncate_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return ' '.join(words[:limit])


def combine_doc(row: dict[str, Any]) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def pseudo_query_text(
    row: dict[str, Any],
    *,
    min_title_terms: int,
    max_query_words: int,
) -> str | None:
    title = str(row.get('title') or '').strip()
    if word_count(title) >= min_title_terms:
        return truncate_words(title, max_query_words)
    text = str(row.get('text') or '').strip()
    for sentence in SENTENCE_RE.split(text):
        sentence = sentence.strip()
        if word_count(sentence) >= min_title_terms:
            return truncate_words(sentence, max_query_words)
    return None


def select_docs(
    *,
    corpus_path: Path,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen = 0
    rng = random.Random(seed)
    for row in iter_jsonl(corpus_path):
        seen += 1
        if len(selected) < limit:
            selected.append(row)
            continue
        replacement = rng.randrange(seen)
        if replacement < limit:
            selected[replacement] = row
    selected.sort(key=lambda row: str(row.get('_id')))
    return selected


def build_artifact(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = args.official_root / args.source_dataset / 'corpus.jsonl'
    if not corpus_path.exists():
        raise FileNotFoundError(f'Missing corpus: {corpus_path}')
    docs = select_docs(
        corpus_path=corpus_path,
        limit=args.max_docs,
        seed=args.seed,
    )
    query_candidates: list[dict[str, Any]] = []
    for row in docs:
        doc_id = str(row.get('_id'))
        query_text = pseudo_query_text(
            row,
            min_title_terms=args.min_title_terms,
            max_query_words=args.max_query_words,
        )
        if not query_text:
            continue
        query_candidates.append(
            {
                'id': f'{args.dataset}:{doc_id}',
                'text': query_text,
                'embedding': [],
                'relevant_ids': [doc_id],
                'metadata': {
                    'artifact_kind': 'hard_family_pseudo_query',
                    'source_dataset': args.source_dataset,
                    'source_doc_id': doc_id,
                    'quality_claim_allowed': False,
                },
            }
        )
    if len(query_candidates) > args.max_pseudo_queries:
        rng = random.Random(args.seed + 1)
        rng.shuffle(query_candidates)
        query_candidates = sorted(
            query_candidates[: args.max_pseudo_queries],
            key=lambda row: row['id'],
        )
    qrels = {
        row['id']: {row['relevant_ids'][0]: 1.0}
        for row in query_candidates
    }
    qrel_rows = [
        {
            'query_id': query_id,
            'doc_id': doc_id,
            'score': score,
        }
        for query_id, doc_scores in qrels.items()
        for doc_id, score in doc_scores.items()
    ]
    output_dir = args.output_root / args.artifact / args.dataset
    document_rows = [
        {
            'id': str(row.get('_id')),
            'text': combine_doc(row),
            'embedding': [],
            'relevant_ids': [],
            'metadata': {
                'source_dataset': args.source_dataset,
                'title': str(row.get('title') or ''),
            },
        }
        for row in docs
    ]
    write_jsonl(output_dir / 'documents.jsonl', document_rows)
    write_jsonl(output_dir / 'queries.jsonl', query_candidates)
    write_json(output_dir / 'quality_qrels.json', qrels)
    write_jsonl(output_dir / 'qrels.jsonl', qrel_rows)
    manifest = {
        'artifact': args.artifact,
        'dataset': args.dataset,
        'source_dataset': args.source_dataset,
        'source_corpus': str(corpus_path),
        'documents': len(document_rows),
        'queries': len(query_candidates),
        'qrel_pairs': len(qrel_rows),
        'quality_claim_allowed': False,
        'seed': args.seed,
        'elapsed_seconds': time.perf_counter() - started,
        'notes': [
            'Uses source corpus text only; no official test qrels are used.',
            'Pseudo self-qrels are a distribution/supervision aid, not a '
            'quality benchmark.',
        ],
    }
    write_json(output_dir / 'manifest.json', manifest)
    return manifest


def render_summary(manifest: dict[str, Any], output_root: Path) -> None:
    lines = [
        '# M33 Hard-Family Pseudo Artifact',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| Documents | {manifest['documents']} |",
        f"| Queries | {manifest['queries']} |",
        f"| Qrel pairs | {manifest['qrel_pairs']} |",
        '',
        'Quality claims from this artifact are not allowed. It is training '
        'supervision only.',
        '',
        '```text',
        f"quality_claim_allowed = {manifest['quality_claim_allowed']}",
        '```',
    ]
    (output_root / 'summary.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_root)
    manifest = build_artifact(args)
    render_summary(manifest, args.output_root)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
