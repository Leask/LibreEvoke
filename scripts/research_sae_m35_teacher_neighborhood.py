#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    load_sae_model,
    tokenize,
    write_embedding_records,
    write_json,
    write_jsonl,
    write_latent_records,
)
from research_sae_export_embeddings import (
    DEFAULT_SNOWFLAKE_MODEL,
    embed_texts,
)
from research_sae_m29_query_ranking_train import DEFAULT_DATA_ROOT
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


DEFAULT_OUTPUT_ROOT = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m35_teacher_neighborhood'
)
DEFAULT_DATASETS = [
    'trec-covid',
    'nfcorpus',
    'scifact',
    'msmarco',
    'dbpedia-entity',
]
STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'of', 'in', 'on', 'for', 'to', 'from', 'with', 'without', 'and', 'or',
    'if', 'as', 'by', 'about', 'into', 'at', 'has', 'have', 'had', 'do',
    'does', 'did', 'what', 'why', 'how', 'when', 'where', 'who', 'which',
    'this', 'that', 'these', 'those', 'it', 'its', 'their', 'there', 'can',
    'could', 'should', 'will', 'would', 'may', 'might', 'not', 'no', 'yes',
}
SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')
BOILERPLATE_RE = re.compile(
    r'^(abstract|background|objective|objectives|methods?|results?|'
    r'conclusions?|conclusion|importance)[:\s-]+',
    flags=re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M35 teacher-neighborhood pseudo-label artifacts.',
    )
    parser.add_argument('--source-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--artifact', default='m35-neighborhood-q100')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument(
        '--shared-model-dir',
        type=Path,
        default=DEFAULT_DATA_ROOT / 'shared_sae_8192_64' / 'model',
    )
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--queries-per-dataset', type=int, default=100)
    parser.add_argument('--teacher-qrels-k', type=int, default=50)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--latent-batch-size', type=int, default=256)
    parser.add_argument('--min-content-terms', type=int, default=3)
    parser.add_argument(
        '--max-content-mean-df',
        type=float,
        default=0.0,
        help='Skip pseudo queries above this mean content DF when > 0.',
    )
    parser.add_argument(
        '--diversity-jaccard-threshold',
        type=float,
        default=0.70,
        help='Skip near-duplicate query candidates above this token Jaccard.',
    )
    parser.add_argument('--max-query-words', type=int, default=28)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=71)
    return parser.parse_args()


def content_tokens(text: str) -> list[str]:
    return [
        token for token in tokenize(text)
        if token not in STOPWORDS and not token.isdigit()
    ]


def truncate_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return ' '.join(words[:limit])


def clean_phrase(text: str) -> str:
    text = ' '.join(text.split())
    previous = None
    while previous != text:
        previous = text
        text = BOILERPLATE_RE.sub('', text).strip()
    return text.strip(' -:')


def phrase_candidates(text: str) -> Iterable[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:3]:
        line = clean_phrase(line)
        if line:
            yield line
    body = ' '.join(lines)
    for sentence in SENTENCE_RE.split(body)[:4]:
        sentence = clean_phrase(sentence)
        if sentence:
            yield sentence


def questionize(phrase: str, *, max_words: int) -> str:
    phrase = truncate_words(' '.join(phrase.split()), max_words)
    lowered = phrase.lower()
    if lowered.startswith(('what ', 'why ', 'how ', 'when ', 'where ', 'who ')):
        return phrase
    return f'what is known about {phrase}'


def doc_frequency(records: Sequence[EmbeddingRecord]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(set(content_tokens(record.text)))
    return counts


def candidate_score(
    *,
    phrase: str,
    df: Counter[str],
    doc_count: int,
    min_content_terms: int,
) -> tuple[float, dict[str, Any]] | None:
    tokens = content_tokens(phrase)
    unique_tokens = list(dict.fromkeys(tokens))
    if len(unique_tokens) < min_content_terms:
        return None
    fractions = [df[token] / doc_count for token in unique_tokens if token in df]
    if not fractions:
        return None
    mean_df = statistics.fmean(fractions)
    max_df = max(fractions)
    broad_terms = sum(1 for value in fractions if value >= 0.10)
    length_penalty = abs(len(unique_tokens) - 8) * 0.01
    score = mean_df + 0.25 * max_df + 0.02 * broad_terms - length_penalty
    return score, {
        'content_terms': len(unique_tokens),
        'content_signature': ' '.join(sorted(unique_tokens)),
        'content_mean_df': mean_df,
        'content_max_df': max_df,
        'content_terms_df_ge_10pct': broad_terms,
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def select_queries(
    *,
    dataset: str,
    records: Sequence[EmbeddingRecord],
    limit: int,
    min_content_terms: int,
    max_content_mean_df: float,
    diversity_jaccard_threshold: float,
    max_query_words: int,
    seed: int,
) -> tuple[list[EmbeddingRecord], dict[str, Any]]:
    df = doc_frequency(records)
    doc_count = len(records)
    seen_text: set[str] = set()
    candidates: list[tuple[float, float, EmbeddingRecord]] = []
    rng = random.Random(seed)
    for record in records:
        for phrase in phrase_candidates(record.text):
            scored = candidate_score(
                phrase=phrase,
                df=df,
                doc_count=doc_count,
                min_content_terms=min_content_terms,
            )
            if scored is None:
                continue
            score, metadata = scored
            query_text = questionize(phrase, max_words=max_query_words)
            normalized = query_text.lower()
            if normalized in seen_text:
                continue
            seen_text.add(normalized)
            query = EmbeddingRecord(
                record_id=f'{dataset}:m35:{len(candidates):06d}',
                text=query_text,
                embedding=[],
                relevant_ids=[],
                metadata={
                    'source': 'm35_teacher_neighborhood',
                    'source_dataset': dataset,
                    'source_doc_id': record.record_id,
                    'quality_claim_allowed': False,
                    'selection_score': score,
                    **metadata,
                },
            )
            candidates.append((score, rng.random(), query))
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    selected: list[EmbeddingRecord] = []
    selected_signatures: list[set[str]] = []
    for _score, _random, query in candidates:
        mean_df = float(query.metadata['content_mean_df'])
        if max_content_mean_df > 0.0 and mean_df > max_content_mean_df:
            continue
        signature = set(str(query.metadata['content_signature']).split())
        if any(
            jaccard(signature, existing) > diversity_jaccard_threshold
            for existing in selected_signatures
        ):
            continue
        selected.append(query)
        selected_signatures.append(signature)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        selected_ids = {row.record_id for row in selected}
        for _score, _random, query in candidates:
            if query.record_id in selected_ids:
                continue
            selected.append(query)
            if len(selected) >= limit:
                break
    stats = {
        'candidate_queries': len(candidates),
        'selected_queries': len(selected),
        'selection_score_mean': statistics.fmean(
            float(row.metadata['selection_score']) for row in selected
        ) if selected else 0.0,
        'content_mean_df_mean': statistics.fmean(
            float(row.metadata['content_mean_df']) for row in selected
        ) if selected else 0.0,
    }
    return selected, stats


def teacher_qrels_from_rankings(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    k: int,
) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for query_id, rows in rankings.items():
        labels: dict[str, float] = {}
        for rank, (doc_id, _score) in enumerate(rows[:k], start=1):
            labels[doc_id] = max(0.05, 1.0 - ((rank - 1) / max(1, k)))
        qrels[query_id] = labels
    return qrels


def write_qrels_jsonl(path: Path, qrels: dict[str, dict[str, float]]) -> None:
    rows = [
        {'query_id': query_id, 'doc_id': doc_id, 'score': score}
        for query_id, docs in qrels.items()
        for doc_id, score in docs.items()
    ]
    write_jsonl(path, rows)


def density_payload(records: Sequence[LatentRecord]) -> dict[str, float]:
    active = [len(row.dimensions) for row in records]
    norms = [row.norm for row in records]
    return {
        'rows': float(len(records)),
        'active_mean': statistics.fmean(active) if active else 0.0,
        'norm_mean': statistics.fmean(norms) if norms else 0.0,
    }


def build_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
    sae_model: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    source_dir = args.source_root / dataset
    teacher_dir = source_dir / args.teacher_run
    output_dataset = f'm35-{dataset}-neighborhood'
    output_dir = args.output_root / args.artifact / output_dataset
    documents = load_embedding_records(source_dir / 'documents.jsonl')
    doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    if len(documents) != len(doc_latents):
        raise ValueError(
            f'document/latent count mismatch for {dataset}: '
            f'{len(documents)} != {len(doc_latents)}'
        )
    selected_queries, selection_stats = select_queries(
        dataset=dataset,
        records=documents,
        limit=args.queries_per_dataset,
        min_content_terms=args.min_content_terms,
        max_content_mean_df=args.max_content_mean_df,
        diversity_jaccard_threshold=args.diversity_jaccard_threshold,
        max_query_words=args.max_query_words,
        seed=args.seed,
    )
    embeddings = embed_texts(
        [row.text for row in selected_queries],
        model_name=args.embedding_model,
        batch_size=args.query_batch_size,
        query=True,
        output_dim=args.embedding_dim,
    )
    query_records = [
        EmbeddingRecord(
            record_id=row.record_id,
            text=row.text,
            embedding=embedding,
            relevant_ids=[],
            metadata=row.metadata,
        )
        for row, embedding in zip(selected_queries, embeddings)
    ]
    query_latents = encode_query_latents(
        query_records,
        sae_model=sae_model,
        args=args,
    )
    bm25_postings, _bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, _sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    rankings = run_unified_sparse(
        documents=documents,
        queries=query_records,
        query_latents=query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.teacher_sae_weight},
        final_k=max(100, args.teacher_qrels_k),
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    qrels = teacher_qrels_from_rankings(rankings, k=args.teacher_qrels_k)
    query_records = [
        EmbeddingRecord(
            record_id=row.record_id,
            text=row.text,
            embedding=row.embedding,
            relevant_ids=sorted(qrels.get(row.record_id, {})),
            metadata={
                **(row.metadata or {}),
                'teacher_qrels_k': args.teacher_qrels_k,
            },
        )
        for row in query_records
    ]
    ensure_dir(output_dir / args.teacher_run)
    write_embedding_records(output_dir / 'documents.jsonl', documents)
    write_embedding_records(output_dir / 'queries.jsonl', query_records)
    write_json(output_dir / 'quality_qrels.json', qrels)
    write_qrels_jsonl(output_dir / 'qrels.jsonl', qrels)
    write_latent_records(
        output_dir / args.teacher_run / 'query_latents.jsonl',
        query_latents,
    )
    shutil.copy2(
        teacher_dir / 'doc_latents.jsonl',
        output_dir / args.teacher_run / 'doc_latents.jsonl',
    )
    manifest = {
        'artifact': args.artifact,
        'dataset': output_dataset,
        'source_dataset': dataset,
        'source_root': str(source_dir),
        'documents': len(documents),
        'queries': len(query_records),
        'teacher_qrel_pairs': sum(len(values) for values in qrels.values()),
        'teacher_qrels_k': args.teacher_qrels_k,
        'quality_claim_allowed': False,
        'selection': selection_stats,
        'query_latents': density_payload(query_latents),
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(output_dir / 'manifest.json', manifest)
    return manifest


def encode_query_latents(
    records: Sequence[EmbeddingRecord],
    *,
    sae_model: Any,
    args: argparse.Namespace,
) -> list[LatentRecord]:
    from research_sae_common import encode_latents

    return encode_latents(
        records,
        sae_model,
        batch_size=args.latent_batch_size,
        normalize='l2',
        device=args.device,
    )


def render_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M35 Teacher-Neighborhood Artifact',
        '',
        '| Dataset | Docs | Queries | Teacher qrels | Mean content DF | Seconds |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets']:
        lines.append(
            f"| `{row['dataset']}` | {row['documents']} | {row['queries']} | "
            f"{row['teacher_qrel_pairs']} | "
            f"{row['selection']['content_mean_df_mean']:.4f} | "
            f"{row['elapsed_seconds']:.2f} |"
        )
    lines.extend(
        [
            '',
            'Quality claims from generated teacher-neighborhood labels are not '
            'allowed.',
            '',
            '```text',
            'quality_claim_allowed = false',
            '```',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    ensure_dir(args.output_root / args.artifact)
    sae_model = load_sae_model(args.shared_model_dir, device=args.device)
    rows = [
        build_dataset(dataset=dataset, args=args, sae_model=sae_model)
        for dataset in args.datasets
    ]
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': config,
        'datasets': rows,
    }
    write_json(args.output_root / args.artifact / 'manifest.json', payload)
    render_summary(payload, args.output_root / args.artifact / 'summary.md')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
