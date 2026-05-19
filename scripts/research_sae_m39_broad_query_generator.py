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
from research_sae_m35_teacher_neighborhood import (
    density_payload,
    encode_query_latents,
    teacher_qrels_from_rankings,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


DEFAULT_OUTPUT_ROOT = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m39_broad_query_generator'
)
DEFAULT_DATASETS = ['trec-covid']
STOPWORDS = {
    'a', 'about', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being',
    'by', 'can', 'could', 'did', 'do', 'does', 'for', 'from', 'had', 'has',
    'have', 'how', 'if', 'in', 'into', 'is', 'it', 'its', 'may', 'might',
    'no', 'not', 'of', 'on', 'or', 'should', 'that', 'the', 'their',
    'there', 'these', 'this', 'those', 'to', 'was', 'were', 'what', 'when',
    'where', 'which', 'who', 'why', 'will', 'with', 'without', 'would',
}
BOILERPLATE_RE = re.compile(
    r'^(abstract|background|objective|objectives|methods?|results?|'
    r'conclusions?|conclusion|importance|title)[:\s-]+',
    flags=re.IGNORECASE,
)
SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')
PUNCT_RE = re.compile(r'[^a-zA-Z0-9\-\s]')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build M39 broad-query teacher-neighborhood artifacts. Unlike '
            'M35, this generator targets the audited hard-query DF/diversity '
            'surface instead of selecting the highest-DF phrases.'
        ),
    )
    parser.add_argument('--source-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--artifact', default='m39-broad-neighborhood-q200')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument(
        '--shared-model-dir',
        type=Path,
        default=DEFAULT_DATA_ROOT / 'shared_sae_8192_64' / 'model',
    )
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--queries-per-dataset', type=int, default=200)
    parser.add_argument('--teacher-qrels-k', type=int, default=100)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--latent-batch-size', type=int, default=256)
    parser.add_argument('--target-content-mean-df', type=float, default=0.196)
    parser.add_argument('--min-content-mean-df', type=float, default=0.10)
    parser.add_argument('--max-content-mean-df', type=float, default=0.28)
    parser.add_argument('--min-content-terms', type=int, default=5)
    parser.add_argument('--max-content-terms', type=int, default=14)
    parser.add_argument('--diversity-jaccard-threshold', type=float, default=0.55)
    parser.add_argument('--max-projected-top-term-share', type=float, default=0.18)
    parser.add_argument('--max-query-words', type=int, default=22)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=89)
    return parser.parse_args()


def content_tokens(text: str) -> list[str]:
    return [
        token
        for token in tokenize(text)
        if token not in STOPWORDS
        and not token.isdigit()
        and len(token) > 1
    ]


def clean_phrase(text: str) -> str:
    text = PUNCT_RE.sub(' ', text)
    text = ' '.join(text.split())
    previous = None
    while previous != text:
        previous = text
        text = BOILERPLATE_RE.sub('', text).strip()
    return text.strip(' -:')


def phrase_candidates(text: str) -> Iterable[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:4]:
        line = clean_phrase(line)
        if line:
            yield line
    body = ' '.join(lines)
    for sentence in SENTENCE_RE.split(body)[:6]:
        sentence = clean_phrase(sentence)
        if sentence:
            yield sentence


def doc_frequency(records: Sequence[EmbeddingRecord]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(set(content_tokens(record.text)))
    return counts


def term_fractions(
    tokens: Sequence[str],
    *,
    df: Counter[str],
    doc_count: int,
) -> list[float]:
    return [df[token] / doc_count for token in tokens if token in df]


def truncate_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return ' '.join(words[:limit])


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def query_variants(phrase: str, *, max_words: int) -> list[str]:
    phrase = truncate_words(' '.join(phrase.split()), max_words)
    lowered = phrase.lower()
    if lowered.startswith(('what ', 'why ', 'how ', 'when ', 'where ', 'who ')):
        return [phrase if phrase.endswith('?') else f'{phrase}?']
    return [
        f'what evidence is available about {phrase}?',
        f'what is known about {phrase} and clinical outcomes?',
        f'how does {phrase} relate to disease risk and patient outcomes?',
    ]


def candidate_metadata(
    *,
    query_text: str,
    df: Counter[str],
    doc_count: int,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    tokens = list(dict.fromkeys(content_tokens(query_text)))
    if len(tokens) < args.min_content_terms:
        return None
    if len(tokens) > args.max_content_terms:
        tokens = tokens[: args.max_content_terms]
    fractions = term_fractions(tokens, df=df, doc_count=doc_count)
    if not fractions:
        return None
    mean_df = statistics.fmean(fractions)
    if mean_df < args.min_content_mean_df or mean_df > args.max_content_mean_df:
        return None
    max_df = max(fractions)
    high_share = (
        sum(1 for value in fractions if value >= 0.10)
        / max(1, len(fractions))
    )
    target_delta = abs(mean_df - args.target_content_mean_df)
    length_delta = abs(len(tokens) - 10) * 0.006
    high_df_bonus = min(0.05, high_share * 0.05)
    score = -target_delta - length_delta + high_df_bonus
    return {
        'content_terms': len(tokens),
        'content_signature': ' '.join(sorted(tokens)),
        'content_mean_df': mean_df,
        'content_max_df': max_df,
        'content_high_df_share': high_share,
        'selection_score': score,
    }


def projected_top_term_share(
    *,
    counter: Counter[str],
    total_terms: int,
    signature: set[str],
) -> float:
    projected = counter.copy()
    projected.update(signature)
    projected_total = total_terms + len(signature)
    if projected_total <= 0:
        return 0.0
    return projected.most_common(1)[0][1] / projected_total


def select_queries(
    *,
    dataset: str,
    records: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> tuple[list[EmbeddingRecord], dict[str, Any]]:
    df = doc_frequency(records)
    doc_count = len(records)
    rng = random.Random(args.seed)
    seen_text: set[str] = set()
    candidates: list[tuple[float, float, EmbeddingRecord]] = []
    for record in records:
        for phrase in phrase_candidates(record.text):
            for query_text in query_variants(phrase, max_words=args.max_query_words):
                query_text = ' '.join(query_text.split())
                normalized = query_text.lower()
                if normalized in seen_text:
                    continue
                seen_text.add(normalized)
                metadata = candidate_metadata(
                    query_text=query_text,
                    df=df,
                    doc_count=doc_count,
                    args=args,
                )
                if metadata is None:
                    continue
                query = EmbeddingRecord(
                    record_id=f'{dataset}:m39:{len(candidates):06d}',
                    text=query_text,
                    embedding=[],
                    relevant_ids=[],
                    metadata={
                        'source': 'm39_broad_query_generator',
                        'source_dataset': dataset,
                        'source_doc_id': record.record_id,
                        'quality_claim_allowed': False,
                        **metadata,
                    },
                )
                candidates.append((float(metadata['selection_score']), rng.random(), query))
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    selected: list[EmbeddingRecord] = []
    signatures: list[set[str]] = []
    term_counter: Counter[str] = Counter()
    total_terms = 0
    for _score, _random, query in candidates:
        signature = set(str(query.metadata['content_signature']).split())
        if any(
            jaccard(signature, existing) > args.diversity_jaccard_threshold
            for existing in signatures
        ):
            continue
        top_share = projected_top_term_share(
            counter=term_counter,
            total_terms=total_terms,
            signature=signature,
        )
        if (
            len(selected) >= 8
            and top_share > args.max_projected_top_term_share
        ):
            continue
        selected.append(query)
        signatures.append(signature)
        term_counter.update(signature)
        total_terms += len(signature)
        if len(selected) >= args.queries_per_dataset:
            break
    if len(selected) < args.queries_per_dataset:
        selected_ids = {row.record_id for row in selected}
        for _score, _random, query in candidates:
            if query.record_id in selected_ids:
                continue
            selected.append(query)
            if len(selected) >= args.queries_per_dataset:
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
        'content_mean_df_min': min(
            (float(row.metadata['content_mean_df']) for row in selected),
            default=0.0,
        ),
        'content_mean_df_max': max(
            (float(row.metadata['content_mean_df']) for row in selected),
            default=0.0,
        ),
        'top_terms': term_counter.most_common(12),
        'top_term_share': (
            term_counter.most_common(1)[0][1] / max(1, total_terms)
            if term_counter else 0.0
        ),
    }
    return selected, stats


def write_qrels_jsonl(path: Path, qrels: dict[str, dict[str, float]]) -> None:
    rows = [
        {'query_id': query_id, 'doc_id': doc_id, 'score': score}
        for query_id, docs in qrels.items()
        for doc_id, score in docs.items()
    ]
    write_jsonl(path, rows)


def build_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
    sae_model: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    source_dir = args.source_root / dataset
    teacher_dir = source_dir / args.teacher_run
    output_dataset = f'm39-{dataset}-broad-neighborhood'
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
        args=args,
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


def render_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M39 Broad-Query Teacher-Neighborhood Artifact',
        '',
        '| Dataset | Docs | Queries | Teacher qrels | Mean content DF | Top term share | Seconds |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets']:
        lines.append(
            f"| `{row['dataset']}` | {row['documents']} | {row['queries']} | "
            f"{row['teacher_qrel_pairs']} | "
            f"{row['selection']['content_mean_df_mean']:.4f} | "
            f"{row['selection']['top_term_share']:.4f} | "
            f"{row['elapsed_seconds']:.2f} |"
        )
    lines.extend(
        [
            '',
            'Generated labels are teacher-neighborhood training labels only.',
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
