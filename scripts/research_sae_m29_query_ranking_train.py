#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    tokenize,
    write_json,
    write_latent_records,
)
from research_sae_text_atom_eval_checkpoint import load_checkpoint
from research_sae_text_atom_train import (
    DEFAULT_DATA_ROOT,
    TextAtomDataset,
    TextAtomEncoder,
    TextAtomExample,
    encode_records,
)
from research_sae_unified_sparse_eval import (
    Postings,
    Rankings,
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'results/sae/text-atoms/full15-shared-dense-budget16-w0p04-token-char'
    / 'text_atom_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m29/query-ranking-arm-a'
DEFAULT_PREFIX_CACHE = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm29-prefix-diagnostic-cache'
)
METRIC_KEYS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
DEFAULT_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]


@dataclass(frozen=True)
class QueryRankingExample:
    dataset: str
    query_id: str
    query_text: str
    candidate_ids: list[str]
    bm25_scores: list[float]
    teacher_scores: list[float]
    qrel_mask: list[float]
    qrel_gains: list[float]
    teacher_dims: list[int]
    teacher_weights: list[float]


@dataclass
class DatasetContext:
    dataset: str
    documents: list[EmbeddingRecord]
    queries: list[EmbeddingRecord]
    quality_qrels: dict[str, dict[str, float]]
    doc_latents: list[LatentRecord]
    query_latents: list[LatentRecord]
    bm25_postings: Postings
    teacher_postings: Postings
    teacher_rankings: Rankings
    bm25_rankings: Rankings
    extra_teacher_rankings: list[Rankings]
    doc_vectors: dict[str, tuple[list[int], list[float]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M29 query-side ranking-first text-to-atoms training. The document '
            'side is fixed to teacher doc atoms so this isolates query encoder '
            'quality before any full text-to-atoms product claim.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--train-datasets', nargs='+', default=None)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--student-sae-weight-grid', default='0.25,0.5,0.75,1.0')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument(
        '--query-input-prefix',
        default='',
        help=(
            'Optional natural-language prefix prepended before query text for '
            'the query encoder. This tests whether matching the Snowflake '
            'query distribution helps without changing checkpoint structure.'
        ),
    )
    parser.add_argument(
        '--query-style-prefixes',
        action='store_true',
        help=(
            'Prepend runtime-safe query style words such as question, keyword, '
            'or long before the query. This is the M29 Arm-A prefix-aware '
            'feature path without adding a new incompatible model head.'
        ),
    )
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--teacher-temperature', type=float, default=0.15)
    parser.add_argument('--student-temperature', type=float, default=0.15)
    parser.add_argument(
        '--qrel-target-boost',
        type=float,
        default=0.0,
        help=(
            'Optional boost applied to qrel positives inside the listwise '
            'teacher target. Keep this at 0 for M29 ranking-first training so '
            'teacher-distribution KL and qrel pairwise supervision stay '
            'separate.'
        ),
    )
    parser.add_argument('--qrel-margin', type=float, default=0.25)
    parser.add_argument('--ranking-loss-weight', type=float, default=1.0)
    parser.add_argument('--qrel-loss-weight', type=float, default=0.5)
    parser.add_argument('--fanout-loss-weight', type=float, default=0.02)
    parser.add_argument('--support-aux-weight', type=float, default=0.05)
    parser.add_argument('--value-aux-weight', type=float, default=0.2)
    parser.add_argument('--train-query-limit', type=int, default=0)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def format_weight(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')


def query_style_words(text: str) -> list[str]:
    tokens = tokenize(text)
    words: list[str] = []
    question_starts = {
        'what', 'why', 'how', 'which', 'when', 'where', 'who', 'whom',
        'whose', 'does', 'do', 'did', 'is', 'are', 'can', 'could',
        'should', 'would',
    }
    if '?' in text or (tokens and tokens[0] in question_starts):
        words.append('question')
    if len(tokens) <= 6 and '?' not in text:
        words.append('keyword')
    if len(tokens) >= 32:
        words.append('long')
    return words


def query_model_text(text: str, args: argparse.Namespace) -> str:
    parts: list[str] = []
    if args.query_input_prefix:
        parts.append(args.query_input_prefix.strip())
    if args.query_style_prefixes:
        parts.extend(query_style_words(text))
    if not parts:
        return text
    return f"{' '.join(parts)} {text}"


def metric_row(
    rankings: Rankings,
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    query_ids = [row.record_id for row in queries]
    set_qrels = qrels_from_queries(queries)
    quality = quality_metrics(rankings, query_ids, quality_qrels)
    research = evaluate_rankings(rankings, set_qrels, ks=(20, 100))
    return {
        'recall@100': float(research.get('recall_at_100', 0.0)),
        'mrr@20': float(research.get('mrr_at_20', 0.0)),
        'ndcg@10': float(quality['metrics'].get('ndcg@10') or 0.0),
        'map@100': float(quality['metrics'].get('map@100') or 0.0),
    }


def adjusted_doc_vectors(
    doc_latents: Sequence[LatentRecord],
    *,
    score_mode: str,
) -> dict[str, tuple[list[int], list[float]]]:
    from research_sae_common import compute_idf

    idf = compute_idf(doc_latents)
    output: dict[str, tuple[list[int], list[float]]] = {}
    for row in doc_latents:
        dims: list[int] = []
        weights: list[float] = []
        norm = row.norm or 1.0
        for dim, weight in zip(row.dimensions, row.weights):
            impact = weight
            if score_mode in {'normalized_dot', 'normalized_idf_dot'}:
                impact /= norm
            if score_mode in {'idf_dot', 'normalized_idf_dot'}:
                impact *= idf.get(dim, 1.0)
            if impact > 0.0:
                dims.append(dim)
                weights.append(float(impact))
        output[row.record_id] = (dims, weights)
    return output


def latent_df_cost(
    doc_latents: Sequence[LatentRecord],
    *,
    latent_dims: int,
) -> torch.Tensor:
    counts = np.zeros(latent_dims, dtype=np.float32)
    for row in doc_latents:
        for dim in set(row.dimensions):
            if 0 <= dim < latent_dims:
                counts[dim] += 1.0
    if counts.max() > 0.0:
        counts = np.log1p(counts) / np.log1p(counts.max())
    return torch.tensor(counts, dtype=torch.float32)


def load_extra_query_latents(path: Path) -> list[LatentRecord] | None:
    if not path.exists():
        return None
    return load_latent_records(path)


def build_context(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> DatasetContext:
    dataset_dir = args.data_root / dataset
    teacher_dir = dataset_dir / args.teacher_run
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(teacher_dir / 'query_latents.jsonl')
    query_limit = int(getattr(args, 'context_query_limit_per_dataset', 0) or 0)
    if query_limit > 0 and len(queries) > query_limit:
        # M60 uses source-balanced query caps. Apply the same cap before
        # expensive teacher/current ranking construction, otherwise large
        # sources spend most time scoring queries that training later discards.
        rng = random.Random(int(getattr(args, 'seed', 0)) + sum(map(ord, dataset)))
        selected = list(queries)
        rng.shuffle(selected)
        selected_ids = {row.record_id for row in selected[:query_limit]}
        queries = [row for row in queries if row.record_id in selected_ids]
        query_latents = [
            row for row in query_latents if row.record_id in selected_ids
        ]
        quality_qrels = {
            qid: docs
            for qid, docs in quality_qrels.items()
            if qid in selected_ids
        }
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
    teacher_postings: Postings = {}
    teacher_postings.update(bm25_postings)
    teacher_postings.update(sae_postings)
    weights = {'bm25': args.bm25_weight, 'sae': args.teacher_sae_weight}
    teacher_rankings = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=teacher_postings,
        combos=(('bm25', 'sae'),),
        weights=weights,
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    bm25_rankings = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=bm25_postings,
        combos=(('bm25',),),
        weights={'bm25': args.bm25_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25']
    extra_rankings: list[Rankings] = []
    for variant in ('raw_query_no_prefix', 'mixed_or_blended_query'):
        latents = load_extra_query_latents(
            args.prefix_cache_root
            / args.teacher_run
            / dataset
            / f'{variant}_query_latents.jsonl'
        )
        if latents is None:
            continue
        extra_rankings.append(
            run_unified_sparse(
                documents=documents,
                queries=queries,
                query_latents=latents,
                postings=teacher_postings,
                combos=(('bm25', 'sae'),),
                weights=weights,
                final_k=args.top_k,
                bm25_mode=args.bm25_mode,
            )['bm25+sae']
        )
    return DatasetContext(
        dataset=dataset,
        documents=documents,
        queries=queries,
        quality_qrels=quality_qrels,
        doc_latents=doc_latents,
        query_latents=query_latents,
        bm25_postings=bm25_postings,
        teacher_postings=teacher_postings,
        teacher_rankings=teacher_rankings,
        bm25_rankings=bm25_rankings,
        extra_teacher_rankings=extra_rankings,
        doc_vectors=adjusted_doc_vectors(
            doc_latents,
            score_mode=args.score_mode,
        ),
    )


def score_map(rows: list[tuple[str, float]]) -> dict[str, float]:
    return {doc_id: float(score) for doc_id, score in rows}


def build_examples(
    *,
    context: DatasetContext,
    current_student: Rankings | None,
    args: argparse.Namespace,
) -> list[QueryRankingExample]:
    latent_by_id = {row.record_id: row for row in context.query_latents}
    examples: list[QueryRankingExample] = []
    for query in context.queries:
        qrel_scores = {
            doc_id: float(score)
            for doc_id, score in context.quality_qrels[query.record_id].items()
            if score > 0.0
        }
        qrels = set(qrel_scores)
        candidate_ids: list[str] = []
        seen: set[str] = set()

        def add(doc_id: str) -> None:
            if doc_id in seen:
                return
            seen.add(doc_id)
            candidate_ids.append(doc_id)

        for doc_id in sorted(qrels):
            add(doc_id)
        for rows in [
            context.bm25_rankings.get(query.record_id, []),
            context.teacher_rankings.get(query.record_id, []),
            *(extra.get(query.record_id, []) for extra in context.extra_teacher_rankings),
        ]:
            for doc_id, _score in rows[: args.candidate_k]:
                add(doc_id)
        if current_student is not None:
            for doc_id, _score in current_student.get(query.record_id, [])[: args.candidate_k]:
                add(doc_id)
        candidate_ids = candidate_ids[: args.max_candidates]
        if not candidate_ids:
            continue
        teacher_scores = score_map(context.teacher_rankings.get(query.record_id, []))
        bm25_scores = score_map(context.bm25_rankings.get(query.record_id, []))
        max_teacher = max(teacher_scores.values(), default=0.0)
        max_qrel = max(qrel_scores.values(), default=1.0) or 1.0
        target_scores = []
        for doc_id in candidate_ids:
            value = teacher_scores.get(doc_id, 0.0)
            if args.qrel_target_boost > 0.0 and doc_id in qrels:
                value = max(
                    value,
                    max_teacher
                    + args.qrel_target_boost
                    * (qrel_scores[doc_id] / max_qrel),
                )
            target_scores.append(value)
        max_bm25 = max(bm25_scores.values(), default=0.0) or 1.0
        latent = latent_by_id[query.record_id]
        examples.append(
            QueryRankingExample(
                dataset=context.dataset,
                query_id=query.record_id,
                query_text=query.text,
                candidate_ids=candidate_ids,
                bm25_scores=[
                    bm25_scores.get(doc_id, 0.0) / max_bm25
                    for doc_id in candidate_ids
                ],
                teacher_scores=target_scores,
                qrel_mask=[1.0 if doc_id in qrels else 0.0 for doc_id in candidate_ids],
                qrel_gains=[
                    qrel_scores.get(doc_id, 0.0) / max_qrel
                    for doc_id in candidate_ids
                ],
                teacher_dims=latent.dimensions,
                teacher_weights=latent.weights,
            )
        )
    return examples


def current_student_rankings(
    *,
    context: DatasetContext,
    args: argparse.Namespace,
) -> Rankings | None:
    run_dir = args.checkpoint.parent
    doc_path = run_dir / context.dataset / 'student_doc_latents.jsonl'
    query_path = run_dir / context.dataset / 'student_query_latents.jsonl'
    if not doc_path.exists() or not query_path.exists():
        return None
    student_doc_latents = load_latent_records(doc_path)
    student_query_latents = load_latent_records(query_path)
    student_sae_postings, _stats = build_sae_postings(
        student_doc_latents,
        score_mode=args.score_mode,
    )
    postings: Postings = {}
    postings.update(context.bm25_postings)
    postings.update(student_sae_postings)
    return run_unified_sparse(
        documents=context.documents,
        queries=context.queries,
        query_latents=student_query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.student_sae_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']


def trace_candidate_counts(
    *,
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    bm25_postings: Postings,
    sae_postings: Postings,
) -> dict[str, float]:
    latent_by_id = {row.record_id: row for row in query_latents}
    candidate_counts: list[int] = []
    bm25_postings_touched: list[int] = []
    sae_postings_touched: list[int] = []
    for query in queries:
        candidates: set[int] = set()
        bm25_count = 0
        for term in set(tokenize(query.text)):
            rows = bm25_postings.get(('bm25', term), [])
            bm25_count += len(rows)
            candidates.update(doc_index for doc_index, _score in rows)
        sae_count = 0
        latent = latent_by_id.get(query.record_id)
        if latent is not None:
            for dim in latent.dimensions:
                rows = sae_postings.get(('sae', str(dim)), [])
                sae_count += len(rows)
                candidates.update(doc_index for doc_index, _score in rows)
        candidate_counts.append(len(candidates))
        bm25_postings_touched.append(bm25_count)
        sae_postings_touched.append(sae_count)
    return {
        'candidate_docs': statistics.fmean(candidate_counts)
        if candidate_counts else 0.0,
        'bm25_postings': statistics.fmean(bm25_postings_touched)
        if bm25_postings_touched else 0.0,
        'sae_postings': statistics.fmean(sae_postings_touched)
        if sae_postings_touched else 0.0,
    }


def freeze_for_query_training(model: TextAtomEncoder) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    modules: list[nn.Module] = [
        model.embeddings,
        model.trunk,
        model.query_support,
        model.query_value,
    ]
    if getattr(model, 'transformer', None) is not None:
        modules.append(model.transformer)
    if getattr(model, 'position_embeddings', None) is not None:
        modules.append(model.position_embeddings)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


def token_ids(
    *,
    text: str,
    vocab: dict[str, int],
    max_tokens: int,
    feature_mode: str,
) -> torch.Tensor:
    dataset = TextAtomDataset(
        [],
        vocab=vocab,
        max_tokens=max_tokens,
        feature_mode=feature_mode,
    )
    ids = dataset.token_ids(text)
    return torch.tensor([ids], dtype=torch.long)


def query_records_for_model(
    *,
    queries: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> list[EmbeddingRecord]:
    return [
        EmbeddingRecord(
            record_id=row.record_id,
            text=query_model_text(row.text, args),
            embedding=row.embedding,
            relevant_ids=row.relevant_ids,
            metadata=row.metadata,
        )
        for row in queries
    ]


def candidate_matrix(
    *,
    example: QueryRankingExample,
    context: DatasetContext,
    latent_dims: int,
    device: torch.device,
) -> torch.Tensor:
    matrix = np.zeros((len(example.candidate_ids), latent_dims), dtype=np.float32)
    for row_index, doc_id in enumerate(example.candidate_ids):
        dims, weights = context.doc_vectors.get(doc_id, ([], []))
        if dims:
            matrix[row_index, dims] = np.asarray(weights, dtype=np.float32)
    return torch.tensor(matrix, dtype=torch.float32, device=device)


def target_vector(
    *,
    dims: Sequence[int],
    weights: Sequence[float],
    latent_dims: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    support = torch.zeros((1, latent_dims), dtype=torch.float32, device=device)
    values = torch.zeros((1, latent_dims), dtype=torch.float32, device=device)
    if dims:
        index = torch.tensor(dims, dtype=torch.long, device=device).unsqueeze(0)
        support.scatter_(1, index, 1.0)
        values.scatter_(
            1,
            index,
            torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(0),
        )
    return support, values


def train_query_model(
    *,
    model: TextAtomEncoder,
    vocab: dict[str, int],
    contexts: dict[str, DatasetContext],
    examples: list[QueryRankingExample],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = torch.device(args.device)
    latent_dims = int(checkpoint_config['latent_dims'])
    max_tokens = int(checkpoint_config['max_tokens'])
    feature_mode = str(checkpoint_config['feature_mode'])
    freeze_for_query_training(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    df_cost_by_dataset = {
        name: latent_df_cost(
            context.doc_latents,
            latent_dims=latent_dims,
        ).to(device)
        for name, context in contexts.items()
    }
    bce = nn.BCEWithLogitsLoss()
    rng = random.Random(args.seed)
    epoch_rows: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        losses: list[float] = []
        ranking_losses: list[float] = []
        qrel_losses: list[float] = []
        fanout_losses: list[float] = []
        support_losses: list[float] = []
        value_losses: list[float] = []
        for example in examples:
            context = contexts[example.dataset]
            optimizer.zero_grad(set_to_none=True)
            ids = token_ids(
                text=query_model_text(example.query_text, args),
                vocab=vocab,
                max_tokens=max_tokens,
                feature_mode=feature_mode,
            ).to(device)
            kinds = torch.ones((1,), dtype=torch.long, device=device)
            support_logits, values = model(ids, kinds)
            query_soft = torch.sigmoid(support_logits) * values
            docs = candidate_matrix(
                example=example,
                context=context,
                latent_dims=latent_dims,
                device=device,
            )
            sae_scores = torch.matmul(docs, query_soft.squeeze(0))
            bm25_scores = torch.tensor(
                example.bm25_scores,
                dtype=torch.float32,
                device=device,
            )
            student_scores = (
                args.bm25_weight * bm25_scores
                + args.student_sae_weight * sae_scores
            )
            target_scores = torch.tensor(
                example.teacher_scores,
                dtype=torch.float32,
                device=device,
            )
            target = torch.softmax(
                target_scores / max(args.teacher_temperature, 1.0e-6),
                dim=0,
            )
            log_probs = torch.log_softmax(
                student_scores / max(args.student_temperature, 1.0e-6),
                dim=0,
            )
            ranking_loss = -torch.sum(target * log_probs)

            qrel_mask = torch.tensor(
                example.qrel_mask,
                dtype=torch.bool,
                device=device,
            )
            qrel_gains = torch.tensor(
                example.qrel_gains,
                dtype=torch.float32,
                device=device,
            )
            if torch.any(qrel_mask) and torch.any(~qrel_mask):
                pos = student_scores[qrel_mask].view(-1, 1)
                neg = student_scores[~qrel_mask].view(1, -1)
                pairwise = torch.nn.functional.softplus(
                    args.qrel_margin - (pos - neg)
                )
                # NDCG-style graded qrels should guide ordering, but they
                # should not rewrite the teacher distribution. We therefore
                # weight only the pairwise positive-vs-negative loss here.
                gains = qrel_gains[qrel_mask].view(-1, 1).clamp_min(1.0e-3)
                qrel_loss = torch.sum(pairwise * gains) / (
                    torch.sum(gains) * pairwise.shape[1]
                )
            else:
                qrel_loss = torch.zeros((), dtype=torch.float32, device=device)

            df_cost = df_cost_by_dataset[example.dataset]
            mass = torch.sum(query_soft).clamp_min(1.0e-6)
            fanout_loss = torch.sum(query_soft.squeeze(0) * df_cost) / mass
            support_target, value_target = target_vector(
                dims=example.teacher_dims,
                weights=example.teacher_weights,
                latent_dims=latent_dims,
                device=device,
            )
            support_loss = bce(support_logits, support_target)
            if example.teacher_dims:
                index = torch.tensor(
                    example.teacher_dims,
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                pred_values = torch.gather(values, dim=1, index=index)
                true_values = torch.gather(value_target, dim=1, index=index)
                value_loss = torch.mean((pred_values - true_values) ** 2)
            else:
                value_loss = torch.zeros((), dtype=torch.float32, device=device)
            loss = (
                args.ranking_loss_weight * ranking_loss
                + args.qrel_loss_weight * qrel_loss
                + args.fanout_loss_weight * fanout_loss
                + args.support_aux_weight * support_loss
                + args.value_aux_weight * value_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            ranking_losses.append(float(ranking_loss.detach().cpu()))
            qrel_losses.append(float(qrel_loss.detach().cpu()))
            fanout_losses.append(float(fanout_loss.detach().cpu()))
            support_losses.append(float(support_loss.detach().cpu()))
            value_losses.append(float(value_loss.detach().cpu()))
        row = {
            'epoch': float(epoch + 1),
            'loss': statistics.fmean(losses),
            'ranking_loss': statistics.fmean(ranking_losses),
            'qrel_loss': statistics.fmean(qrel_losses),
            'fanout_loss': statistics.fmean(fanout_losses),
            'support_loss': statistics.fmean(support_losses),
            'value_loss': statistics.fmean(value_losses),
        }
        epoch_rows.append(row)
        print(
            'epoch '
            f'{epoch + 1}/{args.epochs} loss={row["loss"]:.6f} '
            f'ranking={row["ranking_loss"]:.6f} '
            f'qrel={row["qrel_loss"]:.6f} fanout={row["fanout_loss"]:.6f}',
            flush=True,
        )
    if not epoch_rows:
        return {
            'elapsed_seconds': time.perf_counter() - started,
            'examples': len(examples),
            'epochs': [],
            'final_loss': None,
        }
    return {
        'elapsed_seconds': time.perf_counter() - started,
        'examples': len(examples),
        'epochs': epoch_rows,
        'final_loss': epoch_rows[-1]['loss'] if epoch_rows else None,
    }


def encode_query_latents(
    *,
    model: TextAtomEncoder,
    vocab: dict[str, int],
    context: DatasetContext,
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> list[LatentRecord]:
    eval_args = argparse.Namespace(
        device=args.device,
        max_tokens=int(checkpoint_config['max_tokens']),
        feature_mode=str(checkpoint_config['feature_mode']),
        batch_size=32,
        student_active_dims=int(checkpoint_config['student_active_dims']),
        student_doc_active_dims=None,
        student_query_active_dims=int(checkpoint_config['student_active_dims']),
        latent_dims=int(checkpoint_config['latent_dims']),
    )
    return encode_records(
        model=model,
        records=query_records_for_model(queries=context.queries, args=args),
        kind=1,
        vocab=vocab,
        args=eval_args,
    )


def evaluate_query_side(
    *,
    model: TextAtomEncoder,
    vocab: dict[str, int],
    contexts: dict[str, DatasetContext],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    physical_results: dict[str, dict[str, dict[str, float]]] = {}
    weight_grid = parse_float_csv(args.student_sae_weight_grid)
    for dataset, context in contexts.items():
        query_latents = encode_query_latents(
            model=model,
            vocab=vocab,
            context=context,
            checkpoint_config=checkpoint_config,
            args=args,
        )
        output_dir = args.output_dir / dataset
        ensure_dir(output_dir)
        write_latent_records(
            output_dir / 'query_ranking_student_query_latents.jsonl',
            query_latents,
        )
        rankings: dict[str, Rankings] = {
            'bm25': context.bm25_rankings,
            'teacher_fixed_doc': context.teacher_rankings,
        }
        physical: dict[str, dict[str, float]] = {
            'teacher_fixed_doc': trace_candidate_counts(
                queries=context.queries,
                query_latents=context.query_latents,
                bm25_postings=context.bm25_postings,
                sae_postings={
                    key: value
                    for key, value in context.teacher_postings.items()
                    if key[0] == 'sae'
                },
            )
        }
        for weight in weight_grid:
            source = f'query_ranking_fixed_doc_w{format_weight(weight)}'
            rankings[source] = run_unified_sparse(
                documents=context.documents,
                queries=context.queries,
                query_latents=query_latents,
                postings=context.teacher_postings,
                combos=(('bm25', 'sae'),),
                weights={'bm25': args.bm25_weight, 'sae': weight},
                final_k=args.top_k,
                bm25_mode=args.bm25_mode,
            )['bm25+sae']
            physical[source] = trace_candidate_counts(
                queries=context.queries,
                query_latents=query_latents,
                bm25_postings=context.bm25_postings,
                sae_postings={
                    key: value
                    for key, value in context.teacher_postings.items()
                    if key[0] == 'sae'
                },
            )
        current = current_student_rankings(context=context, args=args)
        if current is not None:
            rankings['current_best_text_student'] = current
        metrics = {
            source: metric_row(rows, context.queries, context.quality_qrels)
            for source, rows in rankings.items()
        }
        results[dataset] = {
            'dataset': dataset,
            'stats': {
                'documents': len(context.documents),
                'queries': len(context.queries),
            },
            'metrics': metrics,
            'physical': physical,
        }
        physical_results[dataset] = physical
    sources = sorted(
        {
            source
            for result in results.values()
            for source in result['metrics']
        }
    )
    means: dict[str, dict[str, float]] = {}
    for source in sources:
        means[source] = {}
        for metric in METRIC_KEYS:
            values = [
                result['metrics'][source][metric]
                for result in results.values()
                if source in result['metrics']
            ]
            means[source][metric] = statistics.fmean(values) if values else 0.0
    physical_means: dict[str, dict[str, float]] = {}
    physical_sources = sorted(
        {
            source
            for result in physical_results.values()
            for source in result
        }
    )
    for source in physical_sources:
        physical_means[source] = {}
        for key in ['candidate_docs', 'bm25_postings', 'sae_postings']:
            values = [
                result[source][key]
                for result in physical_results.values()
                if source in result
            ]
            physical_means[source][key] = (
                statistics.fmean(values) if values else 0.0
            )
    return {
        'results': results,
        'means': means,
        'physical_means': physical_means,
    }


def gate_decision(
    *,
    means: dict[str, dict[str, float]],
    results: dict[str, Any],
) -> dict[str, Any]:
    teacher = means['teacher_fixed_doc']
    candidate_sources = [
        source
        for source in means
        if source.startswith('query_ranking_fixed_doc')
    ]
    best_source = max(
        candidate_sources,
        key=lambda source: (means[source]['ndcg@10'], means[source]['map@100']),
    )
    best = means[best_source]
    gap = {
        metric: best[metric] - teacher[metric]
        for metric in METRIC_KEYS
    }
    pass_gate = (
        gap['recall@100'] >= -0.010
        and gap['mrr@20'] >= -0.015
        and gap['ndcg@10'] >= -0.025
        and gap['map@100'] >= -0.025
    )
    collapses: list[dict[str, Any]] = []
    for dataset, result in results.items():
        rows = result['metrics']
        best_row = rows[best_source]
        baseline = rows['teacher_fixed_doc']
        for metric in ['ndcg@10', 'map@100']:
            delta = best_row[metric] - baseline[metric]
            if delta < -0.025:
                collapses.append(
                    {
                        'dataset': dataset,
                        'metric': metric,
                        'delta_vs_baseline': delta,
                        'candidate': best_row[metric],
                        'baseline': baseline[metric],
                    }
                )
    return {
        'best_source': best_source,
        'gap_to_teacher': gap,
        'dataset_collapses': collapses,
        'decision': 'query_side_product_research_pass'
        if pass_gate and not collapses else 'query_side_failed_robustness_gate',
    }


def save_checkpoint(
    *,
    model: TextAtomEncoder,
    vocab: dict[str, int],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    ensure_dir(args.output_dir)
    torch.save(
        {
            'config': checkpoint_config,
            'vocab': vocab,
            'state_dict': model.state_dict(),
            'm29': {
                'mode': 'query_side_ranking_first',
                'teacher_run': args.teacher_run,
                'source_checkpoint': str(args.checkpoint),
            },
        },
        args.output_dir / 'query_ranking_text_atom_student.pt',
    )


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M29 Query-Side Ranking-First Training',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['config']['teacher_run']}`",
        f"- `decision`: `{payload['decision']['decision']}`",
        f"- `best_source`: `{payload['decision']['best_source']}`",
        '',
        '## Full15 Mean Quality',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['means'].items()):
        lines.append(
            f'| `{source}` | {row["recall@100"]:.4f} | '
            f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
            f'{row["map@100"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## Mean Physical Cost',
            '',
            '| Source | Candidate docs | BM25 postings | SAE postings |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for source, row in sorted(payload.get('physical_means', {}).items()):
        lines.append(
            f'| `{source}` | {row["candidate_docs"]:.1f} | '
            f'{row["bm25_postings"]:.1f} | {row["sae_postings"]:.1f} |'
        )
    collapses = payload['decision'].get('dataset_collapses') or []
    if collapses:
        lines.extend(
            [
                '',
                '## Robustness Gate Failures',
                '',
                '| Dataset | Metric | Delta vs baseline | Candidate | Baseline |',
                '| --- | --- | ---: | ---: | ---: |',
            ]
        )
        for row in collapses:
            lines.append(
                f'| `{row["dataset"]}` | `{row["metric"]}` | '
                f'{row["delta_vs_baseline"]:.4f} | '
                f'{row["candidate"]:.4f} | {row["baseline"]:.4f} |'
            )
    lines.extend(
        [
            '',
            '## Dataset Quality',
            '',
            '| Dataset | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset, result in payload['results'].items():
        for source, row in sorted(result['metrics'].items()):
            lines.append(
                f'| `{dataset}` | `{source}` | '
                f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
                f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, vocab, checkpoint_config = load_checkpoint(args.checkpoint, device=device)
    train_datasets = args.train_datasets or args.datasets
    contexts = {
        dataset: build_context(dataset=dataset, args=args)
        for dataset in args.datasets
    }
    examples: list[QueryRankingExample] = []
    for dataset in train_datasets:
        current = current_student_rankings(context=contexts[dataset], args=args)
        rows = build_examples(
            context=contexts[dataset],
            current_student=current,
            args=args,
        )
        examples.extend(rows)
    if args.train_query_limit > 0:
        examples = examples[: args.train_query_limit]
    training = train_query_model(
        model=model,
        vocab=vocab,
        contexts=contexts,
        examples=examples,
        checkpoint_config=checkpoint_config,
        args=args,
    )
    save_checkpoint(
        model=model,
        vocab=vocab,
        checkpoint_config=checkpoint_config,
        args=args,
    )
    evaluation = evaluate_query_side(
        model=model,
        vocab=vocab,
        contexts=contexts,
        checkpoint_config=checkpoint_config,
        args=args,
    )
    decision = gate_decision(
        means=evaluation['means'],
        results=evaluation['results'],
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'train_datasets': train_datasets,
            'teacher_run': args.teacher_run,
            'checkpoint': str(args.checkpoint),
            'candidate_k': args.candidate_k,
            'max_candidates': args.max_candidates,
            'query_input_prefix': args.query_input_prefix,
            'query_style_prefixes': args.query_style_prefixes,
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'qrel_loss_weight': args.qrel_loss_weight,
            'qrel_target_boost': args.qrel_target_boost,
            'student_sae_weight_grid': args.student_sae_weight_grid,
            'device': args.device,
        },
        'decision': decision,
        'training': training,
        'means': evaluation['means'],
        'physical_means': evaluation['physical_means'],
        'results': evaluation['results'],
    }
    write_json(args.output_dir / 'm29_query_ranking_train.json', payload)
    render_markdown(payload, args.output_dir / 'm29_query_ranking_train.md')
    print(f'wrote M29 query ranking training -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
