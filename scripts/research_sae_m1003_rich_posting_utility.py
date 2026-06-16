#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import tokenize, write_json
from research_sae_m1000_sae_bm25_atoms import (
    average,
    bm25_idf,
    bm25_impact,
    encode_queries,
    load_qrels,
    load_queries,
    resolve_device,
)
from research_sae_m1000_unified_posting_surface import (
    allowed_atoms,
    build_lexical_index,
    build_sae_index,
    evaluate,
    load_doc_rows,
    load_query_texts,
    top_heap,
)
from research_sae_m1002_block_wand_simulator import (
    build_impact_ordered,
    build_lookup,
    df_bucket,
    impact_ordered_query,
    query_terms,
)
from research_sae_m1002_posting_utility_canary import split_is_train
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


ImpactRows = dict[Any, list[tuple[int, float, str]]]
PlainRows = dict[Any, list[tuple[int, float]]]
ImpactLookup = dict[Any, dict[int, tuple[float, str]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1003 canary: learn richer posting utility multipliers from '
            'source, df bucket, and posting-impact bucket, then validate via '
            'full scoring and exact impact-ordered traversal.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--sae-df-max-ratio', type=float, default=0.0)
    parser.add_argument('--sae-scale', type=float, default=2.0)
    parser.add_argument('--candidate-k', type=int, default=500)
    parser.add_argument('--multiplier-strength', type=float, default=1.0)
    parser.add_argument('--skip-impact-ordered', action='store_true')
    parser.add_argument(
        '--impact-max-queries',
        type=int,
        default=0,
        help=(
            'Limit exact impact-ordered diagnostics to the first N queries. '
            'Full quality metrics still use all qrel queries.'
        ),
    )
    parser.add_argument('--train-modulo', type=int, default=2)
    parser.add_argument('--train-remainder', type=int, default=0)
    parser.add_argument('--min-multiplier', type=float, default=0.35)
    parser.add_argument('--max-multiplier', type=float, default=2.50)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--encode-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-token-df', type=int, default=1)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1003_rich_utility] {message}', flush=True)


def quantiles(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    mid_index = int(0.50 * (len(ordered) - 1))
    high_index = int(0.90 * (len(ordered) - 1))
    return float(ordered[mid_index]), float(ordered[high_index])


def impact_bucket(value: float, *, q50: float, q90: float) -> str:
    if value <= q50:
        return 'low'
    if value <= q90:
        return 'mid'
    return 'high'


def feature_key(source: str, df_ratio: float, impact_name: str) -> str:
    return f'{source}:{df_bucket(df_ratio)}:{impact_name}'


def clip_multipliers(
    multipliers: Mapping[str, float],
    *,
    low: float,
    high: float,
) -> dict[str, float]:
    return {
        key: min(high, max(low, float(value)))
        for key, value in multipliers.items()
    }


def apply_multiplier_strength(
    multipliers: Mapping[str, float],
    *,
    strength: float,
) -> dict[str, float]:
    if abs(strength - 1.0) <= 1.0e-12:
        return {key: float(value) for key, value in multipliers.items()}
    return {
        key: math.exp(float(strength) * math.log(max(1.0e-8, float(value))))
        for key, value in multipliers.items()
    }


def build_lexical_rows(
    *,
    index: Mapping[str, Any],
    k1: float,
    b: float,
) -> tuple[dict[str, list[tuple[int, float, float]]], list[float]]:
    doc_count = len(index['doc_ids'])
    rows_by_term: dict[str, list[tuple[int, float, float]]] = {}
    impacts: list[float] = []
    for term, postings in index['postings'].items():
        df = int(index['df'].get(term, 0))
        idf = bm25_idf(df, doc_count)
        df_ratio = float(df) / max(1.0, float(doc_count))
        rows: list[tuple[int, float, float]] = []
        for doc_index, tf in postings:
            impact = bm25_impact(
                tf=float(tf),
                doc_len=float(index['doc_lens'][doc_index]),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            if impact > 0.0:
                rows.append((int(doc_index), float(impact), df_ratio))
                impacts.append(float(impact))
        rows_by_term[str(term)] = rows
    return rows_by_term, impacts


def build_sae_rows(
    *,
    index: Mapping[str, Any],
    allowed: set[int] | None,
    k1: float,
    b: float,
) -> tuple[dict[int, list[tuple[int, float, float]]], list[float]]:
    doc_count = len(index['doc_ids'])
    rows_by_atom: dict[int, list[tuple[int, float, float]]] = {}
    impacts: list[float] = []
    for atom, postings in index['postings'].items():
        atom = int(atom)
        if allowed is not None and atom not in allowed:
            continue
        df = int(index['df'].get(atom, 0))
        idf = bm25_idf(df, doc_count)
        df_ratio = float(df) / max(1.0, float(doc_count))
        rows: list[tuple[int, float, float]] = []
        for doc_index, tf in postings:
            impact = bm25_impact(
                tf=max(0.0, float(tf)),
                doc_len=max(0.0, float(index['doc_lens'][doc_index])),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            if impact > 0.0:
                rows.append((int(doc_index), float(impact), df_ratio))
                impacts.append(float(impact))
        rows_by_atom[atom] = rows
    return rows_by_atom, impacts


def attach_feature_keys(
    *,
    source: str,
    rows_by_term: Mapping[Any, Sequence[tuple[int, float, float]]],
    q50: float,
    q90: float,
) -> ImpactRows:
    output: ImpactRows = {}
    for term, rows in rows_by_term.items():
        term_rows: list[tuple[int, float, str]] = []
        for doc_index, impact, df_ratio in rows:
            bucket = impact_bucket(impact, q50=q50, q90=q90)
            term_rows.append((
                int(doc_index),
                float(impact),
                feature_key(source, df_ratio, bucket),
            ))
        output[term] = term_rows
    return output


def plain_rows(
    rows_by_term: Mapping[Any, Sequence[tuple[int, float, str]]],
    *,
    multipliers: Mapping[str, float] | None = None,
) -> PlainRows:
    output: PlainRows = {}
    for term, rows in rows_by_term.items():
        term_rows: list[tuple[int, float]] = []
        for doc_index, impact, key in rows:
            mult = 1.0 if multipliers is None else multipliers.get(key, 1.0)
            value = float(impact) * float(mult)
            if value > 0.0:
                term_rows.append((int(doc_index), value))
        output[term] = term_rows
    return output


def feature_lookup(rows_by_term: ImpactRows) -> ImpactLookup:
    return {
        term: {
            int(doc_index): (float(impact), key)
            for doc_index, impact, key in rows
        }
        for term, rows in rows_by_term.items()
    }


def full_score_query(
    *,
    terms: Sequence[tuple[str, Any, float]],
    lex_rows: Mapping[str, Sequence[tuple[int, float]]],
    sae_rows: Mapping[int, Sequence[tuple[int, float]]],
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[int, float], dict[str, float]]:
    scores: dict[int, float] = defaultdict(float)
    postings_read = 0
    for source, term, weight in terms:
        rows = lex_rows.get(str(term), []) if source == 'lex' else (
            sae_rows.get(int(term), [])
        )
        for doc_index, impact in rows:
            postings_read += 1
            scores[int(doc_index)] += float(weight) * float(impact)
    ranking = top_heap(scores, doc_ids=doc_ids, top_k=top_k)
    return ranking, dict(scores), {
        'postings_read': float(postings_read),
        'touched_docs': float(len(scores)),
    }


def gather_feature_contribs(
    *,
    terms: Sequence[tuple[str, Any, float]],
    candidate_docs: set[int],
    lex_lookup: Mapping[str, Mapping[int, tuple[float, str]]],
    sae_lookup: Mapping[int, Mapping[int, tuple[float, str]]],
) -> dict[int, dict[str, float]]:
    by_doc: dict[int, dict[str, float]] = {
        doc_index: defaultdict(float)
        for doc_index in candidate_docs
    }
    for source, term, weight in terms:
        rows = lex_lookup.get(str(term), {}) if source == 'lex' else (
            sae_lookup.get(int(term), {})
        )
        for doc_index in candidate_docs:
            entry = rows.get(doc_index)
            if entry is None:
                continue
            impact, key = entry
            by_doc[doc_index][key] += float(weight) * float(impact)
    return by_doc


def learn_multipliers(
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    qrels: Mapping[str, set[str]],
    doc_ids: Sequence[str],
    lex_rows: PlainRows,
    sae_rows: PlainRows,
    lex_feature_lookup: Mapping[str, Mapping[int, tuple[float, str]]],
    sae_feature_lookup: Mapping[int, Mapping[int, tuple[float, str]]],
    sae_scale: float,
    candidate_k: int,
    train_modulo: int,
    train_remainder: int,
    top_k: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    doc_ord = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    pos_sum: dict[str, float] = defaultdict(float)
    neg_sum: dict[str, float] = defaultdict(float)
    pos_docs: dict[str, int] = defaultdict(int)
    neg_docs: dict[str, int] = defaultdict(int)
    train_queries = 0
    eval_queries = 0
    for query_id, query_text, query_vector in zip(
        query_ids,
        query_texts,
        query_vectors,
    ):
        terms = query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=sae_scale,
        )
        ranking, scores, _cost = full_score_query(
            terms=terms,
            lex_rows=lex_rows,
            sae_rows=sae_rows,
            doc_ids=doc_ids,
            top_k=max(top_k, candidate_k),
        )
        if not split_is_train(
            query_id,
            modulo=train_modulo,
            remainder=train_remainder,
        ):
            eval_queries += 1
            continue
        train_queries += 1
        candidate_docs = {
            doc_ord[doc_id]
            for doc_id, _score in ranking[:candidate_k]
            if doc_id in doc_ord
        }
        for doc_id in qrels.get(query_id, set()):
            if doc_id in doc_ord and doc_ord[doc_id] in scores:
                candidate_docs.add(doc_ord[doc_id])
        if not candidate_docs:
            continue
        by_doc = gather_feature_contribs(
            terms=terms,
            candidate_docs=candidate_docs,
            lex_lookup=lex_feature_lookup,
            sae_lookup=sae_feature_lookup,
        )
        relevant = qrels.get(query_id, set())
        for doc_index, contribs in by_doc.items():
            doc_id = doc_ids[doc_index]
            is_pos = doc_id in relevant
            for key, value in contribs.items():
                if value <= 0.0:
                    continue
                if is_pos:
                    pos_sum[key] += float(value)
                    pos_docs[key] += 1
                else:
                    neg_sum[key] += float(value)
                    neg_docs[key] += 1

    raw: dict[str, float] = {}
    stats: dict[str, Any] = {}
    for key in sorted(set(pos_sum) | set(neg_sum)):
        pos_mean = pos_sum[key] / max(1, pos_docs[key])
        neg_mean = neg_sum[key] / max(1, neg_docs[key])
        if pos_docs[key] == 0 or neg_docs[key] == 0:
            mult = 1.0
        else:
            mult = math.sqrt((pos_mean + 1.0e-6) / (neg_mean + 1.0e-6))
        raw[key] = float(mult)
        stats[key] = {
            'raw_multiplier': float(mult),
            'pos_mean': float(pos_mean),
            'neg_mean': float(neg_mean),
            'pos_docs': int(pos_docs[key]),
            'neg_docs': int(neg_docs[key]),
        }
    return raw, {
        'train_queries': train_queries,
        'eval_queries': eval_queries,
        'feature_stats': stats,
    }


def evaluate_full(
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    qrels: Mapping[str, set[str]],
    doc_ids: Sequence[str],
    lex_rows: PlainRows,
    sae_rows: PlainRows,
    sae_scale: float,
    top_k: int,
    split: str,
    train_modulo: int,
    train_remainder: int,
) -> tuple[dict[str, float], dict[str, float], list[list[tuple[str, float]]]]:
    rankings: list[list[tuple[str, float]]] = []
    costs: list[dict[str, float]] = []
    filtered_ids: list[str] = []
    for query_id, query_text, query_vector in zip(
        query_ids,
        query_texts,
        query_vectors,
    ):
        is_train = split_is_train(
            query_id,
            modulo=train_modulo,
            remainder=train_remainder,
        )
        if split == 'train' and not is_train:
            continue
        if split == 'eval' and is_train:
            continue
        terms = query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=sae_scale,
        )
        ranking, _scores, cost = full_score_query(
            terms=terms,
            lex_rows=lex_rows,
            sae_rows=sae_rows,
            doc_ids=doc_ids,
            top_k=top_k,
        )
        rankings.append(ranking)
        costs.append(cost)
        filtered_ids.append(query_id)
    return (
        evaluate(rankings=rankings, query_ids=filtered_ids, qrels=qrels),
        summarize_cost(costs),
        rankings,
    )


def summarize_cost(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: average([row.get(key, 0.0) for row in rows])
        for key in rows[0]
    }


def evaluate_impact_ordered(
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    qrels: Mapping[str, set[str]],
    doc_ids: Sequence[str],
    lex_rows: PlainRows,
    sae_rows: PlainRows,
    sae_scale: float,
    top_k: int,
    expected_rankings: Sequence[Sequence[tuple[str, float]]],
    max_queries: int,
) -> dict[str, Any]:
    if max_queries > 0:
        query_ids = query_ids[:max_queries]
        query_texts = query_texts[:max_queries]
        query_vectors = query_vectors[:max_queries]
        expected_rankings = expected_rankings[:max_queries]
    lex_ordered = build_impact_ordered(lex_rows)
    sae_ordered = build_impact_ordered(sae_rows)
    lex_lookup = build_lookup(lex_rows)
    sae_lookup = build_lookup(sae_rows)
    rankings: list[list[tuple[str, float]]] = []
    costs: list[dict[str, float]] = []
    exact = 0
    for query_text, query_vector, expected in zip(
        query_texts,
        query_vectors,
        expected_rankings,
    ):
        terms = query_terms(
            query_text=query_text,
            query_vector=query_vector,
            sae_scale=sae_scale,
        )
        ranking, cost = impact_ordered_query(
            terms=terms,
            lex_ordered=lex_ordered,
            sae_ordered=sae_ordered,
            lex_lookup=lex_lookup,
            sae_lookup=sae_lookup,
            doc_ids=doc_ids,
            top_k=top_k,
        )
        rankings.append(ranking)
        costs.append(cost)
        if [doc for doc, _score in ranking] == [
            doc for doc, _score in expected
        ]:
            exact += 1
    metrics = evaluate(rankings=rankings, query_ids=query_ids, qrels=qrels)
    cost = summarize_cost(costs)
    cost['exact_topk_queries'] = float(exact)
    cost['exact_topk_ratio'] = float(exact / max(1, len(query_ids)))
    cost['diagnostic_queries'] = float(len(query_ids))
    full_postings = sum(
        len(rows)
        for rows in lex_rows.values()
    ) + sum(len(rows) for rows in sae_rows.values())
    # The full index posting count is not per-query work. Keep it only as a
    # stable denominator for corpus-level diagnostics.
    cost['index_postings'] = float(full_postings)
    return {
        'metrics': metrics,
        'cost': cost,
    }


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    device = resolve_device(args.device)
    qrels = load_qrels(args.qrels_path, dataset=args.dataset)
    query_ids, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        qrels=qrels,
        expected_dim=args.expected_dim,
    )
    query_texts = load_query_texts(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        query_ids=query_ids,
    )
    doc_rows = load_doc_rows(args.dataset_root / 'documents.jsonl')
    retriever = load_retriever(args.checkpoint, device=device)

    log(f'build lexical index docs={len(doc_rows)}')
    lexical_index = build_lexical_index(doc_rows, min_df=args.min_token_df)
    log(f'build SAE index doc_active_k={args.doc_active_k}')
    sae_index = build_sae_index(
        retriever=retriever,
        doc_rows=doc_rows,
        expected_dim=args.expected_dim,
        active_k=args.doc_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )
    allowed = allowed_atoms(
        sae_index['df'],
        doc_count=len(sae_index['doc_ids']),
        df_max_ratio=args.sae_df_max_ratio,
    )
    query_vectors = encode_queries(
        retriever=retriever,
        query_embeddings=query_embeddings,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )

    raw_lex_rows, lex_impact_values = build_lexical_rows(
        index=lexical_index,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    raw_sae_rows, sae_impact_values = build_sae_rows(
        index=sae_index,
        allowed=allowed,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    lex_q50, lex_q90 = quantiles(lex_impact_values)
    sae_q50, sae_q90 = quantiles(sae_impact_values)
    lex_keyed = attach_feature_keys(
        source='lex',
        rows_by_term=raw_lex_rows,
        q50=lex_q50,
        q90=lex_q90,
    )
    sae_keyed = attach_feature_keys(
        source='sae',
        rows_by_term=raw_sae_rows,
        q50=sae_q50,
        q90=sae_q90,
    )
    baseline_lex = plain_rows(lex_keyed)
    baseline_sae = plain_rows(sae_keyed)
    before, before_cost, before_rankings = evaluate_full(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=baseline_lex,
        sae_rows=baseline_sae,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='all',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    log(
        'before '
        f"recall@100={before['recall@100']:.6f} "
        f"ndcg@10={before['ndcg@10']:.6f}",
    )
    raw_multipliers, stats = learn_multipliers(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=baseline_lex,
        sae_rows=baseline_sae,
        lex_feature_lookup=feature_lookup(lex_keyed),
        sae_feature_lookup=feature_lookup(sae_keyed),
        sae_scale=args.sae_scale,
        candidate_k=args.candidate_k,
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
        top_k=args.top_k,
    )
    multipliers = clip_multipliers(
        raw_multipliers,
        low=args.min_multiplier,
        high=args.max_multiplier,
    )
    multipliers = apply_multiplier_strength(
        multipliers,
        strength=args.multiplier_strength,
    )
    utility_lex = plain_rows(lex_keyed, multipliers=multipliers)
    utility_sae = plain_rows(sae_keyed, multipliers=multipliers)
    after, after_cost, after_rankings = evaluate_full(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=utility_lex,
        sae_rows=utility_sae,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='all',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    before_train, _before_train_cost, _before_train_rankings = evaluate_full(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=baseline_lex,
        sae_rows=baseline_sae,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='train',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    after_train, _after_train_cost, _after_train_rankings = evaluate_full(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=utility_lex,
        sae_rows=utility_sae,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='train',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    before_eval, _before_eval_cost, _before_eval_rankings = evaluate_full(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=baseline_lex,
        sae_rows=baseline_sae,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='eval',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    after_eval, _after_eval_cost, _after_eval_rankings = evaluate_full(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_rows=utility_lex,
        sae_rows=utility_sae,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='eval',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    log(
        'after '
        f"recall@100={after['recall@100']:.6f} "
        f"ndcg@10={after['ndcg@10']:.6f}",
    )
    before_impact = None
    after_impact = None
    if not args.skip_impact_ordered:
        before_impact = evaluate_impact_ordered(
            query_ids=query_ids,
            query_texts=query_texts,
            query_vectors=query_vectors,
            qrels=qrels,
            doc_ids=lexical_index['doc_ids'],
            lex_rows=baseline_lex,
            sae_rows=baseline_sae,
            sae_scale=args.sae_scale,
            top_k=args.top_k,
            expected_rankings=before_rankings,
            max_queries=args.impact_max_queries,
        )
        after_impact = evaluate_impact_ordered(
            query_ids=query_ids,
            query_texts=query_texts,
            query_vectors=query_vectors,
            qrels=qrels,
            doc_ids=lexical_index['doc_ids'],
            lex_rows=utility_lex,
            sae_rows=utility_sae,
            sae_scale=args.sae_scale,
            top_k=args.top_k,
            expected_rankings=after_rankings,
            max_queries=args.impact_max_queries,
        )
    write_json(args.output_json, {
        'config': {
            'dataset': args.dataset,
            'dataset_root': str(args.dataset_root),
            'qrels_path': str(args.qrels_path),
            'checkpoint': str(args.checkpoint),
            'checkpoint_info': checkpoint,
            'doc_active_k': args.doc_active_k,
            'query_active_k': args.query_active_k,
            'sae_df_max_ratio': args.sae_df_max_ratio,
            'sae_scale': args.sae_scale,
            'candidate_k': args.candidate_k,
            'multiplier_strength': args.multiplier_strength,
            'skip_impact_ordered': args.skip_impact_ordered,
            'impact_max_queries': args.impact_max_queries,
            'train_modulo': args.train_modulo,
            'train_remainder': args.train_remainder,
            'min_multiplier': args.min_multiplier,
            'max_multiplier': args.max_multiplier,
            'impact_quantiles': {
                'lex': {'q50': lex_q50, 'q90': lex_q90},
                'sae': {'q50': sae_q50, 'q90': sae_q90},
            },
        },
        'doc_count': len(doc_rows),
        'query_count': len(query_ids),
        'multipliers': multipliers,
        'raw_multipliers': raw_multipliers,
        'stats': stats,
        'metrics': {
            'before': before,
            'after': after,
            'before_train': before_train,
            'after_train': after_train,
            'before_eval': before_eval,
            'after_eval': after_eval,
        },
        'full_cost': {
            'before': before_cost,
            'after': after_cost,
        },
        'impact_ordered': {
            'before': before_impact,
            'after': after_impact,
        },
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
