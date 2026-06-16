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
    df_bucket,
    full_score_query,
    query_terms,
    source_multiplier,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m307_build_posting_surface import validate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1002 canary: learn source/df-bucket posting utility multipliers '
            'from qrels and emit a utility file consumable by the block-WAND '
            'simulator.'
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
    print(f'[m1002_posting_utility] {message}', flush=True)


def split_is_train(
    query_id: str,
    *,
    modulo: int,
    remainder: int,
) -> bool:
    if modulo <= 1:
        return True
    digest = hashlib.sha1(query_id.encode('utf-8')).hexdigest()
    value = int(digest[:8], 16)
    return value % modulo == remainder


def bucket_key(source: str, df_ratio: float) -> str:
    return f'{source}:{df_bucket(df_ratio)}'


def lexical_doc_impacts_by_term(
    *,
    index: Mapping[str, Any],
    k1: float,
    b: float,
    utility: Mapping[str, float],
) -> tuple[dict[str, dict[int, float]], dict[str, str]]:
    doc_count = len(index['doc_ids'])
    impact_by_term: dict[str, dict[int, float]] = {}
    bucket_by_term: dict[str, str] = {}
    for term, postings in index['postings'].items():
        df = int(index['df'].get(term, 0))
        idf = bm25_idf(df, doc_count)
        df_ratio = float(df) / max(1.0, float(doc_count))
        key = bucket_key('lex', df_ratio)
        mult = source_multiplier(utility=utility, source='lex', df_ratio=df_ratio)
        rows: dict[int, float] = {}
        for doc_index, tf in postings:
            impact = mult * bm25_impact(
                tf=float(tf),
                doc_len=float(index['doc_lens'][doc_index]),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            if impact > 0.0:
                rows[int(doc_index)] = impact
        impact_by_term[str(term)] = rows
        bucket_by_term[str(term)] = key
    return impact_by_term, bucket_by_term


def sae_doc_impacts_by_atom(
    *,
    index: Mapping[str, Any],
    allowed: set[int] | None,
    k1: float,
    b: float,
    utility: Mapping[str, float],
) -> tuple[dict[int, dict[int, float]], dict[int, str]]:
    doc_count = len(index['doc_ids'])
    impact_by_atom: dict[int, dict[int, float]] = {}
    bucket_by_atom: dict[int, str] = {}
    for atom, postings in index['postings'].items():
        atom = int(atom)
        if allowed is not None and atom not in allowed:
            continue
        df = int(index['df'].get(atom, 0))
        idf = bm25_idf(df, doc_count)
        df_ratio = float(df) / max(1.0, float(doc_count))
        key = bucket_key('sae', df_ratio)
        mult = source_multiplier(utility=utility, source='sae', df_ratio=df_ratio)
        rows: dict[int, float] = {}
        for doc_index, tf in postings:
            impact = mult * bm25_impact(
                tf=max(0.0, float(tf)),
                doc_len=max(0.0, float(index['doc_lens'][doc_index])),
                avgdl=float(index['avgdl']),
                idf=idf,
                k1=k1,
                b=b,
            )
            if impact > 0.0:
                rows[int(doc_index)] = impact
        impact_by_atom[atom] = rows
        bucket_by_atom[atom] = key
    return impact_by_atom, bucket_by_atom


def list_impacts(
    impact_maps: Mapping[Any, Mapping[int, float]],
) -> dict[Any, list[tuple[int, float]]]:
    return {
        term: list(rows.items())
        for term, rows in impact_maps.items()
    }


def gather_bucket_contribs(
    *,
    terms: Sequence[tuple[str, Any, float]],
    candidate_docs: set[int],
    lex_impacts: Mapping[str, Mapping[int, float]],
    sae_impacts: Mapping[int, Mapping[int, float]],
    lex_bucket: Mapping[str, str],
    sae_bucket: Mapping[int, str],
) -> dict[int, dict[str, float]]:
    by_doc: dict[int, dict[str, float]] = {
        doc_index: defaultdict(float)
        for doc_index in candidate_docs
    }
    for source, term, weight in terms:
        if source == 'lex':
            key = lex_bucket.get(str(term))
            rows = lex_impacts.get(str(term), {})
        else:
            key = sae_bucket.get(int(term))
            rows = sae_impacts.get(int(term), {})
        if not key:
            continue
        for doc_index in candidate_docs:
            impact = rows.get(doc_index)
            if impact is not None:
                by_doc[doc_index][key] += float(weight) * float(impact)
    return by_doc


def learn_multipliers(
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    qrels: Mapping[str, set[str]],
    doc_ids: Sequence[str],
    lex_impacts: Mapping[str, Mapping[int, float]],
    sae_impacts: Mapping[int, Mapping[int, float]],
    lex_bucket: Mapping[str, str],
    sae_bucket: Mapping[int, str],
    sae_scale: float,
    candidate_k: int,
    train_modulo: int,
    train_remainder: int,
    top_k: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    doc_ord = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    bucket_pos: dict[str, float] = defaultdict(float)
    bucket_neg: dict[str, float] = defaultdict(float)
    bucket_pos_docs: dict[str, int] = defaultdict(int)
    bucket_neg_docs: dict[str, int] = defaultdict(int)
    train_queries = 0
    eval_queries = 0
    full_rankings = []

    lex_lists = list_impacts(lex_impacts)
    sae_lists = list_impacts(sae_impacts)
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
        ranking, _cost, scores = full_score_query(
            terms=terms,
            lex_impacts=lex_lists,
            sae_impacts=sae_lists,
            doc_ids=doc_ids,
            top_k=max(top_k, candidate_k),
        )
        full_rankings.append(ranking[:top_k])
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
        by_doc = gather_bucket_contribs(
            terms=terms,
            candidate_docs=candidate_docs,
            lex_impacts=lex_impacts,
            sae_impacts=sae_impacts,
            lex_bucket=lex_bucket,
            sae_bucket=sae_bucket,
        )
        relevant = qrels.get(query_id, set())
        for doc_index, contribs in by_doc.items():
            doc_id = doc_ids[doc_index]
            is_pos = doc_id in relevant
            for key, value in contribs.items():
                if value <= 0.0:
                    continue
                if is_pos:
                    bucket_pos[key] += float(value)
                    bucket_pos_docs[key] += 1
                else:
                    bucket_neg[key] += float(value)
                    bucket_neg_docs[key] += 1

    multipliers: dict[str, float] = {}
    stats: dict[str, Any] = {}
    for key in sorted(set(bucket_pos) | set(bucket_neg)):
        pos_mean = bucket_pos[key] / max(1, bucket_pos_docs[key])
        neg_mean = bucket_neg[key] / max(1, bucket_neg_docs[key])
        if bucket_pos_docs[key] == 0 or bucket_neg_docs[key] == 0:
            mult = 1.0
        else:
            mult = math.sqrt((pos_mean + 1.0e-6) / (neg_mean + 1.0e-6))
        multipliers[key] = mult
        stats[key] = {
            'raw_multiplier': mult,
            'pos_mean': pos_mean,
            'neg_mean': neg_mean,
            'pos_docs': bucket_pos_docs[key],
            'neg_docs': bucket_neg_docs[key],
        }
    return multipliers, {
        'train_queries': train_queries,
        'eval_queries': eval_queries,
        'bucket_stats': stats,
        'full_metrics_before': None,
        'full_rankings_before': full_rankings,
    }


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


def evaluate_with_utility(
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    qrels: Mapping[str, set[str]],
    doc_ids: Sequence[str],
    lex_impacts: Mapping[str, Mapping[int, float]],
    sae_impacts: Mapping[int, Mapping[int, float]],
    sae_scale: float,
    top_k: int,
    split: str,
    train_modulo: int,
    train_remainder: int,
) -> dict[str, float]:
    lex_lists = list_impacts(lex_impacts)
    sae_lists = list_impacts(sae_impacts)
    rankings = []
    filtered_ids = []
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
        ranking, _cost, _scores = full_score_query(
            terms=terms,
            lex_impacts=lex_lists,
            sae_impacts=sae_lists,
            doc_ids=doc_ids,
            top_k=top_k,
        )
        rankings.append(ranking)
        filtered_ids.append(query_id)
    return evaluate(rankings=rankings, query_ids=filtered_ids, qrels=qrels)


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

    empty_utility: dict[str, float] = {}
    lex_impacts, lex_bucket = lexical_doc_impacts_by_term(
        index=lexical_index,
        k1=args.bm25_k1,
        b=args.bm25_b,
        utility=empty_utility,
    )
    sae_impacts, sae_bucket = sae_doc_impacts_by_atom(
        index=sae_index,
        allowed=allowed,
        k1=args.bm25_k1,
        b=args.bm25_b,
        utility=empty_utility,
    )
    before = evaluate_with_utility(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts,
        sae_impacts=sae_impacts,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='all',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    raw_multipliers, stats = learn_multipliers(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts,
        sae_impacts=sae_impacts,
        lex_bucket=lex_bucket,
        sae_bucket=sae_bucket,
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
    lex_impacts_utility, _lex_bucket = lexical_doc_impacts_by_term(
        index=lexical_index,
        k1=args.bm25_k1,
        b=args.bm25_b,
        utility=multipliers,
    )
    sae_impacts_utility, _sae_bucket = sae_doc_impacts_by_atom(
        index=sae_index,
        allowed=allowed,
        k1=args.bm25_k1,
        b=args.bm25_b,
        utility=multipliers,
    )
    after = evaluate_with_utility(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts_utility,
        sae_impacts=sae_impacts_utility,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='all',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    before_train = evaluate_with_utility(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts,
        sae_impacts=sae_impacts,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='train',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    after_train = evaluate_with_utility(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts_utility,
        sae_impacts=sae_impacts_utility,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='train',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    before_eval = evaluate_with_utility(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts,
        sae_impacts=sae_impacts,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='eval',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    after_eval = evaluate_with_utility(
        query_ids=query_ids,
        query_texts=query_texts,
        query_vectors=query_vectors,
        qrels=qrels,
        doc_ids=lexical_index['doc_ids'],
        lex_impacts=lex_impacts_utility,
        sae_impacts=sae_impacts_utility,
        sae_scale=args.sae_scale,
        top_k=args.top_k,
        split='eval',
        train_modulo=args.train_modulo,
        train_remainder=args.train_remainder,
    )
    log(
        'before '
        f"recall@100={before['recall@100']:.6f} "
        f"ndcg@10={before['ndcg@10']:.6f}",
    )
    log(
        'after '
        f"recall@100={after['recall@100']:.6f} "
        f"ndcg@10={after['ndcg@10']:.6f}",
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
            'train_modulo': args.train_modulo,
            'train_remainder': args.train_remainder,
            'min_multiplier': args.min_multiplier,
            'max_multiplier': args.max_multiplier,
        },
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
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
