#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from diffsae import SparseDotConfig
from diffsae.index import SparseVector
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import P1_GAP_CATEGORIES
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_query_adapter_stage2_oracle import (
    Stage2Bank,
    RowFeatures,
    build_row_features,
    contribution,
    dict_to_vector,
    load_or_build_index,
    load_or_encode_doc_vectors,
    load_stage2_bank,
    rank_in_results,
    score_in_results,
    sparse_df_counter,
    vector_to_dict,
)


DEFAULT_ROWS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-p1-hardrows-v2-candidate-rows',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2'
    '/bm25sae_stageb_step3000.pt',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-q0-stage3-targets-v1',
)
DEFAULT_CORPUS_ROOTS = [
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/fiqa'),
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/nfcorpus'),
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/quora'),
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/scifact'),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Generate Stage-3 Q0 oracle action distillation targets from '
            'O2/O3 full-index replacement probes.'
        ),
    )
    parser.add_argument('--rows-root', type=Path, default=DEFAULT_ROWS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--output-jsonl', type=Path, default=None)
    parser.add_argument('--summary-json', type=Path, default=None)
    parser.add_argument('--corpus-root', type=Path, action='append', default=None)
    parser.add_argument('--eval-group', default='p1_gap')
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--hit-k', type=int, default=20)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--target-top-k', type=int, default=16)
    parser.add_argument('--train-m-cap', type=int, default=16)
    parser.add_argument('--neg-only-k', type=int, default=16)
    parser.add_argument('--hard-negative-atom-k', type=int, default=32)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--epsilon', type=float, default=1.0e-4)
    parser.add_argument('--low-idf-drop-weight', type=float, default=0.05)
    parser.add_argument('--replace-m', type=int, action='append', default=[4, 8, 16, 32])
    parser.add_argument(
        '--drop-strategy',
        choices=['bottom', 'high_neg', 'utility'],
        action='append',
        default=['bottom', 'high_neg', 'utility'],
    )
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--doc-vector-cache', type=Path, default=None)
    parser.add_argument('--index-cache', type=Path, default=None)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[stage3_targets] {message}', flush=True)


def jsonable_config_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable_config_value(item) for item in value]
    return value


def stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {'max': 0.0, 'mean': 0.0, 'median': 0.0, 'min': 0.0, 'std': 0.0}
    tensor = torch.tensor(list(values), dtype=torch.float32)
    return {
        'max': float(tensor.max()),
        'mean': float(tensor.mean()),
        'median': float(tensor.median()),
        'min': float(tensor.min()),
        'std': float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
    }


def atom_record(
    atom: int,
    *,
    value: float | None = None,
    target_score: float | None = None,
    drop_score: float | None = None,
    df: int | None = None,
    idf: float | None = None,
    pos_weight: float | None = None,
    neg_weight: float | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {'atom': int(atom)}
    for key, item in (
        ('value', value),
        ('target_score', target_score),
        ('drop_score', drop_score),
        ('df', df),
        ('idf', idf),
        ('pos_weight', pos_weight),
        ('neg_weight', neg_weight),
    ):
        if item is not None:
            record[key] = int(item) if key == 'df' else float(item)
    return record


def vector_atom_records(vector: SparseVector, *, limit: int | None = None) -> list[dict[str, Any]]:
    pairs = [
        (int(atom), float(value))
        for atom, value in zip(vector.indices.tolist(), vector.values.tolist())
    ]
    pairs.sort(key=lambda item: (-abs(item[1]), item[0]))
    if limit is not None:
        pairs = pairs[: max(0, int(limit))]
    return [atom_record(atom, value=value) for atom, value in pairs]


def positive_doc_ids(bank: Stage2Bank, row_index: int) -> list[str]:
    labels = bank.labels[row_index]
    return [
        str(doc_id)
        for doc_id, label in zip(bank.candidate_doc_ids[row_index], labels.tolist())
        if float(label) > 0.0
    ]


def discriminative_positive_atoms(
    *,
    positive: SparseVector,
    hard_negative: SparseVector,
    idf: dict[int, float],
    df: Counter[int],
    allowed: set[int] | None,
    alpha: float,
    beta: float,
    epsilon: float,
) -> list[dict[str, Any]]:
    neg = vector_to_dict(hard_negative)
    rows: list[dict[str, Any]] = []
    for atom, pos_weight in vector_to_dict(positive).items():
        if allowed is not None and atom not in allowed:
            continue
        atom_idf = float(idf.get(atom, 0.0))
        neg_weight = float(neg.get(atom, 0.0))
        score = (
            abs(float(pos_weight))
            * max(atom_idf, 0.0) ** float(alpha)
            / max(float(epsilon) + abs(neg_weight), 1.0e-12) ** float(beta)
        )
        rows.append(
            atom_record(
                atom,
                value=float(pos_weight),
                target_score=score,
                df=int(df.get(atom, 0)),
                idf=atom_idf,
                pos_weight=float(pos_weight),
                neg_weight=neg_weight,
            ),
        )
    rows.sort(key=lambda item: (-float(item['target_score']), int(item['atom'])))
    return rows


def fill_drop_atoms(
    *,
    query_values: dict[int, float],
    ranked: list[dict[str, Any]],
    protected: set[int],
    m: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in ranked:
        atom = int(row['atom'])
        if atom in seen or atom in protected or atom not in query_values:
            continue
        selected.append(row)
        seen.add(atom)
        if len(selected) >= m:
            return selected
    fallback = sorted(
        query_values.items(),
        key=lambda item: (abs(item[1]), item[0]),
    )
    for atom, value in fallback:
        if atom in seen or atom in protected:
            continue
        selected.append(atom_record(atom, value=value, drop_score=abs(value)))
        seen.add(atom)
        if len(selected) >= m:
            break
    return selected


def ranked_drop_atoms(
    *,
    query: SparseVector,
    positive: SparseVector,
    hard_negative: SparseVector,
    idf: dict[int, float],
    strategy: str,
    protected: set[int],
    m: int,
    low_idf_weight: float,
) -> list[dict[str, Any]]:
    query_values = vector_to_dict(query)
    pos = vector_to_dict(positive)
    neg = vector_to_dict(hard_negative)
    if strategy == 'bottom':
        ranked = [
            atom_record(atom, value=value, drop_score=abs(value))
            for atom, value in sorted(
                query_values.items(),
                key=lambda item: (abs(item[1]), item[0]),
            )
        ]
        return fill_drop_atoms(
            query_values=query_values,
            ranked=ranked,
            protected=protected,
            m=m,
        )

    max_query_idf = max((idf.get(atom, 0.0) for atom in query_values), default=0.0)
    ranked: list[dict[str, Any]] = []
    for atom, query_weight in query_values.items():
        pos_contrib = abs(float(query_weight) * float(pos.get(atom, 0.0)))
        neg_contrib = abs(float(query_weight) * float(neg.get(atom, 0.0)))
        if strategy == 'high_neg':
            score = neg_contrib - pos_contrib
        elif strategy == 'utility':
            low_idf_penalty = max(0.0, float(max_query_idf) - float(idf.get(atom, 0.0)))
            score = neg_contrib - pos_contrib + float(low_idf_weight) * low_idf_penalty
        else:
            raise ValueError(f'unknown drop strategy: {strategy}')
        ranked.append(
            atom_record(
                atom,
                value=float(query_weight),
                drop_score=score,
                idf=float(idf.get(atom, 0.0)),
                pos_weight=float(pos.get(atom, 0.0)),
                neg_weight=float(neg.get(atom, 0.0)),
            ),
        )
    ranked.sort(key=lambda item: (-float(item['drop_score']), int(item['atom'])))
    return fill_drop_atoms(
        query_values=query_values,
        ranked=ranked,
        protected=protected,
        m=m,
    )


def replace_atoms(
    *,
    query: SparseVector,
    targets: Sequence[dict[str, Any]],
    drops: Sequence[dict[str, Any]],
) -> SparseVector:
    values = vector_to_dict(query)
    original_atoms = set(values)
    removed = 0
    for row in drops:
        atom = int(row['atom'])
        if atom in values:
            values.pop(atom)
            removed += 1
    added = 0
    for row in targets:
        atom = int(row['atom'])
        if atom in original_atoms or atom in values:
            continue
        values[atom] = float(row.get('value') or row.get('pos_weight') or 0.0)
        added += 1
        if added >= removed:
            break
    return dict_to_vector(values)


def select_add_atoms(
    *,
    query: SparseVector,
    targets: Sequence[dict[str, Any]],
    count: int,
) -> list[dict[str, Any]]:
    current = set(int(atom) for atom in query.indices.tolist())
    selected: list[dict[str, Any]] = []
    for row in targets:
        if int(row['atom']) in current:
            continue
        selected.append(row)
        if len(selected) >= count:
            break
    return selected


def select_neg_only_atoms(
    *,
    query: SparseVector,
    positive: SparseVector,
    hard_negative: SparseVector,
    targets: Sequence[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    target_atoms = {int(row['atom']) for row in targets}
    q = vector_to_dict(query)
    pos = vector_to_dict(positive)
    neg = vector_to_dict(hard_negative)
    rows: list[dict[str, Any]] = []
    for atom, query_weight in q.items():
        if atom in target_atoms:
            continue
        neg_contrib = abs(float(query_weight) * float(neg.get(atom, 0.0)))
        pos_contrib = abs(float(query_weight) * float(pos.get(atom, 0.0)))
        drop_score = neg_contrib - pos_contrib
        if drop_score <= 0.0:
            continue
        rows.append(
            atom_record(
                atom,
                value=float(query_weight),
                drop_score=drop_score,
                pos_weight=float(pos.get(atom, 0.0)),
                neg_weight=float(neg.get(atom, 0.0)),
            ),
        )
    rows.sort(key=lambda item: (-float(item['drop_score']), int(item['atom'])))
    return rows[: max(0, int(limit))]


def search_vector(
    *,
    sparse_index: Any,
    query_vector: SparseVector,
    positive_doc_id: str,
    hard_negative_doc_id: str,
    top_k: int,
    missing_rank: int,
) -> dict[str, Any]:
    result = sparse_index.search_with_stats(query_vector, top_k=int(top_k))
    return {
        'accumulator_entries': int(result.stats.accumulator_entries),
        'elapsed_sec': float(result.stats.elapsed_sec),
        'hard_negative_rank': int(
            rank_in_results(
                result.results,
                hard_negative_doc_id,
                missing_rank=missing_rank,
            ),
        ),
        'hard_negative_score': score_in_results(result.results, hard_negative_doc_id),
        'positive_rank': int(
            rank_in_results(
                result.results,
                positive_doc_id,
                missing_rank=missing_rank,
            ),
        ),
        'positive_score': score_in_results(result.results, positive_doc_id),
        'postings_touched': int(result.stats.postings_touched),
        'query_active_count': int(query_vector.indices.numel()),
    }


def choose_replacement(variants: Sequence[dict[str, Any]], *, hit_k: int) -> dict[str, Any] | None:
    hits = [row for row in variants if int(row['positive_rank']) <= int(hit_k)]
    if not hits:
        return None
    strategy_priority = {'utility': 0, 'high_neg': 1, 'bottom': 2}
    hits.sort(
        key=lambda row: (
            int(row['m']),
            int(row['positive_rank']),
            int(row['postings_touched']),
            strategy_priority.get(str(row['drop_strategy']), 99),
        ),
    )
    return hits[0]


def build_record(
    *,
    row_index: int,
    row: RowFeatures,
    bank: Stage2Bank,
    sparse_index: Any,
    idf: dict[int, float],
    df: Counter[int],
    allowed_query_atoms: set[int] | None,
    args: argparse.Namespace,
    score_scale: float,
) -> dict[str, Any]:
    targets = discriminative_positive_atoms(
        positive=row.positive_vector,
        hard_negative=row.hard_negative_vector,
        idf=idf,
        df=df,
        allowed=allowed_query_atoms,
        alpha=float(args.alpha),
        beta=float(args.beta),
        epsilon=float(args.epsilon),
    )[: int(args.target_top_k)]
    protected = {int(item['atom']) for item in targets}
    missing_rank = int(args.top_k) + 1
    current_search = search_vector(
        sparse_index=sparse_index,
        query_vector=row.query_vector,
        positive_doc_id=row.positive_doc_id,
        hard_negative_doc_id=row.hard_negative_doc_id,
        top_k=int(args.top_k),
        missing_rank=missing_rank,
    )
    o2_vector = dict_to_vector(
        {
            int(item['atom']): float(item.get('value') or item.get('pos_weight') or 0.0)
            for item in targets
        },
    )
    o2_search = search_vector(
        sparse_index=sparse_index,
        query_vector=o2_vector,
        positive_doc_id=row.positive_doc_id,
        hard_negative_doc_id=row.hard_negative_doc_id,
        top_k=int(args.top_k),
        missing_rank=missing_rank,
    )

    replacement_variants: list[dict[str, Any]] = []
    for m in sorted(set(int(value) for value in args.replace_m)):
        for strategy in args.drop_strategy:
            drops = ranked_drop_atoms(
                query=row.query_vector,
                positive=row.positive_vector,
                hard_negative=row.hard_negative_vector,
                idf=idf,
                strategy=str(strategy),
                protected=protected,
                m=int(m),
                low_idf_weight=float(args.low_idf_drop_weight),
            )
            query_vector = replace_atoms(
                query=row.query_vector,
                targets=targets,
                drops=drops,
            )
            search = search_vector(
                sparse_index=sparse_index,
                query_vector=query_vector,
                positive_doc_id=row.positive_doc_id,
                hard_negative_doc_id=row.hard_negative_doc_id,
                top_k=int(args.top_k),
                missing_rank=missing_rank,
            )
            replacement_variants.append(
                {
                    **search,
                    'drop_atoms': drops,
                    'drop_strategy': str(strategy),
                    'm': int(m),
                    'variant': f'O3_{strategy}_m{m}',
                },
            )
    selected = choose_replacement(replacement_variants, hit_k=int(args.hit_k))
    if selected is None:
        train_m = 0
        add_atoms: list[dict[str, Any]] = []
        drop_atoms: list[dict[str, Any]] = []
    else:
        train_m = min(int(selected['m']), int(args.train_m_cap))
        add_atoms = select_add_atoms(
            query=row.query_vector,
            targets=targets,
            count=train_m,
        )
        drop_atoms = list(selected['drop_atoms'])[: len(add_atoms)]

    neg_only = select_neg_only_atoms(
        query=row.query_vector,
        positive=row.positive_vector,
        hard_negative=row.hard_negative_vector,
        targets=targets,
        limit=int(args.neg_only_k),
    )
    return {
        'add_atoms': add_atoms,
        'current_candidate_rank': int(row.current_candidate_rank),
        'current_query_atoms': vector_atom_records(row.query_vector),
        'current_query_active_count': int(row.query_vector.indices.numel()),
        'drop_atoms': drop_atoms,
        'hard_negative_atoms': vector_atom_records(
            row.hard_negative_vector,
            limit=int(args.hard_negative_atom_k),
        ),
        'hard_negative_doc_ids': [row.hard_negative_doc_id],
        'neg_only_atoms': neg_only,
        'o2_search': o2_search,
        'o2_target_atoms': targets,
        'oracle_hit20': selected is not None,
        'oracle_postings': int(selected['postings_touched']) if selected is not None else None,
        'positive_atoms': vector_atom_records(row.positive_vector, limit=int(args.target_top_k)),
        'positive_doc_ids': positive_doc_ids(bank, row_index),
        'query_id': bank.query_ids[row_index],
        'replacement_variants': replacement_variants,
        'row_category': bank.row_categories[row_index],
        'row_id': bank.row_ids[row_index],
        'row_index': int(row_index),
        'selected_replacement': {
            key: value
            for key, value in (selected or {}).items()
            if key != 'drop_atoms'
        },
        'selected_drop_strategy': None if selected is None else str(selected['drop_strategy']),
        'current_full_index_search': current_search,
        'contribution': {
            'current_hard_negative': contribution(
                row.query_vector,
                row.hard_negative_vector,
                score_scale=score_scale,
            ),
            'current_positive': contribution(
                row.query_vector,
                row.positive_vector,
                score_scale=score_scale,
            ),
        },
        'target_alpha': float(args.alpha),
        'target_beta': float(args.beta),
        'train_m': int(train_m),
        'usable_for_q0': bool(selected is not None and add_atoms and drop_atoms),
    }


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    selected = [row for row in records if row.get('oracle_hit20')]
    usable = [row for row in records if row.get('usable_for_q0')]
    by_m = Counter(str(row.get('selected_replacement', {}).get('m')) for row in selected)
    by_strategy = Counter(str(row.get('selected_drop_strategy')) for row in selected)
    current_ranks = [
        float(row['current_full_index_search']['positive_rank'])
        for row in records
    ]
    selected_ranks = [
        float(row.get('selected_replacement', {}).get('positive_rank', 0))
        for row in selected
    ]
    neg_pos_ratios = []
    for row in records:
        pos = float(row['contribution']['current_positive']['shared_score'])
        neg = float(row['contribution']['current_hard_negative']['shared_score'])
        if pos > 0.0:
            neg_pos_ratios.append(neg / pos)
    return {
        'current_full_index_positive_rank': stats(current_ranks),
        'hit@20': {
            'current': sum(rank <= 20 for rank in current_ranks) / max(1, len(records)),
            'selected_replacement': len(selected) / max(1, len(records)),
        },
        'm_distribution': dict(sorted(by_m.items())),
        'neg_pos_shared_score_ratio_current': stats(neg_pos_ratios),
        'oracle_fixable_rows': len(selected),
        'rows': len(records),
        'selected_drop_strategy_distribution': dict(sorted(by_strategy.items())),
        'selected_positive_rank': stats(selected_ranks),
        'usable_for_q0_rows': len(usable),
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_jsonl is None:
        args.output_jsonl = args.output_dir / 'stage3_q0_targets.jsonl'
    if args.summary_json is None:
        args.summary_json = args.output_dir / 'stage3_q0_targets_summary.json'
    if args.doc_vector_cache is None:
        args.doc_vector_cache = args.output_dir / 'stage3_doc_vectors.pt'
    if args.index_cache is None:
        args.index_cache = args.output_dir / 'stage3_sparse_index.bin'

    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    log(f'loading retriever checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    bank = load_stage2_bank(
        args.rows_root,
        group=str(args.eval_group),
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_rows),
    )
    corpus_roots = args.corpus_root or DEFAULT_CORPUS_ROOTS
    args.corpus_root = list(corpus_roots)
    args.eval_root = args.rows_root
    doc_ids, doc_vectors = load_or_encode_doc_vectors(
        args=args,
        retriever=retriever,
        scoring=scoring,
        device=device,
    )
    doc_df = sparse_df_counter(doc_vectors)
    allowed_query_atoms: set[int] | None = None
    if args.max_df_ratio < 1.0:
        max_df = int(float(args.max_df_ratio) * max(1, len(doc_vectors)))
        allowed_query_atoms = {atom for atom, count in doc_df.items() if count <= max_df}
        log(
            f'query DF allow-list atoms={len(allowed_query_atoms)} '
            f'max_df_ratio={args.max_df_ratio:g} max_df={max_df}',
        )
    idf = {
        atom: float(torch.log(torch.tensor((len(doc_vectors) + 1.0) / (count + 1.0))))
        for atom, count in doc_df.items()
    }
    doc_vector_by_id = {doc_id: vector for doc_id, vector in zip(doc_ids, doc_vectors)}
    missing_full_docs = sorted(
        {
            doc_id
            for row in bank.candidate_doc_ids
            for doc_id in row
            if doc_id not in doc_vector_by_id
        },
    )
    if missing_full_docs:
        raise ValueError(
            f'candidate docs missing from full doc index: {len(missing_full_docs)}; '
            f'first={missing_full_docs[0]}',
        )
    sparse_index, backend_name = load_or_build_index(
        args=args,
        doc_ids=doc_ids,
        doc_vectors=doc_vectors,
        scoring=scoring,
    )
    log(f'using sparse index backend: {backend_name}')
    row_features = build_row_features(
        retriever=retriever,
        bank=bank,
        scoring=scoring,
        doc_vector_by_id=doc_vector_by_id,
        allowed_query_atoms=allowed_query_atoms,
        query_active_k=int(args.query_active_k),
        batch_size=int(args.query_batch_size),
        device=device,
    )
    records: list[dict[str, Any]] = []
    with args.output_jsonl.open('w', encoding='utf-8') as handle:
        for row_index, row in enumerate(row_features):
            if row_index > 0 and row_index % 25 == 0:
                log(f'target rows processed={row_index}/{len(row_features)}')
            record = build_record(
                row_index=row_index,
                row=row,
                bank=bank,
                sparse_index=sparse_index,
                idf=idf,
                df=doc_df,
                allowed_query_atoms=allowed_query_atoms,
                args=args,
                score_scale=float(scoring.score_scale),
            )
            records.append(record)
            handle.write(json.dumps(record, sort_keys=True) + '\n')
            handle.flush()

    summary = {
        'config': {
            key: jsonable_config_value(value)
            for key, value in vars(args).items()
        },
        'corpus_roots': [str(root) for root in corpus_roots],
        'data': {
            'doc_count': len(doc_ids),
            'p1_gap_categories': sorted(P1_GAP_CATEGORIES),
            'rows': len(records),
        },
        'elapsed_seconds': time.perf_counter() - started,
        'index_backend': backend_name,
        'summary': summarize_records(records),
    }
    write_json(args.summary_json, summary)
    log(json.dumps({'event': 'wrote_stage3_targets', 'output': str(args.output_jsonl)}))
    print(json.dumps(summary['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
