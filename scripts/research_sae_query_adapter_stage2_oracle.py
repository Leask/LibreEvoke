#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import torch

from diffsae import SparseDotConfig
from diffsae.index import (
    ProductionSparseInvertedIndex,
    SparseVector,
    dense_codes_to_sparse_vectors,
    encode_sparse_vectors,
)
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    P1_GAP_CATEGORIES,
    first_positive,
    load_embedding_map,
)
from research_sae_m110_full_corpus_index_eval import build_sparse_index, load_retriever
from research_sae_p1_qasym_diagnose import first_relevant_rank


DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-p1-hardrows-v2-eval-candidate-rows',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2'
    '/bm25sae_stageb_step3000.pt',
)
DEFAULT_OUTPUT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-p1-qasym-stage2-oracle-v1'
    '/stage2_full_index_oracle.json',
)
DEFAULT_CORPUS_ROOTS = [
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/fiqa'),
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/nfcorpus'),
    Path('/home/huoju/leask/runs/m150-beir-full-pplx/quora'),
]


@dataclass
class Stage2Bank:
    query_embeddings: torch.Tensor
    doc_embeddings: torch.Tensor
    labels: torch.Tensor
    candidate_doc_ids: list[list[str]]
    positive_index: torch.Tensor
    row_categories: list[str]
    row_ids: list[str]
    query_ids: list[str]


@dataclass
class RowFeatures:
    query_vector: SparseVector
    query_activation: torch.Tensor
    positive_vector: SparseVector
    hard_negative_vector: SparseVector
    positive_doc_id: str
    hard_negative_doc_id: str
    current_candidate_rank: int
    current_candidate_sae_scores: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run stage-2 query-adapter full frozen doc-index oracle matrix '
            'for O0/O1/O2/O3/O4/O5.'
        ),
    )
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument(
        '--corpus-root',
        type=Path,
        action='append',
        default=None,
        help=(
            'Full-corpus root containing documents.jsonl, or a documents JSONL '
            'file. Repeatable. Defaults to m150 fiqa/nfcorpus/quora roots.'
        ),
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--eval-group', default='p1_gap')
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-rows', type=int, default=150)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--oracle-b-top-k', type=int, action='append', default=[16, 32, 64])
    parser.add_argument('--replace-m', type=int, action='append', default=[4, 8, 16, 32])
    parser.add_argument('--suppress-m', type=int, action='append', default=[4, 8, 16, 32])
    parser.add_argument('--epsilon', type=float, default=1.0e-6)
    parser.add_argument('--doc-vector-cache', type=Path, default=None)
    parser.add_argument('--index-cache', type=Path, default=None)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[stage2_oracle] {message}', flush=True)


def jsonable_config_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable_config_value(item) for item in value]
    return value


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def row_matches_group(row: dict[str, Any], group: str) -> bool:
    if group == 'all':
        return True
    if group == 'p1_gap':
        return str(row.get('row_category') or 'unknown') in P1_GAP_CATEGORIES
    if group.startswith('category:'):
        return str(row.get('row_category') or 'unknown') == group.split(':', 1)[1]
    if group.startswith('split:'):
        return str(row.get('split') or 'unknown') == group.split(':', 1)[1]
    if group.startswith('family:'):
        return str(row.get('source_family') or 'unknown') == group.split(':', 1)[1]
    raise ValueError(f'unsupported group selector: {group}')


def load_stage2_bank(
    root: Path,
    *,
    group: str,
    candidate_k: int,
    max_rows: int,
) -> Stage2Bank:
    raw_rows = [
        row for row in read_jsonl(root / 'candidate_rows.jsonl')
        if row_matches_group(row, group)
    ]
    if max_rows > 0:
        raw_rows = raw_rows[:max_rows]
    if not raw_rows:
        raise ValueError(f'no rows matched {group!r} under {root}')

    query_ids = {str(row['query_id']) for row in raw_rows}
    doc_ids = {
        str(doc_id)
        for row in raw_rows
        for doc_id in row.get('candidate_doc_ids', ())[:candidate_k]
    }
    query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)

    query_embeddings: list[torch.Tensor] = []
    doc_embeddings: list[torch.Tensor] = []
    labels: list[list[float]] = []
    candidate_doc_ids: list[list[str]] = []
    positive_indices: list[int] = []
    row_categories: list[str] = []
    row_ids: list[str] = []
    kept_query_ids: list[str] = []
    dropped: Counter[str] = Counter()

    for row in raw_rows:
        row_labels = [float(value) for value in row.get('labels', ())]
        positive = first_positive(row_labels)
        if positive is None:
            dropped['no_positive'] += 1
            continue
        if len(row.get('candidate_doc_ids', ())) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        if positive >= candidate_k:
            dropped['positive_truncated'] += 1
            continue
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        doc_ids_k = [str(doc_id) for doc_id in row.get('candidate_doc_ids', ())[:candidate_k]]
        missing = [doc_id for doc_id in doc_ids_k if doc_id not in doc_by_id]
        if missing:
            dropped['missing_doc_embedding'] += 1
            continue

        query_embeddings.append(query_embedding)
        doc_embeddings.append(torch.stack([doc_by_id[doc_id] for doc_id in doc_ids_k]))
        labels.append(row_labels[:candidate_k])
        candidate_doc_ids.append(doc_ids_k)
        positive_indices.append(int(positive))
        row_categories.append(str(row.get('row_category') or 'unknown'))
        row_ids.append(str(row.get('id') or len(row_ids)))
        kept_query_ids.append(query_id)

    if not query_embeddings:
        raise ValueError(f'no usable rows matched {group!r}; dropped={dict(dropped)}')
    log(
        json.dumps(
            {
                'event': 'load_stage2_bank',
                'group': group,
                'kept_rows': len(row_ids),
                'raw_rows': len(raw_rows),
                'dropped': dict(dropped),
            },
            sort_keys=True,
        ),
    )
    return Stage2Bank(
        query_embeddings=torch.stack(query_embeddings),
        doc_embeddings=torch.stack(doc_embeddings),
        labels=torch.tensor(labels, dtype=torch.float32),
        candidate_doc_ids=candidate_doc_ids,
        positive_index=torch.tensor(positive_indices, dtype=torch.long),
        row_categories=row_categories,
        row_ids=row_ids,
        query_ids=kept_query_ids,
    )


def documents_path(root: Path) -> Path:
    if root.is_file():
        return root
    return root / 'documents.jsonl'


def load_all_doc_embeddings(roots: Sequence[Path]) -> tuple[list[str], torch.Tensor]:
    doc_ids: list[str] = []
    vectors: list[torch.Tensor] = []
    seen: set[str] = set()
    for root in roots:
        path = documents_path(root)
        log(f'loading full-corpus document embeddings from {path}')
        loaded_from_root = 0
        for index, row in enumerate(read_jsonl(path), start=1):
            embedding = row.get('embedding')
            if not embedding:
                continue
            doc_id = str(row['id'])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc_ids.append(doc_id)
            vectors.append(torch.tensor(embedding, dtype=torch.float32))
            loaded_from_root += 1
            if index % 100000 == 0:
                log(f'loaded document rows={index} path={path}')
        log(f'loaded unique docs from root={loaded_from_root} path={path}')
    if not vectors:
        raise ValueError(f'no document embeddings loaded from roots={roots}')
    return doc_ids, torch.stack(vectors)


def clip_sparse_vector(
    vector: SparseVector,
    *,
    active_k: int,
    allowed: set[int] | None = None,
) -> SparseVector:
    indices = vector.indices
    values = vector.values
    if allowed is not None:
        mask = torch.tensor(
            [int(index) in allowed for index in indices.tolist()],
            dtype=torch.bool,
        )
        indices = indices[mask]
        values = values[mask]
    if active_k > 0 and indices.numel() > active_k:
        order = values.abs().argsort(descending=True)[:active_k]
        indices = indices[order]
        values = values[order]
    return SparseVector(indices=indices.cpu(), values=values.cpu())


def sparse_df_counter(vectors: Sequence[SparseVector]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        counts.update(int(index) for index in vector.indices.tolist())
    return counts


def vector_to_dict(vector: SparseVector) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(vector.indices.tolist(), vector.values.tolist())
    }


def dict_to_vector(values: dict[int, float]) -> SparseVector:
    if not values:
        return SparseVector(
            indices=torch.empty(0, dtype=torch.long),
            values=torch.empty(0, dtype=torch.float32),
        )
    items = sorted(values.items())
    return SparseVector(
        indices=torch.tensor([key for key, _value in items], dtype=torch.long),
        values=torch.tensor([value for _key, value in items], dtype=torch.float32),
    )


def contribution(query: SparseVector, doc: SparseVector, *, score_scale: float) -> dict[str, Any]:
    q = vector_to_dict(query)
    d = vector_to_dict(doc)
    shared = sorted(set(q) & set(d))
    raw = sum(q[atom] * d[atom] for atom in shared)
    return {
        'shared_atom_count': len(shared),
        'shared_score': float(score_scale * raw),
        'shared_score_unscaled': float(raw),
    }


def rank_in_results(results: Sequence[Any], target_doc_id: str, *, missing_rank: int) -> int:
    for rank, item in enumerate(results, start=1):
        if str(item.doc_id) == target_doc_id:
            return rank
    return missing_rank


def score_in_results(results: Sequence[Any], target_doc_id: str) -> float:
    for item in results:
        if str(item.doc_id) == target_doc_id:
            return float(item.score)
    return 0.0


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


def variant_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ranks = [int(row['positive_rank']) for row in rows]
    total = max(1, len(rows))
    return {
        'accumulator_entries': stats([float(row['accumulator_entries']) for row in rows]),
        'elapsed_sec': stats([float(row['elapsed_sec']) for row in rows]),
        'hard_negative_rank': stats([float(row['hard_negative_rank']) for row in rows]),
        'hit@20': sum(rank <= 20 for rank in ranks) / total,
        'hit@100': sum(rank <= 100 for rank in ranks) / total,
        'hit@1000': sum(rank <= 1000 for rank in ranks) / total,
        'mrr@20': sum((1.0 / rank) if rank <= 20 else 0.0 for rank in ranks) / total,
        'positive_rank': stats([float(rank) for rank in ranks]),
        'positive_shared_count': stats(
            [float(row['positive_contribution']['shared_atom_count']) for row in rows],
        ),
        'positive_shared_score': stats(
            [float(row['positive_contribution']['shared_score']) for row in rows],
        ),
        'postings_touched': stats([float(row['postings_touched']) for row in rows]),
        'query_active_count': stats([float(row['query_active_count']) for row in rows]),
        'neg_pos_shared_score_ratio': stats(
            [
                float(row['hard_negative_contribution']['shared_score'])
                / max(1.0e-8, float(row['positive_contribution']['shared_score']))
                for row in rows
                if float(row['positive_contribution']['shared_score']) > 0.0
            ],
        ),
        'hard_negative_shared_count': stats(
            [float(row['hard_negative_contribution']['shared_atom_count']) for row in rows],
        ),
        'hard_negative_shared_score': stats(
            [float(row['hard_negative_contribution']['shared_score']) for row in rows],
        ),
        'rows': len(rows),
    }


def discriminative_positive_atoms(
    *,
    positive: SparseVector,
    hard_negative: SparseVector,
    idf: dict[int, float],
    allowed: set[int] | None,
    epsilon: float,
) -> list[tuple[int, float, float]]:
    neg = vector_to_dict(hard_negative)
    atoms: list[tuple[int, float, float]] = []
    for atom, pos_weight in vector_to_dict(positive).items():
        if allowed is not None and atom not in allowed:
            continue
        score = abs(pos_weight) * idf.get(atom, 0.0) / (epsilon + abs(neg.get(atom, 0.0)))
        atoms.append((atom, float(pos_weight), float(score)))
    atoms.sort(key=lambda item: (-item[2], item[0]))
    return atoms


def negative_atoms(
    *,
    query: SparseVector,
    positive: SparseVector,
    hard_negative: SparseVector,
) -> list[tuple[int, float]]:
    q = vector_to_dict(query)
    pos = vector_to_dict(positive)
    neg = vector_to_dict(hard_negative)
    rows: list[tuple[int, float]] = []
    for atom, query_weight in q.items():
        neg_contrib = abs(query_weight * neg.get(atom, 0.0))
        pos_contrib = abs(query_weight * pos.get(atom, 0.0))
        if neg_contrib <= 0.0:
            continue
        rows.append((atom, neg_contrib - pos_contrib))
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows


def replace_bottom_atoms(
    *,
    query: SparseVector,
    replacements: Sequence[tuple[int, float, float]],
    m: int,
) -> SparseVector:
    values = vector_to_dict(query)
    remove = sorted(values.items(), key=lambda item: (abs(item[1]), item[0]))[:m]
    for atom, _value in remove:
        values.pop(atom, None)
    added = 0
    for atom, weight, _score in replacements:
        if atom in values:
            continue
        values[atom] = float(weight)
        added += 1
        if added >= m:
            break
    return dict_to_vector(values)


def suppress_atoms(query: SparseVector, atoms: Sequence[tuple[int, float]], *, m: int) -> SparseVector:
    return suppress_atoms_with_count(query, atoms, m=m)[0]


def suppress_atoms_with_count(
    query: SparseVector,
    atoms: Sequence[tuple[int, float]],
    *,
    m: int,
) -> tuple[SparseVector, int]:
    values = vector_to_dict(query)
    removed = 0
    for atom, _score in atoms[:m]:
        if atom in values:
            values.pop(atom)
            removed += 1
    return dict_to_vector(values), removed


def add_replacement_atoms(
    query: SparseVector,
    replacements: Sequence[tuple[int, float, float]],
    *,
    max_add: int,
) -> SparseVector:
    values = vector_to_dict(query)
    added = 0
    for atom, weight, _score in replacements:
        if atom in values:
            continue
        values[atom] = float(weight)
        added += 1
        if added >= max_add:
            break
    return dict_to_vector(values)


def select_atoms(
    source: SparseVector,
    atoms: Sequence[tuple[int, float, float]],
    *,
    k: int,
) -> SparseVector:
    del source
    values = {atom: weight for atom, weight, _score in atoms[:k]}
    return dict_to_vector(values)


def current_query_vector(
    query_z: torch.Tensor,
    *,
    scoring: SparseDotConfig,
    query_active_k: int,
    allowed: set[int] | None,
) -> SparseVector:
    vector = dense_codes_to_sparse_vectors(query_z, scoring=scoring)[0]
    return clip_sparse_vector(vector, active_k=query_active_k, allowed=allowed)


def build_row_features(
    *,
    retriever: Any,
    bank: Stage2Bank,
    scoring: SparseDotConfig,
    doc_vector_by_id: dict[str, SparseVector],
    allowed_query_atoms: set[int] | None,
    query_active_k: int,
    batch_size: int,
    device: torch.device,
) -> list[RowFeatures]:
    rows: list[RowFeatures] = []
    with torch.no_grad():
        for start in range(0, bank.labels.size(0), batch_size):
            stop = min(start + batch_size, bank.labels.size(0))
            out = retriever(
                query_emb=bank.query_embeddings[start:stop].to(device),
                doc_embs=bank.doc_embeddings[start:stop].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            labels = bank.labels[start:stop]
            sae_scores = out.scores.detach().cpu()
            current_rank = first_relevant_rank(sae_scores, labels)
            negative_scores = sae_scores.masked_fill(labels > 0.0, -1.0e9)
            hard_negative = negative_scores.argmax(dim=-1)

            for offset in range(stop - start):
                global_row = start + offset
                positive_index = int(bank.positive_index[global_row])
                hard_negative_index = int(hard_negative[offset])
                positive_doc_id = bank.candidate_doc_ids[global_row][positive_index]
                hard_negative_doc_id = bank.candidate_doc_ids[global_row][hard_negative_index]
                rows.append(
                    RowFeatures(
                        query_vector=current_query_vector(
                            out.query.z[offset].detach().cpu(),
                            scoring=scoring,
                            query_active_k=query_active_k,
                            allowed=allowed_query_atoms,
                        ),
                        query_activation=out.query.activations[offset].detach().cpu(),
                        positive_vector=doc_vector_by_id[positive_doc_id],
                        hard_negative_vector=doc_vector_by_id[hard_negative_doc_id],
                        positive_doc_id=positive_doc_id,
                        hard_negative_doc_id=hard_negative_doc_id,
                        current_candidate_rank=int(current_rank[offset]),
                        current_candidate_sae_scores=sae_scores[offset],
                    ),
                )
    return rows


def row_variant_vectors(
    row: RowFeatures,
    *,
    idf: dict[int, float],
    allowed_query_atoms: set[int] | None,
    oracle_b_top_k: Sequence[int],
    replace_m: Sequence[int],
    suppress_m: Sequence[int],
    epsilon: float,
) -> dict[str, SparseVector]:
    variants = {
        'O0_current_query_top96': row.query_vector,
        'O1_positive_doc_self_top96': row.positive_vector,
    }
    disc = discriminative_positive_atoms(
        positive=row.positive_vector,
        hard_negative=row.hard_negative_vector,
        idf=idf,
        allowed=allowed_query_atoms,
        epsilon=epsilon,
    )
    neg = negative_atoms(
        query=row.query_vector,
        positive=row.positive_vector,
        hard_negative=row.hard_negative_vector,
    )
    for k in oracle_b_top_k:
        variants[f'O2_idf_negaware_pos_top{k}'] = select_atoms(
            row.positive_vector,
            disc,
            k=int(k),
        )
    for m in replace_m:
        variants[f'O3_replace_bottom_m{m}'] = replace_bottom_atoms(
            query=row.query_vector,
            replacements=disc,
            m=int(m),
        )
    for m in suppress_m:
        variants[f'O4_neg_suppress_m{m}'] = suppress_atoms(
            row.query_vector,
            neg,
            m=int(m),
        )
    for m in sorted(set(int(value) for value in replace_m) & set(int(value) for value in suppress_m)):
        suppressed, removed = suppress_atoms_with_count(row.query_vector, neg, m=m)
        variants[f'O5_replace_plus_suppress_m{m}'] = add_replacement_atoms(
            query=suppressed,
            replacements=disc,
            max_add=removed,
        )
    return variants


def run_searches(
    *,
    sparse_index: Any,
    row_features: Sequence[RowFeatures],
    idf: dict[int, float],
    allowed_query_atoms: set[int] | None,
    args: argparse.Namespace,
    score_scale: float,
) -> dict[str, Any]:
    per_variant: dict[str, list[dict[str, Any]]] = {}
    examples: dict[str, list[dict[str, Any]]] = {}
    missing_rank = int(args.top_k) + 1
    for row_index, row in enumerate(row_features):
        variants = row_variant_vectors(
            row,
            idf=idf,
            allowed_query_atoms=allowed_query_atoms,
            oracle_b_top_k=args.oracle_b_top_k,
            replace_m=args.replace_m,
            suppress_m=args.suppress_m,
            epsilon=float(args.epsilon),
        )
        if row_index > 0 and row_index % 25 == 0:
            log(f'oracle rows searched={row_index}/{len(row_features)}')
        for name, query_vector in variants.items():
            result = sparse_index.search_with_stats(query_vector, top_k=int(args.top_k))
            positive_rank = rank_in_results(
                result.results,
                row.positive_doc_id,
                missing_rank=missing_rank,
            )
            hard_negative_rank = rank_in_results(
                result.results,
                row.hard_negative_doc_id,
                missing_rank=missing_rank,
            )
            record = {
                'accumulator_entries': int(result.stats.accumulator_entries),
                'elapsed_sec': float(result.stats.elapsed_sec),
                'hard_negative_doc_id': row.hard_negative_doc_id,
                'hard_negative_rank': int(hard_negative_rank),
                'hard_negative_score': score_in_results(result.results, row.hard_negative_doc_id),
                'hard_negative_contribution': contribution(
                    query_vector,
                    row.hard_negative_vector,
                    score_scale=score_scale,
                ),
                'positive_doc_id': row.positive_doc_id,
                'positive_rank': int(positive_rank),
                'positive_score': score_in_results(result.results, row.positive_doc_id),
                'positive_contribution': contribution(
                    query_vector,
                    row.positive_vector,
                    score_scale=score_scale,
                ),
                'postings_touched': int(result.stats.postings_touched),
                'query_active_count': int(query_vector.indices.numel()),
                'row_index': row_index,
            }
            per_variant.setdefault(name, []).append(record)
            if len(examples.setdefault(name, [])) < 8:
                examples[name].append(record)

    return {
        'examples': examples,
        'summary': {
            name: variant_metrics(rows)
            for name, rows in sorted(per_variant.items())
        },
        'rows': per_variant,
    }


def load_or_encode_doc_vectors(
    *,
    args: argparse.Namespace,
    retriever: Any,
    scoring: SparseDotConfig,
    device: torch.device,
) -> tuple[list[str], list[SparseVector]]:
    if args.doc_vector_cache is not None and args.doc_vector_cache.exists():
        log(f'loading doc vector cache {args.doc_vector_cache}')
        payload = torch.load(args.doc_vector_cache, map_location='cpu', weights_only=False)
        return [str(value) for value in payload['doc_ids']], payload['doc_vectors']

    corpus_roots = args.corpus_root or DEFAULT_CORPUS_ROOTS
    doc_ids, doc_embeddings = load_all_doc_embeddings(corpus_roots)
    log(f'encoding full doc sparse vectors docs={len(doc_ids)}')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.doc_batch_size),
        device=device,
    )
    if args.doc_active_k > 0:
        log(f'clipping full doc sparse vectors k={args.doc_active_k}')
        doc_vectors = [
            clip_sparse_vector(vector, active_k=int(args.doc_active_k))
            for vector in doc_vectors
        ]
    if args.doc_vector_cache is not None:
        args.doc_vector_cache.parent.mkdir(parents=True, exist_ok=True)
        log(f'writing doc vector cache {args.doc_vector_cache}')
        torch.save(
            {
                'checkpoint': str(args.checkpoint),
                'corpus_roots': [str(root) for root in corpus_roots],
                'doc_active_k': int(args.doc_active_k),
                'doc_ids': doc_ids,
                'doc_vectors': doc_vectors,
                'eval_root': str(args.eval_root),
                'scoring': {
                    'normalize': bool(scoring.normalize),
                    'score_scale': float(scoring.score_scale),
                },
            },
            args.doc_vector_cache,
        )
    return doc_ids, doc_vectors


def load_or_build_index(
    *,
    args: argparse.Namespace,
    doc_ids: Sequence[str],
    doc_vectors: Sequence[SparseVector],
    scoring: SparseDotConfig,
) -> tuple[Any, str]:
    if args.index_cache is not None and args.index_cache.exists():
        log(f'loading production sparse index cache {args.index_cache}')
        return ProductionSparseInvertedIndex.load(args.index_cache, scoring=scoring), 'production-cache'
    log('building sparse inverted index')
    sparse_index, backend_name = build_sparse_index(
        backend=str(args.sparse_index_backend),
        vectors=doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    if args.index_cache is not None and hasattr(sparse_index, 'save'):
        args.index_cache.parent.mkdir(parents=True, exist_ok=True)
        log(f'writing sparse index cache {args.index_cache}')
        sparse_index.save(args.index_cache)
    return sparse_index, backend_name


def bucket_summary(summary: dict[str, Any]) -> dict[str, Any]:
    current = summary['O0_current_query_top96']
    o1 = summary['O1_positive_doc_self_top96']
    best_replacement = max(
        (
            (name, value)
            for name, value in summary.items()
            if name.startswith('O3_replace_bottom_')
            or name.startswith('O5_replace_plus_suppress_')
        ),
        key=lambda item: float(item[1]['hit@1000']),
        default=('', {'hit@1000': 0.0, 'hit@20': 0.0}),
    )
    best_suppression = max(
        (
            (name, value)
            for name, value in summary.items()
            if name.startswith('O4_neg_suppress_')
        ),
        key=lambda item: float(item[1]['hit@20']),
        default=('', {'hit@20': 0.0}),
    )
    return {
        'current_hit@20': current['hit@20'],
        'oracle_a_hit@20': o1['hit@20'],
        'oracle_a_hit@1000': o1['hit@1000'],
        'best_replacement_variant': best_replacement[0],
        'best_replacement_hit@20': best_replacement[1]['hit@20'],
        'best_replacement_hit@1000': best_replacement[1]['hit@1000'],
        'best_suppression_variant': best_suppression[0],
        'best_suppression_hit@20': best_suppression[1]['hit@20'],
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if args.doc_vector_cache is None:
        args.doc_vector_cache = args.output.with_name('stage2_doc_vectors.pt')
    if args.index_cache is None:
        args.index_cache = args.output.with_name('stage2_sparse_index.bin')
    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    args.output.parent.mkdir(parents=True, exist_ok=True)

    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    log(f'loading retriever checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    bank = load_stage2_bank(
        args.eval_root,
        group=str(args.eval_group),
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_rows),
    )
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
    result = run_searches(
        sparse_index=sparse_index,
        row_features=row_features,
        idf=idf,
        allowed_query_atoms=allowed_query_atoms,
        args=args,
        score_scale=float(scoring.score_scale),
    )
    payload = {
        'bucket_summary': bucket_summary(result['summary']),
        'config': {
            key: jsonable_config_value(value)
            for key, value in vars(args).items()
        },
        'corpus_roots': [
            str(root)
            for root in (args.corpus_root or DEFAULT_CORPUS_ROOTS)
        ],
        'data': {
            'doc_count': len(doc_ids),
            'rows': len(row_features),
            'top_k': int(args.top_k),
        },
        'elapsed_seconds': time.perf_counter() - started,
        'index_backend': backend_name,
        'summary': result['summary'],
        'examples': result['examples'],
        'rows': result['rows'],
    }
    write_json(args.output, payload)
    log(json.dumps({'event': 'wrote_stage2_oracle', 'output': str(args.output)}))
    print(json.dumps(payload['bucket_summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
