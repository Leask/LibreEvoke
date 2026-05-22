#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import torch

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    read_jsonl,
    tokenize,
    write_json,
    write_jsonl,
    write_latent_records,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_m80_sparse_preservation import (
    SparsePreservationSAE,
    choose_device,
    load_dense_cache_split,
)
from research_sae_m80_trainable_dense_student import ranking_metrics
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
)


DEFAULT_CORPUS_DIR = Path(
    '/home/huoju/leask/data/psql_bm25s_sae_m81/large-stage-a-v0-stable',
)
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/m97-stage-a-validation-v0')
DEFAULT_DENSE_ROOT = Path(
    '/home/huoju/leask/data/psql_bm25s_sae_m81/dense-cache-v0-stable-sharded',
)
DEFAULT_PROFILES = [
    'm90_k1024=/home/huoju/leask/runs/'
    'm90-k1024-checkpoint-interp-v0/checkpoints/interp_alpha_0.35.pt',
    'm93_k768=/home/huoju/leask/runs/'
    'm93-k768-teacher025/m80_sparse_sae.best.pt',
    'm96_k512=/home/huoju/leask/runs/'
    'm96-k512-checkpoint-interp-v0/checkpoints/interp_alpha_0.35.pt',
]


@dataclass(frozen=True)
class CandidateRow:
    row_id: str
    query_id: str
    doc_ids: tuple[str, ...]
    labels: tuple[float, ...]
    dense_scores: tuple[float, ...]
    bm25_scores: tuple[float, ...]
    split: str
    source_family: str


@dataclass(frozen=True)
class Profile:
    name: str
    checkpoint: Path
    active_dims: int
    latent_dims: int
    doc_latents: list[LatentRecord]
    query_latents: list[LatentRecord]
    doc_latents_by_id: dict[str, LatentRecord]
    query_latents_by_id: dict[str, LatentRecord]
    sae_postings: Postings
    sae_stats: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run M97 Stage-A physical cost and BM25+SAE candidate-ranking '
            'validation over the M81 candidate surface.'
        ),
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--dense-cache-dir',
        type=Path,
        action='append',
        default=[],
        help='Dense cache shard dir. Defaults to all M81 stable shards.',
    )
    parser.add_argument('--profile', action='append', default=None)
    parser.add_argument(
        '--split',
        choices=['eval', 'train', 'all'],
        default='eval',
    )
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weights', default='0.25,0.5,1.0,2.0')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=['plain', 'field_aware'],
        default='plain',
    )
    parser.add_argument('--payload-head-size', type=int, default=16)
    parser.add_argument('--payload-doc-budget', type=int, default=0)
    parser.add_argument('--materialized-dataset', default='m97_stage_a_eval')
    return parser.parse_args()


def default_dense_cache_dirs() -> list[Path]:
    return [
        *sorted((DEFAULT_DENSE_ROOT / 'documents').glob('shard*')),
        *sorted((DEFAULT_DENSE_ROOT / 'queries').glob('shard*')),
    ]


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def parse_profile(raw: str) -> tuple[str, Path]:
    name, sep, path = raw.partition('=')
    if not sep or not name or not path:
        raise ValueError(f'invalid profile: {raw}')
    return name, Path(path)


def load_candidate_rows(path: Path, *, split: str, max_rows: int) -> list[CandidateRow]:
    rows: list[CandidateRow] = []
    for raw in read_jsonl(path):
        raw_split = str(raw.get('split') or 'train')
        if split == 'eval' and raw_split == 'train':
            continue
        if split == 'train' and raw_split != 'train':
            continue
        doc_ids = tuple(str(value) for value in raw.get('candidate_doc_ids') or [])
        labels = tuple(float(value) for value in raw.get('labels') or [])
        if not doc_ids or not labels or not any(value > 0.0 for value in labels):
            continue
        rows.append(
            CandidateRow(
                row_id=str(raw.get('id') or raw.get('row_id') or len(rows)),
                query_id=str(raw['query_id']),
                doc_ids=doc_ids,
                labels=labels,
                dense_scores=tuple(
                    float(value)
                    for value in raw.get('dense_scores') or [0.0] * len(doc_ids)
                ),
                bm25_scores=tuple(
                    float(value)
                    for value in raw.get('bm25_scores') or [0.0] * len(doc_ids)
                ),
                split=raw_split,
                source_family=str(raw.get('source_family') or 'unknown'),
            ),
        )
        if max_rows > 0 and len(rows) >= max_rows:
            break
    if not rows:
        raise ValueError(f'no candidate rows selected from {path}')
    return rows


def required_doc_ids(rows: Sequence[CandidateRow]) -> set[str]:
    return {doc_id for row in rows for doc_id in row.doc_ids}


def required_query_ids(rows: Sequence[CandidateRow]) -> set[str]:
    return {row.query_id for row in rows}


def load_selected_embedding_records(
    path: Path,
    *,
    required_ids: set[str],
) -> list[EmbeddingRecord]:
    records: list[EmbeddingRecord] = []
    missing = set(required_ids)
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not missing:
                break
            raw = json.loads(line)
            row_id = str(raw.get('id', raw.get('record_id')))
            if row_id not in missing:
                continue
            embedding = raw.get('embedding') or []
            records.append(
                EmbeddingRecord(
                    record_id=row_id,
                    text=str(raw.get('text') or ''),
                    embedding=[float(value) for value in embedding],
                    relevant_ids=[
                        str(value)
                        for value in raw.get('relevant_ids') or []
                    ] or None,
                    metadata=dict(raw.get('metadata') or {}),
                ),
            )
            missing.remove(row_id)
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(f'{path} misses {len(missing)} selected ids: {sample}')
    return records


def checkpoint_int_arg(payload: dict[str, Any], key: str) -> int:
    for section in ['arguments', 'args']:
        value = payload.get(section, {}).get(key)
        if value is not None:
            return int(value)
    raise ValueError(f'checkpoint missing integer argument: {key}')


def encode_latents(
    *,
    checkpoint: Path,
    vectors_by_id: dict[str, torch.Tensor],
    ids: Sequence[str],
    batch_size: int,
    device: torch.device,
) -> tuple[list[LatentRecord], dict[str, Any]]:
    payload = torch.load(
        checkpoint,
        map_location=torch.device(device),
        weights_only=False,
    )
    latent_dims = checkpoint_int_arg(payload, 'latent_dims')
    active_dims = checkpoint_int_arg(payload, 'active_dims')
    input_dim = int(payload.get('input_dim') or next(iter(vectors_by_id.values())).shape[-1])
    model = SparsePreservationSAE(
        input_dim=input_dim,
        latent_dims=latent_dims,
        active_dims=active_dims,
    ).to(device)
    model.load_state_dict(payload['state_dict'])
    model.eval()

    records: list[LatentRecord] = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch_ids = list(ids[start:start + batch_size])
            batch = torch.stack([
                vectors_by_id[row_id].float()
                for row_id in batch_ids
            ]).to(device)
            sparse = model.encode(
                batch,
                mode='hard',
                tau=1.0,
                impl='sigmoid',
                iters=64,
            ).detach().cpu()
            for row_id, values in zip(batch_ids, sparse):
                nz = torch.nonzero(values > 0.0, as_tuple=False).flatten()
                dims = [int(index) for index in nz.tolist()]
                weights = [float(values[index].item()) for index in nz.tolist()]
                norm = math.sqrt(sum(weight * weight for weight in weights))
                records.append(
                    LatentRecord(
                        record_id=row_id,
                        dimensions=dims,
                        weights=weights,
                        norm=norm,
                        metadata={'checkpoint': str(checkpoint)},
                    ),
                )
    return records, {
        'active_dims': active_dims,
        'latent_dims': latent_dims,
        'checkpoint': str(checkpoint),
    }


def latent_score(
    query: LatentRecord,
    doc: LatentRecord,
    idf: dict[int, float],
    *,
    score_mode: str,
) -> float:
    doc_weights = dict(zip(doc.dimensions, doc.weights))
    doc_norm = doc.norm or 1.0
    score = 0.0
    for dim, query_weight in zip(query.dimensions, query.weights):
        doc_weight = doc_weights.get(dim)
        if doc_weight is None:
            continue
        impact = doc_weight
        if score_mode in {'normalized_dot', 'normalized_idf_dot'}:
            impact /= doc_norm
        if score_mode in {'idf_dot', 'normalized_idf_dot'}:
            impact *= idf.get(dim, 1.0)
        score += query_weight * impact
    return score


def tensor_metrics(scores: Sequence[float], labels: Sequence[float]) -> dict[str, float]:
    return ranking_metrics(
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
    )


def mean_dicts(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {
        key: statistics.fmean(row.get(key, 0.0) for row in rows)
        for key in keys
    }


def evaluate_candidate_rankings(
    *,
    rows: Sequence[CandidateRow],
    profiles: dict[str, Profile],
    sae_weights: Sequence[float],
    bm25_weight: float,
    score_mode: str,
) -> dict[str, Any]:
    all_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    by_family: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    source_positive_scores: dict[str, list[float]] = defaultdict(list)
    idf_by_profile = {
        name: compute_latent_idf(profile.doc_latents)
        for name, profile in profiles.items()
    }

    sparse_scores_by_profile: dict[str, list[list[float]]] = {
        name: []
        for name in profiles
    }
    for row in rows:
        all_metrics['dense'].append(tensor_metrics(row.dense_scores, row.labels))
        all_metrics['bm25'].append(tensor_metrics(row.bm25_scores, row.labels))
        by_family[row.source_family]['dense'].append(
            tensor_metrics(row.dense_scores, row.labels),
        )
        by_family[row.source_family]['bm25'].append(
            tensor_metrics(row.bm25_scores, row.labels),
        )
        for score in row.bm25_scores:
            if score > 0.0:
                source_positive_scores['bm25'].append(float(score))

        for name, profile in profiles.items():
            query = profile.query_latents_by_id[row.query_id]
            idf = idf_by_profile[name]
            scores = [
                latent_score(
                    query,
                    profile.doc_latents_by_id[doc_id],
                    idf,
                    score_mode=score_mode,
                )
                for doc_id in row.doc_ids
            ]
            sparse_scores_by_profile[name].append(scores)
            for score in scores:
                if score > 0.0:
                    source_positive_scores[f'sae:{name}'].append(score)
            run_name = f'{name}_sae'
            metrics = tensor_metrics(scores, row.labels)
            all_metrics[run_name].append(metrics)
            by_family[row.source_family][run_name].append(metrics)

    tau = {
        source: statistics.median(values) if values else 1.0
        for source, values in source_positive_scores.items()
    }
    tau['bm25'] = max(tau.get('bm25', 1.0), 1.0e-9)

    for row_index, row in enumerate(rows):
        bm25_norm = [
            saturate(score, tau['bm25'])
            for score in row.bm25_scores
        ]
        for name, profile in profiles.items():
            sae_tau = max(tau.get(f'sae:{name}', 1.0), 1.0e-9)
            sparse = sparse_scores_by_profile[name][row_index]
            sae_norm = [saturate(score, sae_tau) for score in sparse]
            for sae_weight in sae_weights:
                hybrid = [
                    bm25_weight * bm25_score + sae_weight * sae_score
                    for bm25_score, sae_score in zip(bm25_norm, sae_norm)
                ]
                run_name = f'{name}_bm25_sae_w{sae_weight:g}'
                metrics = tensor_metrics(hybrid, row.labels)
                all_metrics[run_name].append(metrics)
                by_family[row.source_family][run_name].append(metrics)

    return {
        'tau': tau,
        'summary': {
            name: mean_dicts(metrics)
            for name, metrics in sorted(all_metrics.items())
        },
        'by_family': {
            family: {
                name: mean_dicts(metrics)
                for name, metrics in sorted(runs.items())
            }
            for family, runs in sorted(by_family.items())
        },
    }


def saturate(score: float, tau: float) -> float:
    return score / (score + tau) if score > 0.0 else 0.0


def compute_latent_idf(records: Sequence[LatentRecord]) -> dict[int, float]:
    doc_count = len(records)
    df: dict[int, int] = defaultdict(int)
    for record in records:
        for dim in set(record.dimensions):
            df[int(dim)] += 1
    return {
        dim: math.log((doc_count + 1.0) / (freq + 0.5)) + 1.0
        for dim, freq in df.items()
    }


def doc_term_rows(
    documents: Sequence[EmbeddingRecord],
    postings: Postings,
    *,
    source: str,
) -> list[set[str]]:
    rows = [set() for _ in documents]
    for key, posting_rows in postings.items():
        if key[0] != source:
            continue
        for doc_index, _impact in posting_rows:
            rows[doc_index].add(str(key[1]))
    return rows


def posting_bitsets(postings: Postings, *, source: str) -> dict[tuple[str, str], int]:
    bitsets: dict[tuple[str, str], int] = {}
    for key, posting_rows in postings.items():
        if key[0] != source:
            continue
        bits = 0
        for doc_index, _impact in posting_rows:
            bits |= 1 << doc_index
        bitsets[key] = bits
    return bitsets


def bitset_weight_sum(
    bits: int,
    weights: Sequence[int],
    *,
    full_mask: int,
    total_weight: int,
) -> int:
    if bits.bit_count() > len(weights) // 2:
        return total_weight - bitset_weight_sum(
            full_mask ^ bits,
            weights,
            full_mask=full_mask,
            total_weight=0,
        )
    total = 0
    while bits:
        low_bit = bits & -bits
        total += weights[low_bit.bit_length() - 1]
        bits ^= low_bit
    return total


def physical_profile(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    profile: Profile,
    bm25_postings: Postings,
    bm25_doc_terms: Sequence[set[str]],
    top_k: int,
    bm25_mode: str,
    head_size: int,
    doc_row_budget: int,
) -> dict[str, Any]:
    query_by_id = {
        query.record_id: query
        for query in queries
    }
    sae_doc_terms = doc_term_rows(documents, profile.sae_postings, source='sae')
    doc_term_counts = [
        len(bm25_terms) + len(sae_terms)
        for bm25_terms, sae_terms in zip(bm25_doc_terms, sae_doc_terms)
    ]
    full_doc_mask = (1 << len(documents)) - 1
    total_doc_terms = int(sum(doc_term_counts))
    bm25_bitsets = posting_bitsets(bm25_postings, source='bm25')
    sae_bitsets = posting_bitsets(profile.sae_postings, source='sae')
    counters: dict[str, list[float]] = defaultdict(list)
    bm25_dims = set()
    for key in bm25_postings:
        if key[0] == 'bm25':
            bm25_dims.add(key[1])
    sae_dims = set()
    for key in profile.sae_postings:
        if key[0] == 'sae':
            sae_dims.add(key[1])

    for query_latent in profile.query_latents:
        query = query_by_id[query_latent.record_id]
        started = time.perf_counter()
        terms = set(tokenize(query.text))
        bm25_query_keys = []
        for term in terms:
            if bm25_mode == 'plain':
                bm25_query_keys.append(('bm25', term))
            else:
                bm25_query_keys.extend([
                    ('bm25', f'title:{term}'),
                    ('bm25', f'body:{term}'),
                ])
        sae_query_keys = [
            ('sae', str(dim))
            for dim in query_latent.dimensions
        ]
        candidate_bits = 0
        bm25_touched = 0
        sae_touched = 0
        for key in bm25_query_keys:
            posting = bm25_postings.get(key, [])
            bm25_touched += len(posting)
            candidate_bits |= bm25_bitsets.get(key, 0)
        for key in sae_query_keys:
            posting = profile.sae_postings.get(key, [])
            sae_touched += len(posting)
            candidate_bits |= sae_bitsets.get(key, 0)
        candidate_docs = candidate_bits.bit_count()
        rerank_terms = bitset_weight_sum(
            candidate_bits,
            doc_term_counts,
            full_mask=full_doc_mask,
            total_weight=total_doc_terms,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        counters['query_atoms'].append(len(bm25_query_keys) + len(sae_query_keys))
        counters['bm25_postings_touched'].append(bm25_touched)
        counters['sae_postings_touched'].append(sae_touched)
        counters['candidate_postings'].append(bm25_touched + sae_touched)
        counters['candidate_docs'].append(candidate_docs)
        counters['rerank_doc_terms'].append(rerank_terms)
        counters['ms'].append(elapsed_ms)
        counters['returned_k'].append(top_k)

    raw_doc_pair_counts = [
        len(bm25_terms) + len(sae_terms)
        for bm25_terms, sae_terms in zip(bm25_doc_terms, sae_doc_terms)
    ]
    if doc_row_budget > 0:
        doc_pairs = int(sum(min(doc_row_budget, count) for count in raw_doc_pair_counts))
    else:
        doc_pairs = int(sum(raw_doc_pair_counts))
    atom_count = len(bm25_dims) + len(sae_dims)
    head_pairs = 0
    for postings in (bm25_postings, profile.sae_postings):
        for _key, rows in postings.items():
            head_pairs += min(head_size, len(rows))
    estimate_bytes = estimate_payload_bytes(
        doc_ids=[record.record_id for record in documents],
        atom_count=atom_count,
        doc_pairs=doc_pairs,
        head_pairs=head_pairs,
    )
    return {
        'profile': profile.name,
        'active_dims': profile.active_dims,
        'latent_dims': profile.latent_dims,
        'documents': len(documents),
        'queries': len(queries),
        'bm25_dimensions': len(bm25_dims),
        'sae_dimensions': len(sae_dims),
        'bm25_doc_pairs': int(sum(len(row) for row in bm25_doc_terms)),
        'sae_doc_pairs': int(sum(len(row) for row in sae_doc_terms)),
        'doc_row_budget': doc_row_budget,
        'head_size': head_size,
        'payload_estimate_bytes': estimate_bytes,
        'payload_estimate_mb': estimate_bytes / (1024.0 * 1024.0),
        'summary': {
            f'mean_{key}': statistics.fmean(values) if values else 0.0
            for key, values in counters.items()
        } | {
            f'p95_{key}': percentile(values, 95.0)
            for key, values in counters.items()
        },
    }


def estimate_payload_bytes(
    *,
    doc_ids: Sequence[str],
    atom_count: int,
    doc_pairs: int,
    head_pairs: int,
) -> int:
    fixed_header = 8 + 6 * 4
    doc_bytes = sum(4 + len(doc_id.encode('utf-8')) for doc_id in doc_ids)
    # Atom names are not materialized here, so use a conservative average for
    # mixed `token:*` and `sae:*` names.
    atom_bytes = atom_count * (1 + 4 + 16)
    starts = (len(doc_ids) + 1 + atom_count + 1) * 4
    pairs = (doc_pairs + head_pairs) * (4 + 4)
    return fixed_header + doc_bytes + atom_bytes + starts + pairs


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def materialize_dataset(
    *,
    output_dir: Path,
    dataset: str,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    rows: Sequence[CandidateRow],
    profiles: dict[str, Profile],
) -> dict[str, Any]:
    dataset_dir = output_dir / 'm21_payload_root' / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        dataset_dir / 'documents.jsonl',
        (
            {
                'id': record.record_id,
                'text': record.text,
                'embedding': record.embedding,
                'metadata': record.metadata or {},
            }
            for record in documents
        ),
    )
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        for doc_id, label in zip(row.doc_ids, row.labels):
            if label > 0.0:
                qrels[row.query_id][doc_id] = max(
                    float(label),
                    qrels[row.query_id].get(doc_id, 0.0),
                )
    write_jsonl(
        dataset_dir / 'queries.jsonl',
        (
            {
                'id': record.record_id,
                'text': record.text,
                'embedding': record.embedding,
                'relevant_ids': sorted(qrels.get(record.record_id, {})),
                'metadata': record.metadata or {},
            }
            for record in queries
        ),
    )
    write_json(dataset_dir / 'quality_qrels.json', qrels)
    write_jsonl(
        dataset_dir / 'candidate_rows.jsonl',
        (
            {
                'id': row.row_id,
                'query_id': row.query_id,
                'candidate_doc_ids': list(row.doc_ids),
                'labels': list(row.labels),
                'bm25_scores': list(row.bm25_scores),
                'dense_scores': list(row.dense_scores),
                'split': row.split,
                'source_family': row.source_family,
            }
            for row in rows
        ),
    )
    for profile in profiles.values():
        run_dir = dataset_dir / profile.name
        run_dir.mkdir(parents=True, exist_ok=True)
        write_latent_records(run_dir / 'doc_latents.jsonl', profile.doc_latents)
        write_latent_records(run_dir / 'query_latents.jsonl', profile.query_latents)
    return {
        'path': str(dataset_dir),
        'documents': len(documents),
        'queries': len(queries),
        'qrels': sum(len(items) for items in qrels.values()),
        'runs': sorted(profiles),
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M97 Stage-A Cost And Ranking Validation',
        '',
        'M97 validates the promoted Stage-A checkpoints before product work. ',
        'The quality rows are candidate-surface metrics over M81 candidate ',
        'rows, not product full-corpus claims.',
        '',
        '## Configuration',
        '',
        f"- `corpus_dir`: `{payload['config']['corpus_dir']}`",
        f"- `split`: `{payload['config']['split']}`",
        f"- `rows`: `{payload['config']['candidate_rows']}`",
        f"- `documents`: `{payload['config']['documents']}`",
        f"- `queries`: `{payload['config']['queries']}`",
        '',
        '## Candidate Ranking Summary',
        '',
        '| Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, metrics in sorted(payload['ranking']['summary'].items()):
        lines.append(
            f"| `{name}` | "
            f"{format_float(metrics.get('recall_at_10', 0.0))} | "
            f"{format_float(metrics.get('mrr', 0.0))} | "
            f"{format_float(metrics.get('ndcg_at_10', 0.0))} |"
        )
    lines.extend([
        '',
        '## Physical Cost Summary',
        '',
        '| Profile | Active dims | Payload MB est. | SAE doc pairs | Mean postings | Mean candidates | Mean rerank terms | Mean ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in sorted(payload['physical'].items()):
        summary = row['summary']
        lines.append(
            f"| `{name}` | {row['active_dims']} | "
            f"{format_float(row['payload_estimate_mb'])} | "
            f"{format_float(row['sae_doc_pairs'])} | "
            f"{format_float(summary.get('mean_candidate_postings', 0.0))} | "
            f"{format_float(summary.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(summary.get('mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(summary.get('mean_ms', 0.0))} |"
        )
    lines.extend([
        '',
        '## Family Ranking Matrix',
        '',
        '| Family | Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for family, runs in sorted(payload['ranking']['by_family'].items()):
        for name, metrics in sorted(runs.items()):
            lines.append(
                f"| `{family}` | `{name}` | "
                f"{format_float(metrics.get('recall_at_10', 0.0))} | "
                f"{format_float(metrics.get('mrr', 0.0))} | "
                f"{format_float(metrics.get('ndcg_at_10', 0.0))} |"
            )
    lines.extend([
        '',
        '## Read-Only Harness Handoff',
        '',
        f"- `materialized_dataset`: `{payload['materialized_dataset']['path']}`",
        f"- `runs`: `{payload['materialized_dataset']['runs']}`",
        '',
        'Use this root with `research_sae_m20_efficiency_matrix.py`, ',
        '`research_sae_m21_runtime_evidence_atom_parity.py`, or ',
        '`research_sae_bm25_sae_matrix_report.py` for read-only harness ',
        'checks. M97 does not freeze SQL/API and does not authorize product ',
        'claims.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    dense_cache_dirs = args.dense_cache_dir or default_dense_cache_dirs()
    raw_profiles = args.profile or DEFAULT_PROFILES
    candidate_rows = load_candidate_rows(
        args.corpus_dir / 'candidate_rows.jsonl',
        split=args.split,
        max_rows=args.max_rows,
    )
    doc_ids = sorted(required_doc_ids(candidate_rows))
    query_ids = sorted(required_query_ids(candidate_rows))
    print(
        f'M97 selected rows={len(candidate_rows)} docs={len(doc_ids)} '
        f'queries={len(query_ids)}',
        flush=True,
    )
    documents = load_selected_embedding_records(
        args.corpus_dir / 'documents.jsonl',
        required_ids=set(doc_ids),
    )
    queries = load_selected_embedding_records(
        args.corpus_dir / 'queries.jsonl',
        required_ids=set(query_ids),
    )
    documents.sort(key=lambda row: row.record_id)
    queries.sort(key=lambda row: row.record_id)

    doc_vectors = load_dense_cache_split(
        dense_cache_dirs,
        label='documents',
        required_ids=set(doc_ids),
        fill_limit=len(doc_ids),
    )
    query_vectors = load_dense_cache_split(
        dense_cache_dirs,
        label='queries',
        required_ids=set(query_ids),
        fill_limit=len(query_ids),
    )

    profiles: dict[str, Profile] = {}
    for raw_profile in raw_profiles:
        name, checkpoint = parse_profile(raw_profile)
        started = time.perf_counter()
        print(f'[{name}] encode sparse latents from {checkpoint}', flush=True)
        doc_latents, meta = encode_latents(
            checkpoint=checkpoint,
            vectors_by_id=doc_vectors,
            ids=[record.record_id for record in documents],
            batch_size=args.batch_size,
            device=device,
        )
        query_latents, _query_meta = encode_latents(
            checkpoint=checkpoint,
            vectors_by_id=query_vectors,
            ids=[record.record_id for record in queries],
            batch_size=args.batch_size,
            device=device,
        )
        sae_postings, sae_stats = build_sae_postings(
            doc_latents,
            score_mode=args.score_mode,
        )
        profiles[name] = Profile(
            name=name,
            checkpoint=checkpoint,
            active_dims=int(meta['active_dims']),
            latent_dims=int(meta['latent_dims']),
            doc_latents=doc_latents,
            query_latents=query_latents,
            doc_latents_by_id={record.record_id: record for record in doc_latents},
            query_latents_by_id={
                record.record_id: record
                for record in query_latents
            },
            sae_postings=sae_postings,
            sae_stats=sae_stats,
        )
        print(
            f'[{name}] encoded in {time.perf_counter() - started:.1f}s',
            flush=True,
        )

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    bm25_doc_terms = doc_term_rows(documents, bm25_postings, source='bm25')
    ranking = evaluate_candidate_rankings(
        rows=candidate_rows,
        profiles=profiles,
        sae_weights=parse_float_csv(args.sae_weights),
        bm25_weight=args.bm25_weight,
        score_mode=args.score_mode,
    )
    physical = {
        name: physical_profile(
            documents=documents,
            queries=queries,
            profile=profile,
            bm25_postings=bm25_postings,
            bm25_doc_terms=bm25_doc_terms,
            top_k=args.top_k,
            bm25_mode=args.bm25_mode,
            head_size=args.payload_head_size,
            doc_row_budget=args.payload_doc_budget,
        )
        for name, profile in profiles.items()
    }
    materialized = materialize_dataset(
        output_dir=args.output_dir,
        dataset=args.materialized_dataset,
        documents=documents,
        queries=queries,
        rows=candidate_rows,
        profiles=profiles,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_dir': str(args.corpus_dir),
            'split': args.split,
            'candidate_rows': len(candidate_rows),
            'documents': len(documents),
            'queries': len(queries),
            'bm25_stats': bm25_stats,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'profiles': raw_profiles,
            'sae_weights': parse_float_csv(args.sae_weights),
        },
        'ranking': ranking,
        'physical': physical,
        'materialized_dataset': materialized,
    }
    write_json(args.output_dir / 'm97_stage_a_cost_ranking.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M97 Stage-A validation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
