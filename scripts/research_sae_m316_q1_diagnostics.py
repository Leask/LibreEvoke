#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    build_sparse_index,
    clip_sparse_vectors,
    evaluate_rankings,
    load_embeddings,
    load_or_build_bm25,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    read_jsonl,
    resolve_torch_device,
    rrf_fusion,
    search_sparse_index,
    sparse_df_counter,
)
from research_sae_m311_full_corpus_latent_bm25_eval import (
    build_latent_bm25_index,
    search_latent_bm25,
)
from research_sae_m313_rlt_geometry_audit import (
    checkpoint_feature_count,
    first_positive_at,
    macro_average,
    query_high_df_mass,
    ranking_recall,
    stable_dataset_key,
    vector_abs_mass,
)


DEFAULT_NEW_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1'
    '/bm25sae_stageb_step9000.pt',
)
DEFAULT_OLD_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1'
    '/bm25sae_stageb_step9000.pt',
)
DEFAULT_CORPUS_BASE = Path('/home/huoju/leask/runs/ii42-m310b-official-roots-v1')
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-m316-diagnostics-v1',
)
DEFAULT_DATASETS = ('scifact', 'nfcorpus', 'fiqa')
ACTIVE_K_SWEEP = ((32, 64), (64, 128), (96, 192), (128, 256))
SCORER_TRANSFORMS = ('raw', 'sqrt', 'log1p')


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    path: Path


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    group: str
    scorer: str
    checkpoint_name: str = 'new'
    query_active_k: int = 32
    doc_active_k: int = 64
    max_df_ratio: float | None = 0.12
    latent_tf_transform: str = 'sqrt'
    latent_query_transform: str = 'sqrt'
    head_prune_frac: float = 0.0
    domain_macro_allowlist: bool = False
    old_fallback_union: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M316 Q1 positive coverage, active-k, macro rescue, and scorer diagnostics.',
    )
    parser.add_argument('--new-checkpoint', type=Path, default=DEFAULT_NEW_CHECKPOINT)
    parser.add_argument('--old-checkpoint', type=Path, default=DEFAULT_OLD_CHECKPOINT)
    parser.add_argument('--corpus-base', type=Path, default=DEFAULT_CORPUS_BASE)
    parser.add_argument('--dataset', action='append', default=None)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument('--sparse-index-backend', choices=['auto', 'python', 'production'], default='auto')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-bm25-k1', type=float, default=1.2)
    parser.add_argument('--latent-bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-bm25-idf-gamma', type=float, default=1.0)
    parser.add_argument('--latent-bm25-length-mode', choices=['sum', 'l0'], default='sum')
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--macro-df-ratio', type=float, default=0.12)
    parser.add_argument('--domain-macro-max-atoms', type=int, default=256)
    parser.add_argument('--domain-macro-min-query-ratio', type=float, default=0.02)
    parser.add_argument('--negative-depth', type=int, default=100)
    parser.add_argument('--profile-groups', default='A,B,C,D')
    parser.add_argument('--write-rankings', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--list-profiles', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m316_q1_diagnostics] {message}', flush=True)


def dataset_names(args: argparse.Namespace) -> list[str]:
    return list(args.dataset or DEFAULT_DATASETS)


def selected_groups(args: argparse.Namespace) -> set[str]:
    raw = str(args.profile_groups or '').replace(';', ',')
    return {part.strip().upper() for part in raw.split(',') if part.strip()}


def checkpoint_specs(args: argparse.Namespace) -> dict[str, CheckpointSpec]:
    return {
        'new': CheckpointSpec('new', args.new_checkpoint),
        'old': CheckpointSpec('old', args.old_checkpoint),
    }


def build_profiles(args: argparse.Namespace) -> list[ProfileSpec]:
    profiles: list[ProfileSpec] = [
        ProfileSpec(
            name='M316-A_new_positive_negative_decomposition',
            group='A',
            scorer='sparse_dot',
            checkpoint_name='new',
            max_df_ratio=args.max_df_ratio,
        ),
        ProfileSpec(
            name='M316-A_old_positive_negative_decomposition',
            group='A',
            scorer='sparse_dot',
            checkpoint_name='old',
            max_df_ratio=args.max_df_ratio,
        ),
    ]
    for query_k, doc_k in ACTIVE_K_SWEEP:
        profiles.extend(
            [
                ProfileSpec(
                    name=f'M316-B_new_sparse_dot_q{query_k}_d{doc_k}',
                    group='B',
                    scorer='sparse_dot',
                    checkpoint_name='new',
                    query_active_k=query_k,
                    doc_active_k=doc_k,
                    max_df_ratio=args.max_df_ratio,
                ),
                ProfileSpec(
                    name=f'M316-B_old_sparse_dot_q{query_k}_d{doc_k}',
                    group='B',
                    scorer='sparse_dot',
                    checkpoint_name='old',
                    query_active_k=query_k,
                    doc_active_k=doc_k,
                    max_df_ratio=args.max_df_ratio,
                ),
            ],
        )
    profiles.extend(
        [
            ProfileSpec(name='M316-C_current', group='C', scorer='sparse_dot', max_df_ratio=args.max_df_ratio),
            ProfileSpec(
                name='M316-C_restore_high_df_query_atoms',
                group='C',
                scorer='sparse_dot',
                max_df_ratio=None,
            ),
            ProfileSpec(
                name='M316-C_domain_macro_allowlist',
                group='C',
                scorer='sparse_dot',
                max_df_ratio=args.max_df_ratio,
                domain_macro_allowlist=True,
            ),
            ProfileSpec(
                name='M316-C_old_fallback_union',
                group='C',
                scorer='sparse_dot',
                max_df_ratio=args.max_df_ratio,
                old_fallback_union=True,
            ),
            ProfileSpec(
                name='M316-C_old_baseline',
                group='C',
                scorer='sparse_dot',
                checkpoint_name='old',
                max_df_ratio=args.max_df_ratio,
            ),
        ],
    )
    profiles.extend(
        [
            ProfileSpec(name='M316-D_sparse_dot', group='D', scorer='sparse_dot', max_df_ratio=args.max_df_ratio),
            ProfileSpec(
                name='M316-D_BM25_plus_sparse_dot',
                group='D',
                scorer='bm25+sparse_dot',
                max_df_ratio=args.max_df_ratio,
            ),
            ProfileSpec(
                name='M316-D_head_prune_1pct',
                group='D',
                scorer='latent_bm25',
                max_df_ratio=None,
                latent_tf_transform='raw',
                latent_query_transform='raw',
                head_prune_frac=0.01,
            ),
            ProfileSpec(
                name='M316-D_domain_fallback',
                group='D',
                scorer='domain_fallback',
                max_df_ratio=args.max_df_ratio,
                domain_macro_allowlist=True,
            ),
        ],
    )
    for transform in SCORER_TRANSFORMS:
        profiles.extend(
            [
                ProfileSpec(
                    name=f'M316-D_latent_BM25_{transform}',
                    group='D',
                    scorer='latent_bm25',
                    max_df_ratio=args.max_df_ratio,
                    latent_tf_transform=transform,
                    latent_query_transform=transform,
                ),
                ProfileSpec(
                    name=f'M316-D_BM25_plus_latent_BM25_{transform}',
                    group='D',
                    scorer='bm25+latent_bm25',
                    max_df_ratio=args.max_df_ratio,
                    latent_tf_transform=transform,
                    latent_query_transform=transform,
                ),
            ],
        )
    groups = selected_groups(args)
    return [profile for profile in profiles if profile.group in groups]


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def check_inputs(args: argparse.Namespace) -> dict[str, Any]:
    datasets = dataset_names(args)
    checks: dict[str, Any] = {
        'new_checkpoint': {'path': str(args.new_checkpoint), 'exists': args.new_checkpoint.exists()},
        'old_checkpoint': {'path': str(args.old_checkpoint), 'exists': args.old_checkpoint.exists()},
        'corpus_base': {'path': str(args.corpus_base), 'exists': args.corpus_base.exists()},
        'datasets': {},
    }
    for name in datasets:
        root = args.corpus_base / name
        checks['datasets'][name] = {
            'root': str(root),
            'exists': root.exists(),
            'documents_jsonl': (root / 'documents.jsonl').exists(),
            'queries_jsonl': (root / 'queries.jsonl').exists(),
            'quality_qrels_json': (root / 'quality_qrels.json').exists(),
        }
    try:
        import diffsae  # noqa: F401

        checks['diffsae_importable'] = True
    except Exception as exc:  # noqa: BLE001
        checks['diffsae_importable'] = False
        checks['diffsae_import_error'] = f'{type(exc).__name__}: {exc}'
    return checks


def load_dataset(corpus_root: Path) -> dict[str, Any]:
    qrels = json.loads((corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(corpus_root / 'queries.jsonl')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    valid = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    return {
        'doc_ids': doc_ids,
        'doc_texts': doc_texts,
        'doc_embeddings': doc_embeddings,
        'query_ids': [query_ids[index] for index in valid],
        'query_texts': [query_texts[index] for index in valid],
        'query_embeddings': query_embeddings[valid],
        'relevant': [relevant[index] & embed_doc_set for index in valid],
    }


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(vector.indices.tolist(), vector.values.tolist())
    }


def shared_pair_stats(
    query_vector: Any,
    doc_vector: Any,
    *,
    idf: dict[int, float],
    macro_atoms: set[int],
) -> dict[str, float]:
    query = sparse_to_dict(query_vector)
    doc = sparse_to_dict(doc_vector)
    if len(query) > len(doc):
        query, doc = doc, query
    count = 0
    score_sum = 0.0
    idf_weighted_sum = 0.0
    macro_count = 0
    top_atoms: list[tuple[int, float]] = []
    for atom, query_value in query.items():
        doc_value = doc.get(atom)
        if doc_value is None:
            continue
        contribution = float(query_value) * float(doc_value)
        count += 1
        score_sum += contribution
        idf_weighted_sum += contribution * float(idf.get(atom, 0.0))
        if atom in macro_atoms:
            macro_count += 1
        top_atoms.append((atom, abs(contribution)))
    top_atoms.sort(key=lambda item: (-item[1], item[0]))
    return {
        'shared_atom_count': float(count),
        'shared_atom_score_sum': float(score_sum),
        'shared_atom_idf_weighted_sum': float(idf_weighted_sum),
        'shared_macro_atom_count': float(macro_count),
        'shared_micro_atom_count': float(count - macro_count),
        'top_atoms': top_atoms[:10],
    }


def average(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def shared_decomposition(
    *,
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
    query_vectors: Sequence[Any],
    doc_vectors_by_id: dict[str, Any],
    idf: dict[int, float],
    macro_atoms: set[int],
    negative_depth: int,
) -> dict[str, Any]:
    positive_counts: list[float] = []
    positive_scores: list[float] = []
    positive_idf_scores: list[float] = []
    positive_macro_counts: list[float] = []
    positive_micro_counts: list[float] = []
    negative_counts: list[float] = []
    negative_scores: list[float] = []
    top_positive_atoms: Counter[int] = Counter()

    for ranking, rel, query_vector in zip(rankings, relevant, query_vectors):
        for doc_id in rel:
            doc_vector = doc_vectors_by_id.get(doc_id)
            if doc_vector is None:
                continue
            stats = shared_pair_stats(
                query_vector,
                doc_vector,
                idf=idf,
                macro_atoms=macro_atoms,
            )
            positive_counts.append(stats['shared_atom_count'])
            positive_scores.append(stats['shared_atom_score_sum'])
            positive_idf_scores.append(stats['shared_atom_idf_weighted_sum'])
            positive_macro_counts.append(stats['shared_macro_atom_count'])
            positive_micro_counts.append(stats['shared_micro_atom_count'])
            for atom, _score in stats['top_atoms']:
                top_positive_atoms[int(atom)] += 1
        negative_seen = 0
        for doc_id, _score in ranking:
            if doc_id in rel:
                continue
            doc_vector = doc_vectors_by_id.get(doc_id)
            if doc_vector is None:
                continue
            stats = shared_pair_stats(
                query_vector,
                doc_vector,
                idf=idf,
                macro_atoms=macro_atoms,
            )
            negative_counts.append(stats['shared_atom_count'])
            negative_scores.append(stats['shared_atom_score_sum'])
            negative_seen += 1
            if negative_seen >= negative_depth:
                break

    return {
        'positive_shared_atom_count': average(positive_counts),
        'positive_shared_atom_score_sum': average(positive_scores),
        'positive_shared_atom_idf_weighted_sum': average(positive_idf_scores),
        'positive_shared_macro_atom_count': average(positive_macro_counts),
        'positive_shared_micro_atom_count': average(positive_micro_counts),
        'negative_shared_atom_count': average(negative_counts),
        'negative_shared_atom_score_sum': average(negative_scores),
        'positive_pair_count': len(positive_counts),
        'negative_pair_count': len(negative_counts),
        'positive_top_contributing_atoms': [
            {'atom': atom, 'pair_top10_count': count}
            for atom, count in top_positive_atoms.most_common(20)
        ],
    }


def build_idf(doc_df: Counter[int], *, doc_count: int) -> dict[int, float]:
    return {
        int(atom): float(math.log1p((doc_count - count + 0.5) / max(1.0e-9, count + 0.5)))
        for atom, count in doc_df.items()
    }


def atom_set_by_df_ratio(
    doc_df: Counter[int],
    *,
    doc_count: int,
    max_df_ratio: float | None,
) -> set[int] | None:
    if max_df_ratio is None or max_df_ratio >= 1.0:
        return None
    threshold = int(max_df_ratio * max(1, doc_count))
    return {atom for atom, count in doc_df.items() if count <= threshold}


def head_pruned_allowed(
    doc_df: Counter[int],
    *,
    doc_count: int,
    feature_count: int,
    prune_frac: float,
) -> tuple[set[int], list[int]]:
    remove_count = max(1, int(math.ceil(feature_count * prune_frac)))
    ordered = sorted(range(feature_count), key=lambda atom: (-doc_df.get(atom, 0), atom))
    removed = set(ordered[:remove_count])
    return ({atom for atom in range(feature_count) if atom not in removed}, ordered[:remove_count])


def domain_macro_allowlist(
    query_vectors: Sequence[Any],
    doc_df: Counter[int],
    *,
    doc_count: int,
    low_df_allowed: set[int] | None,
    macro_df_ratio: float,
    max_atoms: int,
    min_query_ratio: float,
) -> set[int] | None:
    if low_df_allowed is None:
        low_df_allowed = set(doc_df)
    threshold = int(macro_df_ratio * max(1, doc_count))
    query_presence: Counter[int] = Counter()
    query_mass: Counter[int] = Counter()
    for vector in query_vectors:
        seen = set()
        for atom_value, value in zip(vector.indices.tolist(), vector.values.tolist()):
            atom = int(atom_value)
            seen.add(atom)
            query_mass[atom] += abs(float(value))
        query_presence.update(seen)
    min_queries = max(1, int(math.ceil(min_query_ratio * max(1, len(query_vectors)))))
    candidates = [
        atom for atom, count in doc_df.items()
        if count > threshold and query_presence.get(atom, 0) >= min_queries
    ]
    candidates.sort(key=lambda atom: (-query_mass.get(atom, 0.0), -doc_df.get(atom, 0), atom))
    return set(low_df_allowed) | set(candidates[:max_atoms])


def filter_vectors(vectors: Sequence[Any], *, active_k: int, allowed: set[int] | None) -> list[Any]:
    return clip_sparse_vectors(vectors, active_k=active_k, allowed=allowed)


def profile_rankings(
    *,
    profile: ProfileSpec,
    doc_vectors: Sequence[Any],
    query_vectors: Sequence[Any],
    doc_ids: Sequence[str],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    args: argparse.Namespace,
    doc_df: Counter[int],
    feature_count: int,
    domain_allowed: set[int] | None,
) -> tuple[list[list[tuple[str, float]]], dict[str, Any]]:
    from diffsae import SparseDotConfig

    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    allowed = atom_set_by_df_ratio(
        doc_df,
        doc_count=len(doc_vectors),
        max_df_ratio=profile.max_df_ratio,
    )
    removed_head_atoms: list[int] = []
    if profile.head_prune_frac > 0.0:
        allowed, removed_head_atoms = head_pruned_allowed(
            doc_df,
            doc_count=len(doc_vectors),
            feature_count=feature_count,
            prune_frac=profile.head_prune_frac,
        )
    if profile.domain_macro_allowlist:
        allowed = domain_allowed

    doc_allowed = allowed if profile.head_prune_frac > 0.0 else None
    clipped_docs = filter_vectors(doc_vectors, active_k=profile.doc_active_k, allowed=doc_allowed)
    clipped_queries = filter_vectors(query_vectors, active_k=profile.query_active_k, allowed=allowed)

    if profile.scorer in {'sparse_dot', 'bm25+sparse_dot', 'domain_fallback'}:
        sparse_index, backend_name = build_sparse_index(
            backend=args.sparse_index_backend,
            vectors=clipped_docs,
            scoring=scoring,
            doc_ids=doc_ids,
        )
        sparse_rankings, sparse_stats = search_sparse_index(
            sparse_index=sparse_index,
            backend_name=backend_name,
            query_vectors=clipped_queries,
            top_k=args.top_k,
            batch_size=args.sparse_search_batch_size,
        )
        if profile.scorer == 'sparse_dot':
            return sparse_rankings, {
                'backend': backend_name,
                'sparse': average_stat_rows(sparse_stats),
                'removed_head_atoms_top20': removed_head_atoms[:20],
            }
        fused = [
            minmax_bm25_sae_fusion(
                sparse_ranking,
                bm25_ranking,
                weight_sae=1.0,
                weight_bm25=1.0,
                mode='additive',
                top_k=args.top_k,
            )
            for sparse_ranking, bm25_ranking in zip(sparse_rankings, bm25_rankings)
        ]
        if profile.scorer == 'domain_fallback':
            fused = [
                rrf_fusion([bm25_ranking, sparse_ranking], top_k=args.top_k, rrf_k=60.0)
                for bm25_ranking, sparse_ranking in zip(bm25_rankings, sparse_rankings)
            ]
        return fused, {
            'backend': backend_name,
            'sparse': average_stat_rows(sparse_stats),
            'fusion': 'minmax additive' if profile.scorer != 'domain_fallback' else 'RRF BM25 + domain macro sparse profile',
            'removed_head_atoms_top20': removed_head_atoms[:20],
        }

    if profile.scorer in {'latent_bm25', 'bm25+latent_bm25'}:
        latent_index = build_latent_bm25_index(
            clipped_docs,
            doc_ids=doc_ids,
            tf_transform=profile.latent_tf_transform,
            length_mode=args.latent_bm25_length_mode,
            k1=args.latent_bm25_k1,
            b=args.latent_bm25_b,
            idf_gamma=args.latent_bm25_idf_gamma,
        )
        latent_rankings, latent_stats = search_latent_bm25(
            latent_index,
            clipped_queries,
            top_k=args.top_k,
            query_transform=profile.latent_query_transform,
        )
        if profile.scorer == 'latent_bm25':
            return latent_rankings, {
                'latent_bm25': average_stat_rows(latent_stats),
                'latent_index_atoms': len(latent_index.postings),
                'removed_head_atoms_top20': removed_head_atoms[:20],
            }
        fused = [
            minmax_bm25_sae_fusion(
                latent_ranking,
                bm25_ranking,
                weight_sae=1.0,
                weight_bm25=1.0,
                mode='additive',
                top_k=args.top_k,
            )
            for bm25_ranking, latent_ranking in zip(bm25_rankings, latent_rankings)
        ]
        return fused, {
            'latent_bm25': average_stat_rows(latent_stats),
            'latent_index_atoms': len(latent_index.postings),
            'fusion': 'minmax additive',
            'removed_head_atoms_top20': removed_head_atoms[:20],
        }
    raise ValueError(f'unsupported scorer: {profile.scorer}')


def average_stat_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: average([float(row.get(key, 0.0)) for row in rows])
        for key in keys
    }


def encode_checkpoint_vectors(
    *,
    checkpoint: Path,
    dataset: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[Any], list[Any]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever(checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        dataset['doc_embeddings'],
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        dataset['query_embeddings'],
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    return list(doc_vectors), list(query_vectors)


def evaluate_profile(
    *,
    profile: ProfileSpec,
    dataset_name: str,
    dataset: dict[str, Any],
    checkpoint_vectors: dict[str, tuple[list[Any], list[Any]]],
    checkpoint_paths: dict[str, Path],
    feature_counts: dict[str, int],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_vectors, query_vectors = checkpoint_vectors[profile.checkpoint_name]
    doc_df = sparse_df_counter(filter_vectors(doc_vectors, active_k=profile.doc_active_k, allowed=None))
    idf = build_idf(doc_df, doc_count=len(doc_vectors))
    macro_threshold = int(args.macro_df_ratio * max(1, len(doc_vectors)))
    macro_atoms = {atom for atom, count in doc_df.items() if count > macro_threshold}
    low_df_allowed = atom_set_by_df_ratio(
        doc_df,
        doc_count=len(doc_vectors),
        max_df_ratio=args.max_df_ratio,
    )
    domain_allowed = domain_macro_allowlist(
        query_vectors,
        doc_df,
        doc_count=len(doc_vectors),
        low_df_allowed=low_df_allowed,
        macro_df_ratio=args.macro_df_ratio,
        max_atoms=args.domain_macro_max_atoms,
        min_query_ratio=args.domain_macro_min_query_ratio,
    )

    rankings, diagnostics = profile_rankings(
        profile=profile,
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        doc_ids=dataset['doc_ids'],
        bm25_rankings=bm25_rankings,
        args=args,
        doc_df=doc_df,
        feature_count=feature_counts[profile.checkpoint_name],
        domain_allowed=domain_allowed,
    )
    if profile.old_fallback_union:
        old_profile = ProfileSpec(
            name='old_fallback_component',
            group=profile.group,
            scorer='sparse_dot',
            checkpoint_name='old',
            query_active_k=profile.query_active_k,
            doc_active_k=profile.doc_active_k,
            max_df_ratio=profile.max_df_ratio,
        )
        old_rankings, old_diagnostics = profile_rankings(
            profile=old_profile,
            doc_vectors=checkpoint_vectors['old'][0],
            query_vectors=checkpoint_vectors['old'][1],
            doc_ids=dataset['doc_ids'],
            bm25_rankings=bm25_rankings,
            args=args,
            doc_df=sparse_df_counter(filter_vectors(checkpoint_vectors['old'][0], active_k=profile.doc_active_k, allowed=None)),
            feature_count=feature_counts['old'],
            domain_allowed=None,
        )
        rankings = [
            rrf_fusion([new_row, old_row], top_k=args.top_k, rrf_k=60.0)
            for new_row, old_row in zip(rankings, old_rankings)
        ]
        diagnostics['old_fallback_component'] = old_diagnostics
        diagnostics['fusion'] = 'RRF new current sparse-dot + old current sparse-dot'

    allowed_for_query_mass = atom_set_by_df_ratio(
        doc_df,
        doc_count=len(doc_vectors),
        max_df_ratio=args.max_df_ratio,
    )
    clipped_queries_for_shared = filter_vectors(
        query_vectors,
        active_k=profile.query_active_k,
        allowed=allowed_for_query_mass if profile.max_df_ratio is not None else None,
    )
    clipped_docs_for_shared = filter_vectors(doc_vectors, active_k=profile.doc_active_k, allowed=None)
    shared = shared_decomposition(
        rankings=rankings,
        relevant=dataset['relevant'],
        query_vectors=clipped_queries_for_shared,
        doc_vectors_by_id=dict(zip(dataset['doc_ids'], clipped_docs_for_shared)),
        idf=idf,
        macro_atoms=macro_atoms,
        negative_depth=args.negative_depth,
    )
    metrics = {
        'dataset': dataset_name,
        'checkpoint_name': profile.checkpoint_name,
        'checkpoint': str(checkpoint_paths[profile.checkpoint_name]),
        'profile': profile.name,
        'profile_group': profile.group,
        'scorer': profile.scorer,
        'query_active_k': profile.query_active_k,
        'doc_active_k': profile.doc_active_k,
        'max_df_ratio': profile.max_df_ratio,
        'macro_df_ratio': args.macro_df_ratio,
        'documents': len(dataset['doc_ids']),
        'queries': len(dataset['query_ids']),
        'recall@100': ranking_recall(rankings, dataset['relevant'], k=100),
        'recall@1000': ranking_recall(rankings, dataset['relevant'], k=1000),
        'first_positive@20': first_positive_at(rankings, dataset['relevant'], k=20),
        'first_positive@100': first_positive_at(rankings, dataset['relevant'], k=100),
        'query_high_df_mass': query_high_df_mass(
            query_vectors=filter_vectors(query_vectors, active_k=profile.query_active_k, allowed=None),
            doc_df=doc_df,
            max_df_threshold=int(args.max_df_ratio * max(1, len(doc_vectors))),
        ),
        'doc_macro_atom_count': len(macro_atoms),
        'domain_macro_allowlist_atoms': len(domain_allowed or []),
        **shared,
        'rank_metrics': evaluate_rankings(rankings, dataset['relevant']),
        'diagnostics': diagnostics,
    }
    if args.write_rankings:
        metrics['rankings'] = [
            {
                'query_id': query_id,
                'relevant': sorted(rel),
                'ranking': ranking,
            }
            for query_id, rel, ranking in zip(dataset['query_ids'], dataset['relevant'], rankings)
        ]
    return metrics


def run_dataset(
    *,
    dataset_name: str,
    corpus_root: Path,
    profiles: Sequence[ProfileSpec],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    log(f'loading dataset {dataset_name}: {corpus_root}')
    dataset = load_dataset(corpus_root)
    checkpoints = checkpoint_specs(args)
    checkpoint_paths = {name: spec.path for name, spec in checkpoints.items()}
    feature_counts = {
        name: checkpoint_feature_count(spec.path)
        for name, spec in checkpoints.items()
    }

    checkpoint_vectors: dict[str, tuple[list[Any], list[Any]]] = {}
    needed_checkpoints = {profile.checkpoint_name for profile in profiles}
    if any(profile.old_fallback_union for profile in profiles):
        needed_checkpoints.add('old')
    for checkpoint_name in sorted(needed_checkpoints):
        log(f'encoding {dataset_name} checkpoint={checkpoint_name}')
        checkpoint_vectors[checkpoint_name] = encode_checkpoint_vectors(
            checkpoint=checkpoints[checkpoint_name].path,
            dataset=dataset,
            args=args,
            device=device,
        )

    bm25 = load_or_build_bm25(
        cache_path=args.output_dir / 'cache' / f'{dataset_name}_bm25.pkl',
        doc_ids=dataset['doc_ids'],
        doc_texts=dataset['doc_texts'],
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    bm25_rankings = []
    for index, text in enumerate(dataset['query_texts'], start=1):
        if index % 100 == 0:
            log(f'{dataset_name} BM25 queries={index}/{len(dataset["query_texts"])}')
        ranking, _stats = bm25.search(text, top_k=args.top_k)
        bm25_rankings.append(ranking)

    per_profile: dict[str, Any] = {}
    for profile in profiles:
        log(f'evaluating {dataset_name} {profile.name}')
        per_profile[profile.name] = evaluate_profile(
            profile=profile,
            dataset_name=dataset_name,
            dataset=dataset,
            checkpoint_vectors=checkpoint_vectors,
            checkpoint_paths=checkpoint_paths,
            feature_counts=feature_counts,
            bm25_rankings=bm25_rankings,
            args=args,
        )
    return {
        'dataset': dataset_name,
        'corpus_root': str(corpus_root),
        'profiles': per_profile,
    }


def macro_by_profile(per_dataset: dict[str, Any]) -> dict[str, Any]:
    by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dataset_row in per_dataset.values():
        for profile_name, row in dataset_row['profiles'].items():
            numeric_row = {
                key: value
                for key, value in row.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            numeric_row['profile'] = profile_name
            by_profile[profile_name].append(numeric_row)
    return {
        profile_name: macro_average(rows)
        for profile_name, rows in sorted(by_profile.items())
    }


def render_markdown(payload: dict[str, Any]) -> str:
    fields = [
        'recall@100',
        'recall@1000',
        'first_positive@20',
        'first_positive@100',
        'positive_shared_atom_count',
        'positive_shared_atom_score_sum',
        'positive_shared_atom_idf_weighted_sum',
        'positive_shared_macro_atom_count',
        'positive_shared_micro_atom_count',
        'negative_shared_atom_count',
        'negative_shared_atom_score_sum',
        'query_high_df_mass',
    ]

    def fmt(value: Any) -> str:
        if value is None:
            return 'null'
        if isinstance(value, float):
            return f'{value:.6g}'
        return str(value)

    lines = [
        '# M316 Q1 Diagnostics',
        '',
        '## Macro By Profile',
        '',
        '| profile | ' + ' | '.join(fields) + ' |',
        '| --- | ' + ' | '.join(['---:'] * len(fields)) + ' |',
    ]
    for profile_name, row in payload['macro_by_profile'].items():
        lines.append('| ' + ' | '.join([profile_name, *[fmt(row.get(field)) for field in fields]]) + ' |')
    lines.extend(['', '## Notes', ''])
    for key, value in payload['field_definitions'].items():
        lines.append(f'- `{key}`: {value}')
    lines.append('')
    return '\n'.join(lines)


def field_definitions() -> dict[str, str]:
    return {
        'positive_shared_atom_count': 'Mean shared atom count over query-positive document pairs.',
        'positive_shared_atom_score_sum': 'Mean sparse dot contribution sum over query-positive document pairs.',
        'positive_shared_atom_idf_weighted_sum': 'Mean positive shared contribution weighted by latent document IDF.',
        'positive_shared_macro_atom_count': 'Mean positive shared atoms whose document DF ratio exceeds macro_df_ratio.',
        'positive_shared_micro_atom_count': 'Mean positive shared atoms not classified as macro atoms.',
        'negative_shared_atom_count': 'Mean shared atom count over top non-relevant ranked documents up to negative_depth.',
        'negative_shared_atom_score_sum': 'Mean sparse dot contribution sum over top non-relevant ranked documents up to negative_depth.',
        'query_high_df_mass': 'Share of unclipped query activation mass on atoms whose document DF ratio exceeds max_df_ratio.',
        'domain_macro_allowlist': 'Approximation: keeps low-DF atoms and restores up to domain_macro_max_atoms high-DF atoms selected by query mass and query coverage within each dataset.',
        'old_fallback_union': 'Approximation for old high-DF fallback: RRF union of new current sparse-dot ranking and old current sparse-dot ranking; it does not map old atom ids into the new vocabulary.',
        'domain_fallback': 'Approximation: RRF fusion of BM25 and the domain_macro_allowlist sparse-dot profile.',
        'head_prune_1pct': 'Removes the top 1% atom ids by document DF from latent-BM25 raw scoring.',
    }


def main() -> int:
    args = parse_args()
    profiles = build_profiles(args)
    if args.list_profiles:
        print(json.dumps([jsonable(profile.__dict__) for profile in profiles], indent=2, sort_keys=True))
        return 0

    input_checks = check_inputs(args)
    if args.dry_run:
        payload = {
            'config': jsonable(vars(args)),
            'input_checks': input_checks,
            'profiles': [jsonable(profile.__dict__) for profile in profiles],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_torch_device(args.device)
    used_keys: set[str] = set()
    per_dataset: dict[str, Any] = {}
    for name in dataset_names(args):
        root = args.corpus_base / name
        key = stable_dataset_key(root, used_keys)
        per_dataset[key] = run_dataset(
            dataset_name=name,
            corpus_root=root,
            profiles=profiles,
            args=args,
            device=device,
        )

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': jsonable(vars(args)),
        'input_checks': input_checks,
        'field_definitions': field_definitions(),
        'profiles': [jsonable(profile.__dict__) for profile in profiles],
        'per_dataset': per_dataset,
        'macro_by_profile': macro_by_profile(per_dataset),
    }
    output_json = args.output_dir / 'm316_q1_diagnostics.json'
    output_md = args.output_dir / 'm316_q1_diagnostics.md'
    write_json(output_json, payload)
    output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
