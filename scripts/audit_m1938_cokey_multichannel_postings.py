#!/usr/bin/env python3
"""Measure exact-score co-key compression for lexical and semantic postings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1934_fixed_budget_transfer import (  # noqa: E402
    load_transfer_surface,
)
from audit_m1935_incremental_tail_attribution import (  # noqa: E402
    prepare_tail_surface,
)
from audit_m1936_semantic_tail_provenance import (  # noqa: E402
    parse_datasets,
)


DEFAULT_DATASETS = ('scidocs',)
BOUNDARY_PREFIXES = ('Ġ', '▁')


@dataclass(frozen=True)
class MappingAudit:
    semantic_to_lexical: np.ndarray
    stats: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--lexical-root', type=Path, required=True)
    parser.add_argument('--tokenizer-path', type=Path, required=True)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def decoded_term(tokenizer: Any, token_id: int) -> str | None:
    value = tokenizer.decode(
        [token_id],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip().lower()
    if not value or any(character.isspace() for character in value):
        return None
    if not value.isprintable():
        return None
    return value


def safe_semantic_mapping(
    tokenizer: Any,
    lexical_tokens: Sequence[str],
) -> MappingAudit:
    lexical_lookup = {
        token: index
        for index, token in enumerate(lexical_tokens)
    }
    candidates: dict[int, list[tuple[bool, int]]] = defaultdict(list)
    special_ids = frozenset(int(value) for value in tokenizer.all_special_ids)
    decoded_single_tokens = 0
    reencoded_single_tokens = 0
    for token_id in range(int(tokenizer.vocab_size)):
        if token_id in special_ids:
            continue
        term = decoded_term(tokenizer, token_id)
        if term is None:
            continue
        lexical_id = lexical_lookup.get(term)
        if lexical_id is None:
            continue
        decoded_single_tokens += 1
        raw_token = str(tokenizer.convert_ids_to_tokens(token_id))
        boundary = raw_token.startswith(BOUNDARY_PREFIXES)
        source = f' {term}' if raw_token.startswith('Ġ') else term
        encoded = tokenizer.encode(source, add_special_tokens=False)
        if encoded != [token_id]:
            continue
        reencoded_single_tokens += 1
        candidates[lexical_id].append((boundary, token_id))

    mapping = np.full(int(tokenizer.vocab_size), -1, dtype=np.int32)
    collisions = 0
    mapped = 0
    for lexical_id, values in candidates.items():
        boundary_values = [
            token_id
            for boundary, token_id in values
            if boundary
        ]
        if len(boundary_values) == 1:
            selected = boundary_values[0]
        elif not boundary_values and len(values) == 1:
            selected = values[0][1]
        else:
            collisions += 1
            continue
        mapping[selected] = lexical_id
        mapped += 1
    return MappingAudit(
        semantic_to_lexical=mapping,
        stats={
            'ambiguous_lexical_tokens': collisions,
            'decoded_native_token_matches': decoded_single_tokens,
            'mapped_semantic_dimensions': mapped,
            'reencoded_single_token_matches': reencoded_single_tokens,
        },
    )


def document_overlap(
    lexical_documents: sparse.csr_matrix,
    semantic_documents: sparse.csr_matrix,
    semantic_to_lexical: np.ndarray,
) -> tuple[int, np.ndarray, int]:
    lexical_documents = lexical_documents.tocsr()
    semantic_documents = semantic_documents.tocsr()
    if lexical_documents.shape[0] != semantic_documents.shape[0]:
        raise ValueError('lexical and semantic document counts differ')
    overlap_by_semantic = np.zeros(
        semantic_documents.shape[1],
        dtype=np.int64,
    )
    mapped_postings = 0
    overlap = 0
    for row_index in range(semantic_documents.shape[0]):
        lex_start = lexical_documents.indptr[row_index]
        lex_end = lexical_documents.indptr[row_index + 1]
        lex_indices = lexical_documents.indices[lex_start:lex_end]
        sem_start = semantic_documents.indptr[row_index]
        sem_end = semantic_documents.indptr[row_index + 1]
        sem_indices = semantic_documents.indices[sem_start:sem_end]
        mapped = semantic_to_lexical[sem_indices]
        valid = mapped >= 0
        mapped_postings += int(np.count_nonzero(valid))
        if not bool(valid.any()):
            continue
        valid_semantic = sem_indices[valid]
        shared = np.isin(
            mapped[valid],
            lex_indices,
            assume_unique=True,
        )
        shared_semantic = valid_semantic[shared]
        overlap += int(shared_semantic.size)
        np.add.at(overlap_by_semantic, shared_semantic, 1)
    return overlap, overlap_by_semantic, mapped_postings


def query_touch_cost(
    *,
    lexical_documents: sparse.csr_matrix,
    lexical_queries: sparse.csr_matrix,
    semantic_documents: sparse.csr_matrix,
    semantic_queries: sparse.csr_matrix,
    semantic_to_lexical: np.ndarray,
    overlap_by_semantic: np.ndarray,
) -> dict[str, float]:
    lexical_df = np.diff(lexical_documents.tocsc().indptr).astype(np.int64)
    semantic_df = np.diff(semantic_documents.tocsc().indptr).astype(np.int64)
    lexical_to_semantic = np.full(lexical_df.size, -1, dtype=np.int32)
    mapped_semantic = np.flatnonzero(semantic_to_lexical >= 0)
    lexical_to_semantic[
        semantic_to_lexical[mapped_semantic]
    ] = mapped_semantic
    channel_aware: list[float] = []
    current: list[float] = []
    naive_union: list[float] = []
    for row_index in range(semantic_queries.shape[0]):
        lex_start = lexical_queries.indptr[row_index]
        lex_end = lexical_queries.indptr[row_index + 1]
        lex_indices = lexical_queries.indices[lex_start:lex_end]
        sem_start = semantic_queries.indptr[row_index]
        sem_end = semantic_queries.indptr[row_index + 1]
        sem_indices = semantic_queries.indices[sem_start:sem_end]
        base = float(
            lexical_df[lex_indices].sum()
            + semantic_df[sem_indices].sum()
        )
        mapped = semantic_to_lexical[sem_indices]
        valid = mapped >= 0
        both = np.zeros(sem_indices.size, dtype=np.bool_)
        if bool(valid.any()):
            both[valid] = np.isin(
                mapped[valid],
                lex_indices,
                assume_unique=True,
            )
        saving = float(overlap_by_semantic[sem_indices[both]].sum())
        aware = base - saving

        extra = 0.0
        for sem_id, lex_id, shared in zip(
            sem_indices[valid],
            mapped[valid],
            both[valid],
            strict=True,
        ):
            if shared:
                continue
            if np.isin(lex_id, lex_indices):
                continue
            extra += float(lexical_df[lex_id])
        active_semantic = set(int(value) for value in sem_indices)
        for lex_id in lex_indices:
            sem_id = int(lexical_to_semantic[lex_id])
            if sem_id < 0 or sem_id in active_semantic:
                continue
            extra += float(semantic_df[sem_id])
        current.append(base)
        channel_aware.append(aware)
        naive_union.append(aware + extra)
    current_array = np.asarray(current)
    aware_array = np.asarray(channel_aware)
    naive_array = np.asarray(naive_union)
    return {
        'channel_aware_mean': float(aware_array.mean()),
        'channel_aware_p95': float(np.percentile(aware_array, 95)),
        'current_disjoint_mean': float(current_array.mean()),
        'current_disjoint_p95': float(np.percentile(current_array, 95)),
        'naive_union_mean': float(naive_array.mean()),
        'naive_union_p95': float(np.percentile(naive_array, 95)),
    }


def surface_cost(
    *,
    lexical_documents: sparse.csr_matrix,
    lexical_queries: sparse.csr_matrix,
    semantic_documents: sparse.csr_matrix,
    semantic_queries: sparse.csr_matrix,
    mapping: MappingAudit,
) -> dict[str, Any]:
    overlap, overlap_by_semantic, mapped_postings = document_overlap(
        lexical_documents,
        semantic_documents,
        mapping.semantic_to_lexical,
    )
    disjoint_entries = lexical_documents.nnz + semantic_documents.nnz
    co_key_entries = disjoint_entries - overlap
    return {
        'channel_values': int(disjoint_entries),
        'co_key_physical_entries': int(co_key_entries),
        'document_overlap_entries': int(overlap),
        'entry_reduction_fraction': overlap / disjoint_entries,
        'lexical_postings': int(lexical_documents.nnz),
        'mapped_semantic_posting_fraction': (
            mapped_postings / semantic_documents.nnz
            if semantic_documents.nnz
            else 0.0
        ),
        'mapped_semantic_postings': int(mapped_postings),
        'semantic_postings': int(semantic_documents.nnz),
        'touches': query_touch_cost(
            lexical_documents=lexical_documents,
            lexical_queries=lexical_queries,
            semantic_documents=semantic_documents,
            semantic_queries=semantic_queries,
            semantic_to_lexical=mapping.semantic_to_lexical,
            overlap_by_semantic=overlap_by_semantic,
        ),
    }


def assess_dataset(routes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline = routes['b1']
    candidate = routes['nested_b1.125']
    entries_safe = bool(
        candidate['co_key_physical_entries']
        <= baseline['channel_values']
    )
    touches_safe = bool(
        candidate['touches']['channel_aware_mean']
        <= baseline['touches']['current_disjoint_mean']
    )
    mapping_visible = bool(
        candidate['mapped_semantic_posting_fraction'] >= 0.01
    )
    return {
        'entries_safe': entries_safe,
        'mapping_visible': mapping_visible,
        'passed': bool(entries_safe and touches_safe and mapping_visible),
        'touches_safe': touches_safe,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M1938 Co-Keyed Multi-Channel Posting Oracle',
        '',
        f"Decision: `{payload['decision']}`",
        '',
        '| Dataset | Budget | Disjoint entries | Co-key entries | Reduction | '
        'Disjoint touches | Channel-aware touches | Naive-union touches |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, value in payload['datasets'].items():
        for route, cost in value['routes'].items():
            touches = cost['touches']
            lines.append(
                f"| {dataset} | {route} | {cost['channel_values']:,} | "
                f"{cost['co_key_physical_entries']:,} | "
                f"{cost['entry_reduction_fraction']:.2%} | "
                f"{touches['current_disjoint_mean']:.0f} | "
                f"{touches['channel_aware_mean']:.0f} | "
                f"{touches['naive_union_mean']:.0f} |"
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_datasets(args.datasets)
    if args.candidate_k != 1000:
        raise ValueError('M1938 candidate-k is locked to 1000')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
        use_fast=True,
    )
    output: dict[str, Any] = {}
    all_passed = True
    for dataset in datasets:
        surface = load_transfer_surface(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            candidate_k=args.candidate_k,
        )
        lexical_tokens = json.loads(
            (
                args.lexical_root
                / dataset
                / f'{dataset}.lexical.tokens.json'
            ).read_text(encoding='utf-8')
        )
        mapping = safe_semantic_mapping(tokenizer, lexical_tokens)
        tail = prepare_tail_surface(surface)
        routes = {
            'b1': surface_cost(
                lexical_documents=surface.lexical_documents,
                lexical_queries=surface.lexical_queries,
                semantic_documents=tail.baseline,
                semantic_queries=surface.semantic_queries,
                mapping=mapping,
            ),
            'nested_b1.125': surface_cost(
                lexical_documents=surface.lexical_documents,
                lexical_queries=surface.lexical_queries,
                semantic_documents=tail.candidate,
                semantic_queries=surface.semantic_queries,
                mapping=mapping,
            ),
        }
        assessment = assess_dataset(routes)
        all_passed = bool(all_passed and assessment['passed'])
        output[dataset] = {
            'assessment': assessment,
            'mapping': mapping.stats,
            'routes': routes,
        }
    if all_passed and len(datasets) == 1:
        decision = 'authorize_three_row_cokey_oracle'
    elif all_passed and len(datasets) >= 3:
        decision = 'authorize_engine_prototype'
    else:
        decision = 'close_conservative_cokey_oracle'
    payload = {
        'contract': {
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'mapping': 'collision_free_standalone_token_v1',
            'score_equivalence': 'separate_payload_channels',
        },
        'datasets': output,
        'decision': decision,
        'schema': 'm1938_cokey_multichannel_posting_oracle_v1',
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(f'[m1938] decision={decision}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
