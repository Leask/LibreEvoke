#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Sequence


DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')
DEFAULT_FEATURES = (
    'm6e_sparse_dot',
    'm7f_sparse_dot',
    'm7i_sparse_dot',
    'atom_sparse_dot_max',
    'atom_sparse_dot_mean',
    'atom_lowdf_sparse_dot_max',
    'atom_shared_count_max',
    'atom_shared_jaccard_max',
    'atom_tail_abs_share_max',
    'atom_top1_contrib_share_max',
    'lexical_jaccard',
    'lexical_query_coverage',
)
DEFAULT_KS = (20, 50, 100)
TOKEN_RE = re.compile(r'[a-z0-9]+')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'QA M7 Stage2 B10c control-set evidence/no-harm audit. It encodes '
            'B9 headroom queries plus RRF-hit control queries, then measures '
            'whether lexical/evidence reranking would damage existing RRF hits. '
            'No training is performed.'
        ),
    )
    parser.add_argument('--b9-query-transition-table', type=Path, required=True)
    parser.add_argument(
        '--candidate-root',
        action='append',
        required=True,
        help='Candidate root spec: surface:budget:/path/to/B800/root',
    )
    parser.add_argument(
        '--checkpoint',
        action='append',
        required=True,
        help='Checkpoint spec: profile:/path/to/checkpoint.pt',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--include-headroom', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-hit-control-per-surface', type=int, default=400)
    parser.add_argument('--max-boundary-hit-per-surface', type=int, default=0)
    parser.add_argument('--max-near-miss-per-surface', type=int, default=0)
    parser.add_argument('--max-candidates-per-query', type=int, default=800)
    parser.add_argument('--encode-query-feature-k', type=int, default=192)
    parser.add_argument('--encode-doc-feature-k', type=int, default=384)
    parser.add_argument('--query-batch-size', type=int, default=256)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--df-tail-ratio', type=float, default=0.01)
    parser.add_argument('--df-head-ratio', type=float, default=0.10)
    parser.add_argument('--example-limit', type=int, default=80)
    parser.add_argument('--progress-every-docs', type=int, default=100000)
    return parser.parse_args()


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def parse_optional_int(value: Any) -> int | None:
    if value is None or value == '':
        return None
    return int(float(value))


def parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    return float(value)


def format_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, float):
        return f'{value:.8g}'
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(format_value(row.get(column)) for column in columns) + '\n')


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def stable_hash_mod(text: str, modulo: int = 1_000_000_007) -> int:
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) % modulo
    return value


def sample_rows_stratified(
    rows: Sequence[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row['family']), str(row['query_hash_split']))].append(row)
    for group_rows in groups.values():
        group_rows.sort(key=lambda row: (stable_hash_mod(str(row['query_id'])), str(row['query_id'])))
    selected: list[dict[str, Any]] = []
    group_keys = sorted(groups, key=lambda key: (-len(groups[key]), key))
    while len(selected) < limit:
        changed = False
        for key in group_keys:
            if groups[key]:
                selected.append(groups[key].pop(0))
                changed = True
                if len(selected) >= limit:
                    break
        if not changed:
            break
    return sorted(selected, key=lambda row: (str(row['surface']), str(row['cohort']), str(row['query_id'])))


def query_payload(row: dict[str, str], *, cohort: str) -> dict[str, Any]:
    return {
        'budget': row['budget'],
        'cohort': cohort,
        'family': row['family'],
        'query_hash_split': row.get('query_hash_split') or '',
        'family_balanced_fold5': parse_optional_int(row.get('family_balanced_fold5')),
        'm6e_rank': parse_optional_int(row.get('m6e_rank')),
        'rrf_rank': parse_optional_int(row.get('rrf_rank')),
        'pool_rank': parse_optional_int(row.get('pool_rank')),
    }


def load_selected_queries(
    path: Path,
    *,
    include_headroom: bool,
    max_hit_control_per_surface: int,
    max_boundary_hit_per_surface: int,
    max_near_miss_per_surface: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty B9 query transition table: {path}')
        for row in reader:
            surface = row['surface']
            cats = set((row.get('categories') or '').split(','))
            query_id = row['query_id']
            rrf_rank = parse_optional_int(row.get('rrf_rank'))
            if 'pool_headroom_rrf_miss_100' in cats and include_headroom:
                if row.get('pool_rank'):
                    output[surface][query_id] = query_payload(row, cohort='headroom_rrf_miss100')
                continue
            if rrf_rank is None:
                continue
            if 51 <= rrf_rank <= 100 and row.get('pool_rank'):
                candidates[(surface, 'rrf_boundary_hit_51_100')].append(
                    {'surface': surface, 'query_id': query_id, **query_payload(row, cohort='rrf_boundary_hit_51_100')},
                )
                continue
            if 101 <= rrf_rank <= 200 and row.get('pool_rank'):
                candidates[(surface, 'rrf_near_miss_101_200')].append(
                    {'surface': surface, 'query_id': query_id, **query_payload(row, cohort='rrf_near_miss_101_200')},
                )
                continue
            if rrf_rank <= 100 and row.get('pool_rank'):
                candidates[(surface, 'rrf_hit_control')].append(
                    {'surface': surface, 'query_id': query_id, **query_payload(row, cohort='rrf_hit_control')},
                )
    limits = {
        'rrf_hit_control': max_hit_control_per_surface,
        'rrf_boundary_hit_51_100': max_boundary_hit_per_surface,
        'rrf_near_miss_101_200': max_near_miss_per_surface,
    }
    for (surface, cohort), rows in sorted(candidates.items()):
        for sampled in sample_rows_stratified(rows, limit=int(limits[cohort])):
            query_id = str(sampled.pop('query_id'))
            sampled.pop('surface', None)
            output[surface][query_id] = sampled
    return {surface: dict(rows) for surface, rows in output.items()}


def load_candidate_records(
    *,
    root: Path,
    surface: str,
    budget: str,
    query_info: dict[str, dict[str, Any]],
    max_candidates_per_query: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], set[str], set[str]]:
    records: list[dict[str, Any]] = []
    by_query: dict[str, list[dict[str, Any]]] = {}
    needed_docs: set[str] = set()
    needed_queries: set[str] = set()
    candidate_path = root / 'candidate_rows.jsonl'
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    for row in iter_jsonl(candidate_path):
        query_id = str(row['query_id'])
        info = query_info.get(query_id)
        if info is None:
            continue
        doc_ids = [str(value) for value in row['candidate_doc_ids']]
        labels = [float(value) for value in row.get('labels') or []]
        rrf_scores = [float(value) for value in row.get('bm25_scores') or []]
        best_scores = [float(value) for value in row.get('dense_scores') or []]
        if not (len(doc_ids) == len(labels) == len(rrf_scores) == len(best_scores)):
            raise ValueError(f'candidate row length mismatch: {surface}/{query_id}')
        limit = len(doc_ids)
        if max_candidates_per_query > 0:
            limit = min(limit, max_candidates_per_query)
        order = sorted(range(limit), key=lambda i: (-rrf_scores[i], i))
        rrf_rank_by_index = {index: rank for rank, index in enumerate(order, start=1)}
        query_records: list[dict[str, Any]] = []
        for index in range(limit):
            doc_id = doc_ids[index]
            record = {
                'surface': surface,
                'budget': budget,
                'query_id': query_id,
                'doc_id': doc_id,
                'cohort': info['cohort'],
                'family': info['family'],
                'query_hash_split': info['query_hash_split'],
                'family_balanced_fold5': info['family_balanced_fold5'],
                'candidate_order_rank': index + 1,
                'rrf_rank': rrf_rank_by_index[index],
                'rrf_score': rrf_scores[index],
                'best_profile_score_raw': best_scores[index],
                'label': int(labels[index] > 0.0),
                'query_m6e_rank': info['m6e_rank'],
                'query_rrf_rank': info['rrf_rank'],
                'query_pool_rank': info['pool_rank'],
                'example_top_atoms': {},
            }
            query_records.append(record)
            records.append(record)
            needed_docs.add(doc_id)
        by_query[query_id] = query_records
        needed_queries.add(query_id)
    missing_queries = set(query_info) - set(by_query)
    if missing_queries:
        first = sorted(missing_queries)[0]
        raise KeyError(f'missing candidate rows for {surface}; first missing query: {first}')
    return records, by_query, needed_queries, needed_docs


def load_selected_rows(path: Path, ids: set[str], *, progress_every: int = 0) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    if not ids:
        return output
    scanned = 0
    for row in iter_jsonl(path):
        scanned += 1
        row_id = str(row['id'])
        if row_id in ids:
            output[row_id] = {
                'embedding': row.get('embedding'),
                'text': str(row.get('text') or ''),
            }
            if len(output) == len(ids):
                break
        if progress_every > 0 and scanned % progress_every == 0:
            print(
                json.dumps(
                    {
                        'phase': 'load_selected_rows',
                        'path': str(path),
                        'scanned': scanned,
                        'matched': len(output),
                        'needed': len(ids),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    missing = ids - set(output)
    if missing:
        first = sorted(missing)[0]
        raise KeyError(f'{path} missing {len(missing)} ids; first missing id: {first}')
    return output


def stack_embeddings(rows: dict[str, dict[str, Any]], ids: Sequence[str]) -> Any:
    import torch

    vectors = []
    for row_id in ids:
        embedding = rows[row_id].get('embedding')
        if not embedding:
            raise ValueError(f'missing embedding for {row_id}')
        vectors.append(torch.tensor(embedding, dtype=torch.float32))
    return torch.stack(vectors)


def sparse_vector_payload(vector: Any) -> tuple[list[int], list[float]]:
    indices = [int(value) for value in vector.indices.detach().cpu().tolist()]
    values = [float(value) for value in vector.values.detach().cpu().tolist()]
    return indices, values


def encode_sparse_payloads(
    *,
    ids: Sequence[str],
    embeddings: Any,
    sae: Any,
    scoring: Any,
    active_k: int,
    batch_size: int,
    device: Any,
) -> dict[str, tuple[list[int], list[float]]]:
    from diffsae.index import encode_sparse_vectors
    from research_sae_m110_full_corpus_index_eval import clip_sparse_vectors

    vectors = encode_sparse_vectors(
        sae,
        embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    if active_k > 0:
        vectors = clip_sparse_vectors(vectors, active_k=active_k)
    return {row_id: sparse_vector_payload(vector) for row_id, vector in zip(ids, vectors)}


def doc_frequency(doc_vectors: dict[str, tuple[list[int], list[float]]]) -> Counter[int]:
    counter: Counter[int] = Counter()
    for indices, _values in doc_vectors.values():
        counter.update(set(indices))
    return counter


def entropy(values: Sequence[float]) -> float:
    total = sum(values)
    if total <= 0.0:
        return 0.0
    out = 0.0
    for value in values:
        if value <= 0.0:
            continue
        p = value / total
        out -= p * math.log(p)
    return out


def atom_interaction_features(
    query_vector: tuple[list[int], list[float]],
    doc_vector: tuple[list[int], list[float]],
    *,
    df: Counter[int],
    doc_count: int,
    tail_ratio: float,
    head_ratio: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    q_indices, q_values = query_vector
    d_indices, d_values = doc_vector
    q_map = dict(zip(q_indices, q_values))
    d_map = dict(zip(d_indices, d_values))
    shared = sorted(set(q_map) & set(d_map))
    q_mass_total = sum(abs(value) for value in q_values)
    d_mass_total = sum(abs(value) for value in d_values)
    contributions: list[tuple[int, float, float]] = []
    sparse_dot = 0.0
    abs_sum = 0.0
    query_shared_mass = 0.0
    doc_shared_mass = 0.0
    head_abs = 0.0
    mid_abs = 0.0
    tail_abs = 0.0
    lowdf_sparse_dot = 0.0
    for atom in shared:
        q_value = float(q_map[atom])
        d_value = float(d_map[atom])
        contrib = q_value * d_value
        abs_contrib = abs(contrib)
        df_ratio = float(df.get(atom, 0)) / max(1, doc_count)
        contributions.append((atom, contrib, df_ratio))
        sparse_dot += contrib
        abs_sum += abs_contrib
        query_shared_mass += abs(q_value)
        doc_shared_mass += abs(d_value)
        if df_ratio >= head_ratio:
            head_abs += abs_contrib
        elif df_ratio < tail_ratio:
            tail_abs += abs_contrib
            lowdf_sparse_dot += contrib
        else:
            mid_abs += abs_contrib
            lowdf_sparse_dot += contrib
    abs_values = sorted((abs(value) for _atom, value, _df_ratio in contributions), reverse=True)
    union_count = len(set(q_indices) | set(d_indices))
    top_atoms = [
        {'atom': atom, 'contribution': contrib, 'df_ratio': df_ratio}
        for atom, contrib, df_ratio in sorted(
            contributions,
            key=lambda item: (-abs(item[1]), item[0]),
        )[:5]
    ]
    features = {
        'q_active_count': len(q_indices),
        'd_active_count': len(d_indices),
        'shared_count': len(shared),
        'shared_jaccard': len(shared) / max(1, union_count),
        'sparse_dot': sparse_dot,
        'abs_contrib_sum': abs_sum,
        'top1_contrib_share': (abs_values[0] / abs_sum) if abs_sum > 0.0 and abs_values else 0.0,
        'top3_contrib_share': (sum(abs_values[:3]) / abs_sum) if abs_sum > 0.0 else 0.0,
        'contrib_entropy': entropy(abs_values),
        'query_shared_mass_share': query_shared_mass / q_mass_total if q_mass_total > 0 else 0.0,
        'doc_shared_mass_share': doc_shared_mass / d_mass_total if d_mass_total > 0 else 0.0,
        'head_abs_share': head_abs / abs_sum if abs_sum > 0 else 0.0,
        'mid_abs_share': mid_abs / abs_sum if abs_sum > 0 else 0.0,
        'tail_abs_share': tail_abs / abs_sum if abs_sum > 0 else 0.0,
        'lowdf_sparse_dot': lowdf_sparse_dot,
    }
    return features, top_atoms


def add_lexical_features(
    records: Sequence[dict[str, Any]],
    *,
    query_rows: dict[str, dict[str, Any]],
    doc_rows: dict[str, dict[str, Any]],
) -> None:
    query_tokens = {query_id: tokenize(row['text']) for query_id, row in query_rows.items()}
    doc_tokens = {doc_id: tokenize(row['text']) for doc_id, row in doc_rows.items()}
    for record in records:
        q_tokens = query_tokens.get(record['query_id'], set())
        d_tokens = doc_tokens.get(record['doc_id'], set())
        shared = q_tokens & d_tokens
        union = q_tokens | d_tokens
        record['lexical_overlap_count'] = len(shared)
        record['lexical_jaccard'] = len(shared) / max(1, len(union))
        record['lexical_query_coverage'] = len(shared) / max(1, len(q_tokens))
        record['lexical_doc_coverage'] = len(shared) / max(1, len(d_tokens))


def mark_example_records(by_query: dict[str, list[dict[str, Any]]]) -> set[tuple[str, str, str]]:
    example_keys: set[tuple[str, str, str]] = set()
    for query_id, records in by_query.items():
        positives = sorted(
            [record for record in records if int(record['label']) == 1],
            key=lambda row: (int(row['rrf_rank']), int(row['candidate_order_rank'])),
        )
        false_records = sorted(
            [record for record in records if int(record['label']) == 0],
            key=lambda row: (int(row['rrf_rank']), int(row['candidate_order_rank'])),
        )
        for record in positives[:3] + false_records[:3]:
            example_keys.add((record['surface'], query_id, record['doc_id']))
    return example_keys


def aggregate_profile_features(record: dict[str, Any], profiles: Sequence[str]) -> None:
    sparse_values = [float(record.get(f'{profile}_sparse_dot', 0.0)) for profile in profiles]
    shared_counts = [float(record.get(f'{profile}_shared_count', 0.0)) for profile in profiles]
    jaccards = [float(record.get(f'{profile}_shared_jaccard', 0.0)) for profile in profiles]
    lowdf_values = [float(record.get(f'{profile}_lowdf_sparse_dot', 0.0)) for profile in profiles]
    tail_shares = [float(record.get(f'{profile}_tail_abs_share', 0.0)) for profile in profiles]
    top1_shares = [float(record.get(f'{profile}_top1_contrib_share', 0.0)) for profile in profiles]
    best_profile = max(profiles, key=lambda profile: float(record.get(f'{profile}_sparse_dot', 0.0)))
    record['atom_sparse_dot_max'] = max(sparse_values) if sparse_values else 0.0
    record['atom_sparse_dot_mean'] = mean(sparse_values) if sparse_values else 0.0
    record['atom_sparse_dot_min'] = min(sparse_values) if sparse_values else 0.0
    record['atom_lowdf_sparse_dot_max'] = max(lowdf_values) if lowdf_values else 0.0
    record['atom_shared_count_max'] = max(shared_counts) if shared_counts else 0.0
    record['atom_shared_count_mean'] = mean(shared_counts) if shared_counts else 0.0
    record['atom_shared_jaccard_max'] = max(jaccards) if jaccards else 0.0
    record['atom_shared_jaccard_mean'] = mean(jaccards) if jaccards else 0.0
    record['atom_tail_abs_share_max'] = max(tail_shares) if tail_shares else 0.0
    record['atom_top1_contrib_share_max'] = max(top1_shares) if top1_shares else 0.0
    record['atom_best_dot_profile'] = best_profile


def first_positive_rank(
    records: Sequence[dict[str, Any]],
    feature: str,
) -> int | None:
    ranked = sorted(
        records,
        key=lambda row: (
            -float(row.get(feature, 0.0)),
            -float(row.get('rrf_score', 0.0)),
            int(row.get('candidate_order_rank', 0)),
        ),
    )
    for index, record in enumerate(ranked, start=1):
        if int(record['label']) == 1:
            return index
    return None


def summarize_feature_rankings(
    by_query: dict[str, list[dict[str, Any]]],
    *,
    surface: str,
    family: str,
    feature: str,
) -> dict[str, Any]:
    ranks = [first_positive_rank(records, feature) for records in by_query.values()]
    valid_ranks = [rank for rank in ranks if rank is not None]
    queries = len(ranks)
    return {
        'surface': surface,
        'family': family,
        'feature': feature,
        'queries': queries,
        'hit@20': sum(1 for rank in ranks if rank is not None and rank <= 20) / max(1, queries),
        'hit@50': sum(1 for rank in ranks if rank is not None and rank <= 50) / max(1, queries),
        'hit@100': sum(1 for rank in ranks if rank is not None and rank <= 100) / max(1, queries),
        'mean_first_positive_rank': mean(valid_ranks) if valid_ranks else '',
        'median_first_positive_rank': median(valid_ranks) if valid_ranks else '',
    }


def build_policy_summaries(
    surface_by_query: dict[str, dict[str, list[dict[str, Any]]]],
    features: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    surface_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    for surface, by_query in sorted(surface_by_query.items()):
        for feature in features:
            surface_rows.append(
                summarize_feature_rankings(
                    by_query,
                    surface=surface,
                    family='ALL',
                    feature=feature,
                ),
            )
        family_query_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
        for query_id, records in by_query.items():
            family_query_rows[str(records[0]['family'])][query_id] = records
        for family, family_by_query in sorted(family_query_rows.items()):
            for feature in features:
                family_rows.append(
                    summarize_feature_rankings(
                        family_by_query,
                        surface=surface,
                        family=family,
                        feature=feature,
                    ),
                )
    return surface_rows, family_rows


def build_pair_diffs(
    surface_by_query: dict[str, dict[str, list[dict[str, Any]]]],
    features: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for surface, by_query in sorted(surface_by_query.items()):
        for query_id, records in sorted(by_query.items()):
            positives = sorted(
                [record for record in records if int(record['label']) == 1],
                key=lambda row: (int(row['rrf_rank']), int(row['candidate_order_rank'])),
            )
            false_records = sorted(
                [record for record in records if int(record['label']) == 0],
                key=lambda row: (int(row['rrf_rank']), int(row['candidate_order_rank'])),
            )
            if not positives or not false_records:
                continue
            positive = positives[0]
            top_false = false_records[0]
            base = {
                'surface': surface,
                'query_id': query_id,
                'cohort': positive['cohort'],
                'family': positive['family'],
                'positive_doc_id': positive['doc_id'],
                'positive_rrf_rank': positive['rrf_rank'],
                'top_false_doc_id': top_false['doc_id'],
                'top_false_rrf_rank': top_false['rrf_rank'],
            }
            for feature in features:
                base[f'{feature}_positive'] = positive.get(feature, 0.0)
                base[f'{feature}_top_false'] = top_false.get(feature, 0.0)
                base[f'{feature}_diff'] = float(positive.get(feature, 0.0)) - float(
                    top_false.get(feature, 0.0),
                )
            rows.append(base)
    return rows


def build_family_diff_summary(pair_rows: Sequence[dict[str, Any]], features: Sequence[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        grouped[(row['surface'], row['cohort'], row['family'])].append(row)
    output: list[dict[str, Any]] = []
    for (surface, cohort, family), rows in sorted(grouped.items()):
        queries = len(rows)
        for feature in features:
            diffs = [float(row[f'{feature}_diff']) for row in rows]
            output.append(
                {
                    'surface': surface,
                    'cohort': cohort,
                    'family': family,
                    'feature': feature,
                    'queries': queries,
                    'positive_minus_top_false_mean': mean(diffs) if diffs else 0.0,
                    'positive_beats_top_false_rate': sum(1 for value in diffs if value > 0.0)
                    / max(1, queries),
                    'positive_ties_top_false_rate': sum(1 for value in diffs if value == 0.0)
                    / max(1, queries),
                },
            )
    return output


def rank_hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def new_noharm_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {
        'queries': 0,
        'rrf_rank_sum': 0.0,
        'rrf_rank_count': 0,
        'candidate_rank_sum': 0.0,
        'candidate_rank_count': 0,
    }
    for k in DEFAULT_KS:
        stats[f'rrf_hit_count@{k}'] = 0
        stats[f'candidate_hit_count@{k}'] = 0
        stats[f'gain_vs_rrf@{k}'] = 0
        stats[f'loss_vs_rrf@{k}'] = 0
    return stats


def add_noharm_stats(
    stats: dict[str, Any],
    *,
    rrf_rank: int | None,
    candidate_rank: int | None,
) -> None:
    stats['queries'] += 1
    if rrf_rank is not None:
        stats['rrf_rank_sum'] += float(rrf_rank)
        stats['rrf_rank_count'] += 1
    if candidate_rank is not None:
        stats['candidate_rank_sum'] += float(candidate_rank)
        stats['candidate_rank_count'] += 1
    for k in DEFAULT_KS:
        rrf_hit = rank_hit(rrf_rank, k)
        candidate_hit = rank_hit(candidate_rank, k)
        stats[f'rrf_hit_count@{k}'] += int(rrf_hit)
        stats[f'candidate_hit_count@{k}'] += int(candidate_hit)
        stats[f'gain_vs_rrf@{k}'] += int(candidate_hit and not rrf_hit)
        stats[f'loss_vs_rrf@{k}'] += int(rrf_hit and not candidate_hit)


def noharm_stats_to_row(stats: dict[str, Any]) -> dict[str, Any]:
    queries = max(1, int(stats['queries']))
    row: dict[str, Any] = {
        'queries': int(stats['queries']),
        'rrf_first_positive_rank_mean': (
            float(stats['rrf_rank_sum']) / int(stats['rrf_rank_count'])
            if int(stats['rrf_rank_count']) > 0
            else ''
        ),
        'candidate_first_positive_rank_mean': (
            float(stats['candidate_rank_sum']) / int(stats['candidate_rank_count'])
            if int(stats['candidate_rank_count']) > 0
            else ''
        ),
    }
    for k in DEFAULT_KS:
        rrf_count = int(stats[f'rrf_hit_count@{k}'])
        candidate_count = int(stats[f'candidate_hit_count@{k}'])
        gain = int(stats[f'gain_vs_rrf@{k}'])
        loss = int(stats[f'loss_vs_rrf@{k}'])
        row[f'rrf_hit@{k}'] = rrf_count / queries
        row[f'candidate_hit@{k}'] = candidate_count / queries
        row[f'delta_vs_rrf@{k}'] = (candidate_count - rrf_count) / queries
        row[f'gain_vs_rrf@{k}'] = gain
        row[f'loss_vs_rrf@{k}'] = loss
        row[f'net_vs_rrf@{k}'] = gain - loss
        row[f'loss_rate_vs_rrf@{k}'] = loss / queries
    return row


def noharm_metric_columns() -> list[str]:
    columns = [
        'queries',
        'rrf_first_positive_rank_mean',
        'candidate_first_positive_rank_mean',
    ]
    for k in DEFAULT_KS:
        columns.extend(
            [
                f'rrf_hit@{k}',
                f'candidate_hit@{k}',
                f'delta_vs_rrf@{k}',
                f'gain_vs_rrf@{k}',
                f'loss_vs_rrf@{k}',
                f'net_vs_rrf@{k}',
                f'loss_rate_vs_rrf@{k}',
            ],
        )
    return columns


def build_noharm_rows(
    surface_by_query: dict[str, dict[str, list[dict[str, Any]]]],
    features: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cohort_stats: dict[tuple[str, str, str], dict[str, Any]] = {}
    family_stats: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for surface, by_query in sorted(surface_by_query.items()):
        for records in by_query.values():
            first = records[0]
            cohort = str(first['cohort'])
            family = str(first['family'])
            rrf_rank = first_positive_rank(records, 'rrf_score')
            for feature in features:
                candidate_rank = first_positive_rank(records, feature)
                add_noharm_stats(
                    cohort_stats.setdefault((surface, cohort, feature), new_noharm_stats()),
                    rrf_rank=rrf_rank,
                    candidate_rank=candidate_rank,
                )
                add_noharm_stats(
                    family_stats.setdefault((surface, cohort, family, feature), new_noharm_stats()),
                    rrf_rank=rrf_rank,
                    candidate_rank=candidate_rank,
                )
    cohort_rows = [
        {
            'surface': surface,
            'cohort': cohort,
            'feature': feature,
            **noharm_stats_to_row(stats),
        }
        for (surface, cohort, feature), stats in sorted(cohort_stats.items())
    ]
    family_rows = [
        {
            'surface': surface,
            'cohort': cohort,
            'family': family,
            'feature': feature,
            **noharm_stats_to_row(stats),
        }
        for (surface, cohort, family, feature), stats in sorted(family_stats.items())
    ]
    return cohort_rows, family_rows


def write_candidate_features(
    path: Path,
    records: Sequence[dict[str, Any]],
    profiles: Sequence[str],
    features: Sequence[str],
) -> None:
    base_columns = [
        'surface',
        'budget',
        'query_id',
        'cohort',
        'family',
        'query_hash_split',
        'family_balanced_fold5',
        'doc_id',
        'candidate_order_rank',
        'rrf_rank',
        'rrf_score',
        'best_profile_score_raw',
        'label',
        'query_m6e_rank',
        'query_rrf_rank',
        'query_pool_rank',
        'lexical_overlap_count',
        'lexical_jaccard',
        'lexical_query_coverage',
        'lexical_doc_coverage',
    ]
    profile_columns: list[str] = []
    suffixes = [
        'q_active_count',
        'd_active_count',
        'shared_count',
        'shared_jaccard',
        'sparse_dot',
        'abs_contrib_sum',
        'top1_contrib_share',
        'top3_contrib_share',
        'contrib_entropy',
        'query_shared_mass_share',
        'doc_shared_mass_share',
        'head_abs_share',
        'mid_abs_share',
        'tail_abs_share',
        'lowdf_sparse_dot',
    ]
    for profile in profiles:
        profile_columns.extend([f'{profile}_{suffix}' for suffix in suffixes])
    aggregate_columns = [
        'atom_sparse_dot_max',
        'atom_sparse_dot_mean',
        'atom_sparse_dot_min',
        'atom_lowdf_sparse_dot_max',
        'atom_shared_count_max',
        'atom_shared_count_mean',
        'atom_shared_jaccard_max',
        'atom_shared_jaccard_mean',
        'atom_tail_abs_share_max',
        'atom_top1_contrib_share_max',
        'atom_best_dot_profile',
    ]
    columns = base_columns + profile_columns + aggregate_columns
    # Keep any future feature columns explicit in the schema.
    for feature in features:
        if feature not in columns:
            columns.append(feature)
    with gzip.open(path, 'wt', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for record in records:
            handle.write('\t'.join(format_value(record.get(column)) for column in columns) + '\n')


def build_examples(
    surface_by_query: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for surface, by_query in sorted(surface_by_query.items()):
        for query_id, records in sorted(by_query.items()):
            if len(examples) >= limit:
                return examples
            positives = sorted(
                [record for record in records if int(record['label']) == 1],
                key=lambda row: (int(row['rrf_rank']), int(row['candidate_order_rank'])),
            )
            false_records = sorted(
                [record for record in records if int(record['label']) == 0],
                key=lambda row: (int(row['rrf_rank']), int(row['candidate_order_rank'])),
            )
            if not positives or not false_records:
                continue
            pos = positives[0]
            neg = false_records[0]
            examples.append(
                {
                    'surface': surface,
                    'query_id': query_id,
                    'family': pos['family'],
                    'positive': {
                        'doc_id': pos['doc_id'],
                        'rrf_rank': pos['rrf_rank'],
                        'atom_sparse_dot_max': pos['atom_sparse_dot_max'],
                        'atom_best_dot_profile': pos['atom_best_dot_profile'],
                        'lexical_jaccard': pos['lexical_jaccard'],
                        'top_atoms': pos.get('example_top_atoms', {}),
                    },
                    'top_false': {
                        'doc_id': neg['doc_id'],
                        'rrf_rank': neg['rrf_rank'],
                        'atom_sparse_dot_max': neg['atom_sparse_dot_max'],
                        'atom_best_dot_profile': neg['atom_best_dot_profile'],
                        'lexical_jaccard': neg['lexical_jaccard'],
                        'top_atoms': neg.get('example_top_atoms', {}),
                    },
                },
            )
    return examples


def markdown_summary(
    *,
    summary: dict[str, Any],
    noharm_rows: Sequence[dict[str, Any]],
    output_dir: Path,
) -> str:
    lines = [
        '# QA M7 Stage2 B10c Control Evidence / No-Harm Audit',
        '',
        'No training was performed. This audit encodes sparse atom/evidence '
        'features for B9 headroom and RRF-hit control queries.',
        '',
        f'candidate_features = `{output_dir / "b10c_control_candidate_features.tsv.gz"}`',
        f'noharm_summary = `{output_dir / "b10c_policy_noharm_summary.tsv"}`',
        f'family_noharm_summary = `{output_dir / "b10c_family_noharm_summary.tsv"}`',
        '',
        '## Scope',
        '',
        '| surface | cohort | queries | candidates | positives | unique docs |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for surface, payload in sorted(summary['surfaces'].items()):
        for cohort, cohort_payload in sorted(payload['cohorts'].items()):
            lines.append(
                '| '
                + ' | '.join(
                    [
                        surface,
                        cohort,
                        str(cohort_payload['queries']),
                        str(cohort_payload['candidate_rows']),
                        str(cohort_payload['positive_labels']),
                        str(cohort_payload['unique_docs']),
                    ],
                )
                + ' |',
            )
    lines.extend(
        [
            '',
            '## No-Harm Summary',
            '',
            '| surface | cohort | feature | hit@20 | hit@50 | hit@100 | loss@100 vs RRF | delta@100 vs RRF |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    wanted = {'rrf_hit_control', 'rrf_boundary_hit_51_100', 'headroom_rrf_miss100'}
    display_rows = [
        row
        for row in noharm_rows
        if row['cohort'] in wanted
        and row['feature']
        in {'lexical_query_coverage', 'lexical_jaccard', 'atom_tail_abs_share_max', 'atom_top1_contrib_share_max'}
    ]
    display_rows = sorted(
        display_rows,
        key=lambda row: (
            str(row['surface']),
            str(row['cohort']),
            int(row.get('loss_vs_rrf@100', 0)),
            -float(row.get('candidate_hit@100', 0.0)),
            str(row['feature']),
        ),
    )
    for row in display_rows:
        lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['cohort']),
                    row['feature'],
                    format_value(row['candidate_hit@20']),
                    format_value(row['candidate_hit@50']),
                    format_value(row['candidate_hit@100']),
                    str(row['loss_vs_rrf@100']),
                    format_value(row['delta_vs_rrf@100']),
                ],
            )
            + ' |',
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_specs = [parse_colon_spec(raw, 2) for raw in args.checkpoint]
    checkpoints = {profile: Path(path_text) for profile, path_text in checkpoint_specs}
    missing_profiles = sorted(set(DEFAULT_PROFILES) - set(checkpoints))
    if missing_profiles:
        raise ValueError(f'missing checkpoints for profiles: {missing_profiles}')
    profiles = [profile for profile in DEFAULT_PROFILES if profile in checkpoints]

    root_specs = [parse_colon_spec(raw, 3) for raw in args.candidate_root]
    roots = [(surface, budget, Path(path_text)) for surface, budget, path_text in root_specs]

    selected_queries = load_selected_queries(
        args.b9_query_transition_table,
        include_headroom=bool(args.include_headroom),
        max_hit_control_per_surface=int(args.max_hit_control_per_surface),
        max_boundary_hit_per_surface=int(args.max_boundary_hit_per_surface),
        max_near_miss_per_surface=int(args.max_near_miss_per_surface),
    )
    if not selected_queries:
        raise ValueError('no B10c queries selected')

    all_records: list[dict[str, Any]] = []
    surface_by_query: dict[str, dict[str, list[dict[str, Any]]]] = {}
    example_keys: set[tuple[str, str, str]] = set()
    summary: dict[str, Any] = {
        'b9_query_transition_table': str(args.b9_query_transition_table),
        'checkpoints': {profile: str(path) for profile, path in checkpoints.items()},
        'feature_names': list(DEFAULT_FEATURES),
        'include_headroom': bool(args.include_headroom),
        'max_boundary_hit_per_surface': int(args.max_boundary_hit_per_surface),
        'max_candidates_per_query': int(args.max_candidates_per_query),
        'max_hit_control_per_surface': int(args.max_hit_control_per_surface),
        'max_near_miss_per_surface': int(args.max_near_miss_per_surface),
        'output_dir': str(args.output_dir),
        'surfaces': {},
    }

    import torch
    from diffsae import SparseDotConfig
    from research_sae_m110_full_corpus_index_eval import load_retriever

    if str(args.device) == 'cuda':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(str(args.device))
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    for surface, budget, root in roots:
        query_info = selected_queries.get(surface, {})
        if not query_info:
            continue
        print(
            json.dumps(
                {
                    'phase': 'load_candidates',
                    'surface': surface,
                    'queries': len(query_info),
                    'root': str(root),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        records, by_query, query_ids, doc_ids = load_candidate_records(
            root=root,
            surface=surface,
            budget=budget,
            query_info=query_info,
            max_candidates_per_query=int(args.max_candidates_per_query),
        )
        example_keys.update(mark_example_records(by_query))
        print(
            json.dumps(
                {
                    'phase': 'load_embeddings',
                    'surface': surface,
                    'queries': len(query_ids),
                    'docs': len(doc_ids),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        query_rows = load_selected_rows(root / 'queries.jsonl', query_ids)
        doc_rows = load_selected_rows(
            root / 'documents.jsonl',
            doc_ids,
            progress_every=int(args.progress_every_docs),
        )
        add_lexical_features(records, query_rows=query_rows, doc_rows=doc_rows)

        query_id_list = sorted(query_ids)
        doc_id_list = sorted(doc_ids)
        query_embeddings = stack_embeddings(query_rows, query_id_list)
        doc_embeddings = stack_embeddings(doc_rows, doc_id_list)

        for profile in profiles:
            print(
                json.dumps(
                    {
                        'phase': 'encode_profile',
                        'surface': surface,
                        'profile': profile,
                        'queries': len(query_id_list),
                        'docs': len(doc_id_list),
                        'checkpoint': str(checkpoints[profile]),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            retriever = load_retriever(
                checkpoints[profile],
                device=device,
                query_feature_k_override=int(args.encode_query_feature_k),
                doc_feature_k_override=int(args.encode_doc_feature_k),
            )
            query_vectors = encode_sparse_payloads(
                ids=query_id_list,
                embeddings=query_embeddings,
                sae=retriever.query_sae,
                scoring=scoring,
                active_k=int(args.encode_query_feature_k),
                batch_size=int(args.query_batch_size),
                device=device,
            )
            doc_vectors = encode_sparse_payloads(
                ids=doc_id_list,
                embeddings=doc_embeddings,
                sae=retriever.doc_sae,
                scoring=scoring,
                active_k=int(args.encode_doc_feature_k),
                batch_size=int(args.doc_batch_size),
                device=device,
            )
            df = doc_frequency(doc_vectors)
            doc_count = len(doc_vectors)
            for record in records:
                q_vec = query_vectors[record['query_id']]
                d_vec = doc_vectors[record['doc_id']]
                features, top_atoms = atom_interaction_features(
                    q_vec,
                    d_vec,
                    df=df,
                    doc_count=doc_count,
                    tail_ratio=float(args.df_tail_ratio),
                    head_ratio=float(args.df_head_ratio),
                )
                for key, value in features.items():
                    record[f'{profile}_{key}'] = value
                if (record['surface'], record['query_id'], record['doc_id']) in example_keys:
                    record['example_top_atoms'][profile] = top_atoms
            del retriever
            del query_vectors
            del doc_vectors
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        for record in records:
            aggregate_profile_features(record, profiles)
        all_records.extend(records)
        surface_by_query[surface] = by_query
        cohort_doc_ids: dict[str, set[str]] = defaultdict(set)
        cohort_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            cohort = str(record['cohort'])
            cohort_doc_ids[cohort].add(str(record['doc_id']))
            cohort_rows[cohort].append(record)
        summary['surfaces'][surface] = {
            'budget': budget,
            'candidate_rows': len(records),
            'cohorts': {
                cohort: {
                    'candidate_rows': len(rows),
                    'positive_labels': sum(int(record['label']) for record in rows),
                    'queries': len({str(record['query_id']) for record in rows}),
                    'unique_docs': len(cohort_doc_ids[cohort]),
                }
                for cohort, rows in sorted(cohort_rows.items())
            },
            'positive_labels': sum(int(record['label']) for record in records),
            'queries': len(by_query),
            'unique_docs': len(doc_ids),
        }
        print(
            json.dumps(
                {
                    'phase': 'surface_done',
                    'surface': surface,
                    **summary['surfaces'][surface],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    surface_rows, family_rows = build_policy_summaries(surface_by_query, DEFAULT_FEATURES)
    noharm_rows, noharm_family_rows = build_noharm_rows(surface_by_query, DEFAULT_FEATURES)
    pair_rows = build_pair_diffs(surface_by_query, DEFAULT_FEATURES)
    family_diff_rows = build_family_diff_summary(pair_rows, DEFAULT_FEATURES)
    examples = build_examples(surface_by_query, limit=int(args.example_limit))

    candidate_path = args.output_dir / 'b10c_control_candidate_features.tsv.gz'
    write_candidate_features(candidate_path, all_records, profiles, DEFAULT_FEATURES)
    policy_columns = [
        'surface',
        'family',
        'feature',
        'queries',
        'hit@20',
        'hit@50',
        'hit@100',
        'mean_first_positive_rank',
        'median_first_positive_rank',
    ]
    write_tsv(args.output_dir / 'b10c_surface_feature_policy_summary.tsv', surface_rows, policy_columns)
    write_tsv(args.output_dir / 'b10c_family_feature_policy_summary.tsv', family_rows, policy_columns)
    noharm_columns = noharm_metric_columns()
    write_tsv(
        args.output_dir / 'b10c_policy_noharm_summary.tsv',
        noharm_rows,
        ['surface', 'cohort', 'feature', *noharm_columns],
    )
    write_tsv(
        args.output_dir / 'b10c_family_noharm_summary.tsv',
        noharm_family_rows,
        ['surface', 'cohort', 'family', 'feature', *noharm_columns],
    )

    pair_columns = [
        'surface',
        'query_id',
        'cohort',
        'family',
        'positive_doc_id',
        'positive_rrf_rank',
        'top_false_doc_id',
        'top_false_rrf_rank',
    ]
    for feature in DEFAULT_FEATURES:
        pair_columns.extend(
            [f'{feature}_positive', f'{feature}_top_false', f'{feature}_diff'],
        )
    write_tsv(args.output_dir / 'b10c_pair_diff.tsv', pair_rows, pair_columns)
    family_diff_columns = [
        'surface',
        'cohort',
        'family',
        'feature',
        'queries',
        'positive_minus_top_false_mean',
        'positive_beats_top_false_rate',
        'positive_ties_top_false_rate',
    ]
    write_tsv(
        args.output_dir / 'b10c_family_pair_diff_summary.tsv',
        family_diff_rows,
        family_diff_columns,
    )
    with (args.output_dir / 'b10c_examples.jsonl').open('w', encoding='utf-8') as handle:
        for example in examples:
            handle.write(json.dumps(example, sort_keys=True) + '\n')

    summary['candidate_features'] = str(candidate_path)
    summary['candidate_rows'] = len(all_records)
    summary['queries'] = sum(payload['queries'] for payload in summary['surfaces'].values())
    summary['surface_feature_policy_summary'] = str(
        args.output_dir / 'b10c_surface_feature_policy_summary.tsv',
    )
    summary['family_feature_policy_summary'] = str(
        args.output_dir / 'b10c_family_feature_policy_summary.tsv',
    )
    summary['policy_noharm_summary'] = str(args.output_dir / 'b10c_policy_noharm_summary.tsv')
    summary['family_noharm_summary'] = str(args.output_dir / 'b10c_family_noharm_summary.tsv')
    summary['pair_diff'] = str(args.output_dir / 'b10c_pair_diff.tsv')
    summary['family_pair_diff_summary'] = str(
        args.output_dir / 'b10c_family_pair_diff_summary.tsv',
    )
    summary['examples'] = str(args.output_dir / 'b10c_examples.jsonl')
    write_json(args.output_dir / 'b10c_control_evidence_noharm_summary.json', summary)
    (args.output_dir / 'b10c_control_evidence_noharm_summary.md').write_text(
        markdown_summary(
            summary=summary,
            noharm_rows=noharm_rows,
            output_dir=args.output_dir,
        ),
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'candidate_rows': len(all_records),
                'queries': summary['queries'],
                'summary': str(args.output_dir / 'b10c_control_evidence_noharm_summary.json'),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
