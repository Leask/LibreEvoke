#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
    write_latent_records,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m28/concept-encoder'
DEFAULT_STABLE_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm28-concept-encoder'
)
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
METRIC_KEYS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']


@dataclass(frozen=True)
class ConceptConfig:
    mode: str
    token_top_k: int
    active_dims: int
    sae_weight: float


@dataclass(frozen=True)
class ConceptMap:
    token_dims: dict[str, list[tuple[int, float]]]
    token_df: dict[str, int]
    doc_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate M28 text -> SAE concept atom controls. This is a '
            'research harness, not a product SQL/API path.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_16384_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--stable-root', type=Path, default=DEFAULT_STABLE_ROOT)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument(
        '--sae-weights',
        default='0.25,0.5,0.75,1.0,1.5,2.0',
        help='Comma-separated SAE weights for concept atoms.',
    )
    parser.add_argument(
        '--token-top-k',
        default='4,8,16',
        help='Comma-separated number of SAE dims retained per token.',
    )
    parser.add_argument(
        '--active-dims',
        default='32,64,96',
        help='Comma-separated exported query/doc concept atom budgets.',
    )
    parser.add_argument(
        '--modes',
        nargs='+',
        default=['query_concept_teacher_docs', 'concept_docs'],
        choices=['query_concept_teacher_docs', 'concept_docs'],
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--max-tokens-per-doc', type=int, default=256)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def quality_metric(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    quality_qrels: dict[str, dict[str, float]],
    top_k: int,
) -> dict[str, float]:
    quality = quality_metrics(rankings, query_ids, quality_qrels)['metrics']
    return {
        'recall@100': float(quality.get('recall@100', 0.0)),
        'mrr@20': mrr_at_k(
            rankings=rankings,
            query_ids=query_ids,
            quality_qrels=quality_qrels,
            k=min(20, top_k),
        ),
        'ndcg@10': float(quality.get('ndcg@10', 0.0)),
        'map@100': float(quality.get('map@100', 0.0)),
    }


def mrr_at_k(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    quality_qrels: dict[str, dict[str, float]],
    k: int,
) -> float:
    values: list[float] = []
    for query_id in query_ids:
        qrel = quality_qrels.get(str(query_id), {})
        relevant = {
            str(doc_id)
            for doc_id, score in qrel.items()
            if float(score) > 0.0
        }
        if not relevant:
            continue
        reciprocal = 0.0
        for rank, (doc_id, _score) in enumerate(
            rankings.get(str(query_id), [])[:k],
            start=1,
        ):
            if str(doc_id) in relevant:
                reciprocal = 1.0 / float(rank)
                break
        values.append(reciprocal)
    return mean(values)


def normalize_weights(
    pairs: Sequence[tuple[int, float]],
) -> tuple[list[int], list[float], float]:
    filtered = [
        (int(dim), float(weight))
        for dim, weight in pairs
        if weight > 0.0
    ]
    filtered.sort(key=lambda item: item[0])
    weights = [weight for _dim, weight in filtered]
    norm = math.sqrt(sum(weight * weight for weight in weights))
    return [dim for dim, _weight in filtered], weights, norm


def idf_for_token(
    *,
    token: str,
    token_df: dict[str, int],
    doc_count: int,
) -> float:
    df = token_df.get(token, 0)
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def build_concept_map(
    *,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    token_top_k: int,
    max_tokens_per_doc: int,
) -> ConceptMap:
    token_df: Counter[str] = Counter()
    doc_tokens: list[list[str]] = []
    for record in documents:
        tokens = tokenize(record.text)[:max_tokens_per_doc]
        unique = sorted(set(tokens))
        doc_tokens.append(unique)
        token_df.update(unique)

    doc_count = len(documents)
    token_dim_scores: dict[str, dict[int, float]] = defaultdict(
        lambda: defaultdict(float),
    )
    token_dim_counts: dict[str, Counter[int]] = defaultdict(Counter)

    for tokens, latent in zip(doc_tokens, doc_latents):
        if not tokens:
            continue
        length_norm = 1.0 / math.sqrt(float(len(tokens)))
        for token in tokens:
            idf = idf_for_token(
                token=token,
                token_df=token_df,
                doc_count=doc_count,
            )
            token_weight = idf * length_norm
            for dim, weight in zip(latent.dimensions, latent.weights):
                value = token_weight * float(weight)
                token_dim_scores[token][int(dim)] += value
                token_dim_counts[token][int(dim)] += 1

    token_dims: dict[str, list[tuple[int, float]]] = {}
    for token, scores in token_dim_scores.items():
        rows = []
        for dim, score in scores.items():
            # Penalize one-off token/dim co-occurrences. Without this guard,
            # rare lexical noise creates high-score semantic atoms that improve
            # recall but damage NDCG/MAP.
            count = token_dim_counts[token][dim]
            confidence = math.log1p(float(count))
            rows.append((dim, score * confidence))
        rows.sort(key=lambda item: (-item[1], item[0]))
        token_dims[token] = rows[:token_top_k]

    return ConceptMap(
        token_dims=token_dims,
        token_df=dict(token_df),
        doc_count=doc_count,
    )


def encode_record(
    *,
    record: EmbeddingRecord,
    concept_map: ConceptMap,
    active_dims: int,
    max_tokens_per_doc: int,
) -> LatentRecord:
    scores: dict[int, float] = defaultdict(float)
    tokens = sorted(set(tokenize(record.text)[:max_tokens_per_doc]))
    for token in tokens:
        idf = idf_for_token(
            token=token,
            token_df=concept_map.token_df,
            doc_count=concept_map.doc_count,
        )
        for dim, weight in concept_map.token_dims.get(token, []):
            scores[int(dim)] += idf * float(weight)

    rows = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    dims, weights, norm = normalize_weights(rows[:active_dims])
    return LatentRecord(
        record_id=record.record_id,
        dimensions=dims,
        weights=weights,
        norm=norm,
        metadata={'source': 'm28_concept_encoder'},
    )


def encode_records(
    *,
    records: Sequence[EmbeddingRecord],
    concept_map: ConceptMap,
    active_dims: int,
    max_tokens_per_doc: int,
) -> list[LatentRecord]:
    return [
        encode_record(
            record=record,
            concept_map=concept_map,
            active_dims=active_dims,
            max_tokens_per_doc=max_tokens_per_doc,
        )
        for record in records
    ]


def query_terms_for_bm25(
    *,
    query: EmbeddingRecord,
    bm25_mode: str,
) -> list[tuple[str, str]]:
    output: list[tuple[str, str]] = []
    for token in set(tokenize(query.text)):
        if bm25_mode == 'plain':
            output.append(('bm25', token))
        else:
            output.append(('bm25', f'title:{token}'))
            output.append(('bm25', f'body:{token}'))
    return output


def cost_for_query(
    *,
    query: EmbeddingRecord,
    query_latent: LatentRecord,
    postings: Postings,
    bm25_mode: str,
) -> dict[str, float]:
    candidate_docs: set[int] = set()
    bm25_postings = 0
    sae_postings = 0

    for key in query_terms_for_bm25(query=query, bm25_mode=bm25_mode):
        rows = postings.get(key, [])
        bm25_postings += len(rows)
        candidate_docs.update(doc_index for doc_index, _impact in rows)

    for dim in query_latent.dimensions:
        rows = postings.get(('sae', str(dim)), [])
        sae_postings += len(rows)
        candidate_docs.update(doc_index for doc_index, _impact in rows)

    query_terms = len(set(tokenize(query.text))) + len(query_latent.dimensions)
    return {
        'candidate_docs': float(len(candidate_docs)),
        'bm25_postings': float(bm25_postings),
        'sae_postings': float(sae_postings),
        'selected_sae_terms': float(len(query_latent.dimensions)),
        'estimated_qd_flops': float(bm25_postings + sae_postings),
        'estimated_rerank_terms': float(len(candidate_docs) * query_terms),
    }


def mean_cost(
    *,
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    postings: Postings,
    bm25_mode: str,
) -> dict[str, float]:
    by_id = {latent.record_id: latent for latent in query_latents}
    rows = [
        cost_for_query(
            query=query,
            query_latent=by_id[query.record_id],
            postings=postings,
            bm25_mode=bm25_mode,
        )
        for query in queries
        if query.record_id in by_id
    ]
    if not rows:
        return {}
    return {
        key: mean([row[key] for row in rows])
        for key in rows[0]
    }


def evaluate_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
    token_top_k: int,
    active_dims: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    dataset_dir = args.data_root / dataset
    teacher_dir = dataset_dir / args.teacher_run
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    query_ids = [query.record_id for query in queries]
    teacher_doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    teacher_query_latents = load_latent_records(
        teacher_dir / 'query_latents.jsonl',
    )
    if args.max_queries > 0:
        allowed = set(query_ids)
        teacher_query_latents = [
            row for row in teacher_query_latents if row.record_id in allowed
        ]
    quality_qrels = json.loads(
        (dataset_dir / 'quality_qrels.json').read_text(encoding='utf-8')
    )

    concept_map = build_concept_map(
        documents=documents,
        doc_latents=teacher_doc_latents,
        token_top_k=token_top_k,
        max_tokens_per_doc=args.max_tokens_per_doc,
    )
    concept_query_latents = encode_records(
        records=queries,
        concept_map=concept_map,
        active_dims=active_dims,
        max_tokens_per_doc=args.max_tokens_per_doc,
    )
    concept_doc_latents = encode_records(
        records=documents,
        concept_map=concept_map,
        active_dims=active_dims,
        max_tokens_per_doc=args.max_tokens_per_doc,
    )

    dataset_output = args.output_dir / dataset
    ensure_dir(dataset_output)
    write_latent_records(
        dataset_output / f'query_concepts_t{token_top_k}_a{active_dims}.jsonl',
        concept_query_latents,
    )
    write_latent_records(
        dataset_output / f'doc_concepts_t{token_top_k}_a{active_dims}.jsonl',
        concept_doc_latents,
    )

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    teacher_sae_postings, teacher_sae_stats = build_sae_postings(
        teacher_doc_latents,
        score_mode=args.score_mode,
    )
    concept_sae_postings, concept_sae_stats = build_sae_postings(
        concept_doc_latents,
        score_mode=args.score_mode,
    )

    teacher_postings = {}
    teacher_postings.update(bm25_postings)
    teacher_postings.update(teacher_sae_postings)
    concept_postings = {}
    concept_postings.update(bm25_postings)
    concept_postings.update(concept_sae_postings)

    rows: dict[str, Any] = {}
    teacher_rankings = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=teacher_query_latents,
        postings=teacher_postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': 2.0},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    rows['teacher_16384'] = {
        'quality': quality_metric(
            rankings=teacher_rankings,
            query_ids=query_ids,
            quality_qrels=quality_qrels,
            top_k=args.top_k,
        ),
        'cost': mean_cost(
            queries=queries,
            query_latents=teacher_query_latents,
            postings=teacher_postings,
            bm25_mode=args.bm25_mode,
        ),
    }

    for mode in args.modes:
        query_latents = concept_query_latents
        doc_postings = (
            teacher_postings
            if mode == 'query_concept_teacher_docs'
            else concept_postings
        )
        for sae_weight in parse_float_csv(args.sae_weights):
            source = (
                f'{mode}_t{token_top_k}_a{active_dims}_'
                f'w{format_number(sae_weight)}'
            )
            rankings = run_unified_sparse(
                documents=documents,
                queries=queries,
                query_latents=query_latents,
                postings=doc_postings,
                combos=(('bm25', 'sae'),),
                weights={'bm25': args.bm25_weight, 'sae': sae_weight},
                final_k=args.top_k,
                bm25_mode=args.bm25_mode,
            )['bm25+sae']
            rows[source] = {
                'config': {
                    'mode': mode,
                    'token_top_k': token_top_k,
                    'active_dims': active_dims,
                    'sae_weight': sae_weight,
                },
                'quality': quality_metric(
                    rankings=rankings,
                    query_ids=query_ids,
                    quality_qrels=quality_qrels,
                    top_k=args.top_k,
                ),
                'cost': mean_cost(
                    queries=queries,
                    query_latents=query_latents,
                    postings=doc_postings,
                    bm25_mode=args.bm25_mode,
                ),
            }

    return {
        'dataset': dataset,
        'elapsed_ms': (time.perf_counter() - start) * 1000.0,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'concept_tokens': len(concept_map.token_dims),
        },
        'index': {
            'bm25': bm25_stats,
            'teacher_sae': teacher_sae_stats,
            'concept_sae': concept_sae_stats,
        },
        'rows': rows,
    }


def format_number(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')


def aggregate_results(
    *,
    results: dict[str, Any],
) -> dict[str, Any]:
    sources = sorted(
        {
            source
            for result in results.values()
            for source in result['rows']
        }
    )
    means: dict[str, dict[str, float]] = {}
    for source in sources:
        quality_rows = [
            result['rows'][source]['quality']
            for result in results.values()
            if source in result['rows']
        ]
        cost_rows = [
            result['rows'][source]['cost']
            for result in results.values()
            if source in result['rows']
        ]
        if not quality_rows:
            continue
        means[source] = {
            key: mean([row[key] for row in quality_rows])
            for key in METRIC_KEYS
        }
        if cost_rows:
            for key in cost_rows[0]:
                means[source][key] = mean([row[key] for row in cost_rows])
        means[source]['datasets'] = float(len(quality_rows))
    return means


def best_source(
    means: dict[str, dict[str, float]],
    *,
    prefix: str,
) -> tuple[str, dict[str, float]]:
    candidates = [
        (source, row)
        for source, row in means.items()
        if source.startswith(prefix)
    ]
    if not candidates:
        raise RuntimeError(f'no candidates for prefix {prefix!r}')
    return max(
        candidates,
        key=lambda item: (
            item[1]['ndcg@10'],
            item[1]['map@100'],
            item[1]['mrr@20'],
            item[1]['recall@100'],
        ),
    )


def render_markdown(
    *,
    payload: dict[str, Any],
    output_path: Path,
) -> None:
    means = payload['means']
    best_query = payload['decisions']['best_query_concept_teacher_docs']
    best_full = payload['decisions']['best_concept_docs']
    lines = [
        '# SAE M28 Concept Encoder Report',
        '',
        'This report evaluates M28 concept-vocabulary controls. It is not a '
        'product SQL/API surface and does not claim dense removal is solved.',
        '',
        '## Mean Matrix',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Candidates | SAE postings | Rerank terms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        means.items(),
        key=lambda item: (
            -item[1]['ndcg@10'],
            -item[1]['map@100'],
            item[0],
        ),
    ):
        lines.append(
            f'| `{source}` | '
            f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
            f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} | '
            f'{row.get("candidate_docs", 0.0):.1f} | '
            f'{row.get("sae_postings", 0.0):.1f} | '
            f'{row.get("estimated_rerank_terms", 0.0):.1f} |'
        )

    lines.extend(
        [
            '',
            '## Decisions',
            '',
            f"- Best query-side concept route: `{best_query['source']}`.",
            f"- Best full concept-doc route: `{best_full['source']}`.",
            f"- T3 decision: `{payload['decisions']['t3_decision']}`.",
            f"- Reason: {payload['decisions']['reason']}",
            '',
            '## Dataset Rows For Best Query-Side Route',
            '',
            '| Dataset | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Candidates | SAE postings |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    source = best_query['source']
    for dataset, result in sorted(payload['results'].items()):
        row = result['rows'][source]
        quality = row['quality']
        cost = row['cost']
        lines.append(
            f'| `{dataset}` | {quality["recall@100"]:.4f} | '
            f'{quality["mrr@20"]:.4f} | {quality["ndcg@10"]:.4f} | '
            f'{quality["map@100"]:.4f} | '
            f'{cost.get("candidate_docs", 0.0):.1f} | '
            f'{cost.get("sae_postings", 0.0):.1f} |'
        )

    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_decisions(means: dict[str, dict[str, float]]) -> dict[str, Any]:
    teacher = means['teacher_16384']
    query_source, query_row = best_source(
        means,
        prefix='query_concept_teacher_docs',
    )
    full_source, full_row = best_source(means, prefix='concept_docs')
    current_student = {
        'recall@100': 0.8324372235335838,
        'mrr@20': 0.8290817552686638,
        'ndcg@10': 0.7225444000239104,
        'map@100': 0.6912749089218102,
    }

    query_gap = {
        key: teacher[key] - query_row[key]
        for key in METRIC_KEYS
    }
    full_gap = {
        key: current_student[key] - full_row[key]
        for key in METRIC_KEYS
    }
    if (
        query_gap['recall@100'] <= 0.010
        and query_gap['mrr@20'] <= 0.015
        and query_gap['ndcg@10'] <= 0.025
        and query_gap['map@100'] <= 0.025
    ):
        decision = 'query-side-product-research-pass'
        reason = (
            'Query concept atoms reached the inherited teacher-gap gate. '
            'Doc-side/text-only validation is still required.'
        )
    elif (
        full_row['ndcg@10'] > current_student['ndcg@10']
        and full_row['map@100'] > current_student['map@100']
    ):
        decision = 'concept-doc-promote-for-next-round'
        reason = (
            'Full concept-doc route beat current text-student ranking quality.'
        )
    else:
        decision = 'parked-after-m28-control'
        reason = (
            'Concept atoms have recall signal but do not beat current '
            'text-student NDCG/MAP or close the teacher ranking gap.'
        )

    return {
        'best_query_concept_teacher_docs': {
            'source': query_source,
            'quality': query_row,
            'gap_to_teacher': query_gap,
        },
        'best_concept_docs': {
            'source': full_source,
            'quality': full_row,
            'gap_to_current_student': full_gap,
        },
        'teacher_16384': teacher,
        'current_student': current_student,
        't3_decision': decision,
        'reason': reason,
    }


def copy_outputs(
    *,
    output_dir: Path,
    stable_root: Path,
) -> None:
    ensure_dir(stable_root)
    for filename in ['m28_concept_encoder.json', 'summary.md']:
        source = output_dir / filename
        if source.exists():
            (stable_root / filename).write_text(
                source.read_text(encoding='utf-8'),
                encoding='utf-8',
            )


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] M28 concept encoder start', flush=True)
        config_results: dict[str, Any] = {
            'dataset': dataset,
            'rows': {},
            'configs': {},
        }
        for token_top_k in parse_int_csv(args.token_top_k):
            for active_dims in parse_int_csv(args.active_dims):
                result = evaluate_dataset(
                    dataset=dataset,
                    args=args,
                    token_top_k=token_top_k,
                    active_dims=active_dims,
                )
                config_key = f't{token_top_k}_a{active_dims}'
                config_results['configs'][config_key] = {
                    'elapsed_ms': result['elapsed_ms'],
                    'stats': result['stats'],
                    'index': result['index'],
                }
                config_results['rows'].update(result['rows'])
        results[dataset] = config_results

    means = aggregate_results(results=results)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'teacher_run': args.teacher_run,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'top_k': args.top_k,
            'token_top_k': args.token_top_k,
            'active_dims': args.active_dims,
            'sae_weights': args.sae_weights,
            'modes': args.modes,
            'max_queries': args.max_queries,
        },
        'results': results,
        'means': means,
        'decisions': make_decisions(means),
    }
    write_json(args.output_dir / 'm28_concept_encoder.json', payload)
    render_markdown(payload=payload, output_path=args.output_dir / 'summary.md')
    copy_outputs(output_dir=args.output_dir, stable_root=args.stable_root)
    print(f'wrote M28 concept encoder -> {args.output_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
