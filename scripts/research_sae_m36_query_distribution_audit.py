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
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

from benchmark_pg18_quality_matrix import average_precision_at, ndcg_at
from research_sae_common import (
    EmbeddingRecord,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    read_json,
    tokenize,
    write_json,
)
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_PREFIX_CACHE,
    build_context,
)
from research_sae_text_atom_train import DEFAULT_DATA_ROOT


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_ROOT = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m32_teacher'
    / 'm32-train-20k-q300'
)
DEFAULT_TEST_ROOT = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m32_splits'
    / 'm32-test-official'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m36/query-distribution-audit'
STOPWORDS = {
    'a', 'about', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can',
    'could', 'did', 'do', 'does', 'for', 'from', 'has', 'have', 'how',
    'in', 'is', 'it', 'known', 'of', 'on', 'or', 'should', 'that', 'the',
    'to', 'was', 'were', 'what', 'when', 'where', 'which', 'who', 'why',
    'will', 'with', 'would',
}
QUESTION_STARTS = {
    'what', 'why', 'how', 'which', 'when', 'where', 'who', 'whom', 'whose',
    'does', 'do', 'did', 'is', 'are', 'can', 'could', 'should', 'would',
    'will',
}
HARD_DATASETS = ('trec-covid', 'msmarco', 'dbpedia-entity')
METRIC_KEYS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass(frozen=True)
class Surface:
    name: str
    root: Path
    teacher_aware: bool
    quality_claim_allowed: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit real query distribution before M36 training. The script '
            'compares current eval, M32 train-teacher, and optional M32 '
            'official-test artifacts without using test queries as training '
            'evidence.'
        ),
    )
    parser.add_argument('--current-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--test-root', type=Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--high-df-threshold', type=float, default=0.10)
    parser.add_argument('--many-positive-threshold', type=int, default=100)
    parser.add_argument('--teacher-advantage-threshold', type=float, default=0.10)
    parser.add_argument('--max-sample-queries', type=int, default=12)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return {
        str(query_id): {
            str(doc_id): float(score)
            for doc_id, score in docs.items()
            if float(score) > 0.0
        }
        for query_id, docs in read_json(path).items()
    }


def build_doc_df(documents: Sequence[EmbeddingRecord]) -> tuple[dict[str, int], int]:
    df: dict[str, int] = defaultdict(int)
    for document in documents:
        for token in set(tokenize(document.text)):
            df[token] += 1
    return dict(df), len(documents)


def content_tokens(text: str) -> list[str]:
    return [
        token
        for token in tokenize(text)
        if token not in STOPWORDS and not token.isdigit() and len(token) > 1
    ]


def query_shape(text: str) -> dict[str, Any]:
    tokens = tokenize(text)
    first = tokens[0] if tokens else ''
    return {
        'token_count': len(tokens),
        'content_token_count': len(content_tokens(text)),
        'question_like': bool('?' in text or first in QUESTION_STARTS),
        'question_word': first if first in QUESTION_STARTS else '',
        'keyword_like': bool(len(tokens) <= 6 and '?' not in text),
        'long_natural_language': bool(len(tokens) >= 16 or '?' in text),
    }


def df_features(
    *,
    query_text: str,
    doc_df: dict[str, int],
    doc_count: int,
    high_df_threshold: float,
) -> dict[str, float]:
    tokens = content_tokens(query_text)
    if not tokens or doc_count <= 0:
        return {
            'content_mean_df': 0.0,
            'content_max_df': 0.0,
            'content_high_df_share': 0.0,
        }
    fractions = [doc_df.get(token, 0) / doc_count for token in tokens]
    return {
        'content_mean_df': statistics.fmean(fractions),
        'content_max_df': max(fractions),
        'content_high_df_share': (
            sum(1 for value in fractions if value >= high_df_threshold)
            / len(fractions)
        ),
    }


def ranking_metric(rows: list[tuple[str, float]], qrels: dict[str, float]) -> dict[str, float]:
    ranked_ids = [doc_id for doc_id, _score in rows]
    positives = {doc_id for doc_id, score in qrels.items() if score > 0.0}
    hits = sum(1 for doc_id in ranked_ids[:100] if doc_id in positives)
    return {
        'recall@100': hits / max(1, len(positives)),
        'ndcg@10': ndcg_at(ranked_ids, qrels, 10) or 0.0,
        'map@100': average_precision_at(ranked_ids, qrels, 100) or 0.0,
    }


def ranking_entropy(rows: list[tuple[str, float]]) -> float:
    scores = [max(0.0, score) for _doc_id, score in rows]
    total = sum(scores)
    if total <= 0.0 or len(scores) <= 1:
        return 0.0
    entropy = 0.0
    for score in scores:
        if score <= 0.0:
            continue
        prob = score / total
        entropy -= prob * math.log(prob)
    return entropy / math.log(len(scores))


def top_score_concentration(rows: list[tuple[str, float]], k: int = 10) -> float:
    scores = [max(0.0, score) for _doc_id, score in rows[:k]]
    total = sum(scores)
    if total <= 0.0:
        return 0.0
    return scores[0] / total


def overlap_at(
    left: list[tuple[str, float]],
    right: list[tuple[str, float]],
    k: int,
) -> float:
    left_ids = {doc_id for doc_id, _score in left[:k]}
    right_ids = {doc_id for doc_id, _score in right[:k]}
    union = left_ids | right_ids
    if not union:
        return 0.0
    return len(left_ids & right_ids) / len(union)


def latent_stats(context: Any, query_id: str) -> dict[str, float]:
    latents = {
        row.record_id: row
        for row in context.query_latents
    }
    latent = latents.get(query_id)
    if latent is None or not latent.weights:
        return {
            'query_atom_entropy': 0.0,
            'query_top_atom_mass': 0.0,
            'predicted_sae_fanout': 0.0,
        }
    total = sum(max(0.0, weight) for weight in latent.weights)
    if total <= 0.0:
        return {
            'query_atom_entropy': 0.0,
            'query_top_atom_mass': 0.0,
            'predicted_sae_fanout': 0.0,
        }
    probs = [max(0.0, weight) / total for weight in latent.weights]
    entropy = -sum(prob * math.log(prob) for prob in probs if prob > 0.0)
    entropy /= max(1.0, math.log(len(probs)))
    fanout = 0.0
    for dim, prob in zip(latent.dimensions, probs):
        fanout += prob * len(context.teacher_postings.get(('sae', str(dim)), []))
    return {
        'query_atom_entropy': entropy,
        'query_top_atom_mass': max(probs),
        'predicted_sae_fanout': fanout,
    }


def label_buckets(row: dict[str, Any], args: argparse.Namespace) -> list[str]:
    buckets: list[str] = []
    teacher_map_delta = row.get('teacher_minus_bm25_map') or 0.0
    bm25_map_delta = row.get('bm25_minus_teacher_map') or 0.0
    if (
        row['content_mean_df'] >= args.high_df_threshold
        or row['content_high_df_share'] >= 0.25
    ):
        buckets.append('broad_high_df')
    if row['qrel_count'] >= args.many_positive_threshold:
        buckets.append('many_positive')
    if teacher_map_delta >= args.teacher_advantage_threshold:
        buckets.append('semantic_heavy')
    if (
        bm25_map_delta >= 0.025
        and row['content_mean_df'] < args.high_df_threshold
    ):
        buckets.append('lexical_heavy')
    if row['keyword_like']:
        buckets.append('short_keyword')
    if row['long_natural_language']:
        buckets.append('long_natural_language')
    if not buckets:
        buckets.append('ordinary')
    return buckets


def materialized_surface_has_teacher(dataset_dir: Path, teacher_run: str) -> bool:
    teacher_dir = dataset_dir / teacher_run
    return (
        (teacher_dir / 'doc_latents.jsonl').exists()
        and (teacher_dir / 'query_latents.jsonl').exists()
    )


def build_teacher_context(
    *,
    surface: Surface,
    dataset: str,
    args: argparse.Namespace,
) -> Any | None:
    dataset_dir = surface.root / dataset
    if not surface.teacher_aware:
        return None
    if not materialized_surface_has_teacher(dataset_dir, args.teacher_run):
        return None
    context_args = SimpleNamespace(
        data_root=surface.root,
        teacher_run=args.teacher_run,
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        bm25_weight=args.bm25_weight,
        teacher_sae_weight=args.teacher_sae_weight,
        top_k=args.top_k,
        prefix_cache_root=args.prefix_cache_root,
    )
    return build_context(dataset=dataset, args=context_args)


def row_for_query(
    *,
    surface: Surface,
    dataset: str,
    query: EmbeddingRecord,
    qrels: dict[str, float],
    doc_df: dict[str, int],
    doc_count: int,
    context: Any | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    shape = query_shape(query.text)
    row: dict[str, Any] = {
        'surface': surface.name,
        'dataset': dataset,
        'query_id': query.record_id,
        'query_text': query.text,
        'quality_claim_allowed': surface.quality_claim_allowed,
        'qrel_count': len(qrels),
        'max_possible_recall@100': min(100, len(qrels)) / max(1, len(qrels)),
        **shape,
        **df_features(
            query_text=query.text,
            doc_df=doc_df,
            doc_count=doc_count,
            high_df_threshold=args.high_df_threshold,
        ),
    }
    if context is not None:
        teacher_rows = context.teacher_rankings.get(query.record_id, [])
        bm25_rows = context.bm25_rankings.get(query.record_id, [])
        teacher_metrics = ranking_metric(teacher_rows, qrels)
        bm25_metrics = ranking_metric(bm25_rows, qrels)
        row.update(
            {
                'bm25_concentration@10': top_score_concentration(bm25_rows),
                'teacher_concentration@10': top_score_concentration(teacher_rows),
                'teacher_entropy@100': ranking_entropy(teacher_rows),
                'teacher_bm25_overlap@20': overlap_at(
                    teacher_rows,
                    bm25_rows,
                    20,
                ),
                'teacher_bm25_overlap@100': overlap_at(
                    teacher_rows,
                    bm25_rows,
                    100,
                ),
                'teacher_recall@100': teacher_metrics['recall@100'],
                'bm25_recall@100': bm25_metrics['recall@100'],
                'teacher_ndcg@10': teacher_metrics['ndcg@10'],
                'bm25_ndcg@10': bm25_metrics['ndcg@10'],
                'teacher_map@100': teacher_metrics['map@100'],
                'bm25_map@100': bm25_metrics['map@100'],
                'teacher_minus_bm25_ndcg': (
                    teacher_metrics['ndcg@10'] - bm25_metrics['ndcg@10']
                ),
                'teacher_minus_bm25_map': (
                    teacher_metrics['map@100'] - bm25_metrics['map@100']
                ),
                'bm25_minus_teacher_map': (
                    bm25_metrics['map@100'] - teacher_metrics['map@100']
                ),
            }
        )
        row.update(latent_stats(context, query.record_id))
    else:
        row.update(
            {
                'bm25_concentration@10': None,
                'teacher_concentration@10': None,
                'teacher_entropy@100': None,
                'teacher_bm25_overlap@20': None,
                'teacher_bm25_overlap@100': None,
                'teacher_recall@100': None,
                'bm25_recall@100': None,
                'teacher_ndcg@10': None,
                'bm25_ndcg@10': None,
                'teacher_map@100': None,
                'bm25_map@100': None,
                'teacher_minus_bm25_ndcg': None,
                'teacher_minus_bm25_map': None,
                'bm25_minus_teacher_map': None,
                'query_atom_entropy': None,
                'query_top_atom_mass': None,
                'predicted_sae_fanout': None,
            }
        )
    row['buckets'] = label_buckets(row, args)
    return row


def audit_dataset(
    *,
    surface: Surface,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    dataset_dir = surface.root / dataset
    if not dataset_dir.exists():
        return [], None
    required = [
        dataset_dir / 'documents.jsonl',
        dataset_dir / 'queries.jsonl',
        dataset_dir / 'quality_qrels.json',
    ]
    if any(not path.exists() for path in required):
        return [], None
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    qrels_by_query = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    doc_df, doc_count = build_doc_df(documents)
    context = build_teacher_context(surface=surface, dataset=dataset, args=args)
    rows = [
        row_for_query(
            surface=surface,
            dataset=dataset,
            query=query,
            qrels=qrels_by_query.get(query.record_id, {}),
            doc_df=doc_df,
            doc_count=doc_count,
            context=context,
            args=args,
        )
        for query in queries
        if query.record_id in qrels_by_query
    ]
    manifest = {
        'surface': surface.name,
        'dataset': dataset,
        'root': str(dataset_dir),
        'documents': len(documents),
        'queries': len(rows),
        'qrel_pairs': sum(len(row) for row in qrels_by_query.values()),
        'teacher_aware': context is not None,
        'quality_claim_allowed': surface.quality_claim_allowed,
    }
    return rows, manifest


def mean_or_none(values: Iterable[Any]) -> float | None:
    nums = [float(value) for value in values if value is not None]
    if not nums:
        return None
    return statistics.fmean(nums)


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - index) + ordered[high] * (index - low)


def summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    bucket_counts: Counter[str] = Counter()
    for row in rows:
        bucket_counts.update(row['buckets'])
    qrel_counts = [float(row['qrel_count']) for row in rows]
    return {
        'queries': len(rows),
        'mean_token_count': mean_or_none(row['token_count'] for row in rows),
        'mean_content_df': mean_or_none(row['content_mean_df'] for row in rows),
        'p90_content_df': percentile(
            [float(row['content_mean_df']) for row in rows],
            0.90,
        ),
        'mean_qrel_count': mean_or_none(qrel_counts),
        'p90_qrel_count': percentile(qrel_counts, 0.90),
        'mean_teacher_minus_bm25_map': mean_or_none(
            row.get('teacher_minus_bm25_map') for row in rows
        ),
        'mean_teacher_minus_bm25_ndcg': mean_or_none(
            row.get('teacher_minus_bm25_ndcg') for row in rows
        ),
        'mean_teacher_bm25_overlap@100': mean_or_none(
            row.get('teacher_bm25_overlap@100') for row in rows
        ),
        'mean_bm25_concentration@10': mean_or_none(
            row.get('bm25_concentration@10') for row in rows
        ),
        'mean_teacher_entropy@100': mean_or_none(
            row.get('teacher_entropy@100') for row in rows
        ),
        'bucket_counts': dict(sorted(bucket_counts.items())),
    }


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_surface: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_surface[row['surface']].append(row)
        by_dataset[(row['surface'], row['dataset'])].append(row)
        for bucket in row['buckets']:
            by_bucket[(row['surface'], bucket)].append(row)
    return {
        'surfaces': {
            surface: summarize_group(items)
            for surface, items in sorted(by_surface.items())
        },
        'datasets': {
            f'{surface}/{dataset}': summarize_group(items)
            for (surface, dataset), items in sorted(by_dataset.items())
        },
        'buckets': {
            f'{surface}/{bucket}': summarize_group(items)
            for (surface, bucket), items in sorted(by_bucket.items())
        },
    }


def hard_bucket_name(row: dict[str, Any]) -> bool:
    buckets = set(row['buckets'])
    return bool(
        'broad_high_df' in buckets
        and (
            'many_positive' in buckets
            or 'semantic_heavy' in buckets
        )
    )


def trec_like_bucket_name(row: dict[str, Any]) -> bool:
    buckets = set(row['buckets'])
    return 'broad_high_df' in buckets and 'many_positive' in buckets


def coverage_decision(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_surface = defaultdict(list)
    for row in rows:
        by_surface[row['surface']].append(row)
    hard_counts = {
        surface: sum(1 for row in items if hard_bucket_name(row))
        for surface, items in by_surface.items()
    }
    trec_like_counts = {
        surface: sum(1 for row in items if trec_like_bucket_name(row))
        for surface, items in by_surface.items()
    }
    train_trec_like = trec_like_counts.get('m32_train_teacher', 0)
    current_trec_like = trec_like_counts.get('current_eval', 0)
    has_trec_like_coverage = train_trec_like >= max(
        10,
        int(current_trec_like * 0.25),
    )
    if has_trec_like_coverage:
        decision = 'real_query_replay_allowed'
        rationale = (
            'M32 train has enough broad/high-DF many-positive coverage to run '
            'M36.1 before synthetic query work.'
        )
    else:
        decision = 'needs_validated_synthetic_queries'
        rationale = (
            'M32 train has broad or semantic-heavy queries, but it does not '
            'cover enough broad/high-DF many-positive TREC-like queries. '
            'Synthetic query validation or additional real train queries are '
            'needed before expecting another training run to solve this '
            'blocker.'
        )
    return {
        'decision': decision,
        'rationale': rationale,
        'hard_bucket_counts': dict(sorted(hard_counts.items())),
        'trec_like_counts': dict(sorted(trec_like_counts.items())),
        'train_trec_like_count': train_trec_like,
        'current_trec_like_count': current_trec_like,
    }


def query_samples(
    rows: Sequence[dict[str, Any]],
    *,
    max_samples: int,
) -> list[dict[str, Any]]:
    hard = [row for row in rows if trec_like_bucket_name(row)]
    if not hard:
        hard = [row for row in rows if hard_bucket_name(row)]
    hard.sort(
        key=lambda row: (
            row.get('teacher_minus_bm25_map') or 0.0,
            row['qrel_count'],
            row['content_mean_df'],
        ),
        reverse=True,
    )
    return [
        {
            'surface': row['surface'],
            'dataset': row['dataset'],
            'query_id': row['query_id'],
            'query_text': row['query_text'],
            'buckets': row['buckets'],
            'qrel_count': row['qrel_count'],
            'content_mean_df': row['content_mean_df'],
            'teacher_minus_bm25_map': row.get('teacher_minus_bm25_map'),
        }
        for row in hard[:max_samples]
    ]


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.4f}'
    return str(value)


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M36 Query Distribution Audit',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `decision`: `{payload['decision']['decision']}`",
        '',
        '## Decision',
        '',
        payload['decision']['rationale'],
        '',
        '## Surface Summary',
        '',
        (
            '| Surface | Queries | Mean content DF | P90 content DF | '
            'Mean qrels/query | Mean teacher-BM25 MAP delta | TREC-like buckets |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for surface, row in payload['summary']['surfaces'].items():
        lines.append(
            f'| `{surface}` | {row["queries"]} | '
            f'{fmt(row["mean_content_df"])} | {fmt(row["p90_content_df"])} | '
            f'{fmt(row["mean_qrel_count"])} | '
            f'{fmt(row["mean_teacher_minus_bm25_map"])} | '
            f'{payload["decision"]["trec_like_counts"].get(surface, 0)} |'
        )
    lines.extend(
        [
            '',
            '## Hard Dataset Summary',
            '',
            (
                '| Surface/Dataset | Queries | Mean content DF | '
                'Mean qrels/query | Mean teacher-BM25 MAP delta | Buckets |'
            ),
            '| --- | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    for key, row in payload['summary']['datasets'].items():
        _surface, dataset = key.split('/', 1)
        if dataset not in HARD_DATASETS:
            continue
        buckets = ', '.join(
            f'{name}:{count}'
            for name, count in row['bucket_counts'].items()
        )
        lines.append(
            f'| `{key}` | {row["queries"]} | {fmt(row["mean_content_df"])} | '
            f'{fmt(row["mean_qrel_count"])} | '
            f'{fmt(row["mean_teacher_minus_bm25_map"])} | `{buckets}` |'
        )
    lines.extend(
        [
            '',
            '## Hard Bucket Samples',
            '',
            '| Surface | Dataset | Query | Buckets | Qrels | Mean DF | Teacher-BM25 MAP delta |',
            '| --- | --- | --- | --- | ---: | ---: | ---: |',
        ]
    )
    for row in payload['hard_query_samples']:
        query = row['query_text'].replace('|', '\\|')
        buckets = ','.join(row['buckets'])
        lines.append(
            f'| `{row["surface"]}` | `{row["dataset"]}` | {query} | '
            f'`{buckets}` | {row["qrel_count"]} | '
            f'{fmt(row["content_mean_df"])} | '
            f'{fmt(row["teacher_minus_bm25_map"])} |'
        )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            (
                'This audit is a distribution and coverage check. It does not '
                'promote a model and it does not make product quality claims.'
            ),
            '',
            (
                'If `m32_train_teacher` has weak TREC-like coverage, M36.1 '
                'should not be expected to solve `trec-covid` by ordinary '
                'reweighting. In that case M36.2 must validate a better '
                'synthetic query source before training.'
            ),
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    started = time.perf_counter()
    surfaces = [
        Surface(
            'current_eval',
            args.current_root,
            True,
            True,
        ),
        Surface(
            'm32_train_teacher',
            args.train_root,
            True,
            True,
        ),
        Surface(
            'm32_official_test_artifact',
            args.test_root,
            False,
            False,
        ),
    ]
    all_rows: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    for surface in surfaces:
        for dataset in args.datasets:
            rows, manifest = audit_dataset(surface=surface, dataset=dataset, args=args)
            all_rows.extend(rows)
            if manifest is not None:
                manifests.append(manifest)
            if manifest is not None:
                print(
                    f'[{surface.name}/{dataset}] queries={manifest["queries"]} '
                    f'teacher_aware={manifest["teacher_aware"]}',
                    flush=True,
                )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'current_root': str(args.current_root),
            'train_root': str(args.train_root),
            'test_root': str(args.test_root),
            'datasets': args.datasets,
            'teacher_run': args.teacher_run,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'top_k': args.top_k,
            'high_df_threshold': args.high_df_threshold,
            'many_positive_threshold': args.many_positive_threshold,
            'teacher_advantage_threshold': args.teacher_advantage_threshold,
        },
        'manifests': manifests,
        'summary': summarize(all_rows),
        'decision': coverage_decision(all_rows),
        'hard_query_samples': query_samples(
            all_rows,
            max_samples=args.max_sample_queries,
        ),
        'query_rows': all_rows,
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(args.output_dir / 'm36_query_distribution_audit.json', payload)
    render_markdown(payload, args.output_dir / 'm36_query_distribution_audit.md')
    print(f'wrote M36 query distribution audit -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
