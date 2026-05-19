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
from typing import Any, Iterable, Sequence

from research_sae_common import (
    EmbeddingRecord,
    ensure_dir,
    load_embedding_records,
    read_json,
    tokenize,
    write_json,
)
from research_sae_m36_query_distribution_audit import (
    HARD_DATASETS,
    content_tokens,
    df_features,
    query_shape,
    trec_like_bucket_name,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = (
    REPO_ROOT
    / 'results/sae/m36/query-distribution-audit/m36_query_distribution_audit.json'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m36/synthetic-query-validation'
DEFAULT_SYNTHETIC_ROOTS = [
    (
        'm35_q100',
        Path('/Volumes/Betty/Tmp')
        / 'psql_bm25s_sae_m35_teacher_neighborhood'
        / 'm35-neighborhood-q100',
    ),
    (
        'm35b_diverse_q100',
        Path('/Volumes/Betty/Tmp')
        / 'psql_bm25s_sae_m35_teacher_neighborhood_v2'
        / 'm35-neighborhood-diverse-q100',
    ),
]


@dataclass(frozen=True)
class SyntheticRoot:
    name: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Validate synthetic query artifacts against the M36 hard real-query '
            'distribution before allowing another training run.'
        ),
    )
    parser.add_argument('--audit-json', type=Path, default=DEFAULT_AUDIT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--synthetic-root',
        action='append',
        default=[],
        help='Synthetic root in name=/path form. Defaults to M35 and M35b.',
    )
    parser.add_argument(
        '--allow-known-failed-defaults',
        action='store_true',
        help=(
            'Allow default M35/M35b artifacts to pass. By default they are '
            'treated as known failed training sources even if a sub-artifact '
            'matches some query-shape statistics.'
        ),
    )
    parser.add_argument('--target-surface', default='current_eval')
    parser.add_argument('--target-datasets', nargs='+', default=['trec-covid'])
    parser.add_argument('--jaccard-threshold', type=float, default=0.55)
    parser.add_argument('--content-df-tolerance', type=float, default=0.05)
    parser.add_argument('--long-share-tolerance', type=float, default=0.20)
    parser.add_argument('--duplicate-rate-max', type=float, default=0.25)
    parser.add_argument('--top-term-share-max', type=float, default=0.50)
    return parser.parse_args()


def parse_synthetic_roots(values: Sequence[str]) -> list[SyntheticRoot]:
    if not values:
        return [
            SyntheticRoot(name=name, path=path)
            for name, path in DEFAULT_SYNTHETIC_ROOTS
        ]
    roots: list[SyntheticRoot] = []
    for value in values:
        if '=' not in value:
            raise ValueError(f'expected name=/path synthetic root: {value}')
        name, path = value.split('=', 1)
        roots.append(SyntheticRoot(name=name.strip(), path=Path(path)))
    return roots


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


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def query_rows_for_dataset(
    *,
    artifact: str,
    dataset_dir: Path,
) -> list[dict[str, Any]]:
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    doc_df, doc_count = build_doc_df(documents)
    rows: list[dict[str, Any]] = []
    for query in queries:
        shape = query_shape(query.text)
        row = {
            'artifact': artifact,
            'dataset': dataset_dir.name,
            'query_id': query.record_id,
            'query_text': query.text,
            'qrel_count': len(qrels.get(query.record_id, {})),
            **shape,
            **df_features(
                query_text=query.text,
                doc_df=doc_df,
                doc_count=doc_count,
                high_df_threshold=0.10,
            ),
        }
        row['content_signature'] = sorted(set(content_tokens(query.text)))
        rows.append(row)
    return rows


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    signatures = [
        set(row['content_signature'])
        for row in rows
        if row['content_signature']
    ]
    duplicate_like = 0
    for index, sig in enumerate(signatures):
        if any(jaccard(sig, other) >= 0.55 for other in signatures[:index]):
            duplicate_like += 1
    content_terms: Counter[str] = Counter()
    for row in rows:
        content_terms.update(row['content_signature'])
    total_term_hits = sum(content_terms.values()) or 1
    top_term, top_count = content_terms.most_common(1)[0] if content_terms else ('', 0)
    return {
        'queries': len(rows),
        'mean_token_count': mean_or_none(row['token_count'] for row in rows),
        'mean_content_df': mean_or_none(row['content_mean_df'] for row in rows),
        'p90_content_df': percentile(
            [float(row['content_mean_df']) for row in rows],
            0.90,
        ),
        'question_like_share': mean_or_none(
            1.0 if row['question_like'] else 0.0 for row in rows
        ),
        'long_share': mean_or_none(
            1.0 if row['long_natural_language'] else 0.0 for row in rows
        ),
        'keyword_share': mean_or_none(
            1.0 if row['keyword_like'] else 0.0 for row in rows
        ),
        'mean_qrel_count': mean_or_none(row['qrel_count'] for row in rows),
        'duplicate_like_rate': duplicate_like / max(1, len(signatures)),
        'top_term': top_term,
        'top_term_share': top_count / total_term_hits,
        'top_terms': content_terms.most_common(12),
    }


def target_rows_from_audit(
    audit: dict[str, Any],
    *,
    surface: str,
    datasets: Sequence[str],
) -> list[dict[str, Any]]:
    dataset_set = set(datasets)
    rows = []
    for row in audit['query_rows']:
        if row['surface'] != surface or row['dataset'] not in dataset_set:
            continue
        if trec_like_bucket_name(row):
            rows.append(
                {
                    'query_text': row['query_text'],
                    'token_count': row['token_count'],
                    'content_mean_df': row['content_mean_df'],
                    'question_like': row['question_like'],
                    'long_natural_language': row['long_natural_language'],
                    'keyword_like': row['keyword_like'],
                    'qrel_count': row['qrel_count'],
                    'content_signature': sorted(set(content_tokens(row['query_text']))),
                }
            )
    return rows


def score_candidate(
    *,
    candidate: dict[str, Any],
    target: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    content_df_delta = abs(
        float(candidate['mean_content_df'] or 0.0)
        - float(target['mean_content_df'] or 0.0)
    )
    long_share_delta = abs(
        float(candidate['long_share'] or 0.0)
        - float(target['long_share'] or 0.0)
    )
    failures = []
    if content_df_delta > args.content_df_tolerance:
        failures.append('content_df_mismatch')
    if long_share_delta > args.long_share_tolerance:
        failures.append('query_shape_mismatch')
    if float(candidate['duplicate_like_rate']) > args.duplicate_rate_max:
        failures.append('low_diversity')
    if float(candidate['top_term_share']) > args.top_term_share_max:
        failures.append('top_term_dominance')
    return {
        'decision': 'passed_validation' if not failures else 'failed_validation',
        'failures': failures,
        'content_df_delta': content_df_delta,
        'long_share_delta': long_share_delta,
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M36 Synthetic Query Validation',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `target_surface`: `{payload['config']['target_surface']}`",
        f"- `target_datasets`: `{', '.join(payload['config']['target_datasets'])}`",
        '',
        '## Target',
        '',
        '| Queries | Mean token count | Mean content DF | Long share | Duplicate-like rate | Top term share |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    target = payload['target_summary']
    lines.append(
        f'| {target["queries"]} | {target["mean_token_count"]:.4f} | '
        f'{target["mean_content_df"]:.4f} | {target["long_share"]:.4f} | '
        f'{target["duplicate_like_rate"]:.4f} | '
        f'{target["top_term_share"]:.4f} |'
    )
    lines.extend(
        [
            '',
            '## Synthetic Candidates',
            '',
            (
                '| Artifact | Dataset | Decision | Queries | Mean content DF | '
                'Long share | Duplicate-like rate | Top term | Top term share | Failures |'
            ),
            '| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |',
        ]
    )
    for row in payload['candidate_summaries']:
        failures = ', '.join(row['validation']['failures']) or 'none'
        lines.append(
            f'| `{row["artifact"]}` | `{row["dataset"]}` | '
            f'`{row["validation"]["decision"]}` | {row["queries"]} | '
            f'{row["mean_content_df"]:.4f} | {row["long_share"]:.4f} | '
            f'{row["duplicate_like_rate"]:.4f} | `{row["top_term"]}` | '
            f'{row["top_term_share"]:.4f} | `{failures}` |'
        )
    lines.extend(
        [
            '',
            '## Decision',
            '',
            payload['decision']['rationale'],
            '',
            'This validation does not use synthetic labels as quality evidence. '
            'It only decides whether a synthetic query source is distributionally '
            'safe enough to enter M36 training.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    audit = json.loads(args.audit_json.read_text(encoding='utf-8'))
    synthetic_roots = parse_synthetic_roots(args.synthetic_root)
    target_rows = target_rows_from_audit(
        audit,
        surface=args.target_surface,
        datasets=args.target_datasets,
    )
    target_summary = summarize_rows(target_rows)
    candidate_summaries: list[dict[str, Any]] = []
    for root in synthetic_roots:
        for dataset_dir in sorted(root.path.iterdir() if root.path.exists() else []):
            if not dataset_dir.is_dir():
                continue
            if not all(
                (dataset_dir / name).exists()
                for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json')
            ):
                continue
            rows = query_rows_for_dataset(artifact=root.name, dataset_dir=dataset_dir)
            summary = summarize_rows(rows)
            summary.update(
                {
                    'artifact': root.name,
                    'dataset': dataset_dir.name,
                }
            )
            summary['validation'] = score_candidate(
                candidate=summary,
                target=target_summary,
                args=args,
            )
            candidate_summaries.append(summary)
    passed = [
        row
        for row in candidate_summaries
        if row['validation']['decision'] == 'passed_validation'
    ]
    if passed and (args.synthetic_root or args.allow_known_failed_defaults):
        decision = {
            'decision': 'synthetic_training_allowed',
            'rationale': (
                'At least one synthetic query artifact matches the hard '
                'real-query distribution closely enough to enter M36 training.'
            ),
        }
    elif passed:
        decision = {
            'decision': 'existing_synthetic_sources_insufficient',
            'rationale': (
                'Some default M35/M35b sub-artifacts match coarse query-shape '
                'statistics, but the full M35 training runs already failed the '
                'no-collapse gate. Do not rerun the same default synthetic '
                'sources; validate a new query generator or add real query '
                'sources first.'
            ),
        }
    else:
        decision = {
            'decision': 'synthetic_training_blocked',
            'rationale': (
                'No tested synthetic query artifact matches the hard real-query '
                'distribution. Do not train another M35-style synthetic arm; '
                'the next step must improve query generation or use additional '
                'real query sources.'
            ),
        }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'audit_json': str(args.audit_json),
            'target_surface': args.target_surface,
            'target_datasets': args.target_datasets,
            'synthetic_roots': [
                {'name': root.name, 'path': str(root.path)}
                for root in synthetic_roots
            ],
            'content_df_tolerance': args.content_df_tolerance,
            'long_share_tolerance': args.long_share_tolerance,
            'duplicate_rate_max': args.duplicate_rate_max,
            'top_term_share_max': args.top_term_share_max,
        },
        'target_summary': target_summary,
        'candidate_summaries': candidate_summaries,
        'decision': decision,
    }
    write_json(args.output_dir / 'm36_synthetic_query_validation.json', payload)
    render_markdown(payload, args.output_dir / 'm36_synthetic_query_validation.md')
    print(f'wrote M36 synthetic query validation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
