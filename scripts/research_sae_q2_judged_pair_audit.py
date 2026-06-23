#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit whether top-rank regressions have judged nonrelevant blockers '
            'that are safe to use as repair negatives.'
        ),
    )
    parser.add_argument('--ranking-root', type=Path, required=True)
    parser.add_argument('--corpus-base', type=Path, required=True)
    parser.add_argument(
        '--rankings-filename',
        default='m311_full_corpus_latent_bm25_rankings.jsonl',
    )
    parser.add_argument('--scorer-key', default='bm25_latent_bm25_score_fusion')
    parser.add_argument('--main-label', required=True)
    parser.add_argument('--compare-label', action='append', required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--max-blockers-per-query', type=int, default=20)
    parser.add_argument('--max-examples', type=int, default=25)
    parser.add_argument('--include-doc-text', action='store_true')
    parser.add_argument('--max-doc-text-chars', type=int, default=500)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    raw = json.loads(path.read_text(encoding='utf-8'))
    return {
        str(query_id): {str(doc_id): float(score) for doc_id, score in docs.items()}
        for query_id, docs in raw.items()
    }


def load_rankings(
    *,
    ranking_root: Path,
    label: str,
    dataset: str,
    filename: str,
) -> dict[str, dict[str, Any]]:
    path = ranking_root / label / dataset / 'eval' / filename
    rows = load_jsonl(path)
    return {str(row['query_id']): row for row in rows}


def rank_of_first_relevant(
    ranking: list[Any],
    relevant: set[str],
) -> tuple[int | None, str | None]:
    for index, pair in enumerate(ranking, start=1):
        doc_id = str(pair[0])
        if doc_id in relevant:
            return index, doc_id
    return None, None


def rank_value(rank: int | None) -> float:
    return float(rank) if rank is not None else math.inf


def hit_at(rank: int | None, cutoff: int) -> bool:
    return rank is not None and rank <= cutoff


def classify_doc(qrels_for_query: dict[str, float], doc_id: str) -> tuple[str, float | None]:
    score = qrels_for_query.get(str(doc_id))
    if score is None:
        return 'unjudged', None
    if score <= 0.0:
        return 'judged_nonrelevant', score
    return 'judged_positive', score


def blocker_docs(
    ranking: list[Any],
    *,
    first_relevant_rank: int | None,
    top_k: int,
) -> list[tuple[int, str, float]]:
    limit = min(len(ranking), top_k)
    if first_relevant_rank is not None:
        limit = min(limit, max(0, first_relevant_rank - 1))
    docs: list[tuple[int, str, float]] = []
    for position, pair in enumerate(ranking[:limit], start=1):
        score = float(pair[1]) if len(pair) > 1 else 0.0
        docs.append((position, str(pair[0]), score))
    return docs


def load_doc_texts(
    *,
    corpus_base: Path,
    dataset_doc_ids: dict[str, set[str]],
    max_chars: int,
) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for dataset, needed in dataset_doc_ids.items():
        out[dataset] = {}
        if not needed:
            continue
        path = corpus_base / dataset / 'documents.jsonl'
        with path.open('r', encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                doc_id = str(row.get('id'))
                if doc_id not in needed:
                    continue
                text = str(row.get('text') or '')
                title = ((row.get('metadata') or {}).get('title') or '')
                if title:
                    text = f'{title}\n{text}'
                out[dataset][doc_id] = text[:max_chars]
                if len(out[dataset]) >= len(needed):
                    break
    return out


def audit_comparison(
    *,
    main_rows: dict[str, dict[str, Any]],
    compare_rows: dict[str, dict[str, Any]],
    qrels: dict[str, dict[str, float]],
    scorer_key: str,
    main_label: str,
    compare_label: str,
    top_k: int,
    max_blockers_per_query: int,
    max_examples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str]]:
    counters: Counter[str] = Counter()
    blocker_class_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    needed_doc_ids: set[str] = set()

    for query_id in sorted(set(main_rows) & set(compare_rows)):
        main_row = main_rows[query_id]
        compare_row = compare_rows[query_id]
        relevant = {str(value) for value in main_row.get('relevant') or []}
        main_ranking = main_row.get(scorer_key) or []
        compare_ranking = compare_row.get(scorer_key) or []
        main_rank, main_doc = rank_of_first_relevant(main_ranking, relevant)
        compare_rank, compare_doc = rank_of_first_relevant(compare_ranking, relevant)
        if rank_value(compare_rank) >= rank_value(main_rank):
            continue

        counters['regression_queries'] += 1
        if hit_at(compare_rank, 20) and not hit_at(main_rank, 20):
            counters['compare_top20_to_main_miss20'] += 1
        if hit_at(compare_rank, 100) and not hit_at(main_rank, 100):
            counters['compare_top100_to_main_miss100'] += 1
        if main_rank is None:
            counters['main_missing_relevant_topk'] += 1
        if compare_rank is not None:
            counters['compare_has_relevant_topk'] += 1

        qrels_for_query = qrels.get(query_id, {})
        blockers = []
        safe_pair_count = 0
        for position, doc_id, score in blocker_docs(
            main_ranking,
            first_relevant_rank=main_rank,
            top_k=top_k,
        ):
            cls, judgment = classify_doc(qrels_for_query, doc_id)
            blocker_class_counts[cls] += 1
            counters['main_blockers_before_relevant'] += 1
            if cls == 'judged_nonrelevant':
                safe_pair_count += 1
            if len(blockers) < max_blockers_per_query:
                blockers.append({
                    'rank': position,
                    'doc_id': doc_id,
                    'score': score,
                    'judgment_class': cls,
                    'judgment_score': judgment,
                })
                needed_doc_ids.add(doc_id)
        if safe_pair_count:
            counters['regression_queries_with_safe_judged_negative'] += 1
            counters['safe_judged_negative_pairs'] += safe_pair_count
        else:
            counters['regression_queries_without_safe_judged_negative'] += 1

        if len(examples) < max_examples:
            if main_doc is not None:
                needed_doc_ids.add(main_doc)
            if compare_doc is not None:
                needed_doc_ids.add(compare_doc)
            examples.append({
                'query_id': query_id,
                'query_text': str(main_row.get('query_text') or ''),
                'relevant': sorted(relevant),
                f'{main_label}_first_relevant_rank': main_rank,
                f'{main_label}_first_relevant_doc_id': main_doc,
                f'{compare_label}_first_relevant_rank': compare_rank,
                f'{compare_label}_first_relevant_doc_id': compare_doc,
                f'{main_label}_blockers': blockers,
                'safe_judged_negative_pairs': safe_pair_count,
            })

    summary = {
        **dict(counters),
        'blocker_judgment_classes': dict(blocker_class_counts),
    }
    for key in (
        'regression_queries',
        'compare_top20_to_main_miss20',
        'compare_top100_to_main_miss100',
        'main_missing_relevant_topk',
        'compare_has_relevant_topk',
        'main_blockers_before_relevant',
        'regression_queries_with_safe_judged_negative',
        'regression_queries_without_safe_judged_negative',
        'safe_judged_negative_pairs',
    ):
        summary.setdefault(key, 0)
    return summary, examples, needed_doc_ids


def qrels_coverage(qrels: dict[str, dict[str, float]]) -> dict[str, Any]:
    scores = [float(score) for docs in qrels.values() for score in docs.values()]
    return {
        'queries': len(qrels),
        'judged_pairs': len(scores),
        'positive_pairs': sum(1 for score in scores if score > 0.0),
        'nonpositive_pairs': sum(1 for score in scores if score <= 0.0),
        'unique_scores': sorted(set(scores)),
    }


def attach_doc_texts(
    examples: list[dict[str, Any]],
    *,
    doc_texts: dict[str, str],
    main_label: str,
) -> None:
    for example in examples:
        for key in ('first_relevant_doc_id',):
            doc_id = example.get(f'{main_label}_{key}')
            if doc_id in doc_texts:
                example[f'{main_label}_{key}_text'] = doc_texts[doc_id]
        for blocker in example.get(f'{main_label}_blockers', []):
            doc_id = blocker.get('doc_id')
            if doc_id in doc_texts:
                blocker['text'] = doc_texts[doc_id]


def render_md(payload: dict[str, Any]) -> str:
    lines = [
        '# Q2 Stage-B B16 Judged Pair Audit',
        '',
        '## Qrels Coverage',
        '',
        '| dataset | judged pairs | positive | nonpositive | scores |',
        '|---|---:|---:|---:|---|',
    ]
    for dataset, coverage in payload['qrels_coverage'].items():
        lines.append(
            '| {dataset} | {judged} | {positive} | {nonpositive} | {scores} |'.format(
                dataset=dataset,
                judged=coverage['judged_pairs'],
                positive=coverage['positive_pairs'],
                nonpositive=coverage['nonpositive_pairs'],
                scores=coverage['unique_scores'],
            ),
        )
    lines.extend(['', '## Regression Pair Availability', ''])
    for compare_label, by_dataset in payload['comparisons'].items():
        lines.append(f"### {payload['main_label']} vs {compare_label}")
        lines.append('')
        lines.append(
            '| dataset | regressions | blockers | unjudged blockers | '
            'judged nonrel blockers | safe pair queries | safe pairs |'
        )
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for dataset, row in by_dataset.items():
            classes = row['summary']['blocker_judgment_classes']
            lines.append(
                '| {dataset} | {regressions} | {blockers} | {unjudged} | '
                '{nonrel} | {safe_queries} | {safe_pairs} |'.format(
                    dataset=dataset,
                    regressions=row['summary']['regression_queries'],
                    blockers=row['summary']['main_blockers_before_relevant'],
                    unjudged=classes.get('unjudged', 0),
                    nonrel=classes.get('judged_nonrelevant', 0),
                    safe_queries=row['summary'][
                        'regression_queries_with_safe_judged_negative'
                    ],
                    safe_pairs=row['summary']['safe_judged_negative_pairs'],
                ),
            )
        lines.append('')
    lines.extend([
        '## Decision',
        '',
        'Current M311 FIQA/NFCorpus/SciFact roots do not contain explicit nonpositive qrels. '
        'Regression blockers are therefore unjudged, not safe judged negatives. '
        'Do not train repair pairs from these blockers without external adjudication or a '
        'different qrels source with explicit nonrelevant judgments.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    qrels_by_dataset = {
        dataset: load_qrels(args.corpus_base / dataset / 'quality_qrels.json')
        for dataset in args.dataset
    }
    qrels_payload = {
        dataset: qrels_coverage(qrels)
        for dataset, qrels in qrels_by_dataset.items()
    }

    comparisons: dict[str, dict[str, Any]] = {}
    dataset_doc_ids: dict[str, set[str]] = defaultdict(set)
    for compare_label in args.compare_label:
        comparisons[compare_label] = {}
        for dataset in args.dataset:
            main_rows = load_rankings(
                ranking_root=args.ranking_root,
                label=args.main_label,
                dataset=dataset,
                filename=args.rankings_filename,
            )
            compare_rows = load_rankings(
                ranking_root=args.ranking_root,
                label=compare_label,
                dataset=dataset,
                filename=args.rankings_filename,
            )
            summary, examples, needed_doc_ids = audit_comparison(
                main_rows=main_rows,
                compare_rows=compare_rows,
                qrels=qrels_by_dataset[dataset],
                scorer_key=args.scorer_key,
                main_label=args.main_label,
                compare_label=compare_label,
                top_k=args.top_k,
                max_blockers_per_query=args.max_blockers_per_query,
                max_examples=args.max_examples,
            )
            dataset_doc_ids[dataset].update(needed_doc_ids)
            comparisons[compare_label][dataset] = {
                'summary': summary,
                'examples': examples,
            }

    doc_texts_by_dataset: dict[str, dict[str, str]] = {}
    if args.include_doc_text:
        doc_texts_by_dataset = load_doc_texts(
            corpus_base=args.corpus_base,
            dataset_doc_ids=dataset_doc_ids,
            max_chars=args.max_doc_text_chars,
        )
        for by_dataset in comparisons.values():
            for dataset, row in by_dataset.items():
                attach_doc_texts(
                    row['examples'],
                    doc_texts=doc_texts_by_dataset.get(dataset, {}),
                    main_label=args.main_label,
                )

    payload = {
        'ranking_root': str(args.ranking_root),
        'corpus_base': str(args.corpus_base),
        'rankings_filename': args.rankings_filename,
        'scorer_key': args.scorer_key,
        'main_label': args.main_label,
        'compare_labels': args.compare_label,
        'datasets': args.dataset,
        'qrels_coverage': qrels_payload,
        'comparisons': comparisons,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_md(payload), encoding='utf-8')
    print(json.dumps({
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
