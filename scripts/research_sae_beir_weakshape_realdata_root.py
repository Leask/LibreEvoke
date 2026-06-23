#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable, Sequence


DEFAULT_BEIR_ROOT = Path('/home/huoju/leask/data/beir_official')
DEFAULT_DATASETS = ('hotpotqa', 'fever', 'fiqa', 'nfcorpus', 'scifact')
DEFAULT_SPLITS = ('train', 'dev')

TOKEN_RE = re.compile(r'[a-z0-9]+')

DATASET_SHAPES = {
    'fever': 'claim_fact_verification',
    'fiqa': 'finance_semantic_qa',
    'hotpotqa': 'short_qa_dense_neighbor',
    'msmarco': 'short_qa_dense_neighbor',
    'nfcorpus': 'short_topic_high_recall',
    'quora': 'short_qa_dense_neighbor',
    'scifact': 'citation_related_paper',
}

SHAPE_WEIGHTS = {
    'short_topic_high_recall': 1.50,
    'short_qa_dense_neighbor': 1.30,
    'claim_fact_verification': 1.25,
    'citation_related_paper': 1.20,
    'finance_semantic_qa': 1.00,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build small non-test BEIR weak-shape training roots for M130. '
            'This materializes candidate rows from local train/dev qrels, '
            'BM25-over-sampled-pool hard negatives, and random negatives.'
        ),
    )
    parser.add_argument(
        '--mode',
        choices=['build', 'refresh-dense'],
        default='build',
        help='build roots, or refresh candidate dense_scores from embeddings.',
    )
    parser.add_argument('--beir-root', type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=list(DEFAULT_DATASETS))
    parser.add_argument('--splits', nargs='+', default=list(DEFAULT_SPLITS))
    parser.add_argument('--max-queries-per-dataset-split', type=int, default=256)
    parser.add_argument('--background-docs-per-dataset', type=int, default=30000)
    parser.add_argument('--max-candidates', type=int, default=80)
    parser.add_argument('--max-positives-per-query', type=int, default=8)
    parser.add_argument('--bm25-negatives-per-query', type=int, default=56)
    parser.add_argument('--random-negatives-per-query', type=int, default=24)
    parser.add_argument('--max-pairwise-preferences', type=int, default=16)
    parser.add_argument('--seed', type=int, default=130)
    parser.add_argument('--min-text-chars', type=int, default=0)
    parser.add_argument('--max-text-chars', type=int, default=0)
    parser.add_argument(
        '--initial-dense-scores',
        choices=['bm25', 'labels'],
        default='bm25',
        help='Placeholder dense_scores before embeddings are available.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[beir_weakshape] {message}', flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def token_seed(*parts: object) -> int:
    text = ':'.join(str(part) for part in parts)
    value = 0
    for char in text:
        value = ((value * 131) + ord(char)) & 0xFFFFFFFF
    return value


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def doc_text(row: dict[str, Any], *, max_chars: int = 0) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return truncate_text(f'{title}\n{text}', max_chars)
    return truncate_text(title or text, max_chars)


def query_text(row: dict[str, Any], *, max_chars: int = 0) -> str:
    return truncate_text(str(row.get('text') or '').strip(), max_chars)


def mapped_doc_id(dataset: str, raw_id: str) -> str:
    return f'beir-realdata:{dataset}:d:{raw_id}'


def mapped_query_id(dataset: str, split: str, raw_id: str) -> str:
    return f'beir-realdata:{dataset}:{split}:q:{raw_id}'


def read_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open(encoding='utf-8') as handle:
        header = next(handle, '').rstrip('\n').split('\t')
        if len(header) < 3:
            raise ValueError(f'invalid qrels header: {path}')
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            query_id, doc_id, score_text = parts[:3]
            score = float(score_text)
            if score <= 0.0:
                continue
            current = qrels.setdefault(str(query_id), {}).get(str(doc_id))
            if current is None or score > current:
                qrels[str(query_id)][str(doc_id)] = score
    return qrels


def sample_query_ids(
    qrels: dict[str, dict[str, float]],
    *,
    limit: int,
    seed: int,
    dataset: str,
    split: str,
) -> list[str]:
    query_ids = sorted(query_id for query_id, docs in qrels.items() if docs)
    if limit <= 0 or len(query_ids) <= limit:
        return query_ids
    rng = random.Random(token_seed(seed, dataset, split, 'queries'))
    return sorted(rng.sample(query_ids, k=limit))


def load_selected_queries(
    path: Path,
    *,
    wanted_raw_ids: set[str],
    dataset: str,
    split: str,
    max_text_chars: int,
    min_text_chars: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    rows: dict[str, dict[str, Any]] = {}
    texts: dict[str, str] = {}
    for row in read_jsonl(path):
        raw_id = str(row.get('_id'))
        if raw_id not in wanted_raw_ids:
            continue
        text = query_text(row, max_chars=max_text_chars)
        if len(text) < min_text_chars:
            continue
        query_id = mapped_query_id(dataset, split, raw_id)
        rows[raw_id] = {
            'id': query_id,
            'metadata': {
                'beir_dataset': dataset,
                'beir_raw_id': raw_id,
                'beir_split': split,
                **(row.get('metadata') or {}),
            },
            'text': text,
        }
        texts[raw_id] = text
    return rows, texts


def collect_doc_pool(
    path: Path,
    *,
    dataset: str,
    positive_raw_ids: set[str],
    background_limit: int,
    seed: int,
    max_text_chars: int,
    min_text_chars: int,
) -> dict[str, dict[str, Any]]:
    rng = random.Random(token_seed(seed, dataset, 'background'))
    positive_rows: dict[str, dict[str, Any]] = {}
    background: list[tuple[str, dict[str, Any]]] = []
    seen_background = 0

    for row in read_jsonl(path):
        raw_id = str(row.get('_id'))
        text = doc_text(row, max_chars=max_text_chars)
        if len(text) < min_text_chars:
            continue
        output_row = {
            'id': mapped_doc_id(dataset, raw_id),
            'metadata': {
                'beir_dataset': dataset,
                'beir_raw_id': raw_id,
                **(row.get('metadata') or {}),
            },
            'text': text,
        }
        if raw_id in positive_raw_ids:
            positive_rows[raw_id] = output_row
            continue
        if background_limit <= 0:
            continue
        seen_background += 1
        if len(background) < background_limit:
            background.append((raw_id, output_row))
        else:
            index = rng.randrange(seen_background)
            if index < background_limit:
                background[index] = (raw_id, output_row)

    rows = dict(positive_rows)
    for raw_id, row in background:
        rows.setdefault(raw_id, row)
    return rows


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1.0e-8:
        return [1.0 for _ in values]
    return [(float(value) - lo) / (hi - lo) for value in values]


class BM25Pool:
    def __init__(
        self,
        *,
        rows: Sequence[dict[str, Any]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.doc_ids = [str(row['id']) for row in rows]
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for doc_index, row in enumerate(rows):
            counts = Counter(tokenize(str(row.get('text') or '')))
            length = sum(counts.values())
            self.doc_len.append(length)
            for term, tf in counts.items():
                df[term] += 1
                self.postings[term].append((doc_index, int(tf)))
        self.doc_count = len(self.doc_ids)
        self.avgdl = sum(self.doc_len) / max(1, self.doc_count)
        self.idf = {
            term: math.log(1.0 + (self.doc_count - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, text: str, *, top_k: int) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in tokenize(text):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_index, tf in self.postings.get(term, ()):
                dl = self.doc_len[doc_index]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_index] += idf * (tf * (self.k1 + 1.0)) / denom
        best = heapq.nsmallest(
            min(top_k, len(scores)),
            scores.items(),
            key=lambda item: (-float(item[1]), self.doc_ids[int(item[0])]),
        )
        return [(self.doc_ids[index], float(score)) for index, score in best]


def build_pairwise_preferences(
    *,
    labels: Sequence[float],
    bm25_scores: Sequence[float],
    max_pairs: int,
) -> list[dict[str, Any]]:
    positives = [index for index, value in enumerate(labels) if float(value) > 0.0]
    negatives = [index for index, value in enumerate(labels) if float(value) <= 0.0]
    if not positives or not negatives:
        return []
    negatives = sorted(
        negatives,
        key=lambda index: (-float(bm25_scores[index]), index),
    )
    pairs = []
    cursor = 0
    while len(pairs) < max_pairs and cursor < len(positives) * len(negatives):
        pairs.append(
            {
                'positive_index': positives[cursor % len(positives)],
                'negative_index': negatives[(cursor // len(positives)) % len(negatives)],
                'reason': 'qrel_positive_vs_bm25_or_random_negative',
            },
        )
        cursor += 1
    return pairs


def build_candidate_row(
    *,
    dataset: str,
    split: str,
    raw_query_id: str,
    query_id: str,
    query_text_value: str,
    qrels: dict[str, float],
    bm25_ranking: Sequence[tuple[str, float]],
    pool_doc_ids: Sequence[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], set[str], dict[str, float]]:
    mapped_qrels = {
        mapped_doc_id(dataset, raw_doc_id): float(score)
        for raw_doc_id, score in qrels.items()
        if float(score) > 0.0
    }
    positive_ids = sorted(
        mapped_qrels,
        key=lambda doc_id: (-float(mapped_qrels[doc_id]), doc_id),
    )[: args.max_positives_per_query]
    positive_set = set(positive_ids)
    bm25_score_by_doc = {doc_id: score for doc_id, score in bm25_ranking}
    candidate_ids: list[str] = []
    candidate_sources: dict[str, str] = {}

    def add(doc_id: str, source: str) -> None:
        if doc_id in candidate_sources:
            return
        if len(candidate_ids) >= args.max_candidates:
            return
        candidate_ids.append(doc_id)
        candidate_sources[doc_id] = source

    for doc_id in positive_ids:
        add(doc_id, 'qrel_positive')
    bm25_added = 0
    for doc_id, _score in bm25_ranking:
        if doc_id in positive_set:
            continue
        add(doc_id, 'bm25_negative')
        bm25_added += 1
        if bm25_added >= args.bm25_negatives_per_query:
            break

    rng = random.Random(token_seed(args.seed, dataset, split, raw_query_id, 'row'))
    random_pool = [doc_id for doc_id in pool_doc_ids if doc_id not in positive_set]
    rng.shuffle(random_pool)
    random_added = 0
    for doc_id in random_pool:
        add(doc_id, 'random_negative')
        if candidate_sources.get(doc_id) == 'random_negative':
            random_added += 1
        if random_added >= args.random_negatives_per_query:
            break

    for doc_id, _score in bm25_ranking:
        if len(candidate_ids) >= args.max_candidates:
            break
        add(doc_id, 'bm25_fill')
    for doc_id in random_pool:
        if len(candidate_ids) >= args.max_candidates:
            break
        add(doc_id, 'random_fill')

    if len(candidate_ids) < args.max_candidates:
        return {}, {}, set(), {}

    rng.shuffle(candidate_ids)
    labels = [1.0 if doc_id in positive_set else 0.0 for doc_id in candidate_ids]
    qrel_grades = [float(mapped_qrels.get(doc_id, 0.0)) for doc_id in candidate_ids]
    bm25_raw = [float(bm25_score_by_doc.get(doc_id, 0.0)) for doc_id in candidate_ids]
    bm25_scores = minmax(bm25_raw)
    if args.initial_dense_scores == 'labels':
        dense_scores = minmax(qrel_grades)
    else:
        dense_scores = list(bm25_scores)
    shape = DATASET_SHAPES.get(dataset, 'unknown')
    row_id = f'beir-weakshape:{dataset}:{split}:{raw_query_id}'
    compatible = {
        'bm25_scores': bm25_scores,
        'candidate_doc_ids': candidate_ids,
        'dense_scores': dense_scores,
        'graded_labels': qrel_grades,
        'id': row_id,
        'labels': labels,
        'qrel_grades': qrel_grades,
        'query_id': query_id,
        'row_category': shape,
        'row_weight': float(SHAPE_WEIGHTS.get(shape, 1.0)),
        'source_family': f'beir_realdata:{dataset}:{shape}',
        'split': split,
    }
    preferences = build_pairwise_preferences(
        labels=labels,
        bm25_scores=bm25_scores,
        max_pairs=args.max_pairwise_preferences,
    )
    if preferences:
        compatible['old_teacher_pairwise_preferences'] = preferences

    rich_candidates = [
        {
            'candidate_bucket': candidate_sources.get(doc_id, 'unknown'),
            'doc_id': doc_id,
            'label': label,
            'qrel_grade': grade,
            'sources': {
                'bm25_pool': {
                    'score': float(bm25_score_by_doc.get(doc_id, 0.0)),
                },
            },
        }
        for doc_id, label, grade in zip(candidate_ids, labels, qrel_grades, strict=True)
    ]
    rich = {
        'candidate_count': len(candidate_ids),
        'candidates': rich_candidates,
        'dataset': dataset,
        'id': row_id,
        'positive_count': int(sum(1 for value in labels if value > 0.0)),
        'query_id': query_id,
        'query_shape': shape,
        'query_text': query_text_value,
        'query_token_count': len(tokenize(query_text_value)),
        'qrel_positive_count': int(len(mapped_qrels)),
        'split': split,
    }
    qrels_output = {
        doc_id: float(mapped_qrels[doc_id])
        for doc_id in candidate_ids
        if doc_id in mapped_qrels
    }
    return compatible, rich, set(candidate_ids), qrels_output


def build_dataset_split(
    *,
    dataset: str,
    split: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_root = args.beir_root / dataset
    qrels_path = dataset_root / 'qrels' / f'{split}.tsv'
    if not qrels_path.exists():
        return {
            'dataset': dataset,
            'skipped': True,
            'split': split,
            'skip_reason': f'missing {qrels_path}',
        }
    qrels_all = read_qrels(qrels_path)
    selected_raw_query_ids = sample_query_ids(
        qrels_all,
        limit=args.max_queries_per_dataset_split,
        seed=args.seed,
        dataset=dataset,
        split=split,
    )
    query_rows, query_texts = load_selected_queries(
        dataset_root / 'queries.jsonl',
        wanted_raw_ids=set(selected_raw_query_ids),
        dataset=dataset,
        split=split,
        max_text_chars=args.max_text_chars,
        min_text_chars=args.min_text_chars,
    )
    selected_raw_query_ids = [
        query_id for query_id in selected_raw_query_ids if query_id in query_rows
    ]
    positive_raw_doc_ids = {
        doc_id
        for query_id in selected_raw_query_ids
        for doc_id in qrels_all.get(query_id, {})
    }
    doc_pool_by_raw = collect_doc_pool(
        dataset_root / 'corpus.jsonl',
        dataset=dataset,
        positive_raw_ids=positive_raw_doc_ids,
        background_limit=args.background_docs_per_dataset,
        seed=args.seed,
        max_text_chars=args.max_text_chars,
        min_text_chars=args.min_text_chars,
    )
    missing_positive_docs = len(positive_raw_doc_ids - set(doc_pool_by_raw))
    if missing_positive_docs:
        log(f'{dataset}/{split}: missing positive docs={missing_positive_docs}')
    pool_rows = list(doc_pool_by_raw.values())
    bm25 = BM25Pool(rows=pool_rows)
    pool_doc_ids = [str(row['id']) for row in pool_rows]

    candidate_rows: list[dict[str, Any]] = []
    rich_rows: list[dict[str, Any]] = []
    used_doc_ids: set[str] = set()
    qrels_output: dict[str, dict[str, float]] = {}
    used_query_rows: list[dict[str, Any]] = []
    dropped_short_candidates = 0
    for raw_query_id in selected_raw_query_ids:
        qrow = query_rows[raw_query_id]
        ranking = bm25.search(
            query_texts[raw_query_id],
            top_k=max(args.max_candidates * 4, args.bm25_negatives_per_query * 2),
        )
        row, rich, row_doc_ids, row_qrels = build_candidate_row(
            dataset=dataset,
            split=split,
            raw_query_id=raw_query_id,
            query_id=str(qrow['id']),
            query_text_value=query_texts[raw_query_id],
            qrels=qrels_all.get(raw_query_id, {}),
            bm25_ranking=ranking,
            pool_doc_ids=pool_doc_ids,
            args=args,
        )
        if not row:
            dropped_short_candidates += 1
            continue
        candidate_rows.append(row)
        rich_rows.append(rich)
        used_doc_ids.update(row_doc_ids)
        qrels_output[str(qrow['id'])] = row_qrels
        used_query_rows.append(qrow)

    docs_by_id = {str(row['id']): row for row in pool_rows if str(row['id']) in used_doc_ids}
    return {
        'candidate_rows': candidate_rows,
        'dataset': dataset,
        'doc_rows': list(docs_by_id.values()),
        'dropped_short_candidates': dropped_short_candidates,
        'missing_positive_docs': missing_positive_docs,
        'pool_docs': len(pool_rows),
        'qrels': qrels_output,
        'query_rows': used_query_rows,
        'rich_rows': rich_rows,
        'selected_queries': len(selected_raw_query_ids),
        'split': split,
        'used_docs': len(docs_by_id),
    }


def build_split_root(*, split: str, args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root / split
    all_candidate_rows: list[dict[str, Any]] = []
    all_rich_rows: list[dict[str, Any]] = []
    docs_by_id: dict[str, dict[str, Any]] = {}
    queries_by_id: dict[str, dict[str, Any]] = {}
    qrels_output: dict[str, dict[str, float]] = {}
    dataset_summaries: dict[str, Any] = {}
    shape_counts: Counter[str] = Counter()

    for dataset in args.datasets:
        summary = build_dataset_split(dataset=dataset, split=split, args=args)
        dataset_summaries[dataset] = {
            key: value
            for key, value in summary.items()
            if key
            not in {
                'candidate_rows',
                'doc_rows',
                'qrels',
                'query_rows',
                'rich_rows',
            }
        }
        if summary.get('skipped'):
            log(f'{dataset}/{split}: skipped ({summary["skip_reason"]})')
            continue
        rows = summary['candidate_rows']
        all_candidate_rows.extend(rows)
        all_rich_rows.extend(summary['rich_rows'])
        for row in summary['doc_rows']:
            docs_by_id[str(row['id'])] = row
        for row in summary['query_rows']:
            queries_by_id[str(row['id'])] = row
        qrels_output.update(summary['qrels'])
        shape_counts.update(str(row.get('row_category') or 'unknown') for row in rows)
        log(
            f'{dataset}/{split}: rows={len(rows)} '
            f'docs={summary["used_docs"]} pool={summary["pool_docs"]}'
        )

    write_jsonl(output_root / 'candidate_rows.jsonl', all_candidate_rows)
    write_jsonl(output_root / 'rich_candidate_rows.jsonl', all_rich_rows)
    write_jsonl(
        output_root / 'documents.input.jsonl',
        [docs_by_id[key] for key in sorted(docs_by_id)],
    )
    write_jsonl(
        output_root / 'queries.input.jsonl',
        [queries_by_id[key] for key in sorted(queries_by_id)],
    )
    write_json(output_root / 'quality_qrels.json', qrels_output)
    summary = {
        'candidate_rows': len(all_candidate_rows),
        'config': {
            'background_docs_per_dataset': args.background_docs_per_dataset,
            'beir_root': str(args.beir_root),
            'datasets': list(args.datasets),
            'initial_dense_scores': args.initial_dense_scores,
            'max_candidates': args.max_candidates,
            'max_queries_per_dataset_split': args.max_queries_per_dataset_split,
            'seed': args.seed,
        },
        'dataset_summaries': dataset_summaries,
        'documents': len(docs_by_id),
        'output_root': str(output_root),
        'qrel_queries': len(qrels_output),
        'qrels': sum(len(values) for values in qrels_output.values()),
        'queries': len(queries_by_id),
        'shape_counts': dict(shape_counts),
        'split': split,
    }
    write_json(output_root / 'beir_weakshape_realdata_summary.json', summary)
    return summary


def load_embedding_map(path: Path, wanted_ids: set[str]) -> dict[str, Any]:
    import torch

    output: dict[str, Any] = {}
    for row in read_jsonl(path):
        row_id = str(row.get('id'))
        if row_id not in wanted_ids:
            continue
        embedding = row.get('embedding')
        if not embedding:
            continue
        vector = torch.tensor(embedding, dtype=torch.float32)
        output[row_id] = torch.nn.functional.normalize(vector, dim=0)
        if len(output) >= len(wanted_ids):
            break
    return output


def refresh_dense_scores(root: Path) -> dict[str, Any]:
    import torch

    candidate_path = root / 'candidate_rows.jsonl'
    if not candidate_path.exists():
        return {'root': str(root), 'skipped': True, 'reason': 'missing candidate_rows.jsonl'}
    rows = list(read_jsonl(candidate_path))
    query_ids = {str(row['query_id']) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', ())
    }
    query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)
    missing_queries = 0
    missing_docs = 0
    updated = 0
    output_rows = []
    for row in rows:
        query_id = str(row['query_id'])
        query = query_by_id.get(query_id)
        candidate_ids = [str(doc_id) for doc_id in row.get('candidate_doc_ids', ())]
        docs = [doc_by_id.get(doc_id) for doc_id in candidate_ids]
        if query is None:
            missing_queries += 1
            output_rows.append(row)
            continue
        if any(doc is None for doc in docs):
            missing_docs += 1
            output_rows.append(row)
            continue
        scores = torch.mv(torch.stack(docs), query).tolist()
        row['dense_scores'] = minmax([float(score) for score in scores])
        output_rows.append(row)
        updated += 1
    tmp = candidate_path.with_suffix('.jsonl.tmp')
    write_jsonl(tmp, output_rows)
    tmp.replace(candidate_path)
    summary = {
        'candidate_rows': len(rows),
        'missing_doc_rows': missing_docs,
        'missing_query_rows': missing_queries,
        'root': str(root),
        'updated_rows': updated,
    }
    write_json(root / 'beir_weakshape_dense_refresh_summary.json', summary)
    return summary


def run_build(args: argparse.Namespace) -> int:
    summaries = {}
    for split in args.splits:
        summaries[split] = build_split_root(split=split, args=args)
    write_json(
        args.output_root / 'beir_weakshape_realdata_manifest.json',
        {
            'output_root': str(args.output_root),
            'splits': summaries,
        },
    )
    return 0


def run_refresh_dense(args: argparse.Namespace) -> int:
    roots = []
    if (args.output_root / 'candidate_rows.jsonl').exists():
        roots.append(args.output_root)
    else:
        roots.extend(
            child
            for child in sorted(args.output_root.iterdir())
            if child.is_dir() and (child / 'candidate_rows.jsonl').exists()
        )
    summaries = [refresh_dense_scores(root) for root in roots]
    write_json(
        args.output_root / 'beir_weakshape_dense_refresh_manifest.json',
        {'roots': summaries},
    )
    return 0


def main() -> int:
    args = parse_args()
    if args.mode == 'refresh-dense':
        return run_refresh_dense(args)
    return run_build(args)


if __name__ == '__main__':
    raise SystemExit(main())
