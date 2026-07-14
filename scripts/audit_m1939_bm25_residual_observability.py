#!/usr/bin/env python3
"""Audit CLEAR-style BM25 residual signal on the frozen M1918 surface."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = 'm1939_bm25_residual_observability_v1'
ROUTES = ('m1914', 'opensearch', 'pplx')
PLAIN_TERM_RE = re.compile(r'[^\W_]+', re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-teacher', type=Path, required=True)
    parser.add_argument('--heldout-teacher', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k1', type=float, default=1.5)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--clear-margin', type=float, default=0.20)
    parser.add_argument('--minimum-heldout-error-rows', type=int, default=64)
    parser.add_argument('--minimum-subset-error-rows', type=int, default=8)
    parser.add_argument('--minimum-heldout-joint-errors', type=int, default=16)
    parser.add_argument('--minimum-subset-joint-errors', type=int, default=1)
    parser.add_argument('--minimum-semantic-rescue-rate', type=float, default=0.25)
    parser.add_argument('--minimum-pplx-joint-rescue-rate', type=float, default=0.10)
    parser.add_argument('--maximum-error-rate-delta', type=float, default=0.10)
    parser.add_argument('--maximum-rescue-rate-delta', type=float, default=0.15)
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': stat.st_size,
    }


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(PLAIN_TERM_RE.findall(text.lower()))


def load_rows(path: Path, expected_split: str) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('split') != expected_split:
                raise ValueError(
                    f'{path} contains split {row.get("split")!r}, '
                    f'expected {expected_split!r}'
                )
            if not any(item['label'] == 'positive' for item in row['candidates']):
                raise ValueError('teacher row lacks a positive')
            if not any(item['label'] == 'negative' for item in row['candidates']):
                raise ValueError('teacher row lacks a negative')
            rows.append(row)
    if not rows:
        raise ValueError(f'no teacher rows in {path}')
    return rows


def collect_documents(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, Counter[str]]:
    documents: dict[str, Counter[str]] = {}
    identities: dict[str, tuple[str, str]] = {}
    for row in rows:
        for candidate in row['candidates']:
            key = str(candidate['key'])
            identity = (
                str(candidate.get('title', '')).strip(),
                str(candidate.get('text', '')).strip(),
            )
            previous = identities.get(key)
            if previous is not None and previous != identity:
                raise ValueError(f'inconsistent text for document {key}')
            if previous is None:
                identities[key] = identity
                text = '\n'.join(value for value in identity if value)
                documents[key] = Counter(tokenize(text))
    return documents


class BM25:
    def __init__(
        self,
        documents: Mapping[str, Counter[str]],
        *,
        k1: float,
        b: float,
    ) -> None:
        if not documents:
            raise ValueError('BM25 requires at least one document')
        if k1 <= 0.0 or not 0.0 <= b <= 1.0:
            raise ValueError('invalid BM25 parameters')
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.document_count = len(documents)
        self.lengths = {
            key: sum(terms.values()) for key, terms in documents.items()
        }
        self.average_length = sum(self.lengths.values()) / self.document_count
        if self.average_length <= 0.0:
            raise ValueError('BM25 average document length must be positive')
        document_frequency: Counter[str] = Counter()
        for terms in documents.values():
            document_frequency.update(terms.keys())
        self.document_frequency = document_frequency

    def idf(self, term: str) -> float:
        frequency = self.document_frequency.get(term, 0)
        return math.log1p(
            (self.document_count - frequency + 0.5) / (frequency + 0.5)
        )

    def score(self, query: str, key: str) -> float:
        terms = self.documents[key]
        length = self.lengths[key]
        score = 0.0
        for term in set(tokenize(query)):
            frequency = terms.get(term, 0)
            if not frequency:
                continue
            denominator = self.k1 * (
                (1.0 - self.b)
                + self.b * length / self.average_length
            ) + frequency
            score += self.idf(term) * frequency / denominator
        return score


def quantile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def best_margin(
    candidates: Sequence[Mapping[str, Any]],
    score: callable,
) -> float:
    positives = [score(item) for item in candidates if item['label'] == 'positive']
    negatives = [score(item) for item in candidates if item['label'] == 'negative']
    return max(positives) - max(negatives)


def score_row(
    row: Mapping[str, Any],
    bm25: BM25,
    clear_margin: float,
) -> dict[str, Any]:
    candidates = row['candidates']
    bm25_margin = best_margin(
        candidates,
        lambda item: bm25.score(str(row['query']), str(item['key'])),
    )
    route_margins = {
        route: best_margin(
            candidates,
            lambda item, route=route: float(item['scores'][route]),
        )
        for route in ROUTES
    }
    required_margin = clear_margin - bm25_margin
    return {
        'split': row['split'],
        'subset': row['subset'],
        'query_id': row['query_id'],
        'bm25_margin': bm25_margin,
        'bm25_error': bm25_margin <= 0.0,
        'route_margins': route_margins,
        'clear_required_semantic_margin': required_margin,
        'm1914_clear_hinge': max(
            0.0,
            required_margin - route_margins['m1914'],
        ),
    }


def safe_rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    error_rows = [row for row in rows if row['bm25_error']]
    correct_rows = [row for row in rows if not row['bm25_error']]
    joint_errors = [
        row
        for row in error_rows
        if float(row['route_margins']['m1914']) <= 0.0
    ]
    route_summary = {}
    for route in ROUTES:
        rescue_count = sum(
            float(row['route_margins'][route]) > 0.0 for row in error_rows
        )
        harm_count = sum(
            float(row['route_margins'][route]) <= 0.0 for row in correct_rows
        )
        route_summary[route] = {
            'rescue_count_given_bm25_error': rescue_count,
            'rescue_rate_given_bm25_error': safe_rate(
                rescue_count,
                len(error_rows),
            ),
            'harm_count_given_bm25_correct': harm_count,
            'harm_rate_given_bm25_correct': safe_rate(
                harm_count,
                len(correct_rows),
            ),
            'margin_mean': sum(
                float(row['route_margins'][route]) for row in rows
            ) / count,
        }
    pplx_joint_rescue = sum(
        float(row['route_margins']['pplx']) > 0.0 for row in joint_errors
    )
    hinges = [float(row['m1914_clear_hinge']) for row in rows]
    lexical_margins = [float(row['bm25_margin']) for row in rows]
    return {
        'rows': count,
        'bm25_error_rows': len(error_rows),
        'bm25_error_rate': safe_rate(len(error_rows), count),
        'bm25_m1914_joint_error_rows': len(joint_errors),
        'bm25_m1914_joint_error_rate': safe_rate(len(joint_errors), count),
        'pplx_rescue_count_given_joint_error': pplx_joint_rescue,
        'pplx_rescue_rate_given_joint_error': safe_rate(
            pplx_joint_rescue,
            len(joint_errors),
        ),
        'routes': route_summary,
        'bm25_margin': {
            'p05': quantile(lexical_margins, 0.05),
            'p50': quantile(lexical_margins, 0.50),
            'p95': quantile(lexical_margins, 0.95),
        },
        'm1914_clear_hinge': {
            'active_rate': safe_rate(sum(value > 0.0 for value in hinges), count),
            'mean': sum(hinges) / count,
            'p50': quantile(hinges, 0.50),
            'p95': quantile(hinges, 0.95),
        },
    }


def subset_summaries(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    subsets = sorted({str(row['subset']) for row in rows})
    return {
        subset: summarize([row for row in rows if row['subset'] == subset])
        for subset in subsets
    }


def build_gates(
    train: Mapping[str, Any],
    heldout: Mapping[str, Any],
    heldout_subsets: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
) -> dict[str, bool]:
    gates = {
        'heldout_bm25_error_rows_sufficient': (
            heldout['bm25_error_rows'] >= args.minimum_heldout_error_rows
        ),
        'all_subsets_bm25_error_rows_sufficient': all(
            row['bm25_error_rows'] >= args.minimum_subset_error_rows
            for row in heldout_subsets.values()
        ),
        'heldout_joint_error_rows_sufficient': (
            heldout['bm25_m1914_joint_error_rows']
            >= args.minimum_heldout_joint_errors
        ),
        'all_subsets_have_joint_error_rows': all(
            row['bm25_m1914_joint_error_rows']
            >= args.minimum_subset_joint_errors
            for row in heldout_subsets.values()
        ),
        'all_subsets_have_semantic_rescue': all(
            max(
                row['routes']['m1914']['rescue_rate_given_bm25_error'],
                row['routes']['pplx']['rescue_rate_given_bm25_error'],
            ) >= args.minimum_semantic_rescue_rate
            for row in heldout_subsets.values()
        ),
        'pplx_rescues_joint_errors': (
            heldout['pplx_rescue_rate_given_joint_error']
            >= args.minimum_pplx_joint_rescue_rate
        ),
        'bm25_error_rate_stable': abs(
            train['bm25_error_rate'] - heldout['bm25_error_rate']
        ) <= args.maximum_error_rate_delta,
        'm1914_rescue_rate_stable': abs(
            train['routes']['m1914']['rescue_rate_given_bm25_error']
            - heldout['routes']['m1914']['rescue_rate_given_bm25_error']
        ) <= args.maximum_rescue_rate_delta,
    }
    gates['authorize_m1940_residual_canary'] = all(gates.values())
    return gates


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    with temporary.open('rb') as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    train_rows = load_rows(args.train_teacher, 'train')
    heldout_rows = load_rows(args.heldout_teacher, 'heldout')
    documents = collect_documents((*train_rows, *heldout_rows))
    bm25 = BM25(documents, k1=args.k1, b=args.b)
    scored = {
        'train': [score_row(row, bm25, args.clear_margin) for row in train_rows],
        'heldout': [
            score_row(row, bm25, args.clear_margin) for row in heldout_rows
        ],
    }
    summaries = {split: summarize(rows) for split, rows in scored.items()}
    subsets = {
        split: subset_summaries(rows) for split, rows in scored.items()
    }
    gates = build_gates(
        summaries['train'],
        summaries['heldout'],
        subsets['heldout'],
        args,
    )
    payload = {
        'schema': SCHEMA,
        'config': {
            'k1': args.k1,
            'b': args.b,
            'clear_margin': args.clear_margin,
            'minimum_heldout_error_rows': args.minimum_heldout_error_rows,
            'minimum_subset_error_rows': args.minimum_subset_error_rows,
            'minimum_heldout_joint_errors': args.minimum_heldout_joint_errors,
            'minimum_subset_joint_errors': args.minimum_subset_joint_errors,
            'minimum_semantic_rescue_rate': args.minimum_semantic_rescue_rate,
            'minimum_pplx_joint_rescue_rate': (
                args.minimum_pplx_joint_rescue_rate
            ),
            'maximum_error_rate_delta': args.maximum_error_rate_delta,
            'maximum_rescue_rate_delta': args.maximum_rescue_rate_delta,
        },
        'inputs': {
            'train_teacher': file_signature(args.train_teacher),
            'heldout_teacher': file_signature(args.heldout_teacher),
        },
        'surface': {
            'unique_documents': len(documents),
            'average_document_length': bm25.average_length,
            'vocabulary_size': len(bm25.document_frequency),
            'native_product_result': False,
            'selection_uses_beir_qrels': False,
        },
        'summaries': summaries,
        'subsets': subsets,
        'gates': gates,
    }
    atomic_write_json(args.output, payload)
    print(json.dumps({'output': str(args.output), 'gates': gates}, sort_keys=True))


if __name__ == '__main__':
    main()
