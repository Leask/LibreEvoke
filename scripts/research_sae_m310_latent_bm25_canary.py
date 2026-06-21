#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate BM25-style latent-term scoring over M307 posting '
            'surfaces without training a new scorer.'
        ),
    )
    parser.add_argument('--surface-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument(
        '--fusion-bm25-weights',
        default='0.05,0.10,0.20,0.35,0.50',
        help='Comma-separated BM25 weights for BM25+latent residual fusion.',
    )
    parser.add_argument(
        '--source-fusion-policies',
        default=(
            'lin_latent1_bm250p75_sae1:1,0.75,1;'
            'lin_latent1p25_bm250p75_sae0p5:1.25,0.75,0.5'
        ),
        help=(
            'Semicolon-separated name:latent,bm25,sae fixed source-fusion '
            'policies. These keep latent BM25, lexical BM25, and raw SAE as '
            'separate normalized evidence channels.'
        ),
    )
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def surface_files(root: Path) -> list[Path]:
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if not files and (root / 'posting_surface.jsonl').exists():
        files = [root / 'posting_surface.jsonl']
    if not files:
        raise ValueError(f'no posting_surface.jsonl files under {root}')
    return files


def to_float(row: dict[str, Any], key: str, *, path: str) -> float:
    value = row.get(key)
    if value is None:
        raise ValueError(f'missing {key}: {path}')
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid {key}: {path}: {value!r}') from exc


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    span = high - low
    if span <= 1.0e-12:
        return [0.0 for _value in values]
    return [(float(value) - low) / span for value in values]


def bm25_tf(
    *,
    tf: float,
    doc_len: float,
    avgdl: float,
    k1: float,
    b: float,
) -> float:
    tf = max(0.0, float(tf))
    if tf <= 0.0:
        return 0.0
    denom = tf + k1 * (1.0 - b + b * doc_len / max(1.0e-9, avgdl))
    return (tf * (k1 + 1.0)) / max(1.0e-9, denom)


def query_tf(*, query_value: float, k3: float) -> float:
    query_value = max(0.0, float(query_value))
    if query_value <= 0.0:
        return 0.0
    return (query_value * (k3 + 1.0)) / max(1.0e-9, query_value + k3)


def rank(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    return sorted(
        zip(doc_ids, scores),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )[:top_k]


def residual_fusion(
    *,
    primary: Sequence[float],
    secondary: Sequence[float],
    weight: float,
) -> list[float]:
    primary_norm = minmax(primary)
    secondary_norm = minmax(secondary)
    return [
        first + weight * max(0.0, second - first)
        for first, second in zip(primary_norm, secondary_norm)
    ]


def additive_fusion(
    *,
    primary: Sequence[float],
    secondary: Sequence[float],
    weight: float,
) -> list[float]:
    primary_norm = minmax(primary)
    secondary_norm = minmax(secondary)
    return [
        first + weight * second
        for first, second in zip(primary_norm, secondary_norm)
    ]


def source_fusion(
    *,
    latent: Sequence[float],
    bm25: Sequence[float],
    sae: Sequence[float],
    latent_weight: float,
    bm25_weight: float,
    sae_weight: float,
) -> list[float]:
    latent_norm = minmax(latent)
    bm25_norm = minmax(bm25)
    sae_norm = minmax(sae)
    return [
        latent_weight * latent_value
        + bm25_weight * bm25_value
        + sae_weight * sae_value
        for latent_value, bm25_value, sae_value in zip(
            latent_norm,
            bm25_norm,
            sae_norm,
        )
    ]


def atom_scores(
    candidates: Sequence[dict[str, Any]],
    *,
    k1: float,
    b: float,
    query_k3: float,
    strict: bool,
    row_path: str,
) -> dict[str, list[float]]:
    doc_value_lens: list[float] = []
    impact_lens: list[float] = []
    for candidate_index, candidate in enumerate(candidates):
        atoms = candidate.get('sae_atoms') or []
        if not isinstance(atoms, list):
            raise ValueError(f'invalid sae_atoms: {row_path}:{candidate_index}')
        doc_value_lens.append(
            sum(max(0.0, float(atom.get('doc_value') or 0.0)) for atom in atoms),
        )
        impact_lens.append(
            sum(max(0.0, abs(float(atom.get('impact') or 0.0))) for atom in atoms),
        )
    avg_doc_value_len = sum(doc_value_lens) / max(1, len(doc_value_lens))
    avg_impact_len = sum(impact_lens) / max(1, len(impact_lens))

    idf_dot: list[float] = []
    value_bm25: list[float] = []
    impact_bm25: list[float] = []
    binary_bm25: list[float] = []
    for candidate_index, candidate in enumerate(candidates):
        atoms = candidate.get('sae_atoms') or []
        dot_score = 0.0
        value_score = 0.0
        impact_score = 0.0
        binary_score = 0.0
        for atom_index, atom in enumerate(atoms):
            path = f'{row_path}:{candidate_index}:sae_atoms:{atom_index}'
            try:
                idf = to_float(atom, 'idf', path=path)
                query_value = to_float(atom, 'query_value', path=path)
                doc_value = to_float(atom, 'doc_value', path=path)
                impact = to_float(atom, 'impact', path=path)
                idf_impact = to_float(atom, 'idf_impact', path=path)
            except ValueError:
                if strict:
                    raise
                continue
            qtf = query_tf(query_value=query_value, k3=query_k3)
            dot_score += idf_impact
            value_score += idf * qtf * bm25_tf(
                tf=doc_value,
                doc_len=doc_value_lens[candidate_index],
                avgdl=avg_doc_value_len,
                k1=k1,
                b=b,
            )
            impact_score += idf * bm25_tf(
                tf=abs(impact),
                doc_len=impact_lens[candidate_index],
                avgdl=avg_impact_len,
                k1=k1,
                b=b,
            )
            binary_score += idf * qtf
        idf_dot.append(dot_score)
        value_bm25.append(value_score)
        impact_bm25.append(impact_score)
        binary_bm25.append(binary_score)
    return {
        'latent_idf_dot': idf_dot,
        'latent_value_bm25': value_bm25,
        'latent_impact_bm25': impact_bm25,
        'latent_binary_bm25': binary_bm25,
    }


def metric_deltas(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        f'delta_{metric}': metrics.get(metric, 0.0) - baseline.get(metric, 0.0)
        for metric in METRICS
    }


def evaluate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    top_k: int,
    k1: float,
    b: float,
    query_k3: float,
    weights: Sequence[float],
    source_fusion_policies: Sequence[tuple[str, float, float, float]],
    strict: bool,
) -> dict[str, Any]:
    relevant_rows: list[set[str]] = []
    rankings: dict[str, list[list[tuple[str, float]]]] = defaultdict(list)
    diagnostics = {
        'rows': 0,
        'candidates': 0,
        'candidates_with_bm25': 0,
        'candidates_with_sae': 0,
        'candidates_with_both': 0,
        'forced_positive_candidates': 0,
    }
    per_dataset_rows: dict[str, list[int]] = defaultdict(list)

    for row_index, row in enumerate(rows):
        candidates = row.get('candidates') or []
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not candidates or not relevant:
            continue
        dataset = str(row.get('dataset') or 'unknown')
        doc_ids = [str(candidate['doc_id']) for candidate in candidates]
        row_path = f'{dataset}:{row.get("query_id")}:{row_index}'
        bm25_scores = [float(candidate.get('bm25_score') or 0.0)
                       for candidate in candidates]
        sae_scores = [float(candidate.get('sae_score') or 0.0)
                      for candidate in candidates]
        posting_scores = [float(candidate.get('posting_score') or 0.0)
                          for candidate in candidates]
        traversal_scores = [
            float(candidate.get('posting_traversal_score') or 0.0)
            for candidate in candidates
        ]
        emitted_latent_scores = [
            float(candidate.get('latent_score') or 0.0)
            for candidate in candidates
        ]
        emitted_latent_posting_scores = [
            float(candidate.get('latent_posting_score') or 0.0)
            for candidate in candidates
        ]
        latent_scores = atom_scores(
            candidates,
            k1=k1,
            b=b,
            query_k3=query_k3,
            strict=strict,
            row_path=row_path,
        )

        relevant_rows.append(relevant)
        per_dataset_rows[dataset].append(len(relevant_rows) - 1)
        diagnostics['rows'] += 1
        diagnostics['candidates'] += len(candidates)
        for candidate in candidates:
            has_bm25 = bool(candidate.get('bm25_tokens'))
            has_sae = bool(candidate.get('sae_atoms'))
            diagnostics['candidates_with_bm25'] += int(has_bm25)
            diagnostics['candidates_with_sae'] += int(has_sae)
            diagnostics['candidates_with_both'] += int(has_bm25 and has_sae)
            flags = candidate.get('source_flags') or {}
            diagnostics['forced_positive_candidates'] += int(
                bool(flags.get('forced_positive')),
            )

        source_scores: dict[str, Sequence[float]] = {
            'bm25': bm25_scores,
            'sae': sae_scores,
            'posting_score': posting_scores,
            'traversal': traversal_scores,
            **latent_scores,
        }
        if any(score > 0.0 for score in emitted_latent_scores):
            source_scores['emitted_latent_score'] = emitted_latent_scores
        if any(score > 0.0 for score in emitted_latent_posting_scores):
            source_scores['emitted_latent_posting_score'] = (
                emitted_latent_posting_scores
            )
        for name, scores in source_scores.items():
            rankings[name].append(rank(doc_ids, scores, top_k=top_k))
        for latent_name, scores in latent_scores.items():
            for weight in weights:
                suffix = str(weight).replace('.', 'p')
                rankings[f'bm25_plus_{latent_name}_residual_w{suffix}'].append(
                    rank(
                        doc_ids,
                        residual_fusion(
                            primary=scores,
                            secondary=bm25_scores,
                            weight=weight,
                        ),
                        top_k=top_k,
                    ),
                )
                rankings[f'bm25_plus_{latent_name}_additive_w{suffix}'].append(
                    rank(
                        doc_ids,
                        additive_fusion(
                            primary=scores,
                            secondary=bm25_scores,
                            weight=weight,
                        ),
                        top_k=top_k,
                    ),
                )
        latent_binary = latent_scores['latent_binary_bm25']
        for policy in source_fusion_policies:
            name, latent_weight, bm25_weight, sae_weight = policy
            rankings[name].append(
                rank(
                    doc_ids,
                    source_fusion(
                        latent=latent_binary,
                        bm25=bm25_scores,
                        sae=sae_scores,
                        latent_weight=latent_weight,
                        bm25_weight=bm25_weight,
                        sae_weight=sae_weight,
                    ),
                    top_k=top_k,
                ),
            )

    if not relevant_rows:
        raise ValueError('no evaluable rows')

    metrics = {
        name: evaluate_rankings(value, relevant_rows)
        for name, value in sorted(rankings.items())
    }
    deltas_vs_sae = {
        name: metric_deltas(value, metrics['sae'])
        for name, value in metrics.items()
    }
    deltas_vs_posting = {
        name: metric_deltas(value, metrics['posting_score'])
        for name, value in metrics.items()
    }
    per_dataset: dict[str, dict[str, dict[str, float]]] = {}
    for dataset, indices in sorted(per_dataset_rows.items()):
        rel = [relevant_rows[index] for index in indices]
        per_dataset[dataset] = {}
        for name, ranking_rows in sorted(rankings.items()):
            per_dataset[dataset][name] = evaluate_rankings(
                [ranking_rows[index] for index in indices],
                rel,
            )
    return {
        'diagnostics': diagnostics,
        'metrics': metrics,
        'deltas_vs_sae': deltas_vs_sae,
        'deltas_vs_posting_score': deltas_vs_posting,
        'per_dataset': per_dataset,
    }


def parse_weights(value: str) -> list[float]:
    weights = [float(row.strip()) for row in value.split(',') if row.strip()]
    if not weights:
        raise ValueError('empty fusion weights')
    return weights


def parse_source_fusion_policies(
    value: str,
) -> list[tuple[str, float, float, float]]:
    policies: list[tuple[str, float, float, float]] = []
    for item in value.split(';'):
        item = item.strip()
        if not item:
            continue
        try:
            name, raw_weights = item.split(':', 1)
            latent_weight, bm25_weight, sae_weight = (
                float(raw.strip())
                for raw in raw_weights.split(',')
            )
        except ValueError as exc:
            raise ValueError(
                'source fusion policy must be name:latent,bm25,sae',
            ) from exc
        name = name.strip()
        if not name:
            raise ValueError('source fusion policy name is empty')
        policies.append((name, latent_weight, bm25_weight, sae_weight))
    return policies


def main() -> int:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    files = surface_files(args.surface_root)
    for path in files:
        rows.extend(read_jsonl(path))
    result = evaluate_rows(
        rows,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        query_k3=args.query_k3,
        weights=parse_weights(args.fusion_bm25_weights),
        source_fusion_policies=parse_source_fusion_policies(
            args.source_fusion_policies,
        ),
        strict=args.strict,
    )
    result['config'] = {
        'surface_root': str(args.surface_root),
        'files': [str(path) for path in files],
        'top_k': args.top_k,
        'k1': args.k1,
        'b': args.b,
        'query_k3': args.query_k3,
        'fusion_bm25_weights': parse_weights(args.fusion_bm25_weights),
        'source_fusion_policies': [
            {
                'name': name,
                'latent_weight': latent_weight,
                'bm25_weight': bm25_weight,
                'sae_weight': sae_weight,
            }
            for name, latent_weight, bm25_weight, sae_weight
            in parse_source_fusion_policies(args.source_fusion_policies)
        ],
        'strict': bool(args.strict),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
