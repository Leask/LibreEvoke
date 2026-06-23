#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from research_sae_mteb_retrieval_eval import (
    DEFAULT_K_VALUES,
    fmt_float,
    score_source,
    summarize_scores,
)


DEFAULT_SOURCES = (
    'bm25',
    'sae',
    'posting_score',
    'traversal',
    'latent_idf_dot',
    'latent_value_bm25',
    'latent_impact_bm25',
    'latent_binary_bm25',
    'bm25_plus_latent_binary_bm25_additive_w0p35',
    'bm25_plus_latent_binary_bm25_additive_w0p5',
    'lin_latent1_bm250p75_sae1',
    'lin_latent1p25_bm250p75_sae0p5',
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Score M310/M307 posting surfaces with MTEB-style graded qrels. '
            'This keeps the M310 latent-BM25 scorer but replaces the old '
            'binary BEIR canary metrics with MTEB retrieval metrics.'
        ),
    )
    parser.add_argument(
        '--surface-root',
        type=Path,
        required=True,
        help='Directory containing TASK/cache_hit/posting_surface.jsonl files.',
    )
    parser.add_argument(
        '--qrels-root',
        type=Path,
        required=True,
        help='Directory containing TASK/quality_qrels.json and summaries.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--surface-subdir', default='cache_hit')
    parser.add_argument('--tasks', nargs='*', default=[])
    parser.add_argument('--sources', nargs='*', default=list(DEFAULT_SOURCES))
    parser.add_argument('--top-k', type=int, default=300)
    parser.add_argument('--k-values', default=','.join(str(k) for k in DEFAULT_K_VALUES))
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument(
        '--fusion-bm25-weights',
        default='0.05,0.10,0.20,0.35,0.50',
    )
    parser.add_argument(
        '--source-fusion-policies',
        default=(
            'lin_latent1_bm250p75_sae1:1,0.75,1;'
            'lin_latent1p25_bm250p75_sae0p5:1.25,0.75,0.5'
        ),
    )
    parser.add_argument('--allow-missing-rankings', action='store_true')
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_float_list(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('empty float list')
    return values


def parse_int_list(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('empty int list')
    return values


def parse_source_fusion_policies(value: str) -> list[tuple[str, float, float, float]]:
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


def suffix_for_weight(weight: float) -> str:
    return str(weight).replace('.', 'p')


def task_names(surface_root: Path, qrels_root: Path, requested: Sequence[str]) -> list[str]:
    if requested:
        return sorted(set(requested))
    names = {
        path.name
        for path in surface_root.iterdir()
        if path.is_dir()
    }
    names.update(
        path.name
        for path in qrels_root.iterdir()
        if path.is_dir()
    )
    return sorted(names)


def surface_path_for(task: str, surface_root: Path, surface_subdir: str) -> Path:
    task_root = surface_root / task
    candidates = [
        task_root / surface_subdir / 'posting_surface.jsonl',
        task_root / 'posting_surface.jsonl',
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f'no posting_surface.jsonl for {task}; tried '
        + ', '.join(str(path) for path in candidates),
    )


def summary_for(task: str, qrels_root: Path) -> dict[str, Any]:
    path = qrels_root / task / 'mteb_retrieval_prepare_summary.json'
    if path.exists():
        return read_json(path)
    return {
        'main_score': 'ndcg_at_10',
        'split': 'unknown',
        'subset': 'default',
        'task': task,
    }


def qrels_for(task: str, qrels_root: Path) -> dict[str, dict[str, float]]:
    qrels = read_json(qrels_root / task / 'quality_qrels.json')
    return {
        str(query_id): {
            str(doc_id): float(score)
            for doc_id, score in docs.items()
        }
        for query_id, docs in qrels.items()
    }


def build_rankings(
    *,
    surface_path: Path,
    qrels: dict[str, dict[str, float]],
    top_k: int,
    k1: float,
    b: float,
    query_k3: float,
    fusion_bm25_weights: Sequence[float],
    source_fusion_policies: Sequence[tuple[str, float, float, float]],
    strict: bool,
) -> tuple[dict[str, dict[str, list[tuple[str, float]]]], dict[str, Any]]:
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(dict)
    diagnostics = {
        'surface_path': str(surface_path),
        'rows': 0,
        'qrels_backed_rows': 0,
        'candidates': 0,
        'candidates_with_bm25': 0,
        'candidates_with_sae': 0,
        'candidates_with_both': 0,
        'forced_positive_candidates': 0,
    }

    for row_index, row in enumerate(read_jsonl(surface_path)):
        diagnostics['rows'] += 1
        query_id = str(row.get('query_id'))
        if query_id not in qrels:
            continue
        candidates = row.get('candidates') or []
        if not candidates:
            continue
        diagnostics['qrels_backed_rows'] += 1
        diagnostics['candidates'] += len(candidates)

        doc_ids = [str(candidate['doc_id']) for candidate in candidates]
        bm25_scores = [
            float(candidate.get('bm25_score') or 0.0)
            for candidate in candidates
        ]
        sae_scores = [
            float(candidate.get('sae_score') or 0.0)
            for candidate in candidates
        ]
        posting_scores = [
            float(candidate.get('posting_score') or 0.0)
            for candidate in candidates
        ]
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
            row_path=f'{row.get("dataset") or "unknown"}:{query_id}:{row_index}',
        )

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

        for source, scores in source_scores.items():
            rankings[source][query_id] = rank(doc_ids, scores, top_k=top_k)

        for latent_name, scores in latent_scores.items():
            for weight in fusion_bm25_weights:
                suffix = suffix_for_weight(weight)
                rankings[
                    f'bm25_plus_{latent_name}_residual_w{suffix}'
                ][query_id] = rank(
                    doc_ids,
                    residual_fusion(
                        primary=scores,
                        secondary=bm25_scores,
                        weight=weight,
                    ),
                    top_k=top_k,
                )
                rankings[
                    f'bm25_plus_{latent_name}_additive_w{suffix}'
                ][query_id] = rank(
                    doc_ids,
                    additive_fusion(
                        primary=scores,
                        secondary=bm25_scores,
                        weight=weight,
                    ),
                    top_k=top_k,
                )

        latent_binary = latent_scores['latent_binary_bm25']
        for policy_name, latent_weight, bm25_weight, sae_weight in source_fusion_policies:
            rankings[policy_name][query_id] = rank(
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
            )

    return rankings, diagnostics


def score_task(
    *,
    task: str,
    args: argparse.Namespace,
    k_values: Sequence[int],
    fusion_bm25_weights: Sequence[float],
    source_fusion_policies: Sequence[tuple[str, float, float, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    qrels = qrels_for(task, args.qrels_root)
    summary = summary_for(task, args.qrels_root)
    surface_path = surface_path_for(task, args.surface_root, args.surface_subdir)
    rankings, diagnostics = build_rankings(
        surface_path=surface_path,
        qrels=qrels,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        query_k3=args.query_k3,
        fusion_bm25_weights=fusion_bm25_weights,
        source_fusion_policies=source_fusion_policies,
        strict=args.strict,
    )

    requested_sources = set(args.sources)
    source_scores: dict[str, Any] = {}
    for source in sorted(requested_sources):
        if source not in rankings:
            continue
        scored = score_source(
            rankings=rankings[source],
            qrels=qrels,
            k_values=k_values,
            allow_missing=args.allow_missing_rankings,
        )
        if scored is not None:
            source_scores[source] = scored

    if not source_scores:
        raise ValueError(f'no requested source produced scores for {task}')

    unit = {
        'main_score': summary.get('main_score') or 'ndcg_at_10',
        'output_root': str(args.surface_root / task),
        'sources': source_scores,
        'split': summary.get('split') or 'unknown',
        'subset': summary.get('subset') or 'default',
        'task': summary.get('task') or task,
    }
    diagnostics['source_count'] = len(source_scores)
    diagnostics['qrel_queries'] = len(qrels)
    return unit, diagnostics


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# M310 Surface MTEB Retrieval Matrix',
        '',
        f"Benchmark: `{payload['config']['benchmark']}`",
        f"Generated at: `{payload['created_at']}`",
        f"Checkpoint: `{payload['config'].get('checkpoint')}`",
        f"Surface root: `{payload['config']['surface_root']}`",
        '',
        'This report evaluates M310/M307 posting-surface rankings with '
        'MTEB-style graded qrels. It is a local iteration report, not an '
        'official MTEB submission.',
        '',
        '## Macro Mean',
        '',
        '| Source | Main score | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in payload['summary']['source_macro'].items():
        lines.append(
            f"| `{source}` | {fmt_float(row['main_score'])} | {row['tasks']} |",
        )

    lines.extend([
        '',
        '## Task Mean',
        '',
        '| Task | Source | Main score | Units |',
        '| --- | --- | ---: | ---: |',
    ])
    for row in payload['summary']['task_rows']:
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{fmt_float(row['main_score'])} | {row['units']} |",
        )

    lines.extend([
        '',
        '## Unit Detail',
        '',
        '| Task | Source | Main | NDCG@10 | MAP@100 | R@100 | MRR@10 | Missing queries |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        metrics = row['metrics']
        unit = next(
            item for item in payload['units']
            if item['task'] == row['task']
            and item['subset'] == row['subset']
            and item['split'] == row['split']
        )
        missing = unit['sources'][row['source']]['missing_queries']
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{fmt_float(row['main_score'])} | "
            f"{fmt_float(metrics.get('ndcg_at_10'))} | "
            f"{fmt_float(metrics.get('map_at_100'))} | "
            f"{fmt_float(metrics.get('recall_at_100'))} | "
            f"{fmt_float(metrics.get('mrr_at_10'))} | {missing} |",
        )

    lines.extend([
        '',
        '## Diagnostics',
        '',
        '| Task | Rows | Qrels rows | Qrel queries | Candidates | Forced positives |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for task, row in sorted(payload['diagnostics'].items()):
        lines.append(
            f"| `{task}` | {row['rows']} | {row['qrels_backed_rows']} | "
            f"{row['qrel_queries']} | {row['candidates']} | "
            f"{row['forced_positive_candidates']} |",
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    k_values = parse_int_list(args.k_values)
    fusion_bm25_weights = parse_float_list(args.fusion_bm25_weights)
    source_fusion_policies = parse_source_fusion_policies(
        args.source_fusion_policies,
    )
    units: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}

    for task in task_names(args.surface_root, args.qrels_root, args.tasks):
        unit, task_diagnostics = score_task(
            task=task,
            args=args,
            k_values=k_values,
            fusion_bm25_weights=fusion_bm25_weights,
            source_fusion_policies=source_fusion_policies,
        )
        units.append(unit)
        diagnostics[task] = task_diagnostics

    payload = {
        'config': {
            'benchmark': 'MTEB(eng, v2)',
            'checkpoint': str(args.checkpoint) if args.checkpoint else None,
            'fusion_bm25_weights': fusion_bm25_weights,
            'k_values': k_values,
            'main_score': 'ndcg_at_10',
            'qrels_root': str(args.qrels_root),
            'scorer': 'm310_latent_bm25_posting_surface',
            'source_fusion_policies': [
                {
                    'name': name,
                    'latent_weight': latent_weight,
                    'bm25_weight': bm25_weight,
                    'sae_weight': sae_weight,
                }
                for name, latent_weight, bm25_weight, sae_weight
                in source_fusion_policies
            ],
            'sources': args.sources,
            'strict': bool(args.strict),
            'surface_root': str(args.surface_root),
            'surface_subdir': args.surface_subdir,
            'tasks': [unit['task'] for unit in units],
            'top_k': args.top_k,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize_scores(units),
        'units': units,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)

    source_macro = {
        source: {
            'main_score': row['main_score'],
            'tasks': row['tasks'],
        }
        for source, row in payload['summary']['source_macro'].items()
    }
    print(json.dumps(source_macro, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
