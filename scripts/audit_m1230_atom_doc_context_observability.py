#!/usr/bin/env python3
"""M1230 atom-doc context observability.

M1229 showed query-level native guards are too coarse.  M1230 moves the new
native context down to atom candidates: for each candidate atom, add qrels-free
features describing how that atom appears in native top/boundary documents.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_model
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_rules
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1230_atom_doc_context_observability_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit atom-doc native context observability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--doc-context-k', type=int, default=128)
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return 0.0
    return sum(values) / len(values)


def as_atom_map(row: dict[str, Any]) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            row.get('atom_ids', []),
            row.get('atom_impacts', []),
        )
    }


def build_native_contexts(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[int, float]]]]:
    contexts = {}
    doc_ids_by_dataset: dict[str, set[str]] = {}
    for dataset_row in dataset_rows:
        dataset = dataset_row['dataset']
        doc_ids_by_dataset.setdefault(dataset, set())
        for example in dataset_row['examples']:
            rows = baseline_order(query_native_hybrid_feature_rows(
                conn,
                args=example['context']['eval_args'],
                doc_ord_map_table=example['doc_ord_map_table'],
                query=example['context']['query'],
            ))
            top_rows = rows[:args.doc_context_k]
            doc_ids_by_dataset[dataset].update(
                str(row['doc_id']) for row in top_rows
            )
            contexts[f'{dataset}:{example["query_id"]}'] = {
                'feature_rows': top_rows,
                'query': example['context']['query'],
            }
    doc_atoms_by_dataset = {}
    for dataset_row in dataset_rows:
        dataset = dataset_row['dataset']
        relation = dataset_row['examples'][0]['context']['eval_args'].doc_atom_table
        loaded = load_doc_atoms(
            conn,
            relation=relation,
            doc_ids=doc_ids_by_dataset.get(dataset, set()),
        )
        doc_atoms_by_dataset[dataset] = {
            doc_id: as_atom_map(row)
            for doc_id, row in loaded.items()
        }
    return contexts, doc_atoms_by_dataset


def rows_for_window(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    if name == 'top10':
        return rows[:10]
    if name == 'top50':
        return rows[:50]
    if name == 'top95':
        return rows[:95]
    if name == 'top100':
        return rows[:100]
    if name == 'boundary90_110':
        return rows[89:110]
    if name == 'tail100_128':
        return rows[100:128]
    if name == 'p1_only':
        return [
            row for row in rows
            if row.get('p1_rank') is not None and row.get('bm25_rank') is None
        ]
    if name == 'bm25_only':
        return [
            row for row in rows
            if row.get('bm25_rank') is not None and row.get('p1_rank') is None
        ]
    if name == 'both':
        return [
            row for row in rows
            if row.get('bm25_rank') is not None and row.get('p1_rank') is not None
        ]
    raise ValueError(f'unknown window: {name}')


def atom_window_features(
    *,
    atom_id: int,
    atom_maps: dict[str, dict[int, float]],
    rows: list[dict[str, Any]],
    prefix: str,
) -> dict[str, float]:
    if not rows:
        return {
            f'{prefix}_count': 0.0,
            f'{prefix}_hit_share': 0.0,
            f'{prefix}_impact_mean': 0.0,
            f'{prefix}_hit_score_mean': 0.0,
        }
    hits = []
    impacts = []
    hit_scores = []
    for row in rows:
        doc_id = str(row['doc_id'])
        impact = float(atom_maps.get(doc_id, {}).get(atom_id, 0.0))
        hit = impact != 0.0
        hits.append(float(hit))
        impacts.append(abs(impact))
        if hit:
            hit_scores.append(finite(row.get('fused_score')))
    return {
        f'{prefix}_count': float(len(rows)),
        f'{prefix}_hit_share': mean(hits),
        f'{prefix}_hit_score_mean': mean(hit_scores),
        f'{prefix}_impact_max': max(impacts) if impacts else 0.0,
        f'{prefix}_impact_mean': mean(impacts),
        f'{prefix}_impact_sum': sum(impacts),
    }


def atom_doc_features(
    *,
    atom_id: int,
    atom_maps: dict[str, dict[int, float]],
    context: dict[str, Any],
) -> dict[str, float]:
    rows = context.get('feature_rows', [])
    query = context['query']
    query_map = {
        int(atom): abs(float(impact))
        for atom, impact in zip(query.atom_ids, query.atom_impacts)
    }
    features = {
        'atomdoc_query_abs_impact': query_map.get(atom_id, 0.0),
        'atomdoc_query_present': float(atom_id in query_map),
    }
    for name in (
        'top10',
        'top50',
        'top95',
        'top100',
        'boundary90_110',
        'tail100_128',
        'p1_only',
        'bm25_only',
        'both',
    ):
        features.update(atom_window_features(
            atom_id=atom_id,
            atom_maps=atom_maps,
            rows=rows_for_window(rows, name),
            prefix=f'atomdoc_{name}',
        ))
    return features


def enrich_candidate_rows(
    rows: list[dict[str, Any]],
    *,
    contexts: dict[str, dict[str, Any]],
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        context = contexts.get(query_key)
        atom_maps = doc_atoms_by_dataset.get(row['dataset'], {})
        features = dict(row.get('features', {}))
        if context is not None:
            features.update(atom_doc_features(
                atom_id=int(row['atom_id']),
                atom_maps=atom_maps,
                context=context,
            ))
        out.append({**row, 'features': features})
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1230 Atom-Doc Context Observability',
        '',
        'M1230 adds native atom-doc overlap/fanout context to M1224',
        'CUB-specific atom labels.  It does not replay a generated query.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- doc_context_k: `{payload["doc_context_k"]}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    source = payload['summary'].get('source_model_logistic_top8', {})
    context = payload['summary'].get('atomdoc_model_logistic_top8', {})
    source_gap = (
        float(source.get('precision', 0.0))
        - float(source.get('harm_precision', 0.0))
    )
    context_gap = (
        float(context.get('precision', 0.0))
        - float(context.get('harm_precision', 0.0))
    )
    if (
        context.get('target_recall', 0.0) >= source.get('target_recall', 0.0)
        and context_gap > source_gap + 0.02
    ):
        return (
            'Atom-doc native context improves atom target/harm separation.  '
            'The next step can test an atom-level selector replay.'
        )
    if context_gap > source_gap:
        return (
            'Atom-doc context improves precision/harm shape but not enough for '
            'native replay yet.  Add richer source construction or fanout.'
        )
    return (
        'Atom-doc context does not improve target/harm separation.  Do not '
        'train an atom-level selector from this feature shape.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        contexts, doc_atoms_by_dataset = build_native_contexts(
            conn,
            args=args,
            dataset_rows=dataset_rows,
        )
    stats: dict[str, dict[str, float]] = {}
    folds = []
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_rows
            for row in dataset_row['examples']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        allowed = allowed_atoms(contrast)
        train_candidates = candidate_rows(train_examples, allowed, contrast)
        test_candidates = candidate_rows(test_examples, allowed, contrast)
        train_enriched = enrich_candidate_rows(
            train_candidates,
            contexts=contexts,
            doc_atoms_by_dataset=doc_atoms_by_dataset,
        )
        test_enriched = enrich_candidate_rows(
            test_candidates,
            contexts=contexts,
            doc_atoms_by_dataset=doc_atoms_by_dataset,
        )
        targets, harms = target_harm_by_examples(test_examples, allowed)
        evaluate_rules(
            test_candidates,
            prefix='source_rule',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        source_model = evaluate_model(
            train_candidates,
            test_candidates,
            prefix='source_model',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        atomdoc_model = evaluate_model(
            train_enriched,
            test_enriched,
            prefix='atomdoc_model',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        folds.append({
            'allowed_atom_count': len(allowed),
            'heldout_dataset': heldout,
            'source_model': source_model,
            'atomdoc_model': atomdoc_model,
            'query_count': len(test_examples),
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
    output_json = args.output_json or (
        args.output_root / 'm1230_atom_doc_context_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1230_atom_doc_context_observability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'doc_context_k': args.doc_context_k,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1230_atom_doc_context_observability_v1',
        'summary': finalize_stats(stats),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
