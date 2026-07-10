#!/usr/bin/env python3
"""M1234 boundary-document witness source audit.

M1230-M1233 failed to create a deployable selector from existing atom/action
sources.  M1234 tests a different source class before training: use relevant
boundary/tail documents as oracle witnesses, extract their document atoms, and
ask whether those atoms align with the CUB-specific target atoms without
overlapping harm atoms.

This is a source-feasibility audit, not a deployable qrels-free policy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_rules
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1234_boundary_document_witness_source_v1')
WITNESS_VARIANTS = (
    'rel_tail_top8',
    'rel_tail_minus_top_top8',
    'rel_boundary_top8',
    'rel_boundary_minus_top_top8',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit boundary-document witness atom source.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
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
    parser.add_argument('--negative-weight', type=float, default=0.5)
    return parser.parse_args()


def as_atom_map(row: dict[str, Any]) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            row.get('atom_ids', []),
            row.get('atom_impacts', []),
        )
    }


def is_relevant(qrels: dict[str, Any], doc_id: str) -> bool:
    return float(qrels.get(str(doc_id), 0.0)) > 0.0


def build_native_contexts(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, dict[int, float]]]]:
    contexts: dict[str, list[dict[str, Any]]] = {}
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
            query_key = f'{dataset}:{example["query_id"]}'
            contexts[query_key] = rows[:1000]
            qrels = example['context']['qrels']
            for row in rows[:1000]:
                doc_id = str(row['doc_id'])
                rank = int(row.get('fused_rank') or 10_000)
                if is_relevant(qrels, doc_id) and rank > 95:
                    doc_ids_by_dataset[dataset].add(doc_id)
                elif not is_relevant(qrels, doc_id) and rank <= 100:
                    doc_ids_by_dataset[dataset].add(doc_id)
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


def rows_for_variant(
    rows: list[dict[str, Any]],
    qrels: dict[str, Any],
    variant: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if variant.startswith('rel_tail'):
        positives = [
            row for row in rows[:1000]
            if int(row.get('fused_rank') or 10_000) > 100
            and is_relevant(qrels, str(row['doc_id']))
        ]
    elif variant.startswith('rel_boundary'):
        positives = [
            row for row in rows[:256]
            if int(row.get('fused_rank') or 10_000) > 95
            and is_relevant(qrels, str(row['doc_id']))
        ]
    else:
        raise ValueError(f'unknown witness variant: {variant}')
    negatives: list[dict[str, Any]] = []
    if '_minus_top_' in variant:
        negatives = [
            row for row in rows[:100]
            if not is_relevant(qrels, str(row['doc_id']))
        ]
    return positives, negatives


def score_atoms(
    *,
    atom_maps: dict[str, dict[int, float]],
    negative_weight: float,
    negatives: list[dict[str, Any]],
    positives: list[dict[str, Any]],
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for row in positives:
        for atom_id, impact in atom_maps.get(str(row['doc_id']), {}).items():
            scores[atom_id] = scores.get(atom_id, 0.0) + abs(float(impact))
    for row in negatives:
        for atom_id, impact in atom_maps.get(str(row['doc_id']), {}).items():
            scores[atom_id] = (
                scores.get(atom_id, 0.0)
                - negative_weight * abs(float(impact))
            )
    return scores


def select_witness_atoms(
    *,
    atom_maps: dict[str, dict[int, float]],
    negative_weight: float,
    negatives: list[dict[str, Any]],
    positives: list[dict[str, Any]],
    top_n: int,
) -> list[int]:
    scores = score_atoms(
        atom_maps=atom_maps,
        negative_weight=negative_weight,
        negatives=negatives,
        positives=positives,
    )
    ranked = [
        (atom_id, score)
        for atom_id, score in scores.items()
        if score > 0.0
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return [atom_id for atom_id, _score in ranked[:top_n]]


def evaluate_witnesses(
    *,
    args: argparse.Namespace,
    contexts: dict[str, list[dict[str, Any]]],
    dataset: str,
    doc_atoms: dict[str, dict[int, float]],
    examples: list[dict[str, Any]],
    harms: dict[str, set[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    for variant in WITNESS_VARIANTS:
        for example in examples:
            query_key = f'{dataset}:{example["query_id"]}'
            positives, negatives = rows_for_variant(
                contexts.get(query_key, []),
                example['context']['qrels'],
                variant,
            )
            selected = select_witness_atoms(
                atom_maps=doc_atoms,
                negative_weight=args.negative_weight,
                negatives=negatives,
                positives=positives,
                top_n=8,
            )
            update_stats(
                stats,
                name=variant,
                pred=selected,
                target=targets.get(query_key, set()),
                harm=harms.get(query_key, set()),
            )


def interpret(payload: dict[str, Any]) -> str:
    source = payload.get('source_baseline', {})
    source_gap = (
        float(source.get('precision', 0.0))
        - float(source.get('harm_precision', 0.0))
    )
    best_name = ''
    best_gap_gain = 0.0
    best_recall_gain = 0.0
    for name, row in payload['summary'].items():
        gap = float(row['precision']) - float(row['harm_precision'])
        gap_gain = gap - source_gap
        recall_gain = (
            float(row['target_recall'])
            - float(source.get('target_recall', 0.0))
        )
        if gap_gain > best_gap_gain:
            best_gap_gain = gap_gain
            best_recall_gain = recall_gain
            best_name = name
    if best_gap_gain > 0.02 and best_recall_gain >= -0.05:
        return (
            f'{best_name} improves witness-source separation enough to justify '
            'a qrels-free boundary witness proxy audit.'
        )
    return (
        'Boundary-document witness atoms do not improve over the existing '
        'source baseline enough.  Do not train or replay from this source.'
    )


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
        '# M1234 Boundary Document Witness Source',
        '',
        'M1234 tests whether oracle relevant tail/boundary documents expose',
        'document atoms aligned with CUB-specific target atoms.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Negative weight: `{payload["negative_weight"]}`',
        '',
        '## Source Baseline',
        '',
        json.dumps(payload['source_baseline'], indent=2, sort_keys=True),
        '',
        '## Witness Variants',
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
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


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
    source_stats: dict[str, dict[str, float]] = {}
    folds = []
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        label_allowed = allowed_atoms(contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        test_candidates = candidate_rows(test_examples, label_allowed, contrast)
        evaluate_rules(
            test_candidates,
            prefix='source',
            stats=source_stats,
            targets=targets,
            harms=harms,
        )
        evaluate_witnesses(
            args=args,
            contexts=contexts,
            dataset=heldout,
            doc_atoms=doc_atoms_by_dataset.get(heldout, {}),
            examples=test_examples,
            harms=harms,
            stats=stats,
            targets=targets,
        )
        folds.append({
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        })
    output_json = args.output_json or (
        args.output_root / 'm1234_boundary_document_witness_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1234_boundary_document_witness_source.md'
    )
    source_summary = finalize_stats(source_stats).get('source_source_abs_top8', {})
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'negative_weight': args.negative_weight,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1234_boundary_document_witness_source_v1',
        'source_baseline': source_summary,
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
        'source_baseline': payload['source_baseline'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
