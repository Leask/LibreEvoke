#!/usr/bin/env python3
"""M1218 contrastive atom proposal model smoke.

M1217 validated a contrastive atom teacher under LODO filtering, but still
used oracle-winning action identity on held-out rows.  M1218 takes the next
bounded step: train a tiny qrels-free atom proposal model from train-fold
teacher targets and replay it on held-out queries using only baseline query
atoms.

This is intentionally small.  If this smoke cannot preserve CUB/rank metrics,
there is no reason to launch a larger generated-posting model yet.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1216_contrastive_atom_teacher_replay import allowed_atoms
from audit_m1216_contrastive_atom_teacher_replay import atom_contrast
from audit_m1216_contrastive_atom_teacher_replay import collect_examples
from audit_m1216_contrastive_atom_teacher_replay import query_atom_map
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1218_contrastive_atom_proposal_model_v1')


@dataclass
class ProposalModel:
    harm_map: dict[int, Counter[int]]
    harm_prior: Counter[int]
    mean_delta: dict[int, float]
    pos_map: dict[int, Counter[int]]
    pos_prior: Counter[int]
    target_atom_count: int
    train_query_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/replay tiny contrastive atom proposal model.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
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
    return parser.parse_args()


def top_teacher_rows(
    example: dict[str, Any],
    allowed: set[int],
    *,
    top_n: int,
) -> list[dict[str, Any]]:
    winner = str(example['winner'])
    if winner == 'baseline':
        return []
    rows = [
        row for row in example['query_delta_rows'][winner]
        if int(row['atom_id']) in allowed
    ]
    return sorted(
        rows,
        key=lambda row: (-float(row['abs_delta']), int(row['atom_id'])),
    )[:top_n]


def train_model(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    top_n: int,
) -> ProposalModel:
    pos_map: dict[int, Counter[int]] = defaultdict(Counter)
    harm_map: dict[int, Counter[int]] = defaultdict(Counter)
    pos_prior: Counter[int] = Counter()
    harm_prior: Counter[int] = Counter()
    signed_delta: Counter[int] = Counter()
    signed_weight: Counter[int] = Counter()
    train_query_count = 0
    for example in examples:
        base_atoms = query_atom_map(example['context']['query'])
        teacher_rows = top_teacher_rows(example, allowed, top_n=top_n)
        if teacher_rows:
            train_query_count += 1
        for row in teacher_rows:
            atom_id = int(row['atom_id'])
            strength = float(row['abs_delta'])
            pos_prior[atom_id] += strength
            signed_delta[atom_id] += float(row['delta'])
            signed_weight[atom_id] += 1.0
            for base_atom, base_weight in base_atoms.items():
                pos_map[int(base_atom)][atom_id] += abs(float(base_weight)) * strength
        for action_rows in example['query_delta_rows'].values():
            for row in action_rows:
                if row['label'] != 'negative_harm':
                    continue
                atom_id = int(row['atom_id'])
                if atom_id not in allowed:
                    continue
                strength = float(row['abs_delta'])
                harm_prior[atom_id] += strength
                for base_atom, base_weight in base_atoms.items():
                    harm_map[int(base_atom)][atom_id] += (
                        abs(float(base_weight)) * strength
                    )
    mean_delta = {
        atom_id: signed_delta[atom_id] / max(signed_weight[atom_id], 1.0)
        for atom_id in signed_delta
    }
    return ProposalModel(
        harm_map=dict(harm_map),
        harm_prior=harm_prior,
        mean_delta=mean_delta,
        pos_map=dict(pos_map),
        pos_prior=pos_prior,
        target_atom_count=len(mean_delta),
        train_query_count=train_query_count,
    )


def predict_atoms(
    model: ProposalModel,
    query: QueryAtoms,
    *,
    harm_lambda: float,
    prior_weight: float,
    top_n: int,
) -> list[tuple[int, float, float]]:
    base_atoms = query_atom_map(query)
    scores: Counter[int] = Counter()
    candidate_atoms = set(model.mean_delta)
    for atom_id in candidate_atoms:
        scores[atom_id] += prior_weight * (
            model.pos_prior[atom_id] - harm_lambda * model.harm_prior[atom_id]
        )
    for base_atom, base_weight in base_atoms.items():
        weight = abs(float(base_weight))
        for atom_id, value in model.pos_map.get(int(base_atom), {}).items():
            scores[int(atom_id)] += weight * float(value)
        for atom_id, value in model.harm_map.get(int(base_atom), {}).items():
            scores[int(atom_id)] -= harm_lambda * weight * float(value)
    selected = [
        (atom_id, score, model.mean_delta[atom_id])
        for atom_id, score in scores.items()
        if score > 0.0 and atom_id in model.mean_delta
    ]
    selected.sort(key=lambda item: (-item[1], item[0]))
    return selected[:top_n]


def generated_query_from_predictions(
    query: QueryAtoms,
    predictions: list[tuple[int, float, float]],
    *,
    scale: float,
) -> QueryAtoms:
    weights = query_atom_map(query)
    original_atoms = set(weights)
    for atom_id, _score, delta in predictions:
        weights[atom_id] = weights.get(atom_id, 0.0) + scale * float(delta)
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _value in ordered],
        atom_impacts=[value for _atom_id, value in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def evaluate_model(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    harm_lambda: float,
    model: ProposalModel,
    prior_weight: float,
    scale: float,
    top_n: int,
) -> dict[str, Any]:
    rows = []
    for example in examples:
        predictions = predict_atoms(
            model,
            example['context']['query'],
            harm_lambda=harm_lambda,
            prior_weight=prior_weight,
            top_n=top_n,
        )
        if not predictions:
            metrics = example['baseline_metrics']
            selected_count = 0
        else:
            query = generated_query_from_predictions(
                example['context']['query'],
                predictions,
                scale=scale,
            )
            feature_rows = query_native_hybrid_feature_rows(
                conn,
                args=example['context']['eval_args'],
                doc_ord_map_table=example['doc_ord_map_table'],
                query=query,
            )
            docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
            metrics = metrics_for_query(
                docs,
                example['context']['qrels'],
                candidate_k=1000,
            )
            selected_count = len(predictions)
        rows.append({
            'metrics': metrics,
            'query_id': f'{example["dataset"]}:{example["query_id"]}',
            'selected_count': selected_count,
        })
    summary = {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }
    summary['mean_selected_count'] = (
        sum(float(row['selected_count']) for row in rows) / len(rows)
    )
    summary['query_count'] = len(rows)
    return {
        'rows': rows,
        'summary': summary,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1218 Contrastive Atom Proposal Model',
        '',
        'M1218 trains a tiny qrels-free atom proposal model against the',
        'M1217 contrastive teacher and replays on held-out datasets.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    candidates = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('proposal_')
    ]
    if not candidates:
        return 'No proposal model variants were evaluated.'
    best = max(candidates, key=lambda row: row['score'])
    if best['negative_metric_count'] == 0 and best['score'] > 0.0:
        return (
            'The tiny proposal model keeps all macro metrics non-negative.  '
            'This can be expanded to full shared15 before larger training.'
        )
    return (
        'The tiny proposal model does not safely transfer the teacher.  Stop '
        'before launching larger generated-posting training.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_examples(conn, args=args, dataset=dataset))
        all_examples = [
            row
            for dataset_row in dataset_rows
            for row in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        variant_rows: dict[str, list[dict[str, Any]]] = {}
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
            allowed = allowed_atoms(
                contrast,
                min_positive_count=2,
                min_ratio=1.5,
            )
            model = train_model(train_examples, allowed, top_n=8)
            fold_info = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'model_target_atom_count': model.target_atom_count,
                'query_count': len(test_examples),
                'train_query_count': model.train_query_count,
                'variants': {},
            }
            for harm_lambda in (0.0, 0.5, 1.0):
                for top_n in (3, 8):
                    for scale in (0.5, 1.0):
                        name = (
                            f'proposal_h{harm_lambda:g}_top{top_n}'
                            f'_s{scale:g}'
                        )
                        result = evaluate_model(
                            conn,
                            examples=test_examples,
                            harm_lambda=harm_lambda,
                            model=model,
                            prior_weight=0.05,
                            scale=scale,
                            top_n=top_n,
                        )
                        variant_rows.setdefault(name, []).extend(result['rows'])
                        fold_info['variants'][name] = result['summary']
            folds.append(fold_info)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, rows in variant_rows.items():
        summary = summarize_rows(rows)
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
    output_json = args.output_json or (
        args.output_root / 'm1218_contrastive_atom_proposal_model.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1218_contrastive_atom_proposal_model.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1218_contrastive_atom_proposal_model_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
