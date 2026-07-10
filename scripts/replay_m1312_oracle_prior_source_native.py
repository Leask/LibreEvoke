#!/usr/bin/env python3
"""M1312 oracle-conditioned atom prior source construction.

M1311 showed that post-hoc move/source selectors cannot approximate the
M1309 all-safe oracle from current query features.  M1312 changes the
interface: learn a fold-local atom prior from oracle-move versus
oracle-abstain training queries, then construct a new held-out source.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1252_signed_sum_policy_stability import evaluate_policy_rows
from audit_m1309_query_delta_oracle_upper_bound import source_summary
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1310_query_delta_oracle_ranker import DEFAULT_RISK_DATASETS
from train_m1310_query_delta_oracle_ranker import build_candidate_rows
from train_m1310_query_delta_oracle_ranker import fold_rows
from train_m1310_query_delta_oracle_ranker import parse_floats
from train_m1310_query_delta_oracle_ranker import variant_name


DEFAULT_OUTPUT_ROOT = Path('runs/m1312_oracle_prior_source_native_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1312 oracle-conditioned atom prior source.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_RISK_DATASETS)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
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
    parser.add_argument('--modes', default='signed_sum,mean_teacher')
    parser.add_argument('--scales', default='0.5,0.75,1.0')
    parser.add_argument('--risk-penalties', default='0.25,0.5,1.0,2.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def key_for(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def mode_for_variant(variant: str) -> str:
    if variant.startswith('signed_sum_'):
        return 'signed_sum'
    if variant.startswith('mean_teacher_'):
        return 'mean_teacher'
    raise ValueError(f'unknown movement variant: {variant}')


def chosen_variant(rows: list[dict[str, Any]]) -> str:
    chosen = [row for row in rows if row['chosen']]
    if not chosen:
        return 'baseline'
    return str(chosen[0]['variant'])


def group_by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row['query_id']), []).append(row)
    return out


def collect_fold_payloads(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, Any]],
    datasets: list[str],
    modes: list[str],
    scales: tuple[float, ...],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[tuple[int, float, float]]]]:
    candidate_rows: list[dict[str, Any]] = []
    prediction_lookup: dict[tuple[str, str], list[tuple[int, float, float]]] = {}
    for heldout in datasets:
        rows = fold_rows(
            conn,
            args=args,
            dataset_rows=dataset_rows,
            heldout=heldout,
            modes=modes,
            scales=scales,
        )
        for row in rows:
            row['heldout_dataset'] = heldout
        candidate_rows.extend(rows)

        train_sets = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row for dataset_row in train_sets for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row for dataset_row in train_sets for row in dataset_row['examples']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        fold_allowed = allowed_atoms(contrast)
        mean_delta = mean_cub_delta(train_examples, fold_allowed, top_n=8)
        for mode in modes:
            predictions = predictions_for_mode(
                test_examples,
                fold_allowed,
                mean_delta=mean_delta,
                mode=mode,
            )
            for query_id, selected in predictions.items():
                prediction_lookup[(query_id, mode)] = selected
    return candidate_rows, prediction_lookup


def atom_prior(
    rows: list[dict[str, Any]],
    prediction_lookup: dict[tuple[str, str], list[tuple[int, float, float]]],
    *,
    risk_penalty: float,
) -> dict[int, float]:
    pos: Counter[int] = Counter()
    neg: Counter[int] = Counter()
    for query_id, query_rows in group_by_query(rows).items():
        chosen = chosen_variant(query_rows)
        if chosen == 'baseline':
            selected = prediction_lookup.get((query_id, 'signed_sum'), [])
            for atom_id, _score, _delta in selected:
                neg[int(atom_id)] += 1
            continue
        mode = mode_for_variant(chosen)
        selected = prediction_lookup.get((query_id, mode), [])
        for atom_id, _score, _delta in selected:
            pos[int(atom_id)] += 1
    atom_ids = set(pos) | set(neg)
    return {
        atom_id: float(pos[atom_id]) - risk_penalty * float(neg[atom_id])
        for atom_id in atom_ids
    }


def prior_filtered_predictions(
    examples: list[dict[str, Any]],
    prediction_lookup: dict[tuple[str, str], list[tuple[int, float, float]]],
    prior: dict[int, float],
    *,
    mode: str,
    weighted: bool,
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        query_id = key_for(example)
        selected = []
        for atom_id, score, delta in prediction_lookup.get((query_id, mode), []):
            prior_score = prior.get(int(atom_id), 0.0)
            if prior_score <= 0.0:
                continue
            if weighted:
                # Convert source-level trust into a conservative delta shrink.
                trust = min(1.0, prior_score / (prior_score + 1.0))
                delta = delta * trust
            selected.append((atom_id, score, delta))
        out[query_id] = selected
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    lines = [
        '# M1312 Oracle-Prior Source Native Replay',
        '',
        'M1312 moves M1309 all-safe supervision into source construction.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Native Replay',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        if name == 'baseline':
            continue
        lines.append(
            f"| `{name}` | {row['summary']['mean_selected_count']:.3f} | "
            f"{row['negative_metric_count']} | "
            f"{fmt_delta(row['delta_vs_baseline'])} | "
            f"{row['score']:.6f} |"
        )
    lines.extend([
        '',
        '## Prior Statistics',
        '',
        '| Heldout | RiskPenalty | PositiveAtoms | NegativeAtoms | KeptMean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['folds']:
        lines.append(
            f"| `{row['heldout_dataset']}` | {row['risk_penalty']:.3f} | "
            f"{row['positive_atom_count']} | {row['negative_atom_count']} | "
            f"{row['mean_kept_atoms']:.3f} |"
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    best = max(
        [
            row for name, row in sources.items()
            if name.startswith('m1312_')
        ],
        key=lambda row: row['score'],
        default=None,
    )
    fixed = sources.get('signed_sum_s1')
    if best is None:
        return 'M1312 produced no source-construction variants.'
    if (
        best['score'] > 0.0
        and best['negative_metric_count'] == 0
        and fixed
        and best['score'] > fixed['score']
    ):
        return (
            f'{best["variant"]} beats fixed signed_sum with clean macro. '
            'Run row-level anatomy before any full shared15 scale-up.'
        )
    if best['score'] > 0.0 and best['negative_metric_count'] == 0:
        return (
            f'{best["variant"]} is clean but weaker than fixed signed_sum. '
            'Keep only as evidence that source construction can reduce harm.'
        )
    return (
        'Oracle-prior source construction does not beat the retained fixed '
        'source.  The next source must add richer context than global atom '
        'move/abstain counts.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    modes = parse_csv(args.modes)
    scales = parse_floats(args.scales)
    risk_penalties = parse_floats(args.risk_penalties)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        candidate_rows, prediction_lookup = collect_fold_payloads(
            conn,
            args=args,
            dataset_rows=dataset_rows,
            datasets=datasets,
            modes=modes,
            scales=scales,
        )
        sources = {
            'baseline': source_row(
                baseline=baseline,
                name='baseline',
                summary=baseline,
            ),
        }
        for name in ('signed_sum_s1', 'mean_teacher_s1'):
            rows = [row for row in candidate_rows if row['variant'] == name]
            sources[name] = source_summary(
                baseline=baseline,
                name=name,
                rows=rows,
            )

        variant_rows: dict[str, list[dict[str, Any]]] = {}
        folds = []
        for heldout in datasets:
            train_rows = [
                row for row in candidate_rows
                if row['heldout_dataset'] != heldout
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            for risk_penalty in risk_penalties:
                prior = atom_prior(
                    train_rows,
                    prediction_lookup,
                    risk_penalty=risk_penalty,
                )
                positive_atoms = sum(1 for value in prior.values() if value > 0.0)
                negative_atoms = sum(1 for value in prior.values() if value <= 0.0)
                for weighted in (False, True):
                    name = (
                        f'm1312_prior_r{risk_penalty:g}_'
                        f'{"weighted" if weighted else "filter"}_s1'
                    )
                    predictions = prior_filtered_predictions(
                        test_examples,
                        prediction_lookup,
                        prior,
                        mode='signed_sum',
                        weighted=weighted,
                    )
                    rows = evaluate_policy_rows(
                        conn,
                        examples=test_examples,
                        predictions=predictions,
                        scale=1.0,
                    )
                    variant_rows.setdefault(name, []).extend(rows)
                    folds.append({
                        'heldout_dataset': heldout,
                        'mean_kept_atoms': (
                            sum(len(v) for v in predictions.values())
                            / max(len(predictions), 1)
                        ),
                        'negative_atom_count': negative_atoms,
                        'positive_atom_count': positive_atoms,
                        'risk_penalty': risk_penalty,
                        'variant': name,
                        'weighted': weighted,
                    })
        for name, rows in variant_rows.items():
            sources[name] = source_summary(
                baseline=baseline,
                name=name,
                rows=rows,
            )

    output_json = args.output_json or args.output_root / 'm1312_native.json'
    output_md = args.output_md or args.output_root / 'm1312_native.md'
    payload = {
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'modes': modes,
            'risk_penalties': list(risk_penalties),
            'scales': list(scales),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1312_oracle_prior_source_native_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
    }
    payload['interpretation'] = interpret(payload)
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
