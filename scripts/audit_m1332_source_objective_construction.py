#!/usr/bin/env python3
"""M1332 source-objective construction audit.

M1331 showed that M1330 source choices are not observable enough for a
post-hoc query selector. M1332 asks whether the same supervision can be moved
into source construction itself: learn atom priors from oracle-chosen source
families on training datasets, then construct one query-time atom source from
the union of available sources.

This script measures target/harm separation against the oracle source family.
It does not run native retrieval and does not promote a policy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from audit_m1331_source_choice_observability import DEFAULT_ORACLE_JSON
from audit_m1331_source_choice_observability import load_oracle_labels
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1255_corrected_low_reserve_native import corrected_low_tail_predictions
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1332_source_objective_construction_v1')
SOURCE_FAMILIES = ('candidate_self', 'rank_prefix', 'rank_fill')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit source-objective construction from M1330 labels.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--oracle-json', type=Path, default=DEFAULT_ORACLE_JSON)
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
    parser.add_argument('--top-values', default='4,8')
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in value.split(',') if part.strip()]


def numeric(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(out) or math.isinf(out):
        return 0.0
    return out


def source_predictions_for_example(
    *,
    allowed: set[int],
    example: dict[str, Any],
    fill_predictions: dict[str, list[tuple[int, float, float]]],
    prefix_predictions: dict[str, list[tuple[int, float, float]]],
) -> dict[str, list[tuple[int, float, float]]]:
    key = f'{example["dataset"]}:{example["query_id"]}'
    base = all_ranked_predictions(example, allowed)[:8]
    tail = corrected_low_tail_predictions(
        example,
        allowed,
        exclude={atom_id for atom_id, _score, _delta in base},
        top_n=1,
    )
    return {
        'candidate_self': [*base, *tail],
        'rank_fill': fill_predictions.get(key, []),
        'rank_prefix': prefix_predictions.get(key, []),
    }


def prediction_map(
    predictions: list[tuple[int, float, float]],
) -> dict[int, tuple[float, float]]:
    out = {}
    for atom_id, score, delta in predictions:
        atom_id = int(atom_id)
        score = abs(numeric(score))
        delta = numeric(delta)
        previous = out.get(atom_id)
        if previous is None or score > previous[0]:
            out[atom_id] = (score, delta)
    return out


def learn_atom_priors(
    examples: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
    source_predictions: dict[str, dict[str, list[tuple[int, float, float]]]],
) -> dict[int, dict[str, float]]:
    stats: dict[int, dict[str, float]] = defaultdict(lambda: {
        'negative_abs': 0.0,
        'negative_count': 0.0,
        'positive_abs': 0.0,
        'positive_count': 0.0,
    })
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        family = labels.get(key, {}).get('family', 'baseline')
        per_family = source_predictions.get(key, {})
        positive_atoms = set()
        if family in SOURCE_FAMILIES:
            positive_atoms = {
                int(atom_id)
                for atom_id, _score, _delta in per_family.get(family, [])
            }
        for source_family in SOURCE_FAMILIES:
            for atom_id, score, _delta in per_family.get(source_family, []):
                atom_id = int(atom_id)
                value = abs(numeric(score))
                if source_family == family:
                    stats[atom_id]['positive_abs'] += value
                    stats[atom_id]['positive_count'] += 1.0
                elif atom_id not in positive_atoms:
                    stats[atom_id]['negative_abs'] += value
                    stats[atom_id]['negative_count'] += 1.0
    priors = {}
    for atom_id, row in stats.items():
        pos_abs = row['positive_abs']
        neg_abs = row['negative_abs']
        pos_count = row['positive_count']
        neg_count = row['negative_count']
        row['contrast_abs'] = pos_abs - neg_abs
        row['contrast_count'] = pos_count - neg_count
        row['log_ratio_abs'] = math.log1p(pos_abs) - math.log1p(neg_abs)
        row['log_ratio_count'] = math.log1p(pos_count) - math.log1p(neg_count)
        row['prior_score'] = (
            row['log_ratio_abs'] + 0.25 * row['log_ratio_count']
        )
        priors[atom_id] = dict(row)
    return priors


def local_union(
    per_family: dict[str, list[tuple[int, float, float]]],
) -> dict[int, dict[str, float]]:
    atoms: dict[int, dict[str, float]] = {}
    for family, predictions in per_family.items():
        for atom_id, score, delta in predictions:
            atom_id = int(atom_id)
            row = atoms.setdefault(atom_id, {
                'delta': 0.0,
                'family_count': 0.0,
                'score_max': 0.0,
                'score_sum': 0.0,
            })
            score = abs(numeric(score))
            row['delta'] += numeric(delta)
            row['family_count'] += 1.0
            row['score_max'] = max(row['score_max'], score)
            row['score_sum'] += score
    return atoms


def select_atoms(
    *,
    mode: str,
    per_family: dict[str, list[tuple[int, float, float]]],
    priors: dict[int, dict[str, float]],
    top_n: int,
) -> list[int]:
    if mode == 'candidate_self':
        return [int(atom_id) for atom_id, _score, _delta in per_family['candidate_self'][:top_n]]
    if mode == 'rank_prefix':
        return [int(atom_id) for atom_id, _score, _delta in per_family['rank_prefix'][:top_n]]
    atoms = local_union(per_family)
    scored = []
    for atom_id, row in atoms.items():
        prior = priors.get(atom_id, {})
        if mode == 'union_score':
            score = row['score_sum']
        elif mode == 'source_objective':
            prior_score = numeric(prior.get('prior_score'))
            if prior_score <= 0.0:
                continue
            score = row['score_sum'] * prior_score
        elif mode == 'source_objective_consensus':
            prior_score = numeric(prior.get('prior_score'))
            if prior_score <= 0.0 or row['family_count'] < 2.0:
                continue
            score = row['score_sum'] * prior_score * row['family_count']
        else:
            raise ValueError(f'unknown mode: {mode}')
        scored.append((score, atom_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [atom_id for _score, atom_id in scored[:top_n]]


def target_harm_sets(
    *,
    family: str,
    per_family: dict[str, list[tuple[int, float, float]]],
) -> tuple[set[int], set[int]]:
    target = set()
    if family in SOURCE_FAMILIES:
        target = {
            int(atom_id)
            for atom_id, _score, _delta in per_family.get(family, [])
        }
    nonchosen = set()
    for source_family in SOURCE_FAMILIES:
        if source_family == family:
            continue
        nonchosen.update(
            int(atom_id)
            for atom_id, _score, _delta in per_family.get(source_family, [])
        )
    return target, nonchosen - target


def empty_metrics() -> dict[str, float]:
    return {
        'harm_hit': 0.0,
        'harm_total': 0.0,
        'pred_count': 0.0,
        'query_count': 0.0,
        'target_hit': 0.0,
        'target_queries': 0.0,
        'target_total': 0.0,
    }


def add_eval(
    metrics: dict[str, float],
    *,
    selected: list[int],
    target: set[int],
    harm: set[int],
) -> None:
    selected_set = set(selected)
    metrics['query_count'] += 1.0
    metrics['pred_count'] += len(selected)
    metrics['target_total'] += len(target)
    metrics['harm_total'] += len(harm)
    target_hit = len(selected_set & target)
    harm_hit = len(selected_set & harm)
    metrics['target_hit'] += target_hit
    metrics['harm_hit'] += harm_hit
    if target:
        metrics['target_queries'] += 1.0


def finalize_metrics(metrics: dict[str, float]) -> dict[str, float]:
    pred_count = metrics['pred_count']
    target_total = metrics['target_total']
    harm_total = metrics['harm_total']
    query_count = metrics['query_count']
    return dict(metrics) | {
        'harm_precision': metrics['harm_hit'] / pred_count if pred_count else 0.0,
        'harm_recall': metrics['harm_hit'] / harm_total if harm_total else 0.0,
        'mean_pred_count': metrics['pred_count'] / query_count if query_count else 0.0,
        'precision': metrics['target_hit'] / pred_count if pred_count else 0.0,
        'target_recall': metrics['target_hit'] / target_total if target_total else 0.0,
    }


def build_sources_for_fold(
    *,
    allowed: set[int],
    examples: list[dict[str, Any]],
    fill_predictions: dict[str, list[tuple[int, float, float]]],
    prefix_predictions: dict[str, list[tuple[int, float, float]]],
) -> dict[str, dict[str, list[tuple[int, float, float]]]]:
    return {
        f'{example["dataset"]}:{example["query_id"]}': source_predictions_for_example(
            allowed=allowed,
            example=example,
            fill_predictions=fill_predictions,
            prefix_predictions=prefix_predictions,
        )
        for example in examples
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    top_values = parse_int_csv(args.top_values)
    labels = load_oracle_labels(args.oracle_json)
    modes = [
        'candidate_self',
        'rank_prefix',
        'union_score',
        'source_objective',
        'source_objective_consensus',
    ]
    aggregate = {
        f'{mode}_top{top_n}': empty_metrics()
        for mode in modes
        for top_n in top_values
    }
    fold_summaries = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
        for heldout in datasets:
            train_dataset_rows = [
                row for row in dataset_rows if row['dataset'] != heldout
            ]
            test_dataset_rows = [
                row for row in dataset_rows if row['dataset'] == heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in test_dataset_rows
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            train_rows = candidate_rows(train_examples, fold_allowed, contrast)
            test_rows = candidate_rows(test_examples, fold_allowed, contrast)
            names = feature_names(train_rows)
            model = train_model(train_rows, names)
            train_targets, train_harms = target_harm_by_rows(train_rows)
            train_probs = predict_prob(model, train_rows, names)
            threshold, train_summary = choose_threshold(
                train_rows,
                train_probs,
                harms=train_harms,
                max_per_query=3,
                targets=train_targets,
            )
            train_prefix = selected_rows_by_threshold(
                train_rows,
                train_probs,
                max_per_query=3,
                threshold=threshold,
            )
            test_probs = predict_prob(model, test_rows, names)
            test_prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            train_prefix_predictions = prefix_only_predictions(
                train_prefix,
                geometry='uniform_l1',
            )
            test_prefix_predictions = prefix_only_predictions(
                test_prefix,
                geometry='uniform_l1',
            )
            train_fill_predictions = build_two_tier_predictions(
                train_prefix,
                train_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            test_fill_predictions = build_two_tier_predictions(
                test_prefix,
                test_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            train_sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=train_examples,
                fill_predictions=train_fill_predictions,
                prefix_predictions=train_prefix_predictions,
            )
            test_sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=test_examples,
                fill_predictions=test_fill_predictions,
                prefix_predictions=test_prefix_predictions,
            )
            priors = learn_atom_priors(train_examples, labels, train_sources)
            fold_metrics = {
                f'{mode}_top{top_n}': empty_metrics()
                for mode in modes
                for top_n in top_values
            }
            label_counts = Counter()
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                family = labels.get(key, {}).get('family', 'baseline')
                label_counts[family] += 1
                per_family = test_sources[key]
                target, harm = target_harm_sets(
                    family=family,
                    per_family=per_family,
                )
                for mode in modes:
                    for top_n in top_values:
                        name = f'{mode}_top{top_n}'
                        selected = select_atoms(
                            mode=mode,
                            per_family=per_family,
                            priors=priors,
                            top_n=top_n,
                        )
                        add_eval(
                            aggregate[name],
                            selected=selected,
                            target=target,
                            harm=harm,
                        )
                        add_eval(
                            fold_metrics[name],
                            selected=selected,
                            target=target,
                            harm=harm,
                        )
            fold_summaries.append({
                'allowed_atom_count': len(fold_allowed),
                'heldout_dataset': heldout,
                'label_counts': dict(label_counts),
                'policy_metrics': {
                    name: finalize_metrics(metrics)
                    for name, metrics in fold_metrics.items()
                },
                'prior_count': len(priors),
                'query_count': len(test_examples),
                'threshold': threshold,
                'train_summary': train_summary,
            })
    policies = {
        name: finalize_metrics(metrics)
        for name, metrics in aggregate.items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1332_source_objective_construction.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1332_source_objective_construction.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': fold_summaries,
        'oracle_json': str(args.oracle_json),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'policies': policies,
        'schema': 'm1332_source_objective_construction_v1',
        'top_values': top_values,
    }
    payload['interpretation'] = interpret(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def policy_score(row: dict[str, float]) -> float:
    return (
        row['target_recall']
        + row['precision']
        - 2.0 * row['harm_precision']
        - 0.5 * row['harm_recall']
    )


def interpret(payload: dict[str, Any]) -> str:
    policies = payload['policies']
    best = max(policies, key=lambda name: policy_score(policies[name]))
    best_row = policies[best]
    union = policies.get('union_score_top8')
    if (
        union
        and best.startswith('source_objective')
        and best_row['target_recall'] >= union['target_recall'] * 0.9
        and best_row['harm_precision'] <= union['harm_precision'] * 0.75
    ):
        return (
            f'{best} improves source-objective separation over union source. '
            'Proceed to hard-row native replay only after checking fold rows.'
        )
    return (
        'Source-objective construction did not create a clean enough '
        'target/harm frontier. Do not run native replay from this construction.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['policies'].items(),
        key=lambda item: policy_score(item[1]),
        reverse=True,
    )
    lines = [
        '# M1332 Source-Objective Construction',
        '',
        'M1332 moves M1330 source-family supervision into atom source',
        'construction instead of training a post-hoc source selector.',
        '',
        f'- Oracle labels: `{payload["oracle_json"]}`',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro Target/Harm Frontier',
        '',
        '| Policy | TargetRecall | Precision | HarmPrecision | HarmRecall | PredCount | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{row["harm_recall"]:.4f} | {row["mean_pred_count"]:.3f} | '
            f'{policy_score(row):.4f} |'
        )
    lines.extend([
        '',
        '## Per-Dataset Best Policy',
        '',
        '| Dataset | BestPolicy | TargetRecall | Precision | HarmPrecision | PredCount |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        best = max(
            fold['policy_metrics'],
            key=lambda name: policy_score(fold['policy_metrics'][name]),
        )
        row = fold['policy_metrics'][best]
        lines.append(
            f'| `{fold["heldout_dataset"]}` | `{best}` | '
            f'{row["target_recall"]:.4f} | {row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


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
