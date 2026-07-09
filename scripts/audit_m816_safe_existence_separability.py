#!/usr/bin/env python3
"""M816A safe-existence separability audit.

M815 showed that pairwise oracle winners are separable, but deployable replay
still fails because the selector cannot reliably abstain when the query has no
safe generated bundle.  M816A tests that missing gate directly: can we predict
whether a query contains any safe-positive generated bundle using only
inference-available aggregate candidate features?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
)
from audit_m815_pairwise_oracle_separability import (  # noqa: E402
    is_safe_positive,
    utility,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m799_interaction_generated_bundle_selector import (  # noqa: E402
    FEATURES,
    safe_float,
)
from train_m803_harmful_aware_generated_selector import (  # noqa: E402
    predict_positive,
)


STAT_NAMES = ('mean', 'max', 'min', 'std', 'p90')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
    parser.add_argument('--surface', action='append', required=True)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--seed', type=int, default=8161)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--model', action='append', default=None)
    parser.add_argument(
        '--title',
        default='M816A Safe-Existence Separability',
    )
    return parser.parse_args()


def group_rows(
    rows: list[dict[str, Any]],
    *,
    split: str,
    surfaces: set[str],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row['split'] != split or row['surface'] not in surfaces:
            continue
        key = (str(row['surface']), str(row['task']), str(row['query_id']))
        groups.setdefault(key, []).append(row)
    return groups


def feature_names(score_names: Sequence[str]) -> list[str]:
    names = ['row_count']
    for feature in FEATURES:
        for stat in STAT_NAMES:
            names.append(f'{feature}:{stat}')
    for score_name in score_names:
        names.append(f'score_family={score_name}:share')
    return names


def query_vector(
    rows: list[dict[str, Any]],
    *,
    score_names: Sequence[str],
) -> np.ndarray:
    values: list[float] = [float(len(rows))]
    for feature in FEATURES:
        column = np.asarray([
            safe_float(row['features'].get(feature)) for row in rows
        ], dtype=float)
        values.extend([
            float(np.mean(column)),
            float(np.max(column)),
            float(np.min(column)),
            float(np.std(column)),
            float(np.quantile(column, 0.90)),
        ])
    for score_name in score_names:
        matching = [
            row for row in rows
            if str(row['score_name']) == score_name
        ]
        values.append(len(matching) / max(1.0, float(len(rows))))
    return np.asarray(values, dtype=np.float32)


def make_examples(
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    score_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    x_rows = []
    y_rows = []
    meta = []
    for key, rows in sorted(groups.items()):
        safe_rows = [row for row in rows if is_safe_positive(row)]
        x_rows.append(query_vector(rows, score_names=score_names))
        y_rows.append(int(bool(safe_rows)))
        meta.append({
            'key': key,
            'row_count': len(rows),
            'safe_count': len(safe_rows),
            'safe_exists': bool(safe_rows),
            'safe_oracle_utility': max(
                [utility(row['delta']) for row in safe_rows],
                default=0.0,
            ),
        })
    if not x_rows:
        return (
            np.zeros((0, len(feature_names(score_names))), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int64),
        meta,
    )


def build_model(seed: int, model_name: str) -> Any:
    if model_name == 'hgb':
        return HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=160,
            max_leaf_nodes=8,
            min_samples_leaf=24,
            random_state=seed,
        )
    if model_name == 'logistic':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                class_weight='balanced',
                max_iter=1000,
                random_state=seed,
            ),
        )
    raise ValueError(f'unknown model: {model_name}')


def precision_at_fraction(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    fraction: float,
) -> dict[str, float]:
    if y_true.size == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'selected': 0,
        }
    order = np.argsort(-y_score)
    selected_count = max(1, int(round(float(y_true.size) * fraction)))
    chosen = order[:selected_count]
    positives = float(np.sum(y_true))
    hits = float(np.sum(y_true[chosen]))
    return {
        'precision': hits / float(selected_count),
        'recall': hits / positives if positives else 0.0,
        'selected': selected_count,
    }


def run_case(
    *,
    args: argparse.Namespace,
    heldout: str,
    model_name: str,
    rows: list[dict[str, Any]],
    score_names: Sequence[str],
    surface_names: set[str],
) -> dict[str, Any]:
    train_groups = group_rows(
        rows,
        split=args.train_split,
        surfaces=surface_names - {heldout},
    )
    eval_groups = group_rows(
        rows,
        split=args.eval_split,
        surfaces={heldout},
    )
    x_train, y_train, train_meta = make_examples(
        train_groups,
        score_names=score_names,
    )
    x_eval, y_eval, eval_meta = make_examples(
        eval_groups,
        score_names=score_names,
    )
    if x_train.shape[0] == 0 or len(set(y_train.tolist())) < 2:
        raise ValueError('M816A needs safe-existence label variation')
    model = build_model(args.seed, model_name)
    model.fit(x_train, y_train)
    y_score = predict_positive(model, x_eval)
    if len(set(y_eval.tolist())) > 1:
        auc = float(roc_auc_score(y_eval, y_score))
        ap = float(average_precision_score(y_eval, y_score))
    else:
        auc = 0.5
        ap = float(np.mean(y_eval)) if y_eval.size else 0.0
    return {
        'ap': ap,
        'auc': auc,
        'eval_positive_rate': float(np.mean(y_eval)) if y_eval.size else 0.0,
        'eval_query_count': int(y_eval.size),
        'heldout': heldout,
        'model': model_name,
        'p_at_05': precision_at_fraction(y_eval, y_score, fraction=0.05),
        'p_at_10': precision_at_fraction(y_eval, y_score, fraction=0.10),
        'p_at_20': precision_at_fraction(y_eval, y_score, fraction=0.20),
        'train_positive_rate': (
            float(np.mean(y_train)) if y_train.size else 0.0
        ),
        'train_query_count': int(y_train.size),
    }


def common_model_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(str(row['model']), []).append(row)
    output = []
    for model_name, rows in grouped.items():
        output.append({
            'mean_ap': float(np.mean([row['ap'] for row in rows])),
            'mean_auc': float(np.mean([row['auc'] for row in rows])),
            'mean_p10': float(np.mean([
                row['p_at_10']['precision'] for row in rows
            ])),
            'min_ap': float(np.min([row['ap'] for row in rows])),
            'min_auc': float(np.min([row['auc'] for row in rows])),
            'min_p10': float(np.min([
                row['p_at_10']['precision'] for row in rows
            ])),
            'model': model_name,
        })
    output.sort(key=lambda row: row['mean_auc'], reverse=True)
    return output


def make_decision(common_rows: list[dict[str, Any]]) -> str:
    if not common_rows:
        return 'M816A produced no common model rows.'
    best = common_rows[0]
    if (
        best['min_auc'] >= 0.75
        and best['min_p10'] >= 0.70
    ):
        return (
            'M816A found robust safe-existence separability. Proceed to M816B '
            'and use query-level existence probability as an abstention guard.'
        )
    if (
        best['mean_auc'] >= 0.70
        and best['mean_p10'] >= 0.60
    ):
        return (
            'M816A found partial safe-existence signal but not a robust common '
            'gate. Combine it with pairwise/top-bundle abstention and inspect '
            'held-out failures before scaling.'
        )
    return (
        'M816A found weak safe-existence separability. Current aggregate '
        'features are insufficient; add retrieval-context or collection-risk '
        'features before further selector training.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M816A tests whether each query has any safe-positive generated',
        'bundle, using only aggregate features over that query candidate set.',
        '',
        '## Leave-Surface-Out Results',
        '',
        '| Held-out | Model | AUC | AP | Pos Rate | P@5% | P@10% | P@20% | '
        'Train Q | Eval Q |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        lines.append(
            '| {heldout} | {model} | {auc:.4f} | {ap:.4f} | {pos:.3f} | '
            '{p05:.3f} | {p10:.3f} | {p20:.3f} | {train_q} | {eval_q} |'
            .format(
                heldout=row['heldout'],
                model=row['model'],
                auc=float(row['auc']),
                ap=float(row['ap']),
                pos=float(row['eval_positive_rate']),
                p05=float(row['p_at_05']['precision']),
                p10=float(row['p_at_10']['precision']),
                p20=float(row['p_at_20']['precision']),
                train_q=int(row['train_query_count']),
                eval_q=int(row['eval_query_count']),
            )
        )
    lines.extend([
        '',
        '## Common Model Check',
        '',
        '| Model | Min AUC | Mean AUC | Min AP | Mean AP | Min P@10% | '
        'Mean P@10% |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['common_models']:
        lines.append(
            '| {model} | {min_auc:.4f} | {mean_auc:.4f} | {min_ap:.4f} | '
            '{mean_ap:.4f} | {min_p10:.3f} | {mean_p10:.3f} |'.format(
                model=row['model'],
                min_auc=float(row['min_auc']),
                mean_auc=float(row['mean_auc']),
                min_ap=float(row['min_ap']),
                mean_ap=float(row['mean_ap']),
                min_p10=float(row['min_p10']),
                mean_p10=float(row['mean_p10']),
            )
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    surface_specs = [parse_surface(raw) for raw in args.surface]
    surface_names = {surface['name'] for surface in surface_specs}
    query_rows_by_surface = load_query_rows(surface_specs)
    rows = annotate_rows(
        iter_feature_rows(args.feature_jsonl),
        query_rows_by_surface=query_rows_by_surface,
    )
    rows = filter_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
    )
    score_names = all_score_names(rows)
    model_names = args.model or ['hgb', 'logistic']
    cases = [
        run_case(
            args=args,
            heldout=heldout,
            model_name=model_name,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
        for model_name in model_names
    ]
    common_models = common_model_rows(cases)
    payload = {
        'cases': cases,
        'common_models': common_models,
        'decision': make_decision(common_models),
        'feature_count': len(feature_names(score_names)),
        'feature_jsonl': str(args.feature_jsonl),
        'schema': 'm816a_safe_existence_separability_v1',
    }
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(args.output_md, args.title, payload)
    return payload


if __name__ == '__main__':
    result = run(parse_args())
    print(json.dumps({
        'decision': result['decision'],
        'schema': result['schema'],
    }, ensure_ascii=False, sort_keys=True))
