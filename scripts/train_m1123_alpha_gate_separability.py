#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_m1122_query_tradeoff import (
    classify_delta,
    feature_row,
    load_data,
    metric_delta,
    metrics_for_alpha,
    parse_alphas,
)
from research_sae_common import write_json


FEATURES = (
    'candidate_count',
    'lex_atom_corr',
    'lex_atom_overlap_10',
    'lex_atom_overlap_50',
    'lex_atom_overlap_100',
    'lex_top1_atom_rank',
    'atom_top1_lex_rank',
    'lex_gap_top1_top10',
    'atom_gap_top1_top10',
)


POSITIVE_CLASSES = {'clean_recall_gain', 'top_gain_no_recall'}
NEGATIVE_CLASSES = {'mixed_gain_damage', 'pure_top_damage'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1123 alpha gate separability smoke.',
    )
    parser.add_argument('--train-candidate-glob', required=True)
    parser.add_argument('--train-query-glob', required=True)
    parser.add_argument('--test-candidate-glob')
    parser.add_argument('--test-query-glob')
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--split', default='heldout')
    parser.add_argument('--train-split')
    parser.add_argument('--test-split')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--alphas', default='0,0.25,0.3,0.5,0.75')
    return parser.parse_args()


def transition_pairs(alphas: Sequence[float]) -> list[tuple[float, float]]:
    return list(zip(alphas, alphas[1:]))


def make_examples(
    candidate_glob: str,
    query_glob: str,
    *,
    split: str,
    left_alpha: float,
    right_alpha: float,
    top_k: int,
) -> list[dict[str, Any]]:
    query_meta, candidates = load_data(candidate_glob, query_glob)
    examples: list[dict[str, Any]] = []
    for query_key, meta in sorted(query_meta.items()):
        if meta.get('split') != split:
            continue
        rows = candidates.get(query_key, [])
        left_metrics, _left_ranked = metrics_for_alpha(
            rows,
            meta,
            alpha=left_alpha,
            top_k=top_k,
        )
        right_metrics, _right_ranked = metrics_for_alpha(
            rows,
            meta,
            alpha=right_alpha,
            top_k=top_k,
        )
        klass = classify_delta(metric_delta(right_metrics, left_metrics))
        if klass not in POSITIVE_CLASSES and klass not in NEGATIVE_CLASSES:
            continue
        features = feature_row(rows)
        examples.append({
            'query_key': query_key,
            'dataset': str(meta['dataset']),
            'class': klass,
            'label': 1 if klass in POSITIVE_CLASSES else 0,
            'features': {name: float(features.get(name, 0.0)) for name in FEATURES},
        })
    return examples


def matrix(examples: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([
        [float(example['features'][name]) for name in FEATURES]
        for example in examples
    ], dtype=np.float64)
    y = np.asarray([int(example['label']) for example in examples], dtype=np.int64)
    return x, y


def can_score(y: np.ndarray) -> bool:
    return len(np.unique(y)) == 2


def score_predictions(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(np.int64)
    precision, recall, f1, _support = precision_recall_fscore_support(
        y,
        pred,
        average='binary',
        zero_division=0,
    )
    return {
        'auc': float(roc_auc_score(y, prob)) if can_score(y) else 0.0,
        'average_precision': (
            float(average_precision_score(y, prob)) if can_score(y) else 0.0
        ),
        'precision_at_0.5': float(precision),
        'recall_at_0.5': float(recall),
        'f1_at_0.5': float(f1),
        'positive_rate': float(np.mean(y)) if len(y) else 0.0,
        'sample_count': float(len(y)),
    }


def fit_model(examples: Sequence[Mapping[str, Any]]):
    x, y = matrix(examples)
    if not can_score(y):
        return None
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1050,
        ),
    )
    model.fit(x, y)
    return model


def eval_model(model: Any, examples: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    x, y = matrix(examples)
    prob = model.predict_proba(x)[:, 1]
    return score_predictions(y, prob)


def lodo_eval(examples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for example in examples:
        by_dataset[str(example['dataset'])].append(example)
    rows = []
    for dataset in sorted(by_dataset):
        test = list(by_dataset[dataset])
        train = [
            example for other, items in by_dataset.items()
            if other != dataset
            for example in items
        ]
        model = fit_model(train)
        if model is None:
            continue
        _x_test, y_test = matrix(test)
        if not can_score(y_test):
            continue
        scores = eval_model(model, test)
        scores['dataset'] = dataset
        scores['train_count'] = float(len(train))
        rows.append(scores)
    if not rows:
        return {'rows': [], 'macro': {}}
    macro = {
        key: float(sum(float(row[key]) for row in rows) / len(rows))
        for key in (
            'auc',
            'average_precision',
            'precision_at_0.5',
            'recall_at_0.5',
            'f1_at_0.5',
        )
    }
    return {'rows': rows, 'macro': macro}


def class_counts(examples: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(example['class']) for example in examples).items()))


def run_transition(
    *,
    train_candidate_glob: str,
    train_query_glob: str,
    test_candidate_glob: str | None,
    test_query_glob: str | None,
    train_split: str,
    test_split: str,
    left_alpha: float,
    right_alpha: float,
    top_k: int,
) -> dict[str, Any]:
    train_examples = make_examples(
        train_candidate_glob,
        train_query_glob,
        split=train_split,
        left_alpha=left_alpha,
        right_alpha=right_alpha,
        top_k=top_k,
    )
    lodo = lodo_eval(train_examples)
    cross = None
    if test_candidate_glob and test_query_glob:
        test_examples = make_examples(
            test_candidate_glob,
            test_query_glob,
            split=test_split,
            left_alpha=left_alpha,
            right_alpha=right_alpha,
            top_k=top_k,
        )
        model = fit_model(train_examples)
        if model is not None:
            _x_test, y_test = matrix(test_examples)
            if can_score(y_test):
                cross = eval_model(model, test_examples)
                cross['class_counts'] = class_counts(test_examples)
    return {
        'left_alpha': left_alpha,
        'right_alpha': right_alpha,
        'train_split': train_split,
        'test_split': test_split,
        'train_sample_count': len(train_examples),
        'train_class_counts': class_counts(train_examples),
        'lodo': lodo,
        'cross_test': cross,
    }


def transition_verdict(row: Mapping[str, Any]) -> str:
    lodo_macro = row.get('lodo', {}).get('macro', {})
    cross = row.get('cross_test') or {}
    lodo_auc = float(lodo_macro.get('auc', 0.0))
    cross_auc = float(cross.get('auc', 0.0)) if cross else lodo_auc
    if lodo_auc >= 0.65 and cross_auc >= 0.60:
        return 'possible_gate_signal'
    return 'fail_no_stable_gate_signal'


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1123 Alpha Gate Separability Smoke',
        '',
        f'Verdict: `{payload["verdict"]}`',
        f'- Train split: `{payload["train_split"]}`',
        f'- Test split: `{payload["test_split"]}`',
        '',
        '| Transition | Samples | Classes | LODO AUC | LODO AP | '
        'Cross AUC | Cross AP | Transition verdict |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['transitions']:
        lodo = row.get('lodo', {}).get('macro', {})
        cross = row.get('cross_test') or {}
        classes = ', '.join(
            f'{name}:{count}'
            for name, count in row['train_class_counts'].items()
        )
        lines.append(
            f'| {row["left_alpha"]:.2f} -> {row["right_alpha"]:.2f} | '
            f'{row["train_sample_count"]} | '
            f'{classes} | '
            f'{float(lodo.get("auc", 0.0)):.6f} | '
            f'{float(lodo.get("average_precision", 0.0)):.6f} | '
            f'{float(cross.get("auc", 0.0)):.6f} | '
            f'{float(cross.get("average_precision", 0.0)):.6f} | '
            f'`{row["verdict"]}` |'
        )
    lines.extend([
        '',
        '## Features',
        '',
        ', '.join(f'`{name}`' for name in FEATURES),
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    alphas = parse_alphas(args.alphas)
    train_split = args.train_split or args.split
    test_split = args.test_split or args.split
    rows = []
    for left_alpha, right_alpha in transition_pairs(alphas):
        row = run_transition(
            train_candidate_glob=args.train_candidate_glob,
            train_query_glob=args.train_query_glob,
            test_candidate_glob=args.test_candidate_glob,
            test_query_glob=args.test_query_glob,
            train_split=train_split,
            test_split=test_split,
            left_alpha=left_alpha,
            right_alpha=right_alpha,
            top_k=args.top_k,
        )
        row['verdict'] = transition_verdict(row)
        rows.append(row)
    verdict = (
        'possible_gate_signal'
        if any(row['verdict'] == 'possible_gate_signal' for row in rows)
        else 'fail_no_stable_gate_signal'
    )
    payload = {
        'schema': 'm1123_alpha_gate_separability_v1',
        'features': list(FEATURES),
        'split': args.split,
        'train_split': train_split,
        'test_split': test_split,
        'top_k': args.top_k,
        'alphas': alphas,
        'transitions': rows,
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
