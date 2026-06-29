#!/usr/bin/env python3

from __future__ import annotations

import ast
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent / 'research_sae_m130_bm25sae_stage_b_train.py'


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ''


def literal_list(node: ast.AST) -> list[str]:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return []
    output: list[str] = []
    for item in node.elts:
        if isinstance(item, ast.Constant):
            output.append(str(item.value))
    return output


def has_primary_loss_arg(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if call_name(node.func) != 'add_argument':
            continue
        if not node.args:
            continue
        first = node.args[0]
        if not isinstance(first, ast.Constant):
            continue
        if first.value != '--primary-loss-score':
            continue
        choices = []
        for keyword in node.keywords:
            if keyword.arg == 'choices':
                choices = literal_list(keyword.value)
        return choices == ['final', 'semantic']
    return False


def first_arg_is_primary_scores(tree: ast.AST, function_name: str) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if call_name(node.func) != function_name:
            continue
        if not node.args:
            return False
        first = node.args[0]
        return isinstance(first, ast.Name) and first.id == 'primary_loss_scores'
    return False


def main() -> int:
    source = SCRIPT.read_text(encoding='utf-8')
    tree = ast.parse(source)
    checks = {
        'primary_loss_arg': has_primary_loss_arg(tree),
        'semantic_assigns_sae_scores': (
            "args.primary_loss_score == 'semantic'" in source
            and 'primary_loss_scores = sae_scores' in source
        ),
        'loss_single_uses_primary_scores': first_arg_is_primary_scores(
            tree,
            'score_cross_entropy_loss',
        ),
        'loss_multi_uses_primary_scores': first_arg_is_primary_scores(
            tree,
            'multi_positive_cross_entropy_loss',
        ),
        'row_pairwise_uses_primary_scores': first_arg_is_primary_scores(
            tree,
            'explicit_row_pairwise_preference_loss',
        ),
    }
    ok = all(checks.values())
    print(json.dumps({'checks': checks, 'ok': ok}, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
