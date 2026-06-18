#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m307_eval_posting_scorer import (
    load_eval_surface,
    load_scorer,
)
from research_sae_m307_train_posting_scorer import (
    evaluate_source,
    normalize_examples,
    resolve_device,
    score_examples,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate adaptive M307 admission profile selection.',
    )
    parser.add_argument('--balanced-root', type=Path, required=True)
    parser.add_argument('--deep-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--scorer-checkpoint', type=Path, required=True)
    parser.add_argument(
        '--policy',
        choices=(
            'term-length',
            'balanced-overlap',
            'oracle-coverage',
            'always-balanced',
            'always-deep',
        ),
        default='term-length',
    )
    parser.add_argument('--term-threshold', type=int, default=3)
    parser.add_argument('--overlap-threshold', type=float, default=0.50)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_rows(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if not files and (root / 'posting_surface.jsonl').exists():
        files = [root / 'posting_surface.jsonl']
    if not files:
        raise ValueError(f'no posting_surface.jsonl files under {root}')
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for path in files:
        for row in read_jsonl(path):
            key = (str(row.get('dataset')), str(row.get('query_id')))
            if key in rows:
                raise ValueError(f'duplicate row key: {key}')
            rows[key] = row
    return rows


def both_ratio(row: dict[str, Any]) -> float:
    candidates = row.get('candidates') or []
    if not candidates:
        return 0.0
    both = sum(
        1
        for candidate in candidates
        if candidate.get('bm25_tokens') and candidate.get('sae_atoms')
    )
    return both / len(candidates)


def positive_count(row: dict[str, Any]) -> int:
    return int((row.get('diagnostics') or {}).get('positive_candidate_count', 0))


def choose_profile(
    *,
    policy: str,
    balanced: dict[str, Any] | None,
    deep: dict[str, Any] | None,
    term_threshold: int,
    overlap_threshold: float,
) -> str:
    if balanced is None:
        return 'deep'
    if deep is None:
        return 'balanced'
    if policy == 'always-balanced':
        return 'balanced'
    if policy == 'always-deep':
        return 'deep'
    if policy == 'oracle-coverage':
        if positive_count(deep) > positive_count(balanced):
            return 'deep'
        return 'balanced'
    if policy == 'balanced-overlap':
        if both_ratio(balanced) < overlap_threshold:
            return 'deep'
        return 'balanced'
    term_count = len(balanced.get('query_terms') or deep.get('query_terms') or [])
    if term_count <= term_threshold:
        return 'deep'
    return 'balanced'


def write_surface(
    *,
    balanced_rows: dict[tuple[str, str], dict[str, Any]],
    deep_rows: dict[tuple[str, str], dict[str, Any]],
    output_dir: Path,
    policy: str,
    term_threshold: int,
    overlap_threshold: float,
) -> dict[str, Any]:
    keys = sorted(set(balanced_rows) | set(deep_rows))
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_counts: Counter[str] = Counter()
    positive_total = 0
    positive_candidates = 0
    selected_docs: set[str] = set()
    with (output_dir / 'posting_surface.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for key in keys:
            balanced = balanced_rows.get(key)
            deep = deep_rows.get(key)
            profile = choose_profile(
                policy=policy,
                balanced=balanced,
                deep=deep,
                term_threshold=term_threshold,
                overlap_threshold=overlap_threshold,
            )
            row = balanced if profile == 'balanced' else deep
            if row is None:
                raise ValueError(f'profile selection produced no row: {key}')
            row = dict(row)
            diagnostics = dict(row.get('diagnostics') or {})
            diagnostics['adaptive_profile'] = profile
            diagnostics['adaptive_policy'] = policy
            diagnostics['balanced_overlap_ratio'] = (
                both_ratio(balanced) if balanced is not None else 0.0
            )
            row['diagnostics'] = diagnostics
            profile_counts[profile] += 1
            positive_total += int(diagnostics.get('positive_count') or 0)
            positive_candidates += int(
                diagnostics.get('positive_candidate_count') or 0,
            )
            for candidate in row.get('candidates') or []:
                selected_docs.add(str(candidate.get('doc_id')))
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    summary = {
        'output_rows': len(keys),
        'policy': policy,
        'positive_candidate_count': positive_candidates,
        'positive_count': positive_total,
        'positive_coverage': (
            positive_candidates / max(1.0, float(positive_total))
        ),
        'profile_counts': dict(profile_counts),
        'selected_doc_count': len(selected_docs),
        'term_threshold': term_threshold,
        'overlap_threshold': overlap_threshold,
    }
    write_json(output_dir / 'posting_surface_summary.json', summary)
    return summary


def evaluate_surface(
    *,
    surface_dir: Path,
    scorer_checkpoint: Path,
    device_name: str,
    top_k: int,
) -> dict[str, Any]:
    device = resolve_device(device_name)
    examples = load_eval_surface(surface_dir)
    normalize_examples(examples)
    baselines = {
        source: evaluate_source(examples, source, top_k=top_k)
        for source in ('bm25', 'sae', 'base', 'traversal')
    }
    model, checkpoint = load_scorer(scorer_checkpoint, device=device)
    rankings = score_examples(
        model,
        examples,
        device=device,
        top_k=top_k,
    )
    model_metrics = evaluate_rankings(
        rankings,
        [example.relevant for example in examples],
    )
    return {
        'baselines': baselines,
        'checkpoint_args': checkpoint.get('args') or {},
        'examples': len(examples),
        'model': model_metrics,
    }


def main() -> int:
    args = parse_args()
    balanced_rows = load_rows(args.balanced_root)
    deep_rows = load_rows(args.deep_root)
    surface_dir = args.output_root / args.policy
    summary = write_surface(
        balanced_rows=balanced_rows,
        deep_rows=deep_rows,
        output_dir=surface_dir,
        policy=args.policy,
        term_threshold=args.term_threshold,
        overlap_threshold=args.overlap_threshold,
    )
    metrics = evaluate_surface(
        surface_dir=surface_dir,
        scorer_checkpoint=args.scorer_checkpoint,
        device_name=args.device,
        top_k=args.top_k,
    )
    output = {
        'config': {
            'balanced_root': str(args.balanced_root),
            'deep_root': str(args.deep_root),
            'output_root': str(args.output_root),
            'policy': args.policy,
            'scorer_checkpoint': str(args.scorer_checkpoint),
            'term_threshold': args.term_threshold,
            'overlap_threshold': args.overlap_threshold,
        },
        'metrics': metrics,
        'surface_summary': summary,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / f'{args.policy}_eval.json', output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
