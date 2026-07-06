#!/usr/bin/env python3
"""Replay a saved M629 ranker over M604 native candidate JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_m628_top100_promotion_dataset import atom_features
from build_m628_top100_promotion_dataset import idf_from_token_sets
from build_m628_top100_promotion_dataset import lexical_features
from build_m628_top100_promotion_dataset import load_atom_rows
from build_m628_top100_promotion_dataset import margin_features
from build_m628_top100_promotion_dataset import query_local_features
from build_m628_top100_promotion_dataset import stable_split
from build_m628_top100_promotion_dataset import text_from_atom
from build_m628_top100_promotion_dataset import tokenize
from build_m629_native_boundary_dataset import boundary_features
from train_m629_native_boundary_ranker import FEATURES
from train_m629_native_boundary_ranker import M629LinearRanker
from train_m629_native_boundary_ranker import evaluate_rows


DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay saved M629 ranker over M604 native JSONL rows.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--model-json', type=Path, required=True)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--surface', default='m629_native_replay')
    parser.add_argument('--source-label', default='P1.3-a010+M629')
    parser.add_argument('--baseline-source-label', default='P1.3-a010')
    parser.add_argument('--model-blend-alpha', type=float, default=-1.0)
    parser.add_argument('--preserve-top-k', type=int, default=-1)
    parser.add_argument('--rerank-max-rank', type=int, default=-1)
    parser.add_argument(
        '--split-filter',
        choices=('all', 'eval', 'train'),
        default='all',
    )
    parser.add_argument('--split-salt', default='m629-p1p3-v1')
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--skip-enrich', action='store_true')
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def load_model_json(path: Path) -> tuple[M629LinearRanker, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('model_type') not in {
        'm629_listwise_native_boundary_linear',
        'm629_pairwise_native_boundary_linear',
    }:
        raise ValueError('expected M629 native-boundary linear model')
    features = tuple(payload.get('features') or FEATURES)
    coef = payload.get('coef')
    if not (
        isinstance(coef, list)
        and len(coef) == 1
        and isinstance(coef[0], list)
    ):
        raise ValueError('invalid M629 model coefficient payload')
    if len(coef[0]) != len(features):
        raise ValueError('M629 coefficient length does not match features')
    model = M629LinearRanker(
        coef=np.asarray(coef[0], dtype=np.float64),
        features=features,
        scaler_mean=np.asarray(payload['scaler_mean'], dtype=np.float64),
        scaler_scale=np.asarray(payload['scaler_scale'], dtype=np.float64),
    )
    return model, payload


def keep_split(args: argparse.Namespace, row: dict[str, Any]) -> bool:
    if args.split_filter == 'all':
        return True
    split = stable_split(
        dataset=str(row['dataset']),
        query_id=str(row['query_id']),
        split_salt=args.split_salt,
        train_fraction=args.train_fraction,
    )
    return split == args.split_filter


def load_eval_rows(
    paths: list[Path],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        for row in iter_jsonl(path):
            if not keep_split(args, row):
                continue
            row = dict(row)
            row['split'] = 'eval'
            rows.append(row)
    return rows


def group_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['query_id'])].append(row)
    return grouped


def zero_feature_defaults(row: dict[str, Any], *, features: tuple[str, ...]) -> None:
    for key in features:
        row.setdefault(key, 0.0)


def enrich_dataset_rows(
    *,
    atom_root: Path,
    dataset: str,
    features: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidate_rows = [
        row for row in rows
        if row.get('candidate_present') is not False
    ]
    grouped = group_rows(candidate_rows)
    local_features = {
        query_id: query_local_features(query_rows)
        for query_id, query_rows in grouped.items()
    }
    query_ids = {str(row['query_id']) for row in rows}
    candidate_doc_ids = {str(row['doc_id']) for row in candidate_rows}
    dataset_root = atom_root / dataset
    query_atoms = load_atom_rows(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=query_ids,
    )
    doc_atoms = load_atom_rows(
        dataset_root / 'documents.p1_atoms.jsonl',
        ids=candidate_doc_ids,
    )
    query_tokens = {
        query_id: tokenize(text_from_atom(query_atoms.get(query_id)))
        for query_id in query_ids
    }
    doc_tokens = {
        doc_id: tokenize(text_from_atom(doc_atoms.get(doc_id)))
        for doc_id in candidate_doc_ids
    }
    idf = idf_from_token_sets(doc_tokens.values())
    enriched = []
    for row in rows:
        out = dict(row)
        if out.get('candidate_present') is False:
            zero_feature_defaults(out, features=features)
            enriched.append(out)
            continue
        query_id = str(out['query_id'])
        doc_id = str(out['doc_id'])
        out.update(margin_features(out))
        out.update(boundary_features(out))
        out.update(local_features.get(query_id, {}).get(doc_id, {}))
        out.update(lexical_features(
            doc_tokens=doc_tokens.get(doc_id, set()),
            idf=idf,
            query_tokens=query_tokens.get(query_id, set()),
        ))
        out['term_coverage'] = out['lexical_coverage']
        out.update(atom_features(
            doc_row=doc_atoms.get(doc_id),
            query_row=query_atoms.get(query_id),
        ))
        out['has_query_text'] = 1.0 if query_id in query_atoms else 0.0
        out['has_doc_text'] = 1.0 if doc_id in doc_atoms else 0.0
        zero_feature_defaults(out, features=features)
        enriched.append(out)
    return enriched


def enrich_rows(
    *,
    atom_root: Path,
    features: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
    enriched = []
    for dataset, dataset_rows in sorted(by_dataset.items()):
        enriched.extend(enrich_dataset_rows(
            atom_root=atom_root,
            dataset=dataset,
            features=features,
            rows=dataset_rows,
        ))
    return enriched


def dataset_query_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        grouped[str(row['dataset'])].add(str(row['query_id']))
    return {dataset: len(query_ids) for dataset, query_ids in grouped.items()}


def write_eval_style_outputs(
    *,
    eval_root: Path,
    metrics_key: str,
    payload: dict[str, Any],
    source_label: str,
    surface: str,
) -> list[str]:
    written = []
    query_counts = payload.get('dataset_query_counts', {})
    for dataset, summary in payload[metrics_key]['dataset_macro'].items():
        eval_summary = dict(summary)
        eval_summary['query_count'] = int(query_counts.get(dataset, 0))
        output_path = eval_root / surface / dataset / source_label / 'eval.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps({
                'dataset': dataset,
                'input_jsonl': payload['input_jsonl'],
                'model_json': payload['model_json'],
                'model_blend_alpha': payload['model_blend_alpha'],
                'preserve_top_k': payload['preserve_top_k'],
                'rerank_max_rank': payload['rerank_max_rank'],
                'schema': 'm629_eval_style_summary_v1',
                'source': source_label,
                'summary': eval_summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output_path))
    return written


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M629 Native Replay',
        '',
        f"- Eval queries: `{payload['query_count']}`",
        f"- Candidate rows: `{payload['candidate_rows']}`",
        f"- Model blend alpha: `{payload['model_blend_alpha']}`",
        f"- Preserve top-k: `{payload['preserve_top_k']}`",
        f"- Rerank max rank: `{payload['rerank_max_rank']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ('baseline', 'm629_ranker'):
        row = payload[source]['macro']
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['candidate_upper_bound']:.6f} |"
        )
    lines.extend(['', '## Promotion Counts', ''])
    lines.append('| Source | Counter | Value |')
    lines.append('| --- | --- | ---: |')
    for source in ('baseline', 'm629_ranker'):
        for key, value in sorted(payload[source]['promotion_counts'].items()):
            lines.append(f'| `{source}` | `{key}` | {value} |')
    lines.extend(['', '## Per-Dataset', ''])
    lines.append('| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    for dataset in sorted(payload['baseline']['dataset_macro']):
        for source in ('baseline', 'm629_ranker'):
            row = payload[source]['dataset_macro'][dataset]
            lines.append(
                f"| `{dataset}` | `{source}` | {row['ndcg_at_10']:.6f} | "
                f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
                f"{row['mrr_at_20']:.6f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def resolve_config(
    *,
    args: argparse.Namespace,
    model_payload: dict[str, Any],
) -> tuple[float, int, int]:
    alpha = (
        float(model_payload.get('model_blend_alpha', 0.0))
        if args.model_blend_alpha < 0.0
        else args.model_blend_alpha
    )
    preserve_top_k = (
        int(model_payload.get('preserve_top_k', 0))
        if args.preserve_top_k < 0
        else args.preserve_top_k
    )
    rerank_max_rank = (
        int(model_payload.get('rerank_max_rank', 0))
        if args.rerank_max_rank < 0
        else args.rerank_max_rank
    )
    return alpha, preserve_top_k, rerank_max_rank


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    if not args.model_json.exists():
        raise FileNotFoundError(args.model_json)
    if not args.skip_enrich and not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    model, model_payload = load_model_json(args.model_json)
    alpha, preserve_top_k, rerank_max_rank = resolve_config(
        args=args,
        model_payload=model_payload,
    )
    rows = load_eval_rows(args.input_jsonl, args=args)
    rows = rows if args.skip_enrich else enrich_rows(
        atom_root=args.atom_root,
        features=model.features,
        rows=rows,
    )
    baseline = evaluate_rows(
        rows,
        model=None,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    reranked = evaluate_rows(
        rows,
        model=model,
        model_blend_alpha=alpha,
        preserve_top_k=preserve_top_k,
        rerank_max_rank=rerank_max_rank,
        split='eval',
    )
    payload = {
        'baseline': baseline,
        'candidate_rows': sum(
            1 for row in rows if row.get('candidate_present') is not False
        ),
        'created_at_unix': time.time(),
        'dataset_query_counts': dataset_query_counts(rows),
        'elapsed_seconds': time.monotonic() - started,
        'features': list(model.features),
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'm629_ranker': reranked,
        'model_blend_alpha': alpha,
        'model_json': str(args.model_json),
        'preserve_top_k': preserve_top_k,
        'query_count': baseline['query_count'],
        'rerank_max_rank': rerank_max_rank,
        'schema': 'm629_saved_ranker_native_replay_v1',
        'source_label': args.source_label,
    }
    if args.eval_root is not None:
        payload['eval_style_outputs'] = write_eval_style_outputs(
            eval_root=args.eval_root,
            metrics_key='m629_ranker',
            payload=payload,
            source_label=args.source_label,
            surface=args.surface,
        )
        if args.baseline_source_label:
            payload['baseline_eval_style_outputs'] = write_eval_style_outputs(
                eval_root=args.eval_root,
                metrics_key='baseline',
                payload=payload,
                source_label=args.baseline_source_label,
                surface=args.surface,
            )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'baseline': payload['baseline']['macro'],
        'm629_ranker': payload['m629_ranker']['macro'],
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
