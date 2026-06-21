#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    resolve_torch_device,
    sparse_df_counter,
)
from research_sae_m313_rlt_geometry_audit import checkpoint_feature_count


DEFAULT_OLD_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1'
    '/bm25sae_stageb_step9000.pt',
)
DEFAULT_CORPUS_BASE = Path('/home/huoju/leask/runs/ii42-m310b-official-roots-v1')
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-m317-old-behavior-profile-v1',
)
DEFAULT_DATASETS = ('scifact', 'nfcorpus', 'fiqa')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M317 old-only atom DF and positive bridge atom profile.',
    )
    parser.add_argument('--old-checkpoint', type=Path, default=DEFAULT_OLD_CHECKPOINT)
    parser.add_argument('--corpus-base', type=Path, default=DEFAULT_CORPUS_BASE)
    parser.add_argument('--dataset', action='append', default=None)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=32)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--macro-df-ratio', type=float, default=0.12)
    parser.add_argument('--top-atoms', type=int, default=50)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m317_old_atom_profile] {message}', flush=True)


def dataset_names(args: argparse.Namespace) -> list[str]:
    return list(args.dataset or DEFAULT_DATASETS)


def load_dataset(corpus_root: Path) -> dict[str, Any]:
    qrels = json.loads((corpus_root / 'quality_qrels.json').read_text(encoding='utf-8'))
    doc_rows = read_jsonl(corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(corpus_root / 'queries.jsonl')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, _query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    valid = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    return {
        'doc_ids': doc_ids,
        'doc_embeddings': doc_embeddings,
        'query_ids': [query_ids[index] for index in valid],
        'query_embeddings': query_embeddings[valid],
        'relevant': [relevant[index] & embed_doc_set for index in valid],
    }


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(vector.indices.tolist(), vector.values.tolist())
    }


def average(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def gini(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    total = sum(ordered)
    if total <= 0.0:
        return 0.0
    weighted = sum((index + 1) * value for index, value in enumerate(ordered))
    n = len(ordered)
    return float((2.0 * weighted) / (n * total) - (n + 1.0) / n)


def build_idf(doc_df: Counter[int], *, doc_count: int) -> dict[int, float]:
    return {
        int(atom): float(math.log1p((doc_count - count + 0.5) / max(1.0e-9, count + 0.5)))
        for atom, count in doc_df.items()
    }


def df_distribution(
    doc_df: Counter[int],
    *,
    doc_count: int,
    feature_count: int,
    macro_df_ratio: float,
    top_atoms: int,
) -> dict[str, Any]:
    ratios = sorted(float(count) / max(1, doc_count) for count in doc_df.values())
    thresholds = (0.001, 0.005, 0.01, 0.05, macro_df_ratio, 0.25, 0.50)
    top = sorted(doc_df.items(), key=lambda item: (-item[1], item[0]))[:top_atoms]
    return {
        'doc_count': doc_count,
        'feature_count': feature_count,
        'live_doc_atoms': len(doc_df),
        'dead_doc_atoms': max(0, feature_count - len(doc_df)),
        'total_doc_postings': int(sum(doc_df.values())),
        'df_gini_live': gini(list(doc_df.values())),
        'df_ratio_quantiles_live': {
            'p50': quantile(ratios, 0.50),
            'p90': quantile(ratios, 0.90),
            'p95': quantile(ratios, 0.95),
            'p99': quantile(ratios, 0.99),
            'max': ratios[-1] if ratios else 0.0,
        },
        'atoms_over_df_ratio': {
            str(threshold): sum(1 for ratio in ratios if ratio > threshold)
            for threshold in thresholds
        },
        'top_doc_df_atoms': [
            {
                'atom': int(atom),
                'doc_df': int(count),
                'doc_df_ratio': float(count) / max(1, doc_count),
                'macro_atom': (float(count) / max(1, doc_count)) > macro_df_ratio,
            }
            for atom, count in top
        ],
    }


def positive_bridge_profile(
    *,
    query_vectors: Sequence[Any],
    relevant: Sequence[set[str]],
    doc_vectors_by_id: dict[str, Any],
    doc_df: Counter[int],
    doc_count: int,
    macro_df_ratio: float,
    top_atoms: int,
) -> dict[str, Any]:
    idf = build_idf(doc_df, doc_count=doc_count)
    shared_counts: list[float] = []
    shared_scores: list[float] = []
    shared_idf_scores: list[float] = []
    macro_counts: list[float] = []
    macro_scores: list[float] = []
    micro_counts: list[float] = []
    micro_scores: list[float] = []
    atom_pair_counts: Counter[int] = Counter()
    atom_top10_counts: Counter[int] = Counter()
    atom_contrib: Counter[int] = Counter()
    atom_idf_contrib: Counter[int] = Counter()

    pair_count = 0
    for query_vector, rel in zip(query_vectors, relevant):
        query = sparse_to_dict(query_vector)
        for doc_id in rel:
            doc_vector = doc_vectors_by_id.get(doc_id)
            if doc_vector is None:
                continue
            pair_count += 1
            doc = sparse_to_dict(doc_vector)
            shared: list[tuple[int, float]] = []
            score_sum = 0.0
            idf_sum = 0.0
            macro_count = 0
            macro_score = 0.0
            for atom, query_value in query.items():
                doc_value = doc.get(atom)
                if doc_value is None:
                    continue
                contribution = float(query_value) * float(doc_value)
                score_sum += contribution
                idf_contribution = contribution * float(idf.get(atom, 0.0))
                idf_sum += idf_contribution
                ratio = float(doc_df.get(atom, 0)) / max(1, doc_count)
                if ratio > macro_df_ratio:
                    macro_count += 1
                    macro_score += contribution
                atom_pair_counts[atom] += 1
                atom_contrib[atom] += contribution
                atom_idf_contrib[atom] += idf_contribution
                shared.append((atom, abs(contribution)))
            shared.sort(key=lambda item: (-item[1], item[0]))
            for atom, _value in shared[:10]:
                atom_top10_counts[atom] += 1
            shared_count = len(shared)
            shared_counts.append(float(shared_count))
            shared_scores.append(score_sum)
            shared_idf_scores.append(idf_sum)
            macro_counts.append(float(macro_count))
            macro_scores.append(macro_score)
            micro_counts.append(float(shared_count - macro_count))
            micro_scores.append(score_sum - macro_score)

    atoms = sorted(
        atom_pair_counts,
        key=lambda atom: (
            -atom_top10_counts.get(atom, 0),
            -atom_contrib.get(atom, 0.0),
            atom,
        ),
    )[:top_atoms]
    return {
        'positive_pair_count': pair_count,
        'shared_atom_count': average(shared_counts),
        'shared_atom_score_sum': average(shared_scores),
        'shared_atom_idf_weighted_sum': average(shared_idf_scores),
        'shared_macro_atom_count': average(macro_counts),
        'shared_macro_atom_score_sum': average(macro_scores),
        'shared_micro_atom_count': average(micro_counts),
        'shared_micro_atom_score_sum': average(micro_scores),
        'top_positive_bridge_atoms': [
            {
                'atom': int(atom),
                'doc_df': int(doc_df.get(atom, 0)),
                'doc_df_ratio': float(doc_df.get(atom, 0)) / max(1, doc_count),
                'macro_atom': (float(doc_df.get(atom, 0)) / max(1, doc_count)) > macro_df_ratio,
                'positive_pair_shared_count': int(atom_pair_counts.get(atom, 0)),
                'positive_pair_top10_count': int(atom_top10_counts.get(atom, 0)),
                'positive_contribution_sum': float(atom_contrib.get(atom, 0.0)),
                'positive_idf_weighted_sum': float(atom_idf_contrib.get(atom, 0.0)),
            }
            for atom in atoms
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M317 Old Atom DF And Bridge Profile',
        '',
        f"- Created at: `{payload['created_at']}`",
        f"- Old checkpoint: `{payload['config']['old_checkpoint']}`",
        f"- Query/doc active_k: `{payload['config']['query_active_k']}` / `{payload['config']['doc_active_k']}`",
        f"- Macro DF ratio: `{payload['config']['macro_df_ratio']}`",
        '',
        '## Domain DF Distribution',
        '',
        '| dataset | docs | live atoms | dead atoms | df_gini | p95 df ratio | p99 df ratio | max df ratio | atoms > macro |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['per_dataset'].items():
        dist = row['old_doc_atom_df_distribution']
        q = dist['df_ratio_quantiles_live']
        atoms_over = dist['atoms_over_df_ratio']
        macro_key = str(payload['config']['macro_df_ratio'])
        lines.append(
            '| {name} | {docs} | {live} | {dead} | {gini:.6f} | {p95:.6f} | {p99:.6f} | {maxv:.6f} | {macro} |'.format(
                name=name,
                docs=dist['doc_count'],
                live=dist['live_doc_atoms'],
                dead=dist['dead_doc_atoms'],
                gini=dist['df_gini_live'],
                p95=q['p95'],
                p99=q['p99'],
                maxv=q['max'],
                macro=atoms_over.get(macro_key, 0),
            ),
        )

    lines.extend([
        '',
        '## Positive Bridge Summary',
        '',
        '| dataset | positive pairs | shared count | shared score | idf weighted | macro count | macro score | micro count | micro score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['per_dataset'].items():
        bridge = row['old_positive_bridge_profile']
        lines.append(
            '| {name} | {pairs} | {count:.6f} | {score:.6f} | {idf:.6f} | {macro_count:.6f} | {macro_score:.6f} | {micro_count:.6f} | {micro_score:.6f} |'.format(
                name=name,
                pairs=bridge['positive_pair_count'],
                count=bridge['shared_atom_count'],
                score=bridge['shared_atom_score_sum'],
                idf=bridge['shared_atom_idf_weighted_sum'],
                macro_count=bridge['shared_macro_atom_count'],
                macro_score=bridge['shared_macro_atom_score_sum'],
                micro_count=bridge['shared_micro_atom_count'],
                micro_score=bridge['shared_micro_atom_score_sum'],
            ),
        )

    for name in ('fiqa', 'nfcorpus'):
        row = payload['per_dataset'].get(name)
        if not row:
            continue
        lines.extend([
            '',
            f'## Top Positive Bridge Atoms: {name}',
            '',
            '| atom | doc_df_ratio | top10 pairs | shared pairs | contrib sum | idf sum | macro |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        ])
        for atom in row['old_positive_bridge_profile']['top_positive_bridge_atoms'][:20]:
            lines.append(
                '| {atom} | {ratio:.6f} | {top10} | {shared} | {contrib:.6f} | {idf:.6f} | {macro} |'.format(
                    atom=atom['atom'],
                    ratio=atom['doc_df_ratio'],
                    top10=atom['positive_pair_top10_count'],
                    shared=atom['positive_pair_shared_count'],
                    contrib=atom['positive_contribution_sum'],
                    idf=atom['positive_idf_weighted_sum'],
                    macro=str(atom['macro_atom']).lower(),
                ),
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_torch_device(args.device)
    retriever = load_retriever(args.old_checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    feature_count = checkpoint_feature_count(args.old_checkpoint)

    per_dataset: dict[str, Any] = {}
    for dataset_name in dataset_names(args):
        corpus_root = args.corpus_base / dataset_name
        log(f'loading {dataset_name}: {corpus_root}')
        dataset = load_dataset(corpus_root)
        log(f'encoding old checkpoint for {dataset_name}')
        doc_vectors = list(
            encode_sparse_vectors(
                retriever.doc_sae,
                dataset['doc_embeddings'],
                scoring=scoring,
                mode='hard',
                batch_size=args.doc_batch_size,
                device=device,
            ),
        )
        query_vectors = list(
            encode_sparse_vectors(
                retriever.query_sae,
                dataset['query_embeddings'],
                scoring=scoring,
                mode='hard',
                batch_size=args.query_batch_size,
                device=device,
            ),
        )
        clipped_docs = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k, allowed=None)
        clipped_queries = clip_sparse_vectors(query_vectors, active_k=args.query_active_k, allowed=None)
        doc_df = sparse_df_counter(clipped_docs)
        per_dataset[dataset_name] = {
            'dataset': dataset_name,
            'documents': len(dataset['doc_ids']),
            'queries': len(dataset['query_ids']),
            'old_doc_atom_df_distribution': df_distribution(
                doc_df,
                doc_count=len(dataset['doc_ids']),
                feature_count=feature_count,
                macro_df_ratio=args.macro_df_ratio,
                top_atoms=args.top_atoms,
            ),
            'old_positive_bridge_profile': positive_bridge_profile(
                query_vectors=clipped_queries,
                relevant=dataset['relevant'],
                doc_vectors_by_id=dict(zip(dataset['doc_ids'], clipped_docs)),
                doc_df=doc_df,
                doc_count=len(dataset['doc_ids']),
                macro_df_ratio=args.macro_df_ratio,
                top_atoms=args.top_atoms,
            ),
        }

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            'old_checkpoint': str(args.old_checkpoint),
            'corpus_base': str(args.corpus_base),
            'datasets': dataset_names(args),
            'output_dir': str(args.output_dir),
            'device': args.device,
            'doc_active_k': args.doc_active_k,
            'query_active_k': args.query_active_k,
            'macro_df_ratio': args.macro_df_ratio,
            'top_atoms': args.top_atoms,
        },
        'per_dataset': per_dataset,
    }
    output_json = args.output_dir / 'm317_old_atom_profile.json'
    output_md = args.output_dir / 'm317_old_atom_profile.md'
    write_json(output_json, payload)
    output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
