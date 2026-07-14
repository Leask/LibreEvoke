#!/usr/bin/env python3
"""Evaluate frozen M1933 b1.125 on unseen M1934 corpora."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

import numpy as np
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1520_ursi_posting_surface import load_qrels  # noqa: E402
from audit_m1930b_one_index_additive_closure import (  # noqa: E402
    DatasetSurface,
    QUALITY_KEYS,
    balanced_prune_rows,
    evaluate_scores,
    macro_metrics,
    parse_strings,
    posting_stats,
    read_ids,
)
from audit_m1931_query_local_source_calibration import (  # noqa: E402
    constrain_scales,
    query_scales,
)
from audit_m1932_cross_corpus_semantic_budget import (  # noqa: E402
    cost_summary,
)
from audit_m1933_semantic_budget_frontier import (  # noqa: E402
    target_postings,
)


DEFAULT_DATASETS = ('scidocs', 'quora', 'trec-covid')
STREAMING_METRIC_KEYS = (*QUALITY_KEYS, 'touched_upper_bound')


@dataclass(frozen=True)
class TransferAssessment:
    decision: str
    head_safe: bool
    quality_gain: bool
    row_safe: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--lexical-root', type=Path, required=True)
    parser.add_argument(
        '--m1931-json',
        type=Path,
        default=Path('runs/m1931_query_local_calibration_v2/matrix.json'),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--baseline-budget-ratio', type=float, default=1.0)
    parser.add_argument('--candidate-budget-ratio', type=float, default=1.125)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--progress-every', type=int, default=1000)
    parser.add_argument('--minimum-datasets', type=int, default=3)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--emit-selected-root', type=Path)
    return parser.parse_args()


def load_transfer_surface(
    *,
    dataset: str,
    semantic_root: Path,
    lexical_root: Path,
    candidate_k: int,
) -> DatasetSurface:
    semantic_dir = semantic_root / dataset
    lexical_dir = lexical_root / dataset
    document_ids = read_ids(semantic_dir / f'{dataset}.document_ids.txt')
    query_ids = read_ids(semantic_dir / f'{dataset}.query_ids.txt')
    lexical_documents = sparse.load_npz(
        lexical_dir / f'{dataset}.lexical.documents.npz'
    ).tocsr()
    lexical_queries = sparse.load_npz(
        lexical_dir / f'{dataset}.lexical.queries.npz'
    ).tocsr()
    semantic_documents = sparse.load_npz(
        semantic_dir / f'{dataset}.documents.npz'
    ).tocsr()
    semantic_queries = sparse.load_npz(
        semantic_dir / f'{dataset}.queries.npz'
    ).tocsr()
    expected_shapes = {
        'lexical_documents': (len(document_ids), lexical_documents.shape[1]),
        'lexical_queries': (len(query_ids), lexical_queries.shape[1]),
        'semantic_documents': (len(document_ids), semantic_documents.shape[1]),
        'semantic_queries': (len(query_ids), semantic_queries.shape[1]),
    }
    matrices = {
        'lexical_documents': lexical_documents,
        'lexical_queries': lexical_queries,
        'semantic_documents': semantic_documents,
        'semantic_queries': semantic_queries,
    }
    for name, expected in expected_shapes.items():
        if matrices[name].shape != expected:
            raise ValueError(
                f'{dataset}: {name} shape {matrices[name].shape} != '
                f'{expected}'
            )
    if lexical_documents.shape[1] != lexical_queries.shape[1]:
        raise ValueError(f'{dataset}: lexical vocabulary mismatch')
    if semantic_documents.shape[1] != semantic_queries.shape[1]:
        raise ValueError(f'{dataset}: semantic vocabulary mismatch')
    qrels = load_qrels(
        semantic_dir / f'{dataset}.quality_qrels.json',
        dataset,
    )
    return DatasetSurface(
        dataset=dataset,
        document_ids=document_ids,
        query_ids=query_ids,
        lexical_documents=lexical_documents,
        lexical_queries=lexical_queries,
        semantic_documents=semantic_documents,
        semantic_queries=semantic_queries,
        qrels=qrels,
        native_bm25_rankings={},
        bm25_scores=sparse.csr_matrix(
            (len(query_ids), len(document_ids)),
            dtype=np.float32,
        ),
        bm25_metrics={},
        m1914_metrics={},
        baseline_validation={
            'passed': True,
            'surface': 'exact_lexical_matrix_without_native_tie_gate',
        },
    )


def weighted_metric_update(
    totals: dict[str, float],
    metrics: dict[str, float],
    count: int,
) -> None:
    for key in STREAMING_METRIC_KEYS:
        totals[key] += metrics[key] * count


def streaming_product_metrics(
    *,
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
    query_ids: Sequence[str],
    document_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    candidate_k: int,
    query_batch_size: int,
    progress_label: str = '',
    progress_every: int = 0,
) -> dict[str, float]:
    totals = {key: 0.0 for key in STREAMING_METRIC_KEYS}
    for start in range(0, len(query_ids), query_batch_size):
        end = min(start + query_batch_size, len(query_ids))
        scores = (queries[start:end] @ documents.T).tocsr()
        metrics, _ = evaluate_scores(
            scores,
            query_ids=query_ids[start:end],
            document_ids=document_ids,
            qrels=qrels,
            candidate_k=candidate_k,
        )
        weighted_metric_update(totals, metrics, end - start)
        if (
            progress_label
            and progress_every
            and (
                end == len(query_ids)
                or end // progress_every != start // progress_every
            )
        ):
            print(
                f'[m1934] {progress_label} queries={end}/{len(query_ids)}',
                flush=True,
            )
    return {key: value / len(query_ids) for key, value in totals.items()}


def parent_metrics(
    surface: DatasetSurface,
    *,
    candidate_k: int,
    query_batch_size: int,
    progress_every: int,
) -> dict[str, dict[str, float]]:
    common = {
        'query_ids': surface.query_ids,
        'document_ids': surface.document_ids,
        'qrels': surface.qrels,
        'candidate_k': candidate_k,
        'query_batch_size': query_batch_size,
    }
    return {
        'bm25': streaming_product_metrics(
            queries=surface.lexical_queries,
            documents=surface.lexical_documents,
            progress_every=progress_every,
            progress_label=f'{surface.dataset}:bm25',
            **common,
        ),
        'm1914': streaming_product_metrics(
            queries=surface.semantic_queries,
            documents=surface.semantic_documents,
            progress_every=progress_every,
            progress_label=f'{surface.dataset}:m1914',
            **common,
        ),
    }


def frozen_query_scales(
    *,
    surface: DatasetSurface,
    semantic_documents: sparse.csr_matrix,
    m1931: dict[str, Any],
) -> np.ndarray:
    selected = m1931['results'][m1931['selected_configuration']]
    global_scale = float(m1931['contract']['global_scale'])
    empty_scores = sparse.csr_matrix(
        (len(surface.query_ids), len(surface.document_ids)),
        dtype=np.float32,
    )
    scales = query_scales(
        surface,
        semantic_documents,
        empty_scores,
        mode=selected['mode'],
        global_scale=global_scale,
    )
    return constrain_scales(
        scales,
        multiplier=float(selected['multiplier']),
        global_scale=global_scale,
        clip_min=float(m1931['contract']['clip_min']),
        clip_max=float(m1931['contract']['clip_max']),
    )


def streaming_combined_metrics(
    *,
    surface: DatasetSurface,
    semantic_documents: sparse.csr_matrix,
    scales: np.ndarray,
    candidate_k: int,
    query_batch_size: int,
    progress_label: str = '',
    progress_every: int = 0,
) -> tuple[dict[str, float], dict[str, float]]:
    totals = {key: 0.0 for key in STREAMING_METRIC_KEYS}
    matched_documents: list[np.ndarray] = []
    frequencies = np.diff(semantic_documents.tocsc().indptr).astype(
        np.float64,
        copy=False,
    )
    query_support = surface.semantic_queries.copy().tocsr()
    query_support.data = np.ones(query_support.nnz, dtype=np.float32)
    posting_touches = np.asarray(query_support @ frequencies).ravel()
    for start in range(0, len(surface.query_ids), query_batch_size):
        end = min(start + query_batch_size, len(surface.query_ids))
        lexical_scores = (
            surface.lexical_queries[start:end]
            @ surface.lexical_documents.T
        ).tocsr()
        semantic_scores = (
            surface.semantic_queries[start:end] @ semantic_documents.T
        ).tocsr()
        matched_documents.append(
            np.diff(semantic_scores.indptr).astype(np.float64)
        )
        combined = (
            lexical_scores
            + sparse.diags(scales[start:end].astype(np.float32))
            @ semantic_scores
        ).tocsr()
        metrics, _ = evaluate_scores(
            combined,
            query_ids=surface.query_ids[start:end],
            document_ids=surface.document_ids,
            qrels=surface.qrels,
            candidate_k=candidate_k,
        )
        weighted_metric_update(totals, metrics, end - start)
        if (
            progress_label
            and progress_every
            and (
                end == len(surface.query_ids)
                or end // progress_every != start // progress_every
            )
        ):
            print(
                f'[m1934] {progress_label} '
                f'queries={end}/{len(surface.query_ids)}',
                flush=True,
            )
    matched = np.concatenate(matched_documents)
    metrics = {
        key: value / len(surface.query_ids)
        for key, value in totals.items()
    }
    cost = {
        'matched_documents_mean': float(np.mean(matched)),
        'matched_documents_p95': float(np.percentile(matched, 95)),
        'posting_touches_mean': float(np.mean(posting_touches)),
        'posting_touches_p95': float(np.percentile(posting_touches, 95)),
    }
    return metrics, cost


def evaluate_budget(
    *,
    ratio: float,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    parents: dict[str, dict[str, dict[str, float]]],
    candidate_k: int,
    query_batch_size: int,
    progress_every: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for dataset in datasets:
        surface = surfaces[dataset]
        documents = balanced_prune_rows(
            surface.semantic_documents,
            target_postings(surface, ratio),
        )
        scales = frozen_query_scales(
            surface=surface,
            semantic_documents=documents,
            m1931=m1931,
        )
        metrics, retrieval_cost = streaming_combined_metrics(
            surface=surface,
            semantic_documents=documents,
            scales=scales,
            candidate_k=candidate_k,
            query_batch_size=query_batch_size,
            progress_every=progress_every,
            progress_label=f'{dataset}:b{ratio:g}',
        )
        rows[dataset] = {
            'bm25_metrics': parents[dataset]['bm25'],
            'lexical_postings': int(surface.lexical_documents.nnz),
            'metrics': metrics,
            'm1914_metrics': parents[dataset]['m1914'],
            'retrieval_cost': retrieval_cost,
            'scale_max': float(scales.max()),
            'scale_median': float(np.median(scales)),
            'scale_min': float(scales.min()),
            'semantic_budget_target_postings': int(
                target_postings(surface, ratio)
            ),
            'semantic_stats': posting_stats(documents),
            'semantic_to_lexical_posting_ratio': (
                documents.nnz / surface.lexical_documents.nnz
            ),
            'source_semantic_to_lexical_ratio': (
                surface.semantic_documents.nnz
                / surface.lexical_documents.nnz
            ),
            'total_to_lexical_posting_ratio': (
                1.0 + documents.nnz / surface.lexical_documents.nnz
            ),
        }
    return {
        'cost': cost_summary(rows.values()),
        'datasets': rows,
        'declared_semantic_budget_ratio': ratio,
        'macro': macro_metrics(row['metrics'] for row in rows.values()),
    }


def metric_deltas(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {key: candidate[key] - baseline[key] for key in QUALITY_KEYS}


def assess_transfer(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    datasets: Sequence[str],
    minimum_datasets: int,
    candidate_budget_ratio: float,
) -> tuple[TransferAssessment, dict[str, Any]]:
    rows: dict[str, Any] = {}
    row_safe = True
    for dataset in datasets:
        base_row = baseline['datasets'][dataset]
        candidate_row = candidate['datasets'][dataset]
        base_metrics = base_row['metrics']
        metrics = candidate_row['metrics']
        deltas = metric_deltas(metrics, base_metrics)
        passed = bool(
            deltas['recall_at_100'] >= -0.01
            and metrics['ndcg_at_10'] >= 0.985 * base_metrics['ndcg_at_10']
            and metrics['mrr_at_20'] >= 0.985 * base_metrics['mrr_at_20']
            and candidate_row['semantic_budget_target_postings']
            == round(
                candidate_row['lexical_postings']
                * candidate_budget_ratio
            )
            and candidate_row['semantic_stats']['postings']
            <= candidate_row['semantic_budget_target_postings']
        )
        rows[dataset] = {'deltas': deltas, 'passed': passed}
        row_safe = bool(row_safe and passed)
    baseline_macro = baseline['macro']
    candidate_macro = candidate['macro']
    macro_deltas = metric_deltas(candidate_macro, baseline_macro)
    head_safe = all(
        candidate_macro[key] >= 0.995 * baseline_macro[key]
        for key in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
    )
    quality_gain = bool(
        macro_deltas['recall_at_100'] >= 0.002
        or macro_deltas['candidate_upper_bound'] >= 0.002
    )
    if not row_safe or not head_safe:
        decision = 'stop_fixed_budget_transfer'
    elif len(datasets) < minimum_datasets:
        decision = 'continue_fixed_budget_transfer'
    elif quality_gain:
        decision = 'authorize_native_unseen_canary'
    else:
        decision = 'retain_m1931_no_unseen_gain'
    return (
        TransferAssessment(
            decision=decision,
            head_safe=head_safe,
            quality_gain=quality_gain,
            row_safe=row_safe,
        ),
        {
            'baseline_macro': baseline_macro,
            'candidate_macro': candidate_macro,
            'macro_deltas': macro_deltas,
            'rows': rows,
        },
    )


def emit_surface(
    *,
    root: Path,
    ratio: float,
    surfaces: dict[str, DatasetSurface],
    datasets: Sequence[str],
    m1931: dict[str, Any],
    semantic_root: Path,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for dataset in datasets:
        surface = surfaces[dataset]
        semantic_documents = balanced_prune_rows(
            surface.semantic_documents,
            target_postings(surface, ratio),
        )
        scales = frozen_query_scales(
            surface=surface,
            semantic_documents=semantic_documents,
            m1931=m1931,
        )
        documents = sparse.hstack(
            [surface.lexical_documents, semantic_documents],
            format='csr',
            dtype=np.float32,
        )
        queries = sparse.hstack(
            [
                surface.lexical_queries,
                sparse.diags(scales.astype(np.float32))
                @ surface.semantic_queries,
            ],
            format='csr',
            dtype=np.float32,
        )
        output = root / dataset
        output.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(output / f'{dataset}.documents.npz', documents)
        sparse.save_npz(output / f'{dataset}.queries.npz', queries)
        source = semantic_root / dataset
        for suffix in (
            'document_ids.txt',
            'query_ids.txt',
            'quality_qrels.json',
        ):
            path = source / f'{dataset}.{suffix}'
            shutil.copyfile(path, output / path.name)
        rows[dataset] = {
            'document_postings': int(documents.nnz),
            'query_postings': int(queries.nnz),
            'semantic_postings': int(semantic_documents.nnz),
        }
    manifest = {
        'datasets': rows,
        'm1931_configuration': m1931['selected_configuration'],
        'schema': 'm1934_fixed_budget_unseen_surface_v1',
        'semantic_budget_ratio': ratio,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return manifest


def markdown_report(payload: dict[str, Any]) -> str:
    baseline = payload['results']['b1']['macro']
    candidate = payload['results']['b1.125']['macro']
    deltas = payload['assessment']['macro_deltas']
    lines = [
        '# II-42 M1934 Fixed-Budget Unseen Transfer',
        '',
        '## Decision',
        '',
        f"`{payload['decision']}`",
        '',
        '| Surface | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB@1000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        f"| b1 | {baseline['ndcg_at_10']:.6f} | "
        f"{baseline['map_at_100']:.6f} | "
        f"{baseline['recall_at_100']:.6f} | "
        f"{baseline['mrr_at_20']:.6f} | "
        f"{baseline['candidate_upper_bound']:.6f} |",
        f"| b1.125 | {candidate['ndcg_at_10']:.6f} | "
        f"{candidate['map_at_100']:.6f} | "
        f"{candidate['recall_at_100']:.6f} | "
        f"{candidate['mrr_at_20']:.6f} | "
        f"{candidate['candidate_upper_bound']:.6f} |",
        f"| delta | {deltas['ndcg_at_10']:+.6f} | "
        f"{deltas['map_at_100']:+.6f} | "
        f"{deltas['recall_at_100']:+.6f} | "
        f"{deltas['mrr_at_20']:+.6f} | "
        f"{deltas['candidate_upper_bound']:+.6f} |",
        '',
        '## Dataset Rows',
        '',
        '| Dataset | Pass | Delta NDCG | Delta MAP | Delta R | '
        'Delta MRR | Delta CUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['assessment']['rows'].items():
        delta = row['deltas']
        lines.append(
            f"| {dataset} | {str(row['passed']).lower()} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    if args.baseline_budget_ratio != 1.0:
        raise ValueError('M1934 baseline budget is locked to 1.0')
    if args.candidate_budget_ratio != 1.125:
        raise ValueError('M1934 candidate budget is locked to 1.125')
    if args.candidate_k != 1000:
        raise ValueError('M1934 candidate-k is locked to 1000')
    if args.minimum_datasets <= 0:
        raise ValueError('minimum-datasets must be positive')
    if args.query_batch_size <= 0:
        raise ValueError('query-batch-size must be positive')
    if args.progress_every <= 0:
        raise ValueError('progress-every must be positive')
    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['selected_configuration'] != 'rms_m4':
        raise ValueError('M1934 requires the frozen M1931 rms_m4 parent')
    surfaces = {
        dataset: load_transfer_surface(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            candidate_k=args.candidate_k,
        )
        for dataset in datasets
    }
    parents = {
        dataset: parent_metrics(
            surfaces[dataset],
            candidate_k=args.candidate_k,
            progress_every=args.progress_every,
            query_batch_size=args.query_batch_size,
        )
        for dataset in datasets
    }
    baseline = evaluate_budget(
        ratio=args.baseline_budget_ratio,
        surfaces=surfaces,
        datasets=datasets,
        m1931=m1931,
        parents=parents,
        candidate_k=args.candidate_k,
        progress_every=args.progress_every,
        query_batch_size=args.query_batch_size,
    )
    candidate = evaluate_budget(
        ratio=args.candidate_budget_ratio,
        surfaces=surfaces,
        datasets=datasets,
        m1931=m1931,
        parents=parents,
        candidate_k=args.candidate_k,
        progress_every=args.progress_every,
        query_batch_size=args.query_batch_size,
    )
    assessment, details = assess_transfer(
        baseline=baseline,
        candidate=candidate,
        datasets=datasets,
        minimum_datasets=args.minimum_datasets,
        candidate_budget_ratio=args.candidate_budget_ratio,
    )
    if assessment.decision == 'authorize_native_unseen_canary':
        interpretation = (
            'The fixed M1933 budget transfers with a macro retrieval gain and '
            'without material heldout row harm. Exact native replay now '
            'decides whether the candidate can be promoted.'
        )
    elif assessment.decision == 'continue_fixed_budget_transfer':
        interpretation = (
            'The staged unseen canary is safe. Continue the same frozen '
            'configuration on the remaining declared corpora without tuning.'
        )
    elif assessment.decision == 'retain_m1931_no_unseen_gain':
        interpretation = (
            'The fixed budget is safe but does not provide enough unseen '
            'macro gain. Retain M1931 and stop scalar budget expansion.'
        )
    else:
        interpretation = (
            'The fixed budget causes material unseen harm. Stop transfer and '
            'do not replace it with another scalar sweep.'
        )
    payload: dict[str, Any] = {
        'assessment': details,
        'contract': {
            'baseline_budget_ratio': args.baseline_budget_ratio,
            'candidate_budget_ratio': args.candidate_budget_ratio,
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'minimum_datasets': args.minimum_datasets,
            'm1931_configuration': m1931['selected_configuration'],
            'progress_every': args.progress_every,
            'query_batch_size': args.query_batch_size,
        },
        'decision': assessment.decision,
        'gates': {
            'head_safe': assessment.head_safe,
            'quality_gain': assessment.quality_gain,
            'row_safe': assessment.row_safe,
        },
        'interpretation': interpretation,
        'results': {'b1': baseline, 'b1.125': candidate},
        'schema': 'm1934_fixed_budget_unseen_transfer_v1',
    }
    if (
        assessment.decision == 'authorize_native_unseen_canary'
        and args.emit_selected_root
    ):
        payload['emitted_surface'] = emit_surface(
            root=args.emit_selected_root,
            ratio=args.candidate_budget_ratio,
            surfaces=surfaces,
            datasets=datasets,
            m1931=m1931,
            semantic_root=args.semantic_root,
        )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown_report(payload), encoding='utf-8')
    print(f'[m1934] decision={assessment.decision}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
