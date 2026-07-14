#!/usr/bin/env python3
"""Test the fixed M1944 selector on every query-visible source dimension."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_m1944_full_tail_latent_separability as m1944  # noqa: E402
from audit_m1930b_one_index_additive_closure import (  # noqa: E402
    balanced_prune_rows,
    parse_strings,
)
from audit_m1934_fixed_budget_transfer import (  # noqa: E402
    frozen_query_scales,
    load_transfer_surface,
)
from audit_m1943_cross_corpus_latent_observability import (  # noqa: E402
    dense_row_max,
    file_signature,
    oracle_latent_labels,
    rank_row,
    safe_divide,
    surface_manifest,
)


SCHEMA = 'm1945_all_source_selector_canary_v1'
DEFAULT_DATASETS = ('fiqa', 'arguana', 'nfcorpus', 'scifact')
BUDGETS = (8, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--lexical-root', type=Path, required=True)
    parser.add_argument('--m1931-json', type=Path, required=True)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--source-k', type=int, default=32)
    parser.add_argument('--protected-k', type=int, default=95)
    parser.add_argument('--boundary-k', type=int, default=256)
    parser.add_argument('--oracle-target-k', type=int, default=8)
    parser.add_argument('--hard-neutral-k', type=int, default=32)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--maximum-queries', type=int, default=0)
    parser.add_argument('--minimum-datasets', type=int, default=4)
    parser.add_argument(
        '--minimum-residual-queries-per-dataset',
        type=int,
        default=8,
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def fit_model(
    records: Sequence[Mapping[str, Any]],
    heldout_dataset: str,
    *,
    mode: str,
) -> Pipeline:
    labelled = m1944.label_records(records, mode)
    train = [row for row in labelled if row['dataset'] != heldout_dataset]
    labels = np.asarray([int(row['target']) for row in train])
    if not train or len(set(labels.tolist())) < 2:
        raise ValueError(
            f'insufficient LODO classes for {heldout_dataset} {mode}'
        )
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1945,
        ),
    )
    model.fit(m1944.feature_matrix(train), labels)
    return model


def selector_scores(
    rest_model: Pipeline,
    harm_model: Pipeline,
    records: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    matrix = m1944.feature_matrix(records)
    rest = rest_model.predict_proba(matrix)[:, 1]
    harm = harm_model.predict_proba(matrix)[:, 1]
    return np.sqrt(np.clip(rest * harm, 0.0, 1.0))


def ranked_dimensions(
    dimensions: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    if dimensions.size != scores.size:
        raise ValueError('dimension and score sizes differ')
    finite = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.lexsort((dimensions, -finite))
    return dimensions[order]


def empty_budget_counts() -> dict[str, int]:
    return {
        'any_harm_queries': 0,
        'any_target_queries': 0,
        'harm_hits': 0,
        'selected': 0,
        'target_hits': 0,
    }


def update_budget_counts(
    counts: dict[str, int],
    ranking: np.ndarray,
    *,
    budget: int,
    targets: set[int],
    harms: set[int],
) -> None:
    selected = set(int(value) for value in ranking[:budget])
    target_hits = len(selected & targets)
    harm_hits = len(selected & harms)
    counts['any_harm_queries'] += int(harm_hits > 0)
    counts['any_target_queries'] += int(target_hits > 0)
    counts['harm_hits'] += harm_hits
    counts['selected'] += min(budget, ranking.size)
    counts['target_hits'] += target_hits


def summarize_budget(
    counts: Mapping[str, int],
    *,
    residual_queries: int,
    target_assignments: int,
    harm_assignments: int,
) -> dict[str, float | int]:
    return {
        **counts,
        'any_harm_query_rate': safe_divide(
            counts['any_harm_queries'],
            residual_queries,
        ),
        'any_target_query_rate': safe_divide(
            counts['any_target_queries'],
            residual_queries,
        ),
        'harm_recall': safe_divide(
            counts['harm_hits'],
            harm_assignments,
        ),
        'target_precision': safe_divide(
            counts['target_hits'],
            counts['selected'],
        ),
        'target_recall': safe_divide(
            counts['target_hits'],
            target_assignments,
        ),
    }


def audit_heldout_dataset(
    *,
    dataset: str,
    semantic_root: Path,
    lexical_root: Path,
    m1931: Mapping[str, Any],
    rest_model: Pipeline,
    harm_model: Pipeline,
    args: argparse.Namespace,
) -> dict[str, Any]:
    surface = load_transfer_surface(
        dataset=dataset,
        semantic_root=semantic_root,
        lexical_root=lexical_root,
        candidate_k=args.candidate_k,
    )
    documents = balanced_prune_rows(
        surface.semantic_documents,
        surface.lexical_documents.nnz,
    )
    scales = frozen_query_scales(
        surface=surface,
        semantic_documents=documents,
        m1931=m1931,
    )
    document_ordinals = {
        document_id: ordinal
        for ordinal, document_id in enumerate(surface.document_ids)
    }
    document_frequencies = np.diff(
        documents.tocsc().indptr
    ).astype(np.float64)
    query_count = len(surface.query_ids)
    if args.maximum_queries > 0:
        query_count = min(query_count, args.maximum_queries)

    selector_counts = {budget: empty_budget_counts() for budget in BUDGETS}
    proposal_counts = {budget: empty_budget_counts() for budget in BUDGETS}
    counters: Counter[str] = Counter()
    source_sizes: list[int] = []
    target_score_gaps: list[float] = []
    target_assignments = 0
    harm_assignments = 0
    finite_scores = True

    for start in range(0, query_count, args.query_batch_size):
        end = min(start + args.query_batch_size, query_count)
        lexical = (
            surface.lexical_queries[start:end]
            @ surface.lexical_documents.T
        ).tocsr()
        semantic = (
            surface.semantic_queries[start:end] @ documents.T
        ).tocsr()
        combined = (
            lexical
            + sparse.diags(scales[start:end].astype(np.float32)) @ semantic
        ).tocsr()
        for local_index, query_index in enumerate(range(start, end)):
            query_id = surface.query_ids[query_index]
            ranking, combined_values = rank_row(
                combined.getrow(local_index),
                surface.document_ids,
                args.candidate_k,
            )
            if ranking.size <= 100:
                counters['insufficient_candidates'] += 1
                continue
            relevant = {
                document_ordinals[document_id]
                for document_id, relevance in surface.qrels.get(
                    query_id,
                    {},
                ).items()
                if relevance > 0.0 and document_id in document_ordinals
            }
            missed = [
                int(value) for value in ranking[100:]
                if int(value) in relevant
            ]
            if not missed:
                counters['no_candidate_present_miss'] += 1
                continue
            competitors = [
                int(value)
                for value in ranking[args.protected_k:args.boundary_k]
                if int(value) not in relevant
            ]
            targets_array, harms_array, _ = oracle_latent_labels(
                documents=documents,
                query=surface.semantic_queries.getrow(query_index),
                missed_positive_ordinals=missed,
                competitor_ordinals=competitors,
                target_k=args.oracle_target_k,
            )
            targets = set(int(value) for value in targets_array)
            harms = set(int(value) for value in harms_array)
            if not targets or not harms:
                counters['missing_target_or_harm'] += 1
                continue
            bm25_ranking, _ = rank_row(
                lexical.getrow(local_index),
                surface.document_ids,
                args.source_k,
            )
            semantic_ranking, _ = rank_row(
                semantic.getrow(local_index),
                surface.document_ids,
                args.source_k,
            )
            head = ranking[:args.protected_k]
            boundary = ranking[args.protected_k:args.boundary_k]
            full_tail = ranking[args.protected_k:]
            maxima = {
                'bm25': dense_row_max(documents, bm25_ranking),
                'semantic': dense_row_max(documents, semantic_ranking),
                'head': dense_row_max(documents, head),
                'boundary': dense_row_max(documents, boundary),
            }
            full_tail_max = dense_row_max(documents, full_tail)
            source, source_max, proposal_score = m1944.source_dimensions(
                maxima=maxima,
                full_tail_max=full_tail_max,
                query=surface.semantic_queries.getrow(query_index),
            )
            records = m1944.feature_rows(
                dataset=dataset,
                query_id=query_id,
                documents=documents,
                document_frequencies=document_frequencies,
                dimensions=source,
                source=source,
                source_max=source_max,
                proposal_score=proposal_score,
                bm25_ordinals=bm25_ranking,
                semantic_ordinals=semantic_ranking,
                head_ordinals=head,
                boundary_ordinals=boundary,
                full_tail_ordinals=full_tail,
                combined_values=combined_values,
                targets=targets,
                harms=harms,
                protected_k=args.protected_k,
                candidate_k=args.candidate_k,
            )
            scores = selector_scores(rest_model, harm_model, records)
            finite_scores = finite_scores and bool(np.isfinite(scores).all())
            selector_ranking = ranked_dimensions(source, scores)
            proposal_ranking = ranked_dimensions(
                source,
                proposal_score[source],
            )
            target_positions = np.asarray([
                index for index, latent_id in enumerate(source)
                if int(latent_id) in targets
            ], dtype=np.int64)
            harm_positions = np.asarray([
                index for index, latent_id in enumerate(source)
                if int(latent_id) in harms
            ], dtype=np.int64)
            if target_positions.size and harm_positions.size:
                target_score_gaps.append(float(
                    scores[target_positions].max()
                    - scores[harm_positions].max()
                ))
            for budget in BUDGETS:
                update_budget_counts(
                    selector_counts[budget],
                    selector_ranking,
                    budget=budget,
                    targets=targets,
                    harms=harms,
                )
                update_budget_counts(
                    proposal_counts[budget],
                    proposal_ranking,
                    budget=budget,
                    targets=targets,
                    harms=harms,
                )
            target_assignments += len(targets)
            harm_assignments += len(harms)
            source_sizes.append(int(source.size))
            counters['residual_queries'] += 1
        print(
            f'[m1945] {dataset} queries={end}/{query_count} '
            f'residual={counters["residual_queries"]}',
            flush=True,
        )

    residual_queries = counters['residual_queries']
    return {
        'budgets': {
            str(budget): {
                'proposal': summarize_budget(
                    proposal_counts[budget],
                    residual_queries=residual_queries,
                    target_assignments=target_assignments,
                    harm_assignments=harm_assignments,
                ),
                'selector': summarize_budget(
                    selector_counts[budget],
                    residual_queries=residual_queries,
                    target_assignments=target_assignments,
                    harm_assignments=harm_assignments,
                ),
            }
            for budget in BUDGETS
        },
        'counters': dict(counters),
        'dataset': dataset,
        'finite_scores': finite_scores,
        'harm_assignments': harm_assignments,
        'queries': query_count,
        'source_dimensions_mean': (
            statistics.fmean(source_sizes) if source_sizes else 0.0
        ),
        'source_dimensions_p95': (
            float(np.percentile(source_sizes, 95)) if source_sizes else 0.0
        ),
        'source_manifest': surface_manifest(
            dataset=dataset,
            semantic_root=semantic_root,
            lexical_root=lexical_root,
        ),
        'target_assignments': target_assignments,
        'target_harm_score_gap_mean': (
            statistics.fmean(target_score_gaps)
            if target_score_gaps
            else 0.0
        ),
    }


def aggregate_budget(
    rows: Mapping[str, Mapping[str, Any]],
    *,
    budget: int,
    method: str,
) -> dict[str, float | int]:
    counts = empty_budget_counts()
    residual_queries = 0
    target_assignments = 0
    harm_assignments = 0
    for row in rows.values():
        metrics = row['budgets'][str(budget)][method]
        for name in counts:
            counts[name] += int(metrics[name])
        residual_queries += int(row['counters'].get('residual_queries', 0))
        target_assignments += int(row['target_assignments'])
        harm_assignments += int(row['harm_assignments'])
    return summarize_budget(
        counts,
        residual_queries=residual_queries,
        target_assignments=target_assignments,
        harm_assignments=harm_assignments,
    )


def build_gates(
    rows: Mapping[str, Mapping[str, Any]],
    *,
    minimum_datasets: int,
    minimum_residual_queries_per_dataset: int,
) -> dict[str, Any]:
    global_metrics = {
        str(budget): {
            method: aggregate_budget(
                rows,
                budget=budget,
                method=method,
            )
            for method in ('proposal', 'selector')
        }
        for budget in BUDGETS
    }
    top8 = global_metrics['8']['selector']
    top64 = global_metrics['64']['selector']
    checks = {
        'dataset_count': len(rows) >= minimum_datasets,
        'finite_scores': all(bool(row['finite_scores']) for row in rows.values()),
        'residual_queries_per_dataset': all(
            int(row['counters'].get('residual_queries', 0))
            >= minimum_residual_queries_per_dataset
            for row in rows.values()
        ),
        'top8_target_recall_global': top8['target_recall'] >= 0.10,
        'top8_target_recall_per_dataset': all(
            row['budgets']['8']['selector']['target_recall'] >= 0.05
            for row in rows.values()
        ),
        'top8_any_target_global': top8['any_target_query_rate'] >= 0.25,
        'top8_any_target_per_dataset': all(
            row['budgets']['8']['selector']['any_target_query_rate'] >= 0.15
            for row in rows.values()
        ),
        'top8_harm_recall_global': top8['harm_recall'] <= 0.02,
        'top8_harm_recall_per_dataset': all(
            row['budgets']['8']['selector']['harm_recall'] <= 0.05
            for row in rows.values()
        ),
        'top64_target_recall_global': top64['target_recall'] >= 0.50,
        'top64_target_recall_per_dataset': all(
            row['budgets']['64']['selector']['target_recall'] >= 0.35
            for row in rows.values()
        ),
        'top64_any_target_global': top64['any_target_query_rate'] >= 0.60,
        'top64_any_target_per_dataset': all(
            row['budgets']['64']['selector']['any_target_query_rate'] >= 0.50
            for row in rows.values()
        ),
        'top64_harm_recall_global': top64['harm_recall'] <= 0.10,
        'top64_harm_recall_per_dataset': all(
            row['budgets']['64']['selector']['harm_recall'] <= 0.20
            for row in rows.values()
        ),
        'selector_beats_proposal_top8': (
            top8['target_recall']
            > global_metrics['8']['proposal']['target_recall']
        ),
        'selector_beats_proposal_top64': (
            top64['target_recall']
            > global_metrics['64']['proposal']['target_recall']
        ),
    }
    return {
        'authorize_native_replay': all(checks.values()),
        'checks': checks,
        'global': global_metrics,
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1945 All-Source Selector Canary',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '## Held-Out Ranking',
        '',
        '| Dataset | Residual | SourceMean | Method | K | TargetRecall | '
        'AnyTarget | HarmRecall | AnyHarm |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['datasets'].items():
        for budget in BUDGETS:
            for method in ('proposal', 'selector'):
                metrics = row['budgets'][str(budget)][method]
                lines.append(
                    f'| {dataset} | '
                    f'{row["counters"].get("residual_queries", 0)} | '
                    f'{row["source_dimensions_mean"]:.1f} | {method} | '
                    f'{budget} | {metrics["target_recall"]:.4f} | '
                    f'{metrics["any_target_query_rate"]:.4f} | '
                    f'{metrics["harm_recall"]:.4f} | '
                    f'{metrics["any_harm_query_rate"]:.4f} |'
                )
    lines.extend([
        '',
        '## Global',
        '',
        '| Method | K | TargetRecall | AnyTarget | HarmRecall | AnyHarm |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for budget in BUDGETS:
        for method in ('proposal', 'selector'):
            metrics = payload['gates']['global'][str(budget)][method]
            lines.append(
                f'| {method} | {budget} | {metrics["target_recall"]:.4f} | '
                f'{metrics["any_target_query_rate"]:.4f} | '
                f'{metrics["harm_recall"]:.4f} | '
                f'{metrics["any_harm_query_rate"]:.4f} |'
            )
    lines.extend([
        '',
        '## Gate',
        '',
        '| Check | Passed |',
        '| --- | --- |',
    ])
    for name, passed in payload['gates']['checks'].items():
        lines.append(f'| `{name}` | `{str(passed).lower()}` |')
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        'The selector sees every qrels-free source dimension. Qrels are used '
        'only for held-out labels and metrics.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = parse_strings(args.datasets)
    if not 0 < args.protected_k < args.boundary_k < args.candidate_k:
        raise ValueError('invalid rank windows')
    m1931 = json.loads(args.m1931_json.read_text(encoding='utf-8'))
    if m1931['selected_configuration'] != 'rms_m4':
        raise ValueError('M1945 requires frozen rms_m4 calibration')

    diagnostic_args = argparse.Namespace(**vars(args))
    diagnostic_rows = {}
    records: list[dict[str, Any]] = []
    for dataset in datasets:
        row, dataset_records, _ = m1944.audit_dataset(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            m1931=m1931,
            args=diagnostic_args,
        )
        diagnostic_rows[dataset] = row
        records.extend(dataset_records)

    dataset_rows = {}
    for dataset in datasets:
        dataset_rows[dataset] = audit_heldout_dataset(
            dataset=dataset,
            semantic_root=args.semantic_root,
            lexical_root=args.lexical_root,
            m1931=m1931,
            rest_model=fit_model(
                records,
                dataset,
                mode='target_vs_rest',
            ),
            harm_model=fit_model(
                records,
                dataset,
                mode='target_vs_harm',
            ),
            args=args,
        )

    gates = build_gates(
        dataset_rows,
        minimum_datasets=args.minimum_datasets,
        minimum_residual_queries_per_dataset=(
            args.minimum_residual_queries_per_dataset
        ),
    )
    if gates['authorize_native_replay']:
        decision = 'authorize_fixed_eight_native_replay'
        interpretation = (
            'The M1944 signal survives complete held-out source ranking at '
            'the fixed budgets. One train-free native replay is authorized; '
            'neural training and promotion remain unauthorized.'
        )
    else:
        decision = 'stop_sampled_separability_not_deployable'
        interpretation = (
            'M1944 sampled AUC does not survive the complete held-out action '
            'space under the declared safety gates. Do not train or sweep '
            'this selector family.'
        )
    payload = {
        'contract': {
            'budgets': list(BUDGETS),
            'candidate_k': args.candidate_k,
            'datasets': list(datasets),
            'hard_neutral_k': args.hard_neutral_k,
            'maximum_queries': args.maximum_queries,
            'oracle_target_k': args.oracle_target_k,
            'protected_k': args.protected_k,
            'selector_score': 'sqrt(target_rest_probability * '
                              'target_harm_probability)',
            'source_k': args.source_k,
        },
        'datasets': dataset_rows,
        'decision': decision,
        'diagnostic_datasets': diagnostic_rows,
        'feature_names': list(m1944.FEATURE_NAMES),
        'gates': gates,
        'interpretation': interpretation,
        'm1931': file_signature(args.m1931_json),
        'schema': SCHEMA,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps({
        'decision': decision,
        'gates': gates,
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
