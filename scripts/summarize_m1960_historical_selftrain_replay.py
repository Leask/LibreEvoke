#!/usr/bin/env python3
"""Summarize an M1960 native replay against modern baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import sparse


DATASETS = ('nfcorpus', 'scifact', 'arguana', 'fiqa')
METHODS = (
    'bm25',
    'dense',
    'p2.1',
    'm190_raw',
    'm190_latent',
    'm190_hybrid_w050',
)
PRINCIPAL_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
)
ALL_METRICS = (
    'candidate_upper_bound',
    *PRINCIPAL_METRICS,
    'dense_overlap_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--run-root',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1'
        ),
    )
    parser.add_argument(
        '--baseline-matrix',
        type=Path,
        default=Path(
            'runs/ii42-p2-beir15-native-full-v1/'
            'ii42_p2_1_beir15_native_full_matrix.json'
        ),
    )
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--surface-name', default='common4')
    parser.add_argument(
        '--engine-decision-json',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1962-m190-official-bmp-v1/m1962_decision.json'
        ),
    )
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1/'
            'm1960_common4_matrix.json'
        ),
    )
    parser.add_argument(
        '--output-report',
        type=Path,
        default=Path(
            'docs/research-reports/m1900-m1999/'
            'ii42-m1960-historical-self-trained-pplx-sae-replay-report.md'
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value


def native_summary(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    summary = payload.get('summary', payload)
    if not isinstance(summary, dict):
        raise ValueError(f'native summary is not an object: {path}')
    return summary


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def metric_macro(
    rows: list[dict[str, Any]],
    *,
    method: str,
    metric: str,
) -> float | None:
    values = [
        row['methods'][method].get(metric)
        for row in rows
        if row['methods'][method].get(metric) is not None
    ]
    if not values:
        return None
    return mean(float(value) for value in values)


def delta_metrics(
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {}
    for metric in ALL_METRICS:
        left_value = left.get(metric)
        right_value = right.get(metric)
        deltas[metric] = (
            None
            if left_value is None or right_value is None
            else float(left_value) - float(right_value)
        )
    return deltas


def posting_touch_stats(
    surface_dir: Path,
    *,
    dataset: str,
) -> dict[str, float | int]:
    documents = sparse.load_npz(
        surface_dir / f'{dataset}.sae.documents.npz'
    ).tocsr()
    queries = sparse.load_npz(
        surface_dir / f'{dataset}.sae.queries.npz'
    ).tocsr()
    if documents.shape[1] != queries.shape[1]:
        raise ValueError(f'{dataset}: document/query atom spaces differ')
    document_frequency = np.bincount(
        documents.indices,
        minlength=documents.shape[1],
    ).astype(np.int64, copy=False)
    touched = np.empty(queries.shape[0], dtype=np.int64)
    for row_index in range(queries.shape[0]):
        start = int(queries.indptr[row_index])
        end = int(queries.indptr[row_index + 1])
        touched[row_index] = int(
            document_frequency[queries.indices[start:end]].sum()
        )
    if touched.size == 0:
        raise ValueError(f'{dataset}: query surface is empty')
    return {
        'maximum': int(touched.max()),
        'mean': float(touched.mean()),
        'p50': float(np.percentile(touched, 50)),
        'p95': float(np.percentile(touched, 95)),
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    datasets = tuple(
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    )
    if not datasets or len(datasets) != len(set(datasets)):
        raise ValueError('--datasets must contain unique dataset names')
    baseline = load_json(args.baseline_matrix)
    baseline_rows = {
        str(row['dataset']): row
        for row in baseline['datasets']
    }
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        baseline_row = baseline_rows[dataset]
        result_root = args.run_root / 'results' / dataset
        raw = native_summary(result_root / 'raw' / 'summary.json')
        latent = native_summary(result_root / 'latent' / 'summary.json')
        hybrid = native_summary(
            result_root / 'latent_bm25_w050' / 'summary.json'
        )
        manifest = load_json(
            args.run_root / 'surfaces' / dataset / 'manifest.json'
        )
        publish = load_json(
            args.run_root / 'native' / f'{dataset}.latent.publish.json'
        )
        touch_stats = posting_touch_stats(
            args.run_root / 'surfaces' / dataset,
            dataset=dataset,
        )
        query_hashes = {
            str(raw['query_ids_sha256']),
            str(latent['query_ids_sha256']),
            str(hybrid['query_ids_sha256']),
            str(baseline_row['query_ids_sha256']),
        }
        if len(query_hashes) != 1:
            raise ValueError(f'{dataset}: query identities differ')
        methods = {
            'bm25': baseline_row['methods']['bm25'],
            'dense': baseline_row['methods']['dense'],
            'm190_hybrid_w050': hybrid,
            'm190_latent': latent,
            'm190_raw': raw,
            'p2.1': baseline_row['methods']['p2.1'],
        }
        document_stats = manifest['stats']['raw_documents']
        row = {
            'cost': {
                'document_count': int(document_stats['rows']),
                'document_nnz': int(document_stats['nnz']),
                'index_bytes': int(
                    publish['stats']['normalized_storage']['total_bytes']
                ),
                'max_df': int(document_stats['max_df']),
                'max_df_ratio': float(document_stats['max_df_ratio']),
                'mean_document_nnz': float(document_stats['mean_nnz']),
                'mean_query_nnz': float(
                    manifest['stats']['raw_queries']['mean_nnz']
                ),
                'query_postings_touched': touch_stats,
            },
            'dataset': dataset,
            'deltas': {
                'hybrid_minus_bm25': delta_metrics(
                    hybrid, methods['bm25']
                ),
                'hybrid_minus_dense': delta_metrics(
                    hybrid, methods['dense']
                ),
                'hybrid_minus_p2.1': delta_metrics(
                    hybrid, methods['p2.1']
                ),
                'raw_minus_dense': delta_metrics(raw, methods['dense']),
            },
            'methods': methods,
            'query_count': int(hybrid['query_count']),
            'query_ids_sha256': query_hashes.pop(),
        }
        rows.append(row)

    macro = {
        method: {
            metric: metric_macro(rows, method=method, metric=metric)
            for metric in ALL_METRICS
        }
        for method in METHODS
    }
    hybrid_macro = macro['m190_hybrid_w050']
    bm25_macro = macro['bm25']
    dense_macro = macro['dense']
    raw_macro = macro['m190_raw']
    p2_macro = macro['p2.1']
    bm25_wins = sum(
        float(hybrid_macro[metric]) > float(bm25_macro[metric])
        for metric in PRINCIPAL_METRICS
    )
    recall_retention = (
        float(hybrid_macro['recall_at_100'])
        / float(dense_macro['recall_at_100'])
    )
    map_retention = (
        float(hybrid_macro['map_at_100'])
        / float(dense_macro['map_at_100'])
    )
    raw_recall_retention = (
        float(raw_macro['recall_at_100'])
        / float(dense_macro['recall_at_100'])
    )
    raw_map_retention = (
        float(raw_macro['map_at_100'])
        / float(dense_macro['map_at_100'])
    )
    gates = {
        'beats_bm25_on_at_least_three_principal_metrics': bm25_wins >= 3,
        'bm25_principal_metric_wins': bm25_wins,
        'hybrid_over_raw_principal_metric_wins': sum(
            float(hybrid_macro[metric]) > float(raw_macro[metric])
            for metric in PRINCIPAL_METRICS
        ),
        'hybrid_over_p2_principal_metric_wins': sum(
            float(hybrid_macro[metric]) > float(p2_macro[metric])
            for metric in PRINCIPAL_METRICS
        ),
        'map_retention_vs_dense': map_retention,
        'raw_map_retention_vs_dense': raw_map_retention,
        'raw_recall_retention_vs_dense': raw_recall_retention,
        'raw_over_p2_principal_metric_wins': sum(
            float(raw_macro[metric]) > float(p2_macro[metric])
            for metric in PRINCIPAL_METRICS
        ),
        'raw_rows_with_material_p2_harm': sum(
            any(
                float(row['methods']['m190_raw'][metric])
                - float(row['methods']['p2.1'][metric])
                < -0.01
                for metric in PRINCIPAL_METRICS
            )
            for row in rows
        ),
        'hybrid_rows_with_material_p2_harm': sum(
            any(
                float(row['methods']['m190_hybrid_w050'][metric])
                - float(row['methods']['p2.1'][metric])
                < -0.01
                for metric in PRINCIPAL_METRICS
            )
            for row in rows
        ),
        'raw_retains_90_percent_dense_map': raw_map_retention >= 0.90,
        'raw_retains_90_percent_dense_recall': raw_recall_retention >= 0.90,
        'recall_retention_vs_dense': recall_retention,
        'retains_90_percent_dense_map': map_retention >= 0.90,
        'retains_90_percent_dense_recall': recall_retention >= 0.90,
    }
    gates['quality_pass'] = all((
        gates['beats_bm25_on_at_least_three_principal_metrics'],
        gates['retains_90_percent_dense_map'],
        gates['retains_90_percent_dense_recall'],
    ))
    gates['selftrained_backup_pass'] = all((
        gates['quality_pass'],
        gates['raw_retains_90_percent_dense_map'],
        gates['raw_retains_90_percent_dense_recall'],
    ))
    payload = {
        'contract': {
            'candidate_k': 1000,
            'datasets': list(datasets),
            'fusion': 'minmax(latent_binary_bm25) + 0.5 * minmax(bm25)',
            'matrix_path': str(args.output_json),
            'pplx_model': 'perplexity-ai/pplx-embed-v1-0.6B',
            'selection': 'global fixed; no dataset-specific tuning',
            'surface_name': args.surface_name,
        },
        'dataset_count': len(rows),
        'gates': gates,
        'macro': macro,
        'rows': rows,
        'schema': 'm1960_historical_selftrain_native_matrix_v2',
    }
    if args.engine_decision_json.is_file():
        engine = load_json(args.engine_decision_json)
        if engine.get('schema') != 'm1962_m190_bmp_decision_v1':
            raise ValueError('invalid M1962 engine decision schema')
        payload['engine_diagnostic'] = engine
        payload['contract']['engine_decision_path'] = str(
            args.engine_decision_json
        )
    return payload


def format_value(value: float | None) -> str:
    return 'n/a' if value is None else f'{float(value):.6f}'


def metric_table(
    payload: dict[str, Any],
    *,
    metric: str,
) -> list[str]:
    labels = {
        'bm25': 'BM25',
        'dense': 'PPLX dense',
        'm190_hybrid_w050': 'M190 fixed hybrid',
        'm190_latent': 'M190 latent',
        'm190_raw': 'M190 raw SAE',
        'p2.1': 'P2.1',
    }
    lines = [
        f'| Dataset | {" | ".join(labels[method] for method in METHODS)} |',
        f'| --- | {" | ".join("---:" for _ in METHODS)} |',
    ]
    for row in payload['rows']:
        values = [
            format_value(row['methods'][method].get(metric))
            for method in METHODS
        ]
        lines.append(f"| {row['dataset']} | {' | '.join(values)} |")
    values = [
        format_value(payload['macro'][method].get(metric))
        for method in METHODS
    ]
    lines.append(f"| **Macro** | {' | '.join(values)} |")
    return lines


def historical_audit_section() -> list[str]:
    return [
        '## Historical Candidate Audit',
        '',
        'These rows explain candidate selection; they are not one comparable ',
        'leaderboard. Continuity, official9, old full15, and common4 use ',
        'different corpora or query sets. Only the current native matrix below ',
        'can decide promotion.',
        '',
        '| Route | Historical surface | Recall@100 | MRR@20 | NDCG@10 | '
        'MAP@100 | Decision |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- |',
        '| M130 raw SAE | continuity | 0.3394 | 0.3653 | 0.2570 | 0.1642 | '
        'dominated |',
        '| M150 A1 C6 raw SAE | continuity | 0.3899 | 0.4363 | 0.3120 | '
        '0.2107 | strong but original data non-canonical |',
        '| M160 raw SAE | official9 | 0.6436 | 0.5483 | 0.4791 | 0.3382 | '
        'secondary control |',
        '| M160 BM25+SAE | official9 | 0.6574 | 0.5764 | 0.5055 | 0.3573 | '
        'below dense on same surface |',
        '| PPLX dense | old corrected full15 | 0.7092 | 0.6670 | 0.5874 | '
        '0.4318 | reference only |',
        '| M190 raw SAE | old corrected full15 | 0.6436 | 0.5979 | 0.5122 | '
        '0.3656 | canonical self-trained checkpoint |',
        '| M190 latent+BM25 w=0.5 | old corrected full15 | 0.6835 | 0.6245 | '
        '0.5466 | 0.3973 | frozen replay candidate |',
        '| M1914 compact learned sparse | common4 native | 0.7252 | 0.4906 | '
        '0.4527 | 0.3539 | compact external control |',
        '',
        'M180 and the M210-M222 scorer/calibrator families were eliminated ',
        'before new GPU work: M180 was dominated on its official partial ',
        'surface, while later score, gate, and tail variants produced only ',
        'small or unstable gains.',
        '',
        '## Training And Generalization Contract',
        '',
        'M190 is a 134,306,453-byte sparse head over the frozen 0.6B PPLX ',
        'trunk. Stage A trained a shared 16,384-feature hard-TopK96 SAE for ',
        'three epochs (`query_repeat=2`, 35,902,812 expected records/epoch) ',
        'with reconstruction, cosine, neighborhood KL/MSE, and fanout losses. ',
        'Stage B then ran 5,000 retrieval-refinement steps using recall, ',
        'multi/single-candidate CE, teacher KL, complement, reconstruction, ',
        'and K-budget terms.',
        '',
        'Training excluded official test queries and qrel labels, but used ',
        'complete BEIR15 document corpora plus safe and synthetic queries. ',
        'Consequently this replay tests held-out queries and labels, not ',
        'unseen-corpus generalization. A later held-out corpus is required ',
        'before calling M190 broadly generalizable.',
        '',
        'The literature also fixes the interpretation. DeepImpact and uniCOIL ',
        'make contextual learned impacts a first-class sparse representation, ',
        'so replacing M190 impacts with IDF is an ablation rather than an ',
        'automatic modernization. SPLADE-v3 makes mature pretraining and ',
        'hard-negative/multi-teacher supervision the relevant quality control; ',
        'Two-Step SPLADE separates retrieval quality from traversal; SPLATE ',
        'motivates testing a frozen dense interface before changing the trunk; ',
        'DF-FLOPS requires corpus-wide DF rather than average nnz as the cost ',
        'constraint.',
        '',
    ]


def render_report(payload: dict[str, Any]) -> str:
    gates = payload['gates']
    macro = payload['macro']
    surface_name = str(payload['contract']['surface_name'])
    dataset_count = int(payload['dataset_count'])
    is_full15 = dataset_count == 15
    lines = [
        '# M1960 Historical Self-Trained PPLX-SAE Native Replay',
        '',
        '## Decision',
        '',
    ]
    if gates['selftrained_backup_pass']:
        if is_full15:
            lines.extend([
                f'**{surface_name} quality gate: PASS.** M190 remains a ',
                'credible historical self-trained backup candidate. Final ',
                'promotion still depends on row-level and cost analysis.',
            ])
        else:
            lines.extend([
                f'**{surface_name} quality gate: PASS.** M190 is a credible ',
                'historical self-trained backup candidate. It is not promoted ',
                'over P2.1 or PPLX dense until full-15 validation is complete.',
            ])
    else:
        lines.extend([
            f'**{surface_name} quality gate: FAIL.** Stop expansion and treat ',
            'M190 only as historical evidence.',
        ])
    lines.extend([
        '',
        'This replay uses the exact audited M190 checkpoint, the same PPLX ',
        '1,024-dimensional source lineage as current VectorChord, complete ',
        'per-dataset corpora, and native PostgreSQL postings. Qrel labels ',
        'define the evaluation query set and final metrics only; they do not ',
        'influence atom impacts, parameters, candidate generation, or scoring.',
        '',
        'Fixed hybrid:',
        '',
        '```text',
        'minmax(latent_binary_bm25) + 0.5 * minmax(lexical_bm25)',
        '```',
        '',
        'The fixed hybrid is a quality-ceiling and complementarity diagnostic. ',
        'It currently retrieves from separate semantic and lexical candidate ',
        'sources, so it is not evidence for a single physical unified index. ',
        'Raw M190 is the product-shaped self-trained semantic backup surface.',
        '',
        *historical_audit_section(),
        '## Macro Summary',
        '',
        '| Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 | '
        'Dense overlap@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    labels = {
        'bm25': 'BM25',
        'dense': 'PPLX dense / VectorChord',
        'p2.1': 'P2.1',
        'm190_raw': 'M190 raw SAE',
        'm190_latent': 'M190 latent binary-BM25',
        'm190_hybrid_w050': 'M190 fixed hybrid',
    }
    for method in METHODS:
        values = macro[method]
        lines.append(
            f"| {labels[method]} | "
            f"{format_value(values['ndcg_at_10'])} | "
            f"{format_value(values['map_at_100'])} | "
            f"{format_value(values['recall_at_100'])} | "
            f"{format_value(values['mrr_at_20'])} | "
            f"{format_value(values['candidate_upper_bound'])} | "
            f"{format_value(values['dense_overlap_at_100'])} |"
        )
    lines.extend([
        '',
        'The evaluator calls CUB the relevant-document coverage of the final ',
        'top-1000 ranking. For hybrid retrieval it is not the pre-fusion ',
        '2,000-document semantic/lexical union, so it also reflects scorer ',
        'truncation.',
        '',
        '## Per-Dataset Recall@100',
        '',
        *metric_table(payload, metric='recall_at_100'),
        '',
        '## Per-Dataset NDCG@10',
        '',
        *metric_table(payload, metric='ndcg_at_10'),
        '',
        '## Per-Dataset MAP@100',
        '',
        *metric_table(payload, metric='map_at_100'),
        '',
        '## Per-Dataset MRR@20',
        '',
        *metric_table(payload, metric='mrr_at_20'),
        '',
        '## Native Cost',
        '',
        '| Dataset | Docs | Postings | Mean touches/query | p95 touches/query | '
        'maxDF ratio | Index bytes | Raw p50 | Raw p95 | Hybrid p50 | '
        'Hybrid p95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for row in payload['rows']:
        cost = row['cost']
        raw_latency = row['methods']['m190_raw']['query_latency_ms']
        hybrid_latency = row['methods']['m190_hybrid_w050'][
            'query_latency_ms'
        ]
        touch_stats = cost['query_postings_touched']
        lines.append(
            f"| {row['dataset']} | {cost['document_count']} | "
            f"{cost['document_nnz']} | {touch_stats['mean']:.1f} | "
            f"{touch_stats['p95']:.1f} | {cost['max_df_ratio']:.6f} | "
            f"{cost['index_bytes']} | {raw_latency['p50']:.3f} ms | "
            f"{raw_latency['p95']:.3f} ms | "
            f"{hybrid_latency['p50']:.3f} ms | "
            f"{hybrid_latency['p95']:.3f} ms |"
        )
    lines.extend([
        '',
        'The frozen replay clips each document to at most 64 semantic ',
        'postings and each query to at most 80. maxDF is measured on each ',
        'complete corpus rather than inferred from row nnz. PostgreSQL ',
        'normalized storage includes row/index ',
        'overhead and is therefore not a compressed production byte estimate.',
        '',
        'For query support `A_q`, exhaustive inverted traversal is ',
        '`T(q) = sum_{a in A_q} df(a)`. Bounding every document to 64 atoms ',
        'bounds index nnz but does not bound `T(q)` when a few selected atoms ',
        'have high corpus DF. maxDF and measured touches remain required ',
        'observability, but they cannot replace a dynamic-pruning engine gate.',
        '',
    ])
    engine = payload.get('engine_diagnostic')
    if engine is not None:
        engine_quality = engine['quality']
        lines.extend([
            '## Exact BMP Engine Diagnostic',
            '',
            f"- decision: `{engine['decision']}`",
            f"- FiQA quantized Recall retention: `{engine['gates']['quantized_recall_retention']:.6f}`",
            f"- exact score/strict-boundary parity: `{engine['exactness']['score_multiset_match_ratio']:.6f}` / `{engine['exactness']['strict_boundary_match_ratio']:.6f}`",
            f"- BMP p50/p95: `{engine['latency']['bmp']['p50_ms']:.3f}` / `{engine['latency']['bmp']['p95_ms']:.3f} ms`",
            f"- index bytes/document: `{engine['index']['bytes_per_document']:.1f}`",
            f"- BMP minus float Recall@100: `{engine_quality['bmp_minus_float']['recall_at_100']:+.6f}`",
            '',
            'M1962 reused unchanged raw M190 impacts and achieved exact BMP ',
            'parity. PostgreSQL posting-union latency is therefore a backend ',
            'diagnostic, not a reason to prune the representation. The fixed ',
            'M1961 query-DF policy is paused as a representation route.',
            '',
        ])
    raw_p2_wins = gates['raw_over_p2_principal_metric_wins']
    lines.extend([
        '## Findings',
        '',
        '1. **The self-trained route is real.** Raw M190 is not merely an old ',
        '   custom-evaluator artifact. It remains competitive through the ',
        f'   current native posting path across {dataset_count} evaluated ',
        '   rows.',
        '2. **Raw support carries the representation.** Replacing document ',
        '   magnitudes by IDF generally lowers raw ranking quality. IDF becomes ',
        '   useful as a calibration surface for fixed lexical hybridization.',
        '3. **The fixed hybrid is an auditable calibration ceiling.** Relative ',
        '   to raw M190 it improves ',
        f"   {gates['hybrid_over_raw_principal_metric_wins']}/4 principal ",
        '   macro metrics without a dataset-specific weight, but it is not a ',
        '   one-index product result.',
        '4. **Raw M190 does not displace P2.1 on this surface.** It wins ',
        f'   `{raw_p2_wins}/4` principal macro metrics against P2.1 and has ',
        f"   `{gates['raw_rows_with_material_p2_harm']}` rows with at least ",
        '   one material (`<-0.01`) principal-metric loss. The fixed hybrid ',
        f"   wins `{gates['hybrid_over_p2_principal_metric_wins']}/4` macro ",
        '   metrics but remains a separate-source complementarity ceiling.',
        '5. **The next bottleneck is now observable.** It is not another blind ',
        '   training loss. The remaining decision is whether the recall ',
        '   advantage transfers and whether large-corpus DF/latency remain ',
        '   acceptable.',
        '',
        '## Gates',
        '',
        f"- BM25 principal-metric wins: "
        f"`{gates['bm25_principal_metric_wins']}/4`.",
        f"- Recall retention vs dense: "
        f"`{gates['recall_retention_vs_dense']:.4f}`.",
        f"- MAP retention vs dense: "
        f"`{gates['map_retention_vs_dense']:.4f}`.",
        f"- Raw M190 Recall retention vs dense: "
        f"`{gates['raw_recall_retention_vs_dense']:.4f}`.",
        f"- Raw M190 MAP retention vs dense: "
        f"`{gates['raw_map_retention_vs_dense']:.4f}`.",
        f"- Raw M190 principal macro wins vs P2.1: "
        f"`{gates['raw_over_p2_principal_metric_wins']}/4`.",
        f"- Fixed hybrid principal macro wins vs P2.1: "
        f"`{gates['hybrid_over_p2_principal_metric_wins']}/4`.",
        f"- Raw/hybrid rows with material P2.1 harm: "
        f"`{gates['raw_rows_with_material_p2_harm']}` / "
        f"`{gates['hybrid_rows_with_material_p2_harm']}`.",
        f"- {surface_name} quality gate: "
        f"`{'PASS' if gates['quality_pass'] else 'FAIL'}`.",
        f"- Self-trained raw-backup gate: "
        f"`{'PASS' if gates['selftrained_backup_pass'] else 'FAIL'}`.",
        '',
        '## Next Step',
        '',
        'Freeze the checkpoint and scorer. ',
        (
            'Compare raw M190 and P2.1 as complementary product parents before '
            'any isolated optimization.'
            if is_full15
            else 'Expand only to the next contracted BEIR15 surface with the '
            'same parameters. Stop without training if the larger surface '
            'loses the dense-retention or BM25-improvement gate.'
        ),
        '',
        '## Reproducibility',
        '',
        '- Contract: `ii42-m1960-historical-self-trained-pplx-sae-replay-'
        'contract.md`.',
        '- Exporter: `scripts/export_m1960_m190_checkpoint_surface.py`.',
        '- Native runner: `scripts/run_m1960_native_replay_local.sh`.',
        f"- Machine-readable matrix: "
        f"`{payload['contract']['matrix_path']}`.",
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    payload = build_payload(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(render_report(payload), encoding='utf-8')
    print(json.dumps(payload['gates'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
