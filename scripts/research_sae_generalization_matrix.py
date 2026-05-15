#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


VARIANTS = [
    {
        'name': 'q16_real_teacher',
        'query_active_dims': 16,
        'use_pseudo_teacher': False,
        'query_selection_cost_weight': 0.0,
    },
    {
        'name': 'q32_pseudo_frac10',
        'query_active_dims': 32,
        'use_pseudo_teacher': True,
        'query_selection_cost_weight': 0.0,
    },
    {
        'name': 'q32_qsel010',
        'query_active_dims': 32,
        'use_pseudo_teacher': True,
        'query_selection_cost_weight': 0.10,
    },
    {
        'name': 'q64_pseudo_frac10',
        'query_active_dims': 64,
        'use_pseudo_teacher': True,
        'query_selection_cost_weight': 0.0,
    },
    {
        'name': 'q64_qsel010',
        'query_active_dims': 64,
        'use_pseudo_teacher': True,
        'query_selection_cost_weight': 0.10,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run fixed-recipe SAE generalization experiments.',
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--data-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_quality_matrix'),
    )
    parser.add_argument(
        '--work-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_generalization_matrix'),
    )
    parser.add_argument('--baseline-epochs', type=int, default=20)
    parser.add_argument('--variant-epochs', type=int, default=5)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--skip-pseudo-generation', action='store_true')
    return parser.parse_args()


def run_command(command: list[str], *, cwd: Path) -> None:
    print(' '.join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def complete_run(path: Path) -> bool:
    return (
        (path / 'training_metrics.json').exists()
        and (path / 'retrieval_sae_metrics.json').exists()
        and (path / 'doc_latents.jsonl').exists()
        and (path / 'query_latents.jsonl').exists()
    )


def train_baseline(
    *,
    script_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    epochs: int,
    device: str,
    rebuild: bool,
) -> None:
    if complete_run(output_dir) and not rebuild:
        return
    command = [
        sys.executable,
        str(script_dir / 'research_sae_retrieval_train.py'),
        '--documents',
        str(dataset_dir / 'documents.jsonl'),
        '--queries',
        str(dataset_dir / 'queries.jsonl'),
        '--output-dir',
        str(output_dir),
        '--latent-dims',
        '8192',
        '--active-dims',
        '64',
        '--epochs',
        str(epochs),
        '--batch-size',
        '128',
        '--reconstruction-batch-size',
        '256',
        '--learning-rate',
        '5e-4',
        '--contrastive-weight',
        '1.0',
        '--reconstruction-weight',
        '0.5',
        '--activation-l1-weight',
        '1e-4',
        '--load-balance-weight',
        '0.2',
        '--df-selection-weight',
        '0.10',
        '--df-selection-momentum',
        '0.9',
        '--df-selection-warmup-epochs',
        '1',
        '--df-selection-mask-ratio',
        '0.999',
        '--teacher-doc-neighbors',
        '5',
        '--temperature',
        '0.05',
        '--score-mode',
        'normalized_idf_dot',
        '--top-k',
        '100',
        '--train-fraction',
        '0.7',
        '--device',
        device,
    ]
    run_command(command, cwd=script_dir.parent)


def ensure_pseudo_queries(
    *,
    script_dir: Path,
    dataset_dir: Path,
    skip_generation: bool,
) -> Path:
    output = dataset_dir / 'pseudo_queries.jsonl'
    if output.exists() or skip_generation:
        return output
    command = [
        sys.executable,
        str(script_dir / 'research_sae_make_pseudo_queries.py'),
        '--documents',
        str(dataset_dir / 'documents.jsonl'),
        '--output',
        str(output),
        '--embedding-dim',
        '768',
        '--batch-size',
        '32',
    ]
    run_command(command, cwd=script_dir.parent)
    return output


def train_variant(
    *,
    script_dir: Path,
    dataset_dir: Path,
    pseudo_queries: Path,
    baseline_dir: Path,
    output_dir: Path,
    variant: dict[str, Any],
    epochs: int,
    device: str,
    rebuild: bool,
) -> None:
    if complete_run(output_dir) and not rebuild:
        return
    command = [
        sys.executable,
        str(script_dir / 'research_sae_retrieval_train.py'),
        '--documents',
        str(dataset_dir / 'documents.jsonl'),
        '--queries',
        str(dataset_dir / 'queries.jsonl'),
        '--output-dir',
        str(output_dir),
        '--latent-dims',
        '8192',
        '--active-dims',
        '64',
        '--query-active-dims',
        str(variant['query_active_dims']),
        '--separate-query-encoder',
        '--init-model-dir',
        str(baseline_dir / 'model'),
        '--freeze-document-model',
        '--freeze-selection-state',
        '--epochs',
        str(epochs),
        '--batch-size',
        '128',
        '--reconstruction-batch-size',
        '256',
        '--learning-rate',
        '5e-4',
        '--contrastive-weight',
        '1.0',
        '--listwise-weight',
        '0.0',
        '--query-teacher-weight',
        '1.0',
        '--query-teacher-top-k',
        '100',
        '--query-teacher-sample-k',
        '64',
        '--query-teacher-temperature',
        '0.05',
        '--query-teacher-query-only',
        '--reconstruction-weight',
        '0.0',
        '--activation-l1-weight',
        '1e-4',
        '--load-balance-weight',
        '0.0',
        '--df-selection-weight',
        '0.10',
        '--df-selection-momentum',
        '0.9',
        '--df-selection-warmup-epochs',
        '0',
        '--df-selection-mask-ratio',
        '0.999',
        '--teacher-doc-neighbors',
        '0',
        '--temperature',
        '0.05',
        '--score-mode',
        'normalized_idf_dot',
        '--top-k',
        '100',
        '--train-fraction',
        '0.7',
        '--device',
        device,
    ]
    if variant['use_pseudo_teacher']:
        command.extend([
            '--pseudo-queries',
            str(pseudo_queries),
            '--skip-pseudo-pairs',
            '--query-teacher-include-pseudo',
            '--query-teacher-pseudo-fraction',
            '0.10',
        ])
    if variant['query_selection_cost_weight'] > 0.0:
        command.extend([
            '--query-selection-cost-weight',
            str(variant['query_selection_cost_weight']),
            '--query-selection-cost-power',
            '1.0',
            '--query-selection-warmup-epochs',
            '0',
        ])
    run_command(command, cwd=script_dir.parent)


def symlink_force(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def run_unified_cost_eval(
    *,
    script_dir: Path,
    dataset: str,
    dataset_dir: Path,
    run_dir: Path,
    output_dir: Path,
    rebuild: bool,
) -> Path:
    report = output_dir / 'dense_replacement_eval.json'
    if report.exists() and not rebuild:
        return report

    eval_work = output_dir / 'work'
    latent_dir = eval_work / dataset / 'sae_8192_64'
    ensure_dir(latent_dir)
    symlink_force(dataset_dir / 'documents.jsonl', eval_work / dataset / 'documents.jsonl')
    symlink_force(dataset_dir / 'queries.jsonl', eval_work / dataset / 'queries.jsonl')
    symlink_force(run_dir / 'doc_latents.jsonl', latent_dir / 'doc_latents.jsonl')
    symlink_force(run_dir / 'query_latents.jsonl', latent_dir / 'query_latents.jsonl')

    command = [
        sys.executable,
        str(script_dir / 'research_sae_dense_replacement_eval.py'),
        '--work-dir',
        str(eval_work),
        '--output-dir',
        str(output_dir),
        '--datasets',
        dataset,
        '--latent-dims',
        '8192',
        '--active-dims',
        '64',
        '--score-mode',
        'normalized_idf_dot',
        '--bm25-mode',
        'plain',
        '--top-k',
        '100',
    ]
    run_command(command, cwd=script_dir.parent)
    return report


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def collect_result(
    *,
    dataset: str,
    variant: str,
    run_dir: Path,
    eval_report: Path,
) -> dict[str, Any]:
    retrieval = load_json(run_dir / 'retrieval_sae_metrics.json')
    training = load_json(run_dir / 'training_metrics.json')
    replacement = load_json(eval_report)
    ranking = retrieval['rankings']['retrieval_sae_test']
    all_ranking = retrieval['rankings']['retrieval_sae_all']
    density = retrieval['density']
    dataset_eval = replacement['results'][dataset]
    best_recall = dataset_eval['best']['boundable_recall_at_100']
    best_mrr = dataset_eval['best']['boundable_mrr_at_20']
    cost = dataset_eval['cost_model']
    return {
        'dataset': dataset,
        'variant': variant,
        'direct_test': {
            'recall_at_20': ranking['recall_at_20'],
            'recall_at_100': ranking['recall_at_100'],
            'mrr_at_20': ranking['mrr_at_20'],
        },
        'direct_all': {
            'recall_at_100': all_ranking['recall_at_100'],
            'mrr_at_20': all_ranking['mrr_at_20'],
        },
        'density': {
            'doc_mean_active_dims': density['documents']['mean_active_dims'],
            'query_mean_active_dims': density['queries']['mean_active_dims'],
            'max_df_ratio': density['document_df']['max_df_ratio'],
        },
        'unified': {
            'best_recall_at_100': best_recall['run']['metrics']['recall_at_100'],
            'best_recall_name': best_recall['name'],
            'best_mrr_at_20': best_mrr['run']['metrics']['mrr_at_20'],
            'best_mrr_name': best_mrr['name'],
            'mean_candidate_docs': cost['mean_candidate_docs'],
            'mean_sae_candidate_docs': cost['mean_sae_candidate_docs'],
            'mean_sae_postings_touched': cost['mean_sae_postings_touched'],
        },
        'training': {
            'query_teacher': training.get('query_teacher'),
            'query_selection_cost': training.get('query_selection_cost'),
            'elapsed_seconds': training.get('elapsed_seconds'),
        },
    }


def metric_mean(rows: list[dict[str, Any]], key_path: list[str]) -> float:
    values = []
    for row in rows:
        value: Any = row
        for key in key_path:
            value = value[key]
        values.append(float(value))
    return sum(values) / max(1, len(values))


def render_markdown(payload: dict[str, Any], output: Path) -> None:
    rows = payload['results']
    lines = [
        '# SAE Generalization Matrix',
        '',
        '## Scope',
        '',
        (
            'This matrix applies one fixed recipe across BEIR-style sampled '
            'datasets. It is stronger than tuning only on SciDocs, but it is '
            'still dataset-local document SAE training, not zero-shot model '
            'transfer.'
        ),
        '',
        '## Aggregate By Variant',
        '',
        '| Variant | Direct test R@100 | Direct test MRR@20 | '
        'Unified R@100 | Unified MRR@20 | SAE candidates | SAE postings |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_variant.setdefault(row['variant'], []).append(row)
    for variant, variant_rows in sorted(by_variant.items()):
        lines.append(
            f"| `{variant}` | "
            f"{metric_mean(variant_rows, ['direct_test', 'recall_at_100']):.4f} | "
            f"{metric_mean(variant_rows, ['direct_test', 'mrr_at_20']):.4f} | "
            f"{metric_mean(variant_rows, ['unified', 'best_recall_at_100']):.4f} | "
            f"{metric_mean(variant_rows, ['unified', 'best_mrr_at_20']):.4f} | "
            f"{metric_mean(variant_rows, ['unified', 'mean_sae_candidate_docs']):.1f} | "
            f"{metric_mean(variant_rows, ['unified', 'mean_sae_postings_touched']):.1f} |"
        )
    lines.extend([
        '',
        '## Dataset Results',
        '',
        '| Dataset | Variant | Direct R@100 | Direct MRR@20 | '
        'Unified R@100 | Unified MRR@20 | SAE candidates | SAE postings |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f"| `{row['dataset']}` | `{row['variant']}` | "
            f"{row['direct_test']['recall_at_100']:.4f} | "
            f"{row['direct_test']['mrr_at_20']:.4f} | "
            f"{row['unified']['best_recall_at_100']:.4f} | "
            f"{row['unified']['best_mrr_at_20']:.4f} | "
            f"{row['unified']['mean_sae_candidate_docs']:.1f} | "
            f"{row['unified']['mean_sae_postings_touched']:.1f} |"
        )
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    script_dir = Path(__file__).resolve().parent
    ensure_dir(args.work_root)
    results: list[dict[str, Any]] = []

    for dataset in args.datasets:
        dataset_dir = args.data_root / dataset
        if not (dataset_dir / 'documents.jsonl').exists():
            raise FileNotFoundError(dataset_dir / 'documents.jsonl')
        if not (dataset_dir / 'queries.jsonl').exists():
            raise FileNotFoundError(dataset_dir / 'queries.jsonl')

        pseudo_queries = ensure_pseudo_queries(
            script_dir=script_dir,
            dataset_dir=dataset_dir,
            skip_generation=args.skip_pseudo_generation,
        )
        dataset_root = args.work_root / dataset
        baseline_dir = dataset_root / 'runs' / 'baseline_dcost10_mask999'
        train_baseline(
            script_dir=script_dir,
            dataset_dir=dataset_dir,
            output_dir=baseline_dir,
            epochs=args.baseline_epochs,
            device=args.device,
            rebuild=args.rebuild,
        )
        baseline_eval = run_unified_cost_eval(
            script_dir=script_dir,
            dataset=dataset,
            dataset_dir=dataset_dir,
            run_dir=baseline_dir,
            output_dir=dataset_root / 'eval' / 'baseline_dcost10_mask999',
            rebuild=args.rebuild,
        )
        results.append(
            collect_result(
                dataset=dataset,
                variant='baseline_dcost10_mask999',
                run_dir=baseline_dir,
                eval_report=baseline_eval,
            )
        )

        for variant in VARIANTS:
            variant_dir = dataset_root / 'runs' / variant['name']
            train_variant(
                script_dir=script_dir,
                dataset_dir=dataset_dir,
                pseudo_queries=pseudo_queries,
                baseline_dir=baseline_dir,
                output_dir=variant_dir,
                variant=variant,
                epochs=args.variant_epochs,
                device=args.device,
                rebuild=args.rebuild,
            )
            eval_report = run_unified_cost_eval(
                script_dir=script_dir,
                dataset=dataset,
                dataset_dir=dataset_dir,
                run_dir=variant_dir,
                output_dir=dataset_root / 'eval' / variant['name'],
                rebuild=args.rebuild,
            )
            results.append(
                collect_result(
                    dataset=dataset,
                    variant=variant['name'],
                    run_dir=variant_dir,
                    eval_report=eval_report,
                )
            )

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            'datasets': args.datasets,
            'data_root': str(args.data_root),
            'work_root': str(args.work_root),
            'baseline_epochs': args.baseline_epochs,
            'variant_epochs': args.variant_epochs,
            'device': args.device,
            'variants': VARIANTS,
        },
        'results': results,
    }
    write_json(args.work_root / 'generalization_matrix.json', payload)
    render_markdown(payload, args.work_root / 'generalization_matrix.md')
    print(f"wrote {args.work_root / 'generalization_matrix.json'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
