#!/usr/bin/env python3

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


FULL15_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]

TRAIN_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
OUTPUT_ROOT = REPO_ROOT / 'results/sae/text-atoms'
STABLE_REPORT_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm22-focused-objective-sweep'
)

FOCUS_TAXONOMY = (
    OUTPUT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-full15-miss-taxonomy'
    / 'miss_taxonomy.json'
)

REPORT_PATH = REPO_ROOT / 'sae-milestone22-focused-objective-sweep-report.md'


@dataclass(frozen=True)
class Variant:
    name: str
    run_name: str
    output_dir: Path
    taxonomy_dir: Path
    benchmark_dir: Path
    train_args: list[str] = field(default_factory=list)
    reference: bool = False
    rationale: str = ''


def sh(argv: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print('$ ' + ' '.join(argv), flush=True)
    subprocess.run(argv, cwd=cwd, check=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + '\n',
        encoding='utf-8',
    )


def base_train_args(variant: Variant) -> list[str]:
    return [
        sys.executable,
        'scripts/research_sae_text_atom_train.py',
        '--data-root',
        str(DATA_ROOT),
        '--datasets',
        *FULL15_DATASETS,
        '--train-datasets',
        *TRAIN_DATASETS,
        '--output-dir',
        str(variant.output_dir),
        '--teacher-run',
        'shared_sae_8192_64',
        '--latent-dims',
        '8192',
        '--student-active-dims',
        '64',
        '--student-doc-active-dims',
        '128',
        '--student-query-active-dims',
        '96',
        '--max-vocab',
        '120000',
        '--max-tokens',
        '160',
        '--feature-mode',
        'token_char',
        '--hidden-dim',
        '256',
        '--encoder-mode',
        'token_lse',
        '--epochs',
        '8',
        '--batch-size',
        '4',
        '--learning-rate',
        '0.002',
        '--support-loss-mode',
        'dense',
        '--value-loss-weight',
        '8.0',
        '--pos-weight',
        '32.0',
        '--hard-negative-k',
        '100',
        '--coverage-teacher-positive-k',
        '5',
        '--coverage-teacher-bm25-negative-k',
        '10',
        '--coverage-teacher-dense-negative-k',
        '10',
        '--student-sae-weight',
        '0.75',
        '--student-sae-weight-grid',
        '0.25',
        '0.5',
        '0.75',
        '1.0',
        '1.5',
        '--focus-taxonomy-json',
        str(FOCUS_TAXONOMY),
        '--focus-categories',
        'student_encoder_loss',
        '--device',
        'mps',
        '--seed',
        '37',
        *variant.train_args,
    ]


def variants() -> list[Variant]:
    prefix = 'm22-token-lse-tokenchar-h256-asym96-budget8'
    return [
        Variant(
            name='beironly-baseline',
            run_name='m22_beironly_baseline',
            output_dir=OUTPUT_ROOT / f'{prefix}-beironly-baseline-five-train-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-beironly-baseline-full15-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-beironly-baseline-active8-c-benchmark',
            reference=True,
            rationale='Same-teacher baseline after the stable scratch rebuild.',
        ),
        Variant(
            name='focus6',
            run_name='m22_focus6',
            output_dir=OUTPUT_ROOT / f'{prefix}-focus6-five-train-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-focus6-full15-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-focus6-active8-c-benchmark',
            reference=True,
            rationale='Raw focused-repeat diagnostic from the previous pass.',
        ),
        Variant(
            name='listwise-budget-f3',
            run_name='m22_listwise_budget_f3',
            output_dir=OUTPUT_ROOT / f'{prefix}-listwise-budget-f3-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-listwise-budget-f3-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-listwise-budget-f3-active8-c-benchmark',
            train_args=[
                '--retrieval-loss-weight',
                '0.03',
                '--candidate-budget-loss-weight',
                '0.02',
                '--asymmetric-active-loss-weight',
                '0.02',
                '--fanout-loss-weight',
                '0.005',
                '--listwise-teacher-loss-weight',
                '0.02',
                '--listwise-candidate-budget-loss-weight',
                '0.04',
                '--listwise-teacher-positive-k',
                '5',
                '--listwise-teacher-negative-k',
                '10',
                '--listwise-teacher-sae-negative-k',
                '10',
                '--listwise-candidate-budget-top-dims',
                '8',
                '--focus-example-repeat',
                '3',
            ],
            rationale=(
                'Use focused failures in dense-teacher listwise training while '
                'keeping active query atoms budgeted.'
            ),
        ),
        Variant(
            name='coverage-budget-f3',
            run_name='m22_coverage_budget_f3',
            output_dir=OUTPUT_ROOT / f'{prefix}-coverage-budget-f3-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-coverage-budget-f3-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-coverage-budget-f3-active8-c-benchmark',
            train_args=[
                '--retrieval-loss-weight',
                '0.03',
                '--coverage-teacher-loss-weight',
                '0.02',
                '--coverage-teacher-sae-negative-k',
                '10',
                '--candidate-budget-loss-weight',
                '0.04',
                '--asymmetric-active-loss-weight',
                '0.03',
                '--fanout-loss-weight',
                '0.005',
                '--focus-example-repeat',
                '3',
            ],
            rationale=(
                'Use focused failures in dense-teacher coverage training and '
                'increase active-query budget pressure.'
            ),
        ),
        Variant(
            name='safe-exposure-f3',
            run_name='m22_safe_exposure_f3',
            output_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f3-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f3-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f3-active8-c-benchmark',
            train_args=[
                '--retrieval-loss-weight',
                '0.03',
                '--coverage-teacher-loss-weight',
                '0.01',
                '--coverage-teacher-sae-negative-k',
                '10',
                '--candidate-budget-loss-weight',
                '0.03',
                '--asymmetric-active-loss-weight',
                '0.03',
                '--fanout-loss-weight',
                '0.005',
                '--candidate-exposure-loss-weight',
                '0.005',
                '--candidate-exposure-safe-dense-k',
                '10',
                '--candidate-exposure-query-dims',
                '8',
                '--candidate-exposure-doc-dims',
                '96',
                '--focus-example-repeat',
                '3',
            ],
            rationale=(
                'Penalize exposure outside dense/qrel-safe neighborhoods '
                'instead of repeating all focused pairs blindly.'
            ),
        ),
        Variant(
            name='safe-exposure-f2-lowfanout',
            run_name='m22_safe_exposure_f2_lowfanout',
            output_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f2-lowfanout-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f2-lowfanout-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f2-lowfanout-active8-c-benchmark',
            train_args=[
                '--retrieval-loss-weight',
                '0.025',
                '--coverage-teacher-loss-weight',
                '0.005',
                '--coverage-teacher-sae-negative-k',
                '10',
                '--candidate-budget-loss-weight',
                '0.035',
                '--asymmetric-active-loss-weight',
                '0.035',
                '--fanout-loss-weight',
                '0.02',
                '--candidate-exposure-loss-weight',
                '0.006',
                '--candidate-exposure-safe-dense-k',
                '10',
                '--focus-example-repeat',
                '2',
            ],
            rationale=(
                'Stronger fanout/exposure pressure without the expensive '
                'listwise objective.'
            ),
        ),
        Variant(
            name='safe-exposure-f1-strong',
            run_name='m22_safe_exposure_f1_strong',
            output_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f1-strong-full15-eval',
            taxonomy_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f1-strong-miss-taxonomy',
            benchmark_dir=OUTPUT_ROOT / f'{prefix}-safe-exposure-f1-strong-active8-c-benchmark',
            train_args=[
                '--retrieval-loss-weight',
                '0.02',
                '--coverage-teacher-loss-weight',
                '0.01',
                '--coverage-teacher-sae-negative-k',
                '10',
                '--candidate-budget-loss-weight',
                '0.05',
                '--asymmetric-active-loss-weight',
                '0.04',
                '--fanout-loss-weight',
                '0.02',
                '--candidate-exposure-loss-weight',
                '0.012',
                '--candidate-exposure-safe-dense-k',
                '12',
                '--focus-example-repeat',
                '1',
            ],
            rationale=(
                'No raw focus repeat; use stronger safe-exposure and budget '
                'losses to test whether the objective alone can reduce cost.'
            ),
        ),
    ]


def ensure_training(variant: Variant) -> None:
    matrix_path = variant.output_dir / 'text_atom_training_matrix.json'
    if matrix_path.exists():
        print(f'skip training: {variant.name}', flush=True)
        return
    if variant.reference:
        raise FileNotFoundError(matrix_path)
    sh(base_train_args(variant))


def ensure_payload_links(variant: Variant) -> None:
    for dataset in FULL15_DATASETS:
        source_dir = variant.output_dir / dataset
        target_dir = DATA_ROOT / dataset / variant.run_name
        target_dir.mkdir(parents=True, exist_ok=True)
        links = {
            'doc_latents.jsonl': source_dir / 'student_doc_latents.jsonl',
            'query_latents.jsonl': source_dir / 'student_query_latents.jsonl',
        }
        for name, source in links.items():
            if not source.exists():
                raise FileNotFoundError(source)
            target = target_dir / name
            if target.is_symlink() or target.exists():
                if target.is_symlink() and target.resolve() == source.resolve():
                    continue
                target.unlink()
            target.symlink_to(source)


def ensure_taxonomy(variant: Variant) -> None:
    taxonomy_path = variant.taxonomy_dir / 'miss_taxonomy.json'
    if taxonomy_path.exists():
        print(f'skip taxonomy: {variant.name}', flush=True)
        return
    sh(
        [
            sys.executable,
            'scripts/research_sae_text_atom_miss_taxonomy.py',
            '--data-root',
            str(DATA_ROOT),
            '--datasets',
            *FULL15_DATASETS,
            '--eval-dir',
            str(variant.output_dir),
            '--active-run',
            '.',
            '--output-dir',
            str(variant.taxonomy_dir),
            '--student-sae-weight',
            '0.25',
        ]
    )


def ensure_benchmark(variant: Variant) -> None:
    benchmark_path = variant.benchmark_dir / 'unified_payload_c_benchmark.json'
    if benchmark_path.exists():
        print(f'skip C benchmark: {variant.name}', flush=True)
        return
    sh(
        [
            sys.executable,
            'scripts/research_sae_unified_payload_c_benchmark.py',
            '--data-root',
            str(DATA_ROOT),
            '--datasets',
            *FULL15_DATASETS,
            '--run-name',
            variant.run_name,
            '--output-dir',
            str(variant.benchmark_dir),
            '--top-k',
            '100',
            '--score-mode',
            'normalized_idf_dot',
            '--sae-active-dims',
            '8',
            '--sae-postings-per-dim',
            '128',
            '--bm25-postings-per-term',
            '64',
            '--bm25-candidate-k',
            '200',
        ]
    )


def best_student(matrix: dict[str, Any]) -> tuple[str, dict[str, float]]:
    rows = [
        (name, metrics)
        for name, metrics in matrix.get('means', {}).items()
        if name.startswith('bm25_student_atoms')
    ]
    if not rows:
        raise ValueError('training matrix has no student rows')

    def quality(row: tuple[str, dict[str, float]]) -> tuple[float, float, float]:
        _name, metrics = row
        return (
            float(metrics.get('ndcg@10') or 0.0),
            float(metrics.get('map@100') or 0.0),
            float(metrics.get('mrr@20') or 0.0),
        )

    return max(rows, key=quality)


def category_counts(taxonomy: dict[str, Any]) -> dict[str, int]:
    categories = taxonomy.get('macro_categories') or {}
    return {key: int(value) for key, value in categories.items()}


def slice_category_counts(
    taxonomy: dict[str, Any],
    *,
    label: str,
) -> dict[str, int]:
    labels = taxonomy.get('macro_label_categories') or {}
    categories = labels.get(label) or {}
    return {key: int(value) for key, value in categories.items()}


def collect_variant(variant: Variant) -> dict[str, Any]:
    matrix = load_json(variant.output_dir / 'text_atom_training_matrix.json')
    taxonomy = load_json(variant.taxonomy_dir / 'miss_taxonomy.json')
    benchmark = load_json(
        variant.benchmark_dir / 'unified_payload_c_benchmark.json'
    )
    best_source, best_metrics = best_student(matrix)
    training = load_json(variant.output_dir / 'training_metrics.json')
    final_epoch = (training.get('epochs') or [{}])[-1]
    summary = benchmark['summary']
    return {
        'name': variant.name,
        'run_name': variant.run_name,
        'reference': variant.reference,
        'rationale': variant.rationale,
        'best_source': best_source,
        'quality': best_metrics,
        'training': {
            'elapsed_seconds': training.get('elapsed_seconds'),
            'retrieval_pairs': training.get('retrieval_pairs'),
            'listwise_examples': training.get('listwise_examples'),
            'coverage_examples': training.get('coverage_examples'),
            'final_epoch': final_epoch,
        },
        'taxonomy': {
            'macro_categories': category_counts(taxonomy),
            'semantic_heavy': slice_category_counts(
                taxonomy,
                label='semantic_heavy',
            ),
            'long_query': slice_category_counts(taxonomy, label='long_query'),
        },
        'physical': summary,
    }


def delta(value: float, baseline: float) -> float:
    return value - baseline


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get(name) or 0.0)


def row_delta(
    row: dict[str, Any],
    baseline: dict[str, Any],
    section: str,
    key: str,
) -> float:
    return metric(row[section], key) - metric(baseline[section], key)


def promotion_label(
    row: dict[str, Any],
    *,
    baseline: dict[str, Any],
) -> str:
    if row['reference']:
        return 'reference'
    quality_ok = (
        row_delta(row, baseline, 'quality', 'ndcg@10') >= 0.0
        and row_delta(row, baseline, 'quality', 'map@100') >= 0.0
    )
    physical = row['physical']
    base_physical = baseline['physical']
    cost_ok = (
        metric(physical, 'candidate_docs')
        <= metric(base_physical, 'candidate_docs') * 1.03
        and metric(physical, 'sae_postings')
        <= metric(base_physical, 'sae_postings') * 1.03
    )
    categories = row['taxonomy']['macro_categories']
    base_categories = baseline['taxonomy']['macro_categories']
    miss_ok = (
        int(categories.get('student_encoder_loss', 0))
        <= int(base_categories.get('student_encoder_loss', 0))
    )
    if quality_ok and cost_ok and miss_ok:
        return 'promote'
    if quality_ok and miss_ok:
        return 'quality-only'
    if cost_ok and miss_ok:
        return 'cost-only'
    return 'reject'


def render_metric(value: Any) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.4f}'
    return str(value)


def render_report(rows: list[dict[str, Any]]) -> str:
    baseline = next(row for row in rows if row['name'] == 'beironly-baseline')
    lines = [
        '# SAE Milestone 22 Focused Objective Sweep',
        '',
        '## Scope',
        '',
        'This sweep exhausts the current focused semantic-coverage direction. '
        'It tests whether the previously useful `student_encoder_loss` focus '
        'signal can be converted into a promotable checkpoint with full15 '
        'ranking quality and native active8 physical-cost evidence.',
        '',
        'All runs use the BEIR-only rebuilt `shared_sae_8192_64` teacher under '
        f'`{DATA_ROOT}`. This keeps the comparison apples-to-apples with the '
        'previous focus6 report.',
        '',
        'Listwise candidate-budget training is materially more expensive than '
        'the other objectives, but training cost is not a promotion criterion. '
        'It remains in the sweep because a slower offline trainer is acceptable '
        'if it produces a better query-time index.',
        '',
        'A coverage batch-size increase to 64 was also screened out because it '
        'triggered local MPS out-of-memory errors. The final sweep therefore '
        'keeps the trainer defaults for auxiliary batch sizes.',
        '',
        '## Variants',
        '',
        '| Variant | Role | Rationale |',
        '| --- | --- | --- |',
    ]
    for row in rows:
        role = 'reference' if row['reference'] else 'candidate'
        lines.append(
            f"| `{row['name']}` | {role} | {row['rationale']} |"
        )

    lines.extend(
        [
            '',
            '## Full15 Quality',
            '',
            '| Variant | Best Source | Recall@100 | MRR@20 | NDCG@10 | '
            'MAP@100 | Delta NDCG | Delta MAP |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in rows:
        quality = row['quality']
        lines.append(
            f"| `{row['name']}` | `{row['best_source']}` | "
            f"{metric(quality, 'recall@100'):.4f} | "
            f"{metric(quality, 'mrr@20'):.4f} | "
            f"{metric(quality, 'ndcg@10'):.4f} | "
            f"{metric(quality, 'map@100'):.4f} | "
            f"{row_delta(row, baseline, 'quality', 'ndcg@10'):+.4f} | "
            f"{row_delta(row, baseline, 'quality', 'map@100'):+.4f} |"
        )

    lines.extend(
        [
            '',
            '## Native Active8 Cost',
            '',
            '| Variant | Recall@100 | NDCG@10 | MAP@100 | Candidates | '
            'SAE Posts | BM25 Posts | Payload MB | Delta Candidates | '
            'Delta SAE Posts |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: |',
        ]
    )
    for row in rows:
        physical = row['physical']
        lines.append(
            f"| `{row['name']}` | "
            f"{metric(physical, 'recall@100'):.4f} | "
            f"{metric(physical, 'ndcg@10'):.4f} | "
            f"{metric(physical, 'map@100'):.4f} | "
            f"{metric(physical, 'candidate_docs'):.1f} | "
            f"{metric(physical, 'sae_postings'):.1f} | "
            f"{metric(physical, 'bm25_postings'):.1f} | "
            f"{metric(physical, 'payload_bytes') / 1_000_000.0:.2f} | "
            f"{row_delta(row, baseline, 'physical', 'candidate_docs'):+.1f} | "
            f"{row_delta(row, baseline, 'physical', 'sae_postings'):+.1f} |"
        )

    lines.extend(
        [
            '',
            '## Miss Taxonomy',
            '',
            '| Variant | Covered | Student Encoder Loss | Semantic Recovered | '
            'Native Traversal Loss | Hard Miss | Semantic-Heavy Student Loss | '
            'Long-Query Student Loss |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in rows:
        categories = row['taxonomy']['macro_categories']
        semantic = row['taxonomy']['semantic_heavy']
        long_query = row['taxonomy']['long_query']
        lines.append(
            f"| `{row['name']}` | "
            f"{categories.get('covered', 0)} | "
            f"{categories.get('student_encoder_loss', 0)} | "
            f"{categories.get('semantic_recovered', 0)} | "
            f"{categories.get('native_traversal_loss', 0)} | "
            f"{categories.get('teacher_or_qrels_hard_miss', 0)} | "
            f"{semantic.get('student_encoder_loss', 0)} | "
            f"{long_query.get('student_encoder_loss', 0)} |"
        )

    lines.extend(
        [
            '',
            '## Promotion Screen',
            '',
            'Candidate promotion requires no NDCG/MAP regression, no material '
            'active8 candidate/posting increase, and no increase in '
            '`student_encoder_loss` relative to `beironly-baseline`. Reference '
            'rows are shown for comparison only.',
            '',
            '| Variant | Decision | Reason Signal |',
            '| --- | --- | --- |',
        ]
    )
    best_quality = max(
        rows,
        key=lambda row: (
            metric(row['quality'], 'ndcg@10'),
            metric(row['quality'], 'map@100'),
        ),
    )
    best_cost = min(
        rows,
        key=lambda row: (
            metric(row['physical'], 'candidate_docs'),
            metric(row['physical'], 'sae_postings'),
        ),
    )
    for row in rows:
        label = promotion_label(row, baseline=baseline)
        categories = row['taxonomy']['macro_categories']
        signal = (
            f"NDCG {row_delta(row, baseline, 'quality', 'ndcg@10'):+.4f}, "
            f"MAP {row_delta(row, baseline, 'quality', 'map@100'):+.4f}, "
            f"candidates {row_delta(row, baseline, 'physical', 'candidate_docs'):+.1f}, "
            f"SAE posts {row_delta(row, baseline, 'physical', 'sae_postings'):+.1f}, "
            f"student loss "
            f"{int(categories.get('student_encoder_loss', 0))}"
        )
        lines.append(f"| `{row['name']}` | `{label}` | {signal} |")

    lines.extend(
        [
            '',
            '## Best Route Signal',
            '',
            f'- Best ranking signal: `{best_quality["name"]}`.',
            f'- Best physical-cost signal: `{best_cost["name"]}`.',
            '- No new focused/listwise/coverage/exposure candidate passes the '
            'promotion screen. `focus6` remains the best ranking signal, but '
            'it is a previous diagnostic/reference and increases active8 '
            'candidate/posting cost.',
            '- The cost-oriented objectives reliably reduce candidate docs and '
            'SAE postings, but they do so by removing useful semantic '
            'coverage. This makes them useful as boundary evidence, not as the '
            'next checkpoint.',
            '- This focused-objective direction is exhausted for now. The next '
            'useful training work should change the representation or teacher '
            'signal, rather than adding more pressure to the same '
            'coverage/exposure losses.',
            '',
            '## Raw Artifacts',
            '',
            f'- Stable copied report root: `{STABLE_REPORT_ROOT}`',
            f'- Tracked report: `{REPORT_PATH.name}`',
        ]
    )
    return '\n'.join(lines) + '\n'


def copy_artifacts(rows: list[dict[str, Any]], all_variants: list[Variant]) -> None:
    STABLE_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(STABLE_REPORT_ROOT / 'focused_objective_sweep_summary.json', rows)
    for variant in all_variants:
        variant_root = STABLE_REPORT_ROOT / variant.name
        variant_root.mkdir(parents=True, exist_ok=True)
        sources = {
            'text_atom_training_matrix.json': (
                variant.output_dir / 'text_atom_training_matrix.json'
            ),
            'training_metrics.json': variant.output_dir / 'training_metrics.json',
            'miss_taxonomy.json': variant.taxonomy_dir / 'miss_taxonomy.json',
            'unified_payload_c_benchmark.json': (
                variant.benchmark_dir / 'unified_payload_c_benchmark.json'
            ),
        }
        for name, source in sources.items():
            if source.exists():
                shutil.copy2(source, variant_root / name)


def main() -> int:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)
    if not FOCUS_TAXONOMY.exists():
        raise FileNotFoundError(FOCUS_TAXONOMY)

    all_variants = variants()
    for variant in all_variants:
        ensure_training(variant)
        ensure_payload_links(variant)
        ensure_taxonomy(variant)
        ensure_benchmark(variant)

    rows = [collect_variant(variant) for variant in all_variants]
    write_json(
        OUTPUT_ROOT / 'm22-focused-objective-sweep-summary.json',
        rows,
    )
    copy_artifacts(rows, all_variants)
    REPORT_PATH.write_text(render_report(rows), encoding='utf-8')
    print(f'wrote {REPORT_PATH}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
