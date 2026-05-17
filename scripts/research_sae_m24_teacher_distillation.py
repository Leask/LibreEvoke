#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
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
TEXT_ROOT = REPO_ROOT / 'results/sae/text-atoms'
RESULT_ROOT = REPO_ROOT / 'results/sae/m24-16384-distillation'
STABLE_REPORT_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm24-16384-distillation'
)
REPORT_PATH = REPO_ROOT / 'sae-milestone24-16384-distillation-report.md'

BASELINE_TEXT_DIR = (
    TEXT_ROOT
    / 'full15-shared-dense-budget16-w0p04-token-char'
)
BASELINE_C_DIR = (
    TEXT_ROOT
    / 'full15-shared-dense-budget16-w0p04-unified-payload-c-full15-smoke'
)
FOCUS6_TEXT_DIR = (
    TEXT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-focus6-five-train-'
    'full15-eval'
)
FOCUS6_C_DIR = (
    TEXT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-focus6-active8-c-benchmark'
)
TEACHER_MATRIX_ROOT = REPO_ROOT / 'results/sae/next-training-frontier'


@dataclass(frozen=True)
class DistillRun:
    name: str
    run_name: str
    teacher_run: str
    latent_dims: int
    hidden_dim: int
    optional: bool = False

    @property
    def output_dir(self) -> Path:
        return TEXT_ROOT / self.name

    @property
    def taxonomy_dir(self) -> Path:
        return TEXT_ROOT / f'{self.name}-taxonomy'

    @property
    def benchmark_dir(self) -> Path:
        return TEXT_ROOT / f'{self.name}-active8-c'


def sh(argv: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print('$ ' + ' '.join(argv), flush=True)
    env = os.environ.copy()
    env.setdefault('OMP_NUM_THREADS', '4')
    env.setdefault('VECLIB_MAXIMUM_THREADS', '4')
    env.setdefault('MKL_NUM_THREADS', '4')
    subprocess.run(argv, cwd=cwd, env=env, check=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + '\n',
        encoding='utf-8',
    )


def distill_runs() -> list[DistillRun]:
    return [
        DistillRun(
            name='m24-16384-budget16-w0p04-token-lse',
            run_name='m24_16384_budget16_w0p04_token_lse',
            teacher_run='shared_sae_16384_64',
            latent_dims=16384,
            hidden_dim=256,
        ),
        DistillRun(
            name='m24-12288-budget16-w0p04-token-lse',
            run_name='m24_12288_budget16_w0p04_token_lse',
            teacher_run='shared_sae_12288_64',
            latent_dims=12288,
            hidden_dim=256,
        ),
        DistillRun(
            name='m24-16384-budget16-w0p04-token-lse-h384',
            run_name='m24_16384_budget16_w0p04_token_lse_h384',
            teacher_run='shared_sae_16384_64',
            latent_dims=16384,
            hidden_dim=384,
            optional=True,
        ),
    ]


def required_runs(summary: dict[str, Any] | None = None) -> list[DistillRun]:
    runs = distill_runs()[:2]
    if summary and should_run_h384_retry(summary['runs'][0]):
        runs.append(distill_runs()[2])
    return runs


def ensure_teacher_latents(run: DistillRun) -> None:
    model_path = DATA_ROOT / run.teacher_run / 'model/sae.pt'
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    for dataset in FULL15_DATASETS:
        teacher_dir = DATA_ROOT / dataset / run.teacher_run
        for filename in ['doc_latents.jsonl', 'query_latents.jsonl']:
            path = teacher_dir / filename
            if not path.exists():
                raise FileNotFoundError(path)


def text_train_args(run: DistillRun) -> list[str]:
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
        str(run.output_dir),
        '--teacher-run',
        run.teacher_run,
        '--latent-dims',
        str(run.latent_dims),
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
        str(run.hidden_dim),
        '--encoder-mode',
        'token_lse',
        '--epochs',
        '8',
        '--batch-size',
        '2',
        '--learning-rate',
        '0.002',
        '--support-loss-mode',
        'sampled',
        '--negative-dims',
        '256',
        '--value-loss-weight',
        '8.0',
        '--pos-weight',
        '32.0',
        '--retrieval-loss-weight',
        '0.05',
        '--retrieval-batch-size',
        '4',
        '--max-retrieval-pairs',
        '2000',
        '--dense-teacher-pairs-per-query',
        '5',
        '--dense-teacher-positive-k',
        '10',
        '--dense-teacher-negative-k',
        '100',
        '--candidate-budget-loss-weight',
        '0.04',
        '--candidate-budget-top-dims',
        '16',
        '--coverage-teacher-batch-size',
        '2',
        '--fanout-loss-weight',
        '0.01',
        '--hard-negative-k',
        '100',
        '--student-sae-weight',
        '0.75',
        '--student-sae-weight-grid',
        '0.25',
        '0.5',
        '0.75',
        '1.0',
        '1.5',
        '--device',
        'cpu',
        '--seed',
        '37',
    ]


def ensure_text_training(run: DistillRun) -> None:
    ensure_teacher_latents(run)
    matrix_path = run.output_dir / 'text_atom_training_matrix.json'
    if matrix_path.exists():
        print(f'skip text training: {run.name}', flush=True)
        return
    sh(text_train_args(run))


def ensure_payload_links(run: DistillRun) -> None:
    for dataset in FULL15_DATASETS:
        source_dir = run.output_dir / dataset
        target_dir = DATA_ROOT / dataset / run.run_name
        target_dir.mkdir(parents=True, exist_ok=True)
        links = {
            'doc_latents.jsonl': source_dir / 'student_doc_latents.jsonl',
            'query_latents.jsonl': source_dir / 'student_query_latents.jsonl',
        }
        for filename, source in links.items():
            if not source.exists():
                raise FileNotFoundError(source)
            target = target_dir / filename
            if target.is_symlink() or target.exists():
                if target.is_symlink() and target.resolve() == source.resolve():
                    continue
                target.unlink()
            target.symlink_to(source)


def ensure_taxonomy(run: DistillRun) -> None:
    output = run.taxonomy_dir / 'miss_taxonomy.json'
    if output.exists():
        print(f'skip taxonomy: {run.name}', flush=True)
        return
    sh([
        sys.executable,
        'scripts/research_sae_text_atom_miss_taxonomy.py',
        '--data-root',
        str(DATA_ROOT),
        '--datasets',
        *FULL15_DATASETS,
        '--eval-dir',
        str(run.output_dir),
        '--active-run',
        '.',
        '--output-dir',
        str(run.taxonomy_dir),
        '--student-sae-weight',
        '0.25',
    ])


def ensure_c_benchmark(run: DistillRun) -> None:
    output = run.benchmark_dir / 'unified_payload_c_benchmark.json'
    if output.exists():
        print(f'skip C benchmark: {run.name}', flush=True)
        return
    sh([
        sys.executable,
        'scripts/research_sae_unified_payload_c_benchmark.py',
        '--data-root',
        str(DATA_ROOT),
        '--datasets',
        *FULL15_DATASETS,
        '--run-name',
        run.run_name,
        '--output-dir',
        str(run.benchmark_dir),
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
    ])


def best_student(matrix: dict[str, Any]) -> tuple[str, dict[str, float]]:
    rows = [
        (name, metrics)
        for name, metrics in matrix.get('means', {}).items()
        if name.startswith('bm25_student_atoms')
    ]
    if not rows:
        raise ValueError('missing bm25_student_atoms rows')
    return max(
        rows,
        key=lambda row: (
            float(row[1].get('ndcg@10') or 0.0),
            float(row[1].get('map@100') or 0.0),
            float(row[1].get('mrr@20') or 0.0),
        ),
    )


def reference_summary() -> dict[str, Any]:
    baseline = load_json(BASELINE_TEXT_DIR / 'text_atom_training_matrix.json')
    focus = load_json(FOCUS6_TEXT_DIR / 'text_atom_training_matrix.json')
    baseline_c = load_json(
        BASELINE_C_DIR / 'unified_payload_c_benchmark.json'
    )
    focus_c = load_json(FOCUS6_C_DIR / 'unified_payload_c_benchmark.json')
    baseline_source, baseline_quality = best_student(baseline)
    focus_source, focus_quality = best_student(focus)
    return {
        'baseline_budget16': {
            'best_source': baseline_source,
            'quality': baseline_quality,
            'active8': baseline_c['summary'],
        },
        'focus6': {
            'best_source': focus_source,
            'quality': focus_quality,
            'active8': focus_c['summary'],
        },
    }


def teacher_summary(teacher_run: str, latent_dims: int) -> dict[str, Any]:
    name = 'latent-vocab-16384' if latent_dims == 16384 else 'latent-vocab-12288'
    matrix_path = (
        TEACHER_MATRIX_ROOT
        / name
        / 'bm25-sae-matrix'
        / 'bm25_vs_sae_matrix.json'
    )
    c_path = (
        TEACHER_MATRIX_ROOT
        / name
        / 'active8-c'
        / 'unified_payload_c_benchmark.json'
    )
    matrix = load_json(matrix_path)
    c_bench = load_json(c_path)
    accuracy = matrix['summary']['accuracy']['bm25_sae']
    return {
        'teacher_run': teacher_run,
        'latent_dims': latent_dims,
        'quality': {
            'recall@20': accuracy['recall_at_20'],
            'recall@100': accuracy['recall_at_100'],
            'mrr@20': accuracy['mrr_at_20'],
            'ndcg@10': accuracy['ndcg_at_10'],
            'map@100': accuracy['map_at_100'],
        },
        'active8': c_bench['summary'],
    }


def run_summary(run: DistillRun) -> dict[str, Any]:
    matrix = load_json(run.output_dir / 'text_atom_training_matrix.json')
    taxonomy = load_json(run.taxonomy_dir / 'miss_taxonomy.json')
    c_bench = load_json(run.benchmark_dir / 'unified_payload_c_benchmark.json')
    best_source, quality = best_student(matrix)
    return {
        'name': run.name,
        'run_name': run.run_name,
        'teacher_run': run.teacher_run,
        'latent_dims': run.latent_dims,
        'hidden_dim': run.hidden_dim,
        'optional': run.optional,
        'best_source': best_source,
        'quality': quality,
        'active8': c_bench['summary'],
        'taxonomy': taxonomy.get('macro_categories') or {},
        'training': matrix.get('training') or {},
    }


def metric(row: dict[str, Any], section: str, key: str) -> float:
    return float(row[section].get(key) or 0.0)


def delta(row: dict[str, Any], base: dict[str, Any], section: str, key: str) -> float:
    return metric(row, section, key) - metric(base, section, key)


def promotion_decision(row: dict[str, Any], base: dict[str, Any]) -> str:
    ndcg_delta = delta(row, base, 'quality', 'ndcg@10')
    map_delta = delta(row, base, 'quality', 'map@100')
    recall_delta = delta(row, base, 'quality', 'recall@100')
    candidates_delta = delta(row, base, 'active8', 'candidate_docs')
    postings_delta = delta(row, base, 'active8', 'sae_postings')
    quality_margin = ndcg_delta + map_delta + max(0.0, recall_delta)
    quality_ok = ndcg_delta >= 0.0 and map_delta >= 0.0
    recall_ok = recall_delta >= -0.003
    cost_ok = candidates_delta <= 0.0 or postings_delta <= 0.0
    quality_offsets_cost = quality_margin >= 0.01
    if quality_ok and recall_ok and (cost_ok or quality_offsets_cost):
        return 'promote'
    if quality_ok and recall_ok:
        return 'quality-only'
    if cost_ok:
        return 'cost-only'
    return 'reject'


def teacher_gap(row: dict[str, Any], teacher: dict[str, Any], key: str) -> float:
    return metric(teacher, 'quality', key) - metric(row, 'quality', key)


def strong_pass(row: dict[str, Any], base: dict[str, Any], teacher: dict[str, Any]) -> bool:
    return (
        promotion_decision(row, base) == 'promote'
        and teacher_gap(row, teacher, 'recall@100') <= 0.02
        and delta(row, base, 'quality', 'ndcg@10') >= 0.0
        and delta(row, base, 'quality', 'map@100') >= 0.0
    )


def loss_mean(epochs: list[dict[str, Any]], key: str, start: int, end: int) -> float:
    rows = epochs[start:end]
    values = [float(row.get(key) or 0.0) for row in rows]
    return sum(values) / max(1, len(values))


def should_run_h384_retry(primary: dict[str, Any]) -> bool:
    training = primary.get('training') or {}
    epochs = training.get('epochs') or []
    if len(epochs) < 6:
        return False
    prev_loss = loss_mean(epochs, 'loss', -4, -2)
    last_loss = loss_mean(epochs, 'loss', -2, len(epochs))
    final = epochs[-1]
    still_improving = last_loss < prev_loss * 0.95
    high_support = float(final.get('support_loss') or 0.0) > 0.30
    high_budget = float(final.get('candidate_budget_loss') or 0.0) > 1.0
    return still_improving and (high_support or high_budget)


def render_table_row(
    *,
    name: str,
    row: dict[str, Any],
    base: dict[str, Any],
    teacher: dict[str, Any],
) -> str:
    quality = row['quality']
    active = row['active8']
    return (
        f"| `{name}` | `{row.get('best_source', 'bm25_sae')}` | "
        f"{quality['recall@100']:.4f} | {quality['mrr@20']:.4f} | "
        f"{quality['ndcg@10']:.4f} | {quality['map@100']:.4f} | "
        f"{delta(row, base, 'quality', 'recall@100'):+.4f} | "
        f"{delta(row, base, 'quality', 'ndcg@10'):+.4f} | "
        f"{delta(row, base, 'quality', 'map@100'):+.4f} | "
        f"{teacher_gap(row, teacher, 'recall@100'):.4f} | "
        f"{active['recall@100']:.4f} | {active['candidate_docs']:.1f} | "
        f"{active['sae_postings']:.1f} | {active['payload_bytes'] / 1_000_000.0:.2f} | "
        f"`{promotion_decision(row, base)}` |"
    )


def render_report(summary: dict[str, Any]) -> str:
    refs = summary['references']
    base = refs['baseline_budget16']
    focus = refs['focus6']
    teacher16384 = summary['teachers']['shared_sae_16384_64']
    runs = summary['runs']
    promoted = [
        row for row in runs if promotion_decision(row, base) == 'promote'
    ]
    strongest = [row for row in runs if strong_pass(row, base, teacher16384)]
    best = max(
        runs,
        key=lambda row: (
            float(row['quality'].get('ndcg@10') or 0.0),
            float(row['quality'].get('map@100') or 0.0),
            float(row['quality'].get('mrr@20') or 0.0),
        ),
    )
    if promoted:
        decision = (
            'M24 promotes the 16384/12288 distillation line. Continue with '
            'runtime-query UBMX SQL after preserving this checkpoint.'
        )
    else:
        decision = (
            'M24 does not promote the larger-teacher student line. Freeze '
            '12288/16384 text-student loss tuning and move to read-only '
            'engineering with the teacher/read-only payload path.'
        )

    lines = [
        '# SAE Milestone 24 16384 Teacher Distillation Report',
        '',
        '## Scope',
        '',
        'This milestone tests whether the stronger 12288/16384 SAE teachers '
        'can produce a better direct text-to-atoms student. It intentionally '
        'does not add SQL/API productization or mutable index work.',
        '',
        'The planned MPS path was attempted first, but the 16384 output head '
        'stalled in Metal tensor copy/sync and saturated swap before the first '
        'epoch completed. CPU dense support was also too memory-heavy for a '
        'complete full15 run. The final reproducible runs therefore use CPU '
        'sampled support loss and explicitly small support/retrieval/coverage '
        'batches with the same teacher, retrieval, and candidate-budget '
        'objectives.',
        '',
        '## Reference Rows',
        '',
        '| Reference | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Active8 Recall@100 | Candidates | SAE Posts | Payload MB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        render_reference_row('baseline_budget16', base),
        render_reference_row('focus6', focus),
        render_reference_row('teacher_16384', teacher16384),
        '',
        '## Distillation Runs',
        '',
        '| Run | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Delta Recall vs baseline | Delta NDCG | Delta MAP | '
        'Recall Gap To 16384 Teacher | Active8 Recall@100 | Candidates | '
        'SAE Posts | Payload MB | Decision |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in runs:
        teacher = summary['teachers'][row['teacher_run']]
        lines.append(
            render_table_row(
                name=row['name'],
                row=row,
                base=base,
                teacher=teacher,
            )
        )

    lines.extend([
        '',
        '## Decision',
        '',
        f'- Best M24 row by ranking quality: `{best["name"]}`.',
        f'- Promoted rows: `{", ".join(row["name"] for row in promoted) or "none"}`.',
        f'- Strong-pass rows: `{", ".join(row["name"] for row in strongest) or "none"}`.',
        f'- Decision: {decision}',
        '',
        '## Retry Gate',
        '',
        f'- h384 retry required by primary loss slope: `{summary["h384_retry_required"]}`.',
        f'- h384 retry executed: `{summary["h384_retry_executed"]}`.',
        '',
        '## Artifacts',
        '',
        f'- Stable report root: `{STABLE_REPORT_ROOT}`',
        f'- Tracked report: `{REPORT_PATH.name}`',
        f'- Data root: `{DATA_ROOT}`',
    ])
    return '\n'.join(lines) + '\n'


def render_reference_row(name: str, row: dict[str, Any]) -> str:
    quality = row['quality']
    active = row['active8']
    return (
        f"| `{name}` | `{row.get('best_source', 'bm25_sae')}` | "
        f"{quality['recall@100']:.4f} | {quality['mrr@20']:.4f} | "
        f"{quality['ndcg@10']:.4f} | {quality['map@100']:.4f} | "
        f"{active['recall@100']:.4f} | {active['candidate_docs']:.1f} | "
        f"{active['sae_postings']:.1f} | "
        f"{active['payload_bytes'] / 1_000_000.0:.2f} |"
    )


def copy_artifacts(summary: dict[str, Any]) -> None:
    STABLE_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(STABLE_REPORT_ROOT / 'summary.json', summary)
    for row in summary['runs']:
        run = next(item for item in distill_runs() if item.name == row['name'])
        dst = STABLE_REPORT_ROOT / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for source in [
            run.output_dir / 'text_atom_training_matrix.json',
            run.output_dir / 'training_metrics.json',
            run.taxonomy_dir / 'miss_taxonomy.json',
            run.benchmark_dir / 'unified_payload_c_benchmark.json',
        ]:
            if source.exists():
                shutil.copy2(source, dst / source.name)


def execute_run(run: DistillRun) -> None:
    ensure_text_training(run)
    ensure_payload_links(run)
    ensure_taxonomy(run)
    ensure_c_benchmark(run)


def main() -> int:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)

    base_runs = distill_runs()[:2]
    for run in base_runs:
        execute_run(run)

    base_summary = {
        'runs': [run_summary(run) for run in base_runs],
    }
    h384_needed = should_run_h384_retry(base_summary['runs'][0])
    executed_runs = list(base_runs)
    if h384_needed:
        retry = distill_runs()[2]
        execute_run(retry)
        executed_runs.append(retry)

    summary = {
        'references': reference_summary(),
        'teachers': {
            'shared_sae_12288_64': teacher_summary('shared_sae_12288_64', 12288),
            'shared_sae_16384_64': teacher_summary('shared_sae_16384_64', 16384),
        },
        'runs': [run_summary(run) for run in executed_runs],
        'h384_retry_required': h384_needed,
        'h384_retry_executed': h384_needed,
        'config': {
            'data_root': str(DATA_ROOT),
            'datasets': FULL15_DATASETS,
            'train_datasets': TRAIN_DATASETS,
            'student_query_active_dims': 96,
            'student_doc_active_dims': 128,
            'candidate_budget_top_dims': 16,
            'candidate_budget_loss_weight': 0.04,
            'device': 'cpu',
            'support_loss_mode': 'sampled',
            'negative_dims': 256,
            'batch_size': 2,
            'retrieval_batch_size': 4,
            'coverage_teacher_batch_size': 2,
            'omp_num_threads': 4,
        },
    }
    write_json(RESULT_ROOT / 'm24_16384_distillation_summary.json', summary)
    copy_artifacts(summary)
    REPORT_PATH.write_text(render_report(summary), encoding='utf-8')
    print(f'wrote {REPORT_PATH}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
