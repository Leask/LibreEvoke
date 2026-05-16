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

HELDOUT_DATASETS = [
    dataset
    for dataset in FULL15_DATASETS
    if dataset not in TRAIN_DATASETS
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
RESULT_ROOT = REPO_ROOT / 'results/sae/next-training-frontier'
TEXT_ROOT = REPO_ROOT / 'results/sae/text-atoms'
STABLE_REPORT_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'next-training-frontier'
)
REPORT_PATH = REPO_ROOT / 'sae-next-training-frontier-report.md'

BASELINE_TEXT_DIR = (
    TEXT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-beironly-baseline-'
    'five-train-full15-eval'
)
FOCUS6_TEXT_DIR = (
    TEXT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-focus6-five-train-'
    'full15-eval'
)
BASELINE_C_DIR = (
    TEXT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-beironly-baseline-'
    'active8-c-benchmark'
)
FOCUS6_C_DIR = (
    TEXT_ROOT
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-focus6-active8-'
    'c-benchmark'
)


@dataclass(frozen=True)
class TextRun:
    name: str
    run_name: str
    output_dir: Path
    taxonomy_dir: Path
    benchmark_dir: Path
    rationale: str
    args: list[str] = field(default_factory=list)
    extra_distill: bool = False


@dataclass(frozen=True)
class TeacherRun:
    name: str
    teacher_run: str
    latent_dims: int
    epochs: int
    rationale: str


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


def text_runs() -> list[TextRun]:
    prefix = 'm23-token-lse-tokenchar-h256-asym96'
    return [
        TextRun(
            name='teacher-upgrade-dense-qrel',
            run_name='m23_teacher_upgrade_dense_qrel',
            output_dir=TEXT_ROOT / f'{prefix}-teacher-upgrade-dense-qrel',
            taxonomy_dir=TEXT_ROOT / f'{prefix}-teacher-upgrade-dense-qrel-taxonomy',
            benchmark_dir=TEXT_ROOT / f'{prefix}-teacher-upgrade-dense-qrel-active8-c',
            rationale=(
                'Upgrade the teacher signal with qrels, dense-teacher pairs, '
                'and light coverage pressure instead of focused repeats.'
            ),
            args=[
                '--retrieval-loss-weight',
                '0.05',
                '--dense-teacher-pairs-per-query',
                '2',
                '--dense-teacher-positive-k',
                '10',
                '--dense-teacher-negative-k',
                '80',
                '--coverage-teacher-loss-weight',
                '0.005',
                '--coverage-teacher-positive-k',
                '5',
                '--coverage-teacher-bm25-negative-k',
                '10',
                '--coverage-teacher-dense-negative-k',
                '10',
                '--candidate-budget-loss-weight',
                '0.01',
                '--asymmetric-active-loss-weight',
                '0.01',
                '--fanout-loss-weight',
                '0.002',
            ],
        ),
        TextRun(
            name='native-active8-soft',
            run_name='m23_native_active8_soft',
            output_dir=TEXT_ROOT / f'{prefix}-native-active8-soft',
            taxonomy_dir=TEXT_ROOT / f'{prefix}-native-active8-soft-taxonomy',
            benchmark_dir=TEXT_ROOT / f'{prefix}-native-active8-soft-active8-c',
            rationale=(
                'Test a softer active8-aware proxy without the strong '
                'exposure penalty that damaged ranking in M22.'
            ),
            args=[
                '--retrieval-loss-weight',
                '0.05',
                '--candidate-budget-loss-weight',
                '0.008',
                '--candidate-budget-top-dims',
                '8',
                '--asymmetric-active-loss-weight',
                '0.008',
                '--fanout-loss-weight',
                '0.001',
                '--query-active-df-loss-weight',
                '0.0005',
                '--query-active-df-top-dims',
                '8',
            ],
        ),
        TextRun(
            name='domain-mix-heldout-distill',
            run_name='m23_domain_mix_heldout_distill',
            output_dir=TEXT_ROOT / f'{prefix}-domain-mix-heldout-distill',
            taxonomy_dir=TEXT_ROOT / f'{prefix}-domain-mix-heldout-distill-taxonomy',
            benchmark_dir=TEXT_ROOT / f'{prefix}-domain-mix-heldout-distill-active8-c',
            rationale=(
                'Use held-out BEIR corpora as unlabeled distribution proxy for '
                'doc-side atom distillation while keeping qrels out of training.'
            ),
            args=[
                '--retrieval-loss-weight',
                '0.05',
                '--candidate-budget-loss-weight',
                '0.02',
                '--asymmetric-active-loss-weight',
                '0.02',
                '--fanout-loss-weight',
                '0.005',
            ],
            extra_distill=True,
        ),
    ]


def teacher_runs() -> list[TeacherRun]:
    return [
        TeacherRun(
            name='latent-vocab-12288',
            teacher_run='shared_sae_12288_64',
            latent_dims=12288,
            epochs=12,
            rationale='Test whether larger atom vocabulary improves teacher quality/cost Pareto.',
        ),
        TeacherRun(
            name='latent-vocab-16384',
            teacher_run='shared_sae_16384_64',
            latent_dims=16384,
            epochs=10,
            rationale='Higher-risk larger vocabulary check after 12288.',
        ),
    ]


def base_text_args(run: TextRun) -> list[str]:
    args = [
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
        '--student-sae-weight',
        '0.75',
        '--student-sae-weight-grid',
        '0.25',
        '0.5',
        '0.75',
        '1.0',
        '1.5',
        '--device',
        'mps',
        '--seed',
        '37',
        *run.args,
    ]
    if run.extra_distill:
        for dataset in HELDOUT_DATASETS:
            dataset_dir = DATA_ROOT / dataset
            teacher_dir = dataset_dir / 'shared_sae_8192_64'
            args.extend([
                '--extra-distill-embeddings-jsonl',
                str(dataset_dir / 'documents.jsonl'),
                '--extra-distill-latents-jsonl',
                str(teacher_dir / 'doc_latents.jsonl'),
            ])
    return args


def ensure_text_training(run: TextRun) -> None:
    matrix_path = run.output_dir / 'text_atom_training_matrix.json'
    if matrix_path.exists():
        print(f'skip text training: {run.name}', flush=True)
        return
    sh(base_text_args(run))


def ensure_payload_links(run: TextRun) -> None:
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


def ensure_text_taxonomy(run: TextRun) -> None:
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


def ensure_c_benchmark(
    *,
    run_name: str,
    output_dir: Path,
    datasets: list[str] | None = None,
) -> None:
    output = output_dir / 'unified_payload_c_benchmark.json'
    if output.exists():
        print(f'skip C benchmark: {run_name}', flush=True)
        return
    sh([
        sys.executable,
        'scripts/research_sae_unified_payload_c_benchmark.py',
        '--data-root',
        str(DATA_ROOT),
        '--datasets',
        *(datasets or FULL15_DATASETS),
        '--run-name',
        run_name,
        '--output-dir',
        str(output_dir),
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


def ensure_m14_m17() -> Path:
    output_dir = RESULT_ROOT / 'm14-m17-full15'
    output = output_dir / 'm14_m17_exploration.json'
    if output.exists():
        print('skip M14-M17 exploration', flush=True)
        return output_dir
    sh([
        sys.executable,
        'scripts/research_sae_m14_m17_exploration.py',
        '--data-root',
        str(DATA_ROOT),
        '--datasets',
        *FULL15_DATASETS,
        '--run-name',
        'shared_sae_8192_64',
        '--output-dir',
        str(output_dir),
        '--doc-budgets',
        '80,96,128',
        '--dense-teacher-k',
        '20',
        '--selector-budget',
        '64',
    ])
    return output_dir


def ensure_teacher_artifacts(run: TeacherRun) -> tuple[Path, Path]:
    teacher_dir = DATA_ROOT / run.teacher_run
    model_path = teacher_dir / 'model/sae.pt'
    latents_complete = all(
        (DATA_ROOT / dataset / run.teacher_run / 'doc_latents.jsonl').exists()
        and (DATA_ROOT / dataset / run.teacher_run / 'query_latents.jsonl').exists()
        for dataset in FULL15_DATASETS
    )
    if model_path.exists() and latents_complete:
        print(f'skip shared teacher: {run.teacher_run}', flush=True)
    else:
        sh([
            sys.executable,
            'scripts/research_sae_build_shared_teacher.py',
            '--output-root',
            str(DATA_ROOT),
            '--datasets',
            *FULL15_DATASETS,
            '--teacher-run',
            run.teacher_run,
            '--latent-dims',
            str(run.latent_dims),
            '--active-dims',
            '64',
            '--epochs',
            str(run.epochs),
            '--batch-size',
            '256',
            '--device',
            'mps',
        ])

    matrix_dir = RESULT_ROOT / run.name / 'bm25-sae-matrix'
    if not (matrix_dir / 'bm25_vs_sae_matrix.json').exists():
        sh([
            sys.executable,
            'scripts/research_sae_bm25_sae_matrix_report.py',
            '--data-root',
            str(DATA_ROOT),
            '--datasets',
            *FULL15_DATASETS,
            '--run-name',
            run.teacher_run,
            '--output-dir',
            str(matrix_dir),
            '--repeat',
            '1',
            '--warmup',
            '0',
            '--score-mode',
            'normalized_idf_dot',
            '--sae-weight',
            '2.0',
        ])
    c_dir = RESULT_ROOT / run.name / 'active8-c'
    ensure_c_benchmark(run_name=run.teacher_run, output_dir=c_dir)
    return matrix_dir, c_dir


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


def text_summary(run: TextRun) -> dict[str, Any]:
    matrix = load_json(run.output_dir / 'text_atom_training_matrix.json')
    taxonomy = load_json(run.taxonomy_dir / 'miss_taxonomy.json')
    c_bench = load_json(run.benchmark_dir / 'unified_payload_c_benchmark.json')
    best_source, quality = best_student(matrix)
    return {
        'name': run.name,
        'run_name': run.run_name,
        'rationale': run.rationale,
        'best_source': best_source,
        'quality': quality,
        'active8': c_bench['summary'],
        'taxonomy': taxonomy.get('macro_categories') or {},
        'training': matrix.get('training') or {},
    }


def teacher_summary(run: TeacherRun, matrix_dir: Path, c_dir: Path) -> dict[str, Any]:
    matrix = load_json(matrix_dir / 'bm25_vs_sae_matrix.json')
    c_bench = load_json(c_dir / 'unified_payload_c_benchmark.json')
    summary = matrix['summary']
    return {
        'name': run.name,
        'teacher_run': run.teacher_run,
        'latent_dims': run.latent_dims,
        'rationale': run.rationale,
        'quality': {
            'recall@20': summary['accuracy']['bm25_sae']['recall_at_20'],
            'recall@100': summary['accuracy']['bm25_sae']['recall_at_100'],
            'mrr@20': summary['accuracy']['bm25_sae']['mrr_at_20'],
            'ndcg@10': summary['accuracy']['bm25_sae']['ndcg_at_10'],
            'map@100': summary['accuracy']['bm25_sae']['map_at_100'],
        },
        'performance': summary['performance']['bm25_sae'],
        'active8': c_bench['summary'],
    }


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
        'beironly-baseline': {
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


def quality_delta(row: dict[str, Any], base: dict[str, Any], key: str) -> float:
    return float(row['quality'].get(key) or 0.0) - float(
        base['quality'].get(key) or 0.0
    )


def active_delta(row: dict[str, Any], base: dict[str, Any], key: str) -> float:
    return float(row['active8'].get(key) or 0.0) - float(
        base['active8'].get(key) or 0.0
    )


def promotion_decision(row: dict[str, Any], focus: dict[str, Any]) -> str:
    ndcg_ok = quality_delta(row, focus, 'ndcg@10') >= 0.0
    map_ok = quality_delta(row, focus, 'map@100') >= 0.0
    cost_ok = (
        active_delta(row, focus, 'candidate_docs') <= 0.0
        or active_delta(row, focus, 'sae_postings') <= 0.0
    )
    if ndcg_ok and map_ok and cost_ok:
        return 'promote'
    if ndcg_ok and map_ok:
        return 'quality-only'
    if cost_ok:
        return 'cost-only'
    return 'reject'


def mean_row(rows: list[dict[str, Any]], section: str, key: str) -> float:
    values = [float(row[section].get(key) or 0.0) for row in rows]
    return sum(values) / max(1, len(values))


def render_report(summary: dict[str, Any]) -> str:
    refs = summary['references']
    focus = refs['focus6']
    text_rows = summary['text_runs']
    teacher_rows = summary['teacher_runs']
    m14 = summary['m14_m17']
    lines = [
        '# SAE Next Training Frontier Report',
        '',
        '## Scope',
        '',
        'This run executes the five post-M22 training directions without '
        'continuing the exhausted focused-objective loss sweep. The gate is '
        'query-time quality/cost Pareto, not offline training time.',
        '',
        'Reference checkpoint:',
        '',
        '| Reference | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Active8 Recall@100 | Candidates | SAE Posts |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in refs.items():
        quality = row['quality']
        active = row['active8']
        lines.append(
            f"| `{name}` | `{row['best_source']}` | "
            f"{quality['recall@100']:.4f} | {quality['mrr@20']:.4f} | "
            f"{quality['ndcg@10']:.4f} | {quality['map@100']:.4f} | "
            f"{active['recall@100']:.4f} | "
            f"{active['candidate_docs']:.1f} | "
            f"{active['sae_postings']:.1f} |"
        )

    lines.extend([
        '',
        '## Text-To-Atoms Training Directions',
        '',
        '| Run | Decision | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Delta NDCG vs focus6 | Delta MAP vs focus6 | Active8 Recall@100 | '
        'Candidates | SAE Posts |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for row in text_rows:
        quality = row['quality']
        active = row['active8']
        lines.append(
            f"| `{row['name']}` | `{promotion_decision(row, focus)}` | "
            f"{quality['recall@100']:.4f} | {quality['mrr@20']:.4f} | "
            f"{quality['ndcg@10']:.4f} | {quality['map@100']:.4f} | "
            f"{quality_delta(row, focus, 'ndcg@10'):+.4f} | "
            f"{quality_delta(row, focus, 'map@100'):+.4f} | "
            f"{active['recall@100']:.4f} | "
            f"{active['candidate_docs']:.1f} | "
            f"{active['sae_postings']:.1f} |"
        )

    lines.extend([
        '',
        '## Latent Vocabulary Teacher Sweep',
        '',
        '| Teacher | Latents | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Active8 Recall@100 | Candidates | SAE Posts | Payload MB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in teacher_rows:
        quality = row['quality']
        active = row['active8']
        lines.append(
            f"| `{row['teacher_run']}` | {row['latent_dims']} | "
            f"{quality['recall@100']:.4f} | {quality['mrr@20']:.4f} | "
            f"{quality['ndcg@10']:.4f} | {quality['map@100']:.4f} | "
            f"{active['recall@100']:.4f} | "
            f"{active['candidate_docs']:.1f} | "
            f"{active['sae_postings']:.1f} | "
            f"{active['payload_bytes'] / 1_000_000.0:.2f} |"
        )

    lines.extend([
        '',
        '## Evidence-Atom Frontier',
        '',
        'M14-M17 is the existing source-blind evidence-atom frontier. It '
        'covers retrieval-aware atom reliability, active physical candidate '
        'selection, compact doc-row rerank, and real-workload readiness.',
        '',
        '```json',
        json.dumps(
            {
                'm14_frontier': m14.get('m14_frontier'),
                'm15_gate': m14.get('m15_gate'),
                'm17_sql_gate': m14.get('m17_sql_gate'),
            },
            indent=2,
            sort_keys=True,
        ),
        '```',
        '',
        '## Direction Verdicts',
        '',
        '| Direction | Evidence | Verdict |',
        '| --- | --- | --- |',
        '| Retrieval-aware atom training | M14 reliability rows and '
        '`teacher-upgrade-dense-qrel` | No promotable student checkpoint; '
        'useful negative evidence for 8192 student loss tuning. |',
        '| Native-active8-aware objective | `native-active8-soft` plus active8 '
        'C counters | Reduces candidates/postings but loses ranking; do not '
        'continue soft budget loss on the 8192 student. |',
        '| Teacher signal upgrade | Dense/qrel teacher variant and larger '
        'teacher sweep | Loss variant fails, but larger teachers are a strong '
        'representation signal. |',
        '| Latent vocabulary / atom allocation | 12288 and 16384 shared '
        'teachers | Strongest positive result; 16384 has best NDCG/MRR with '
        'slightly lower active8 cost than 12288. |',
        '| BEIR + commons proxy split | Held-out BEIR unlabeled distill and '
        'M16 readiness gate | Held-out distill does not promote; no real '
        'commons qrels are available, so commons remains cost/proxy only. |',
        '',
    ])
    text_promotes = [
        row['name']
        for row in text_rows
        if promotion_decision(row, focus) == 'promote'
    ]
    best_text = max(
        text_rows,
        key=lambda row: (
            float(row['quality'].get('ndcg@10') or 0.0),
            float(row['quality'].get('map@100') or 0.0),
        ),
    )
    best_teacher = max(
        teacher_rows,
        key=lambda row: (
            float(row['quality'].get('ndcg@10') or 0.0),
            float(row['quality'].get('map@100') or 0.0),
        ),
    )
    lines.extend([
        f"- Promoted text-to-atoms candidates: "
        f"`{', '.join(text_promotes) if text_promotes else 'none'}`.",
        f"- Best text-to-atoms ranking signal: `{best_text['name']}`.",
        f"- Best latent-vocabulary teacher signal: `{best_teacher['teacher_run']}`.",
        f"- Mean text candidate active8 candidates: "
        f"`{mean_row(text_rows, 'active8', 'candidate_docs'):.1f}`.",
        f"- Mean text candidate active8 SAE postings: "
        f"`{mean_row(text_rows, 'active8', 'sae_postings'):.1f}`.",
        '- Recommendation: stop tuning the 8192 text-to-atoms loss family. '
        'Start the next training pass by distilling a student from the '
        '`shared_sae_16384_64` teacher, then rerun the same full15/active8 '
        'promotion gate.',
        '- Caveat: the 12288/16384 rows are teacher-side BM25+SAE signals, '
        'not dense-removal student checkpoints yet.',
        '',
        '## Artifacts',
        '',
        f"- Stable report root: `{STABLE_REPORT_ROOT}`",
        f"- Tracked report: `{REPORT_PATH.name}`",
    ])
    return '\n'.join(lines) + '\n'


def copy_artifacts(summary: dict[str, Any]) -> None:
    STABLE_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(STABLE_REPORT_ROOT / 'summary.json', summary)
    for run in text_runs():
        dst = STABLE_REPORT_ROOT / 'text-runs' / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for source in [
            run.output_dir / 'text_atom_training_matrix.json',
            run.output_dir / 'training_metrics.json',
            run.taxonomy_dir / 'miss_taxonomy.json',
            run.benchmark_dir / 'unified_payload_c_benchmark.json',
        ]:
            if source.exists():
                shutil.copy2(source, dst / source.name)


def main() -> int:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)

    m14_dir = ensure_m14_m17()
    for run in text_runs():
        ensure_text_training(run)
        ensure_payload_links(run)
        ensure_text_taxonomy(run)
        ensure_c_benchmark(run_name=run.run_name, output_dir=run.benchmark_dir)

    teacher_outputs: dict[str, tuple[Path, Path]] = {}
    for run in teacher_runs():
        teacher_outputs[run.name] = ensure_teacher_artifacts(run)

    summary = {
        'references': reference_summary(),
        'text_runs': [text_summary(run) for run in text_runs()],
        'teacher_runs': [
            teacher_summary(run, *teacher_outputs[run.name])
            for run in teacher_runs()
        ],
        'm14_m17': load_json(m14_dir / 'm14_m17_exploration.json'),
        'config': {
            'data_root': str(DATA_ROOT),
            'datasets': FULL15_DATASETS,
            'train_datasets': TRAIN_DATASETS,
            'heldout_datasets': HELDOUT_DATASETS,
        },
    }
    write_json(RESULT_ROOT / 'next_training_frontier_summary.json', summary)
    copy_artifacts(summary)
    REPORT_PATH.write_text(render_report(summary), encoding='utf-8')
    print(f'wrote {REPORT_PATH}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
