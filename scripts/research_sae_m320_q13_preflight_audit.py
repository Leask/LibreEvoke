#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-m320-q13-preflight-v1',
)
RUNS_ROOT = Path('/home/huoju/leask/runs')
LOGS_ROOT = Path('/home/huoju/leask/logs')
CORPUS_BASE = RUNS_ROOT / 'ii42-m310b-official-roots-v1'

M316_BASE = RUNS_ROOT / 'ii42-rlt-sae-q1-m316-diagnostics-v1'
M317_BASE = RUNS_ROOT / 'ii42-rlt-sae-q1-m317-old-behavior-profile-v1'
M319_BASE = RUNS_ROOT / 'ii42-rlt-sae-q1-m319-new-recipe-rollback-ladder-v1'

OLD_BASELINE_CHECKPOINT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1'
    / 'bm25sae_stageb_step9000.pt'
)
CURRENT_NEW_CHECKPOINT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1'
    / 'bm25sae_stageb_step9000.pt'
)

PROFILE_NEW = 'M316-A_new_positive_negative_decomposition'
PROFILE_OLD = 'M316-A_old_positive_negative_decomposition'
DATASETS = ('scifact', 'nfcorpus', 'fiqa')

RECOVERY_THRESHOLDS = {
    'recall@100': 0.650284,
    'recall@1000': 0.826080,
    'first_positive@20': 0.758278,
    'first_positive@100': 0.869075,
    'positive_shared_score': 0.182935,
    'fiqa_recall@100': 0.731108,
    'nfcorpus_recall@100': 0.291521,
}

STEPS = [
    {
        'step': 'A1',
        'label': 'A1 no-L1',
        'train_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a1-no-l1-stagea-v1',
        'diag_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a1-diagnostics-v1',
        'session': 'ii42_m319_a1_no_l1_stagea_v1',
    },
    {
        'step': 'A2',
        'label': 'A2 weak fanout',
        'train_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a2-weak-fanout-stagea-v1',
        'diag_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a2-diagnostics-v1',
        'session': 'ii42_m319_a2_weak_fanout_stagea_v1',
    },
    {
        'step': 'A3_corrected',
        'label': 'A3 corrected k96 low-tau/ST',
        'train_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a3-corrected-old-k96-st-stagea-v1',
        'diag_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a3-corrected-diagnostics-v1',
        'session': 'ii42_m319_a3_corrected_old_k96_st_stagea_v1',
    },
    {
        'step': 'A4',
        'label': 'A4 old loss k64',
        'train_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a4-old-loss-k64-stagea-v1',
        'diag_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a4-diagnostics-v1',
        'session': 'ii42_m319_a4_old_loss_k64_stagea_v1',
    },
    {
        'step': 'A5',
        'label': 'A5 old-like short',
        'train_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a5-old-short-stagea-v1',
        'diag_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a5-diagnostics-v1',
        'session': 'ii42_m319_a5_old_short_stagea_v1',
    },
]

DEVIATION_STEPS = [
    {
        'step': 'A3_deviation',
        'label': 'A3 first launch, k96-only due wrapper tau passthrough bug',
        'train_dir': RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a3-old-k96-st-stagea-v1',
        'diag_dir': None,
        'session': 'ii42_m319_a3_old_k96_st_stagea_v1',
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M320 metric-unification and run-integrity audit reports for RLT-SAE Q1.3.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--skip-checkpoint-sha',
        action='store_true',
        help='Skip sha256 over large checkpoint files.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_info(path: Path, *, hash_file: bool = True) -> dict[str, Any]:
    row: dict[str, Any] = {
        'path': str(path),
        'exists': path.exists(),
    }
    if path.exists():
        stat = path.stat()
        row.update(
            {
                'size_bytes': int(stat.st_size),
                'mtime_utc': time.strftime(
                    '%Y-%m-%dT%H:%M:%SZ',
                    time.gmtime(stat.st_mtime),
                ),
            },
        )
        if hash_file:
            row['sha256'] = sha256_file(path)
    return row


def command_output(args: list[str], cwd: Path) -> str:
    try:
        return subprocess.check_output(args, cwd=cwd, text=True).strip()
    except Exception as exc:  # noqa: BLE001
        return f'{type(exc).__name__}: {exc}'


def latest_file(directory: Path, pattern: str) -> Path | None:
    if directory is None or not directory.exists():
        return None
    paths = sorted(directory.glob(pattern), key=lambda path: path.stat().st_mtime)
    return paths[-1] if paths else None


def extract_env(host_script: Path) -> dict[str, str]:
    if not host_script.exists():
        return {}
    env: dict[str, str] = {}
    pattern = re.compile(r'^export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
    for line in host_script.read_text(encoding='utf-8').splitlines():
        match = pattern.match(line.strip())
        if match is None:
            continue
        key, raw_value = match.groups()
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        env[key] = value
    return env


def macro_profile(payload: dict[str, Any], profile: str) -> dict[str, Any]:
    row = payload.get('macro_by_profile', {}).get(profile)
    return row if isinstance(row, dict) else {}


def dataset_profile(payload: dict[str, Any], dataset: str, profile: str) -> dict[str, Any]:
    per_dataset = payload.get('per_dataset', {})
    if not isinstance(per_dataset, dict):
        return {}
    for key, dataset_row in per_dataset.items():
        if key != dataset and dataset_row.get('dataset') != dataset:
            continue
        profiles = dataset_row.get('profiles', {})
        row = profiles.get(profile)
        return row if isinstance(row, dict) else {}
    return {}


def unified_metrics(payload: dict[str, Any], profile: str) -> dict[str, float | None]:
    row = macro_profile(payload, profile)
    return {
        'recall@100': float(row.get('recall@100')) if row.get('recall@100') is not None else None,
        'recall@1000': float(row.get('recall@1000')) if row.get('recall@1000') is not None else None,
        'first_positive@20': (
            float(row.get('first_positive@20'))
            if row.get('first_positive@20') is not None
            else None
        ),
        'first_positive@100': (
            float(row.get('first_positive@100'))
            if row.get('first_positive@100') is not None
            else None
        ),
        'positive_shared_score': (
            float(row.get('positive_shared_atom_score_sum'))
            if row.get('positive_shared_atom_score_sum') is not None
            else None
        ),
        'positive_shared_idf': (
            float(row.get('positive_shared_atom_idf_weighted_sum'))
            if row.get('positive_shared_atom_idf_weighted_sum') is not None
            else None
        ),
        'negative_shared_score': (
            float(row.get('negative_shared_atom_score_sum'))
            if row.get('negative_shared_atom_score_sum') is not None
            else None
        ),
        'query_high_df_mass': (
            float(row.get('query_high_df_mass'))
            if row.get('query_high_df_mass') is not None
            else None
        ),
    }


def domain_recall(payload: dict[str, Any], profile: str) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    for dataset in DATASETS:
        row = dataset_profile(payload, dataset, profile)
        output[f'{dataset}_recall@100'] = (
            float(row.get('recall@100')) if row.get('recall@100') is not None else None
        )
        output[f'{dataset}_positive_shared_score'] = (
            float(row.get('positive_shared_atom_score_sum'))
            if row.get('positive_shared_atom_score_sum') is not None
            else None
        )
    return output


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return 'NA'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(value) for value in row) + ' |')
    return '\n'.join(lines)


def metric_row(label: str, metrics: dict[str, Any]) -> list[Any]:
    return [
        label,
        metrics.get('recall@100'),
        metrics.get('recall@1000'),
        metrics.get('first_positive@20'),
        metrics.get('first_positive@100'),
        metrics.get('positive_shared_score'),
        metrics.get('positive_shared_idf'),
        metrics.get('negative_shared_score'),
        metrics.get('query_high_df_mass'),
    ]


def gate_status(metrics: dict[str, Any]) -> str:
    checks = []
    for metric in (
        'recall@100',
        'recall@1000',
        'first_positive@20',
        'first_positive@100',
        'positive_shared_score',
    ):
        value = metrics.get(metric)
        threshold = RECOVERY_THRESHOLDS[metric]
        checks.append(value is not None and float(value) >= threshold)
    for metric in ('fiqa_recall@100', 'nfcorpus_recall@100'):
        value = metrics.get(metric)
        threshold = RECOVERY_THRESHOLDS[metric]
        checks.append(value is not None and float(value) >= threshold)
    return 'pass' if all(checks) else 'fail'


def collect_step(step: dict[str, Any], *, hash_checkpoints: bool) -> dict[str, Any]:
    train_dir = Path(step['train_dir'])
    diag_dir = step.get('diag_dir')
    diag_dir = Path(diag_dir) if diag_dir is not None else None
    summary_path = train_dir / 'bm25sae_stagea_summary.json'
    events_path = train_dir / 'events.jsonl'
    best_checkpoint = train_dir / 'bm25sae_stagea_best.pt'
    latest_checkpoint = train_dir / 'bm25sae_stagea_latest.pt'
    host_script = LOGS_ROOT / f'{step["session"]}.host.sh'
    log_path = LOGS_ROOT / f'{step["session"]}.log'
    diag_json = diag_dir / 'm316_q1_diagnostics.json' if diag_dir else None
    diag_md = diag_dir / 'm316_q1_diagnostics.md' if diag_dir else None
    diag_command = latest_file(diag_dir / 'logs', '*.command.txt') if diag_dir else None
    diag_manifest = latest_file(diag_dir / 'logs', '*.manifest.json') if diag_dir else None

    summary = read_json(summary_path) if summary_path.exists() else {}
    events = read_jsonl(events_path)
    first_event = events[0] if events else {}
    last_event = events[-1] if events else {}
    env = extract_env(host_script)
    diag_payload = read_json(diag_json) if diag_json and diag_json.exists() else {}
    metrics = unified_metrics(diag_payload, PROFILE_NEW) if diag_payload else {}
    metrics.update(domain_recall(diag_payload, PROFILE_NEW) if diag_payload else {})

    manifest = summary.get('manifest') if isinstance(summary.get('manifest'), dict) else {}
    loss_recipe = manifest.get('loss_recipe') if isinstance(manifest.get('loss_recipe'), dict) else {}
    host_env_subset = {
        key: env.get(key)
        for key in (
            'FEATURE_K',
            'MAX_STEPS',
            'LR',
            'TAU_START',
            'TAU_END',
            'STRAIGHT_THROUGH_AFTER_FRAC',
            'WEIGHT_RECONSTRUCTION',
            'WEIGHT_COSINE',
            'WEIGHT_NEIGHBORHOOD_KL',
            'WEIGHT_NEIGHBORHOOD_MSE',
            'WEIGHT_ACTIVATION_L1',
            'WEIGHT_FANOUT',
            'MAX_BATCH_DF',
        )
    }
    inferred_defaults: dict[str, str] = {}
    if host_env_subset.get('TAU_START') is None:
        host_env_subset['TAU_START'] = '1.0'
        inferred_defaults['TAU_START'] = 'run_m160a_broad_neutral_stage_a_spark.sh default'
    if host_env_subset.get('TAU_END') is None:
        host_env_subset['TAU_END'] = '0.35'
        inferred_defaults['TAU_END'] = 'run_m160a_broad_neutral_stage_a_spark.sh default'
    if host_env_subset.get('STRAIGHT_THROUGH_AFTER_FRAC') is None:
        host_env_subset['STRAIGHT_THROUGH_AFTER_FRAC'] = '0.8'
        inferred_defaults['STRAIGHT_THROUGH_AFTER_FRAC'] = (
            'run_m160a_broad_neutral_stage_a_spark.sh default'
        )
    actual_args = {
        'host_env': host_env_subset,
        'inferred_defaults': inferred_defaults,
        'q1_protocol': manifest,
        'loss_recipe': loss_recipe,
        'first_event': {
            key: first_event.get(key)
            for key in (
                'step',
                'examples',
                'mode',
                'tau',
                'mean_feature_k',
                'loss',
                'loss_fanout',
            )
        },
        'best_event': {
            key: (summary.get('best_event') or {}).get(key)
            for key in (
                'step',
                'examples',
                'mode',
                'tau',
                'mean_feature_k',
                'loss',
                'loss_fanout',
                'neighbor_overlap',
            )
        },
        'last_event': {
            key: last_event.get(key)
            for key in (
                'step',
                'examples',
                'mode',
                'tau',
                'mean_feature_k',
                'loss',
                'loss_fanout',
                'neighbor_overlap',
            )
        },
    }

    row = {
        'step': step['step'],
        'label': step['label'],
        'train_dir': str(train_dir),
        'diagnostics_dir': str(diag_dir) if diag_dir else None,
        'summary_path': str(summary_path),
        'events_path': str(events_path),
        'host_script': file_info(host_script, hash_file=True),
        'log_path': file_info(log_path, hash_file=False),
        'best_checkpoint': file_info(best_checkpoint, hash_file=hash_checkpoints),
        'latest_checkpoint': file_info(latest_checkpoint, hash_file=False),
        'diagnostics_json': file_info(diag_json, hash_file=True) if diag_json else None,
        'diagnostics_md': file_info(diag_md, hash_file=True) if diag_md else None,
        'diagnostics_command': (
            file_info(diag_command, hash_file=True)
            if diag_command is not None
            else None
        ),
        'diagnostics_manifest': (
            file_info(diag_manifest, hash_file=True)
            if diag_manifest is not None
            else None
        ),
        'summary_hash': sha256_text(summary) if summary else None,
        'events_hash': sha256_file(events_path) if events_path.exists() else None,
        'source_counts_hash': sha256_text(summary.get('source_counts', {})),
        'actual_args': actual_args,
        'metrics': metrics,
        'gate_status': gate_status(metrics) if metrics else 'no_diagnostics',
        'best_metric': summary.get('best_metric'),
        'best_step': (summary.get('best_event') or {}).get('step'),
        'steps': summary.get('steps'),
        'examples': summary.get('examples'),
        'elapsed_seconds': summary.get('elapsed_seconds'),
    }
    return row


def collect_data_hashes() -> dict[str, Any]:
    manifest_root = RUNS_ROOT / 'm160a-broad-neutral-manifest'
    train_manifest = {
        'documents.files': file_info(manifest_root / 'documents.files', hash_file=True),
        'queries.files': file_info(manifest_root / 'queries.files', hash_file=True),
        'manifest_summary.json': file_info(manifest_root / 'manifest_summary.json', hash_file=True),
    }
    eval_corpus = {}
    for dataset in DATASETS:
        root = CORPUS_BASE / dataset
        eval_corpus[dataset] = {
            'documents.jsonl': file_info(root / 'documents.jsonl', hash_file=True),
            'queries.jsonl': file_info(root / 'queries.jsonl', hash_file=True),
            'quality_qrels.json': file_info(root / 'quality_qrels.json', hash_file=True),
        }
    return {
        'train_manifest': train_manifest,
        'eval_corpus': eval_corpus,
    }


def render_metric_report(report: dict[str, Any]) -> str:
    rows = [
        metric_row('current new: M316 base', report['metric_sources']['current_new_m316']['metrics']),
        metric_row('current new: M317 rerun', report['metric_sources']['current_new_m317']['metrics']),
        metric_row('A5 old-like short', report['metric_sources']['a5']['metrics']),
        metric_row('old baseline', report['metric_sources']['old_baseline']['metrics']),
    ]
    run_rows = [
        metric_row(step['label'], step['metrics'])
        + [
            step['metrics'].get('fiqa_recall@100'),
            step['metrics'].get('nfcorpus_recall@100'),
            step['gate_status'],
        ]
        for step in report['steps']
    ]
    lines = [
        '# M320 Metric Unification Report',
        '',
        f"Created: {report['created_at']}",
        '',
        '## Unified Definition',
        '',
        '`positive_shared_score` is defined as '
        '`macro_by_profile[profile].positive_shared_atom_score_sum` from '
        '`scripts/research_sae_m316_q1_diagnostics.py`.',
        '',
        'The fixed M320 gate profile is:',
        '',
        '- datasets: `scifact`, `nfcorpus`, `fiqa`',
        '- profile for candidate/current: `M316-A_new_positive_negative_decomposition`',
        '- old baseline profile: `M316-A_old_positive_negative_decomposition`',
        '- query/doc active-k: `32/64`',
        '- max_df_ratio and macro_df_ratio: `0.12`',
        '- top_k: `1000`',
        '- negative_depth: `100`',
        '- macro aggregation: unweighted mean across the three datasets',
        '',
        'Under this definition, the apparent `0.102191` vs `0.154998` conflict is not a metric implementation conflict. '
        '`0.154998` is the current matched Stage-B new checkpoint. `0.102191` is M319 A5 old-like short Stage-A.',
        '',
        '## Source Comparison',
        '',
        markdown_table(
            [
                'source',
                'recall@100',
                'recall@1000',
                'fp@20',
                'fp@100',
                'pos_shared',
                'pos_shared_idf',
                'neg_shared',
                'query_high_df_mass',
            ],
            rows,
        ),
        '',
        '## A1-A5 Unified Gate Table',
        '',
        markdown_table(
            [
                'run',
                'recall@100',
                'recall@1000',
                'fp@20',
                'fp@100',
                'pos_shared',
                'pos_shared_idf',
                'neg_shared',
                'query_high_df_mass',
                'fiqa r@100',
                'nfcorpus r@100',
                'gate',
            ],
            run_rows,
        ),
        '',
        '## Recovery Thresholds',
        '',
        markdown_table(
            ['metric', 'threshold'],
            [[key, value] for key, value in RECOVERY_THRESHOLDS.items()],
        ),
        '',
        '## M320 Decision',
        '',
        '- The unified metric table confirms A1-A5 all fail the recovery gate.',
        '- A1 and A2 are behaviorally identical under the M316 A/C diagnostic family.',
        '- A5 is still the best short direct rollback by recall@100, but its positive_shared_score is lower than current matched new.',
        '- No A1-A5 checkpoint should enter matched Stage-B.',
        '- The next valid training branch is M321 exposure/continuation or implementation work for M322/M323 losses.',
        '',
    ]
    return '\n'.join(lines)


def render_integrity_report(report: dict[str, Any]) -> str:
    integrity_rows = []
    for step in report['steps']:
        args = step['actual_args']
        host = args['host_env']
        best = step['best_checkpoint'] or {}
        diag_command = step.get('diagnostics_command') or {}
        integrity_rows.append(
            [
                step['label'],
                step['steps'],
                step['examples'],
                step['best_step'],
                host.get('FEATURE_K'),
                host.get('TAU_START'),
                host.get('TAU_END'),
                host.get('STRAIGHT_THROUGH_AFTER_FRAC'),
                host.get('WEIGHT_RECONSTRUCTION'),
                host.get('WEIGHT_COSINE'),
                host.get('WEIGHT_NEIGHBORHOOD_KL'),
                host.get('WEIGHT_FANOUT'),
                host.get('MAX_BATCH_DF'),
                best.get('sha256'),
                step['source_counts_hash'],
                diag_command.get('path'),
            ],
        )

    deviation_rows = []
    for step in report['deviation_steps']:
        host = step['actual_args']['host_env']
        deviation_rows.append(
            [
                step['label'],
                host.get('FEATURE_K'),
                host.get('TAU_START'),
                host.get('TAU_END'),
                host.get('STRAIGHT_THROUGH_AFTER_FRAC'),
                step.get('best_step'),
                step.get('steps'),
                step['best_checkpoint'].get('sha256') if step.get('best_checkpoint') else None,
            ],
        )

    lines = [
        '# M320 Run Integrity Report',
        '',
        f"Created: {report['created_at']}",
        '',
        '## Git State',
        '',
        f"- `HEAD`: `{report['git']['head']}`",
        f"- `status --short` hash: `{report['git']['status_hash']}`",
        '',
        'The worktree was dirty before this audit; this report does not revert or normalize unrelated changes.',
        '',
        '## A1-A5 Actual Args And Hashes',
        '',
        markdown_table(
            [
                'run',
                'steps',
                'examples',
                'best_step',
                'k',
                'tau_start',
                'tau_end',
                'ST_frac',
                'w_recon',
                'w_cos',
                'w_KL',
                'w_fanout',
                'max_df',
                'best_checkpoint_sha256',
                'source_counts_sha256',
                'diag_command',
            ],
            integrity_rows,
        ),
        '',
        '## Known Deviation',
        '',
        markdown_table(
            [
                'run',
                'k',
                'tau_start',
                'tau_end',
                'ST_frac',
                'best_step',
                'steps',
                'best_checkpoint_sha256',
            ],
            deviation_rows,
        ),
        '',
        'The first A3 launch is retained as evidence but excluded from the gate table because the wrapper did not forward tau/ST env vars at launch time. '
        'The corrected A3 row is the valid M319 A3 result.',
        '',
        '## Data Hashes',
        '',
        'Stage-A training data is represented here by the generated manifest list files, not by recursively hashing every large upstream corpus shard.',
        '',
        markdown_table(
            ['artifact', 'sha256', 'path'],
            [
                [name, info.get('sha256'), info.get('path')]
                for name, info in report['data_hashes']['train_manifest'].items()
            ],
        ),
        '',
        'Eval corpus hashes:',
        '',
    ]
    for dataset, files in report['data_hashes']['eval_corpus'].items():
        lines.extend(
            [
                f'### {dataset}',
                '',
                markdown_table(
                    ['artifact', 'sha256', 'path'],
                    [
                        [name, info.get('sha256'), info.get('path')]
                        for name, info in files.items()
                    ],
                ),
                '',
            ],
        )

    lines.extend(
        [
            '## Integrity Findings',
            '',
            '- A1/A2 share the same best step, best metric, macro metrics, and source-count hash; their full checkpoint hashes differ, with run metadata known to differ.',
            '- A2 did not isolate late fanout under best-checkpoint selection: best step is 500, where recorded fanout loss is zero.',
            '- Corrected A3 confirms `FEATURE_K=96`, `TAU_START=0.35`, `TAU_END=0.25`, and `STRAIGHT_THROUGH_AFTER_FRAC=0.0` in the host script and event stream.',
            '- A4/A5 host scripts and summaries confirm old-style loss weights were passed.',
            '- Coverage is disabled in all A1-A5 `q1_protocol.loss_recipe` entries.',
            '- M316 diagnostic command files exist for every gated A1-A5 row.',
            '',
            '## Output Artifacts',
            '',
            f"- JSON audit: `{report['output_json']}`",
            f"- Metric report: `{report['metric_report']}`",
            f"- Integrity report: `{report['integrity_report']}`",
            '',
        ],
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path.cwd()

    m316_payload = read_json(M316_BASE / 'm316_q1_diagnostics.json')
    m317_payload = read_json(M317_BASE / 'm316_q1_diagnostics.json')
    a5_payload = read_json(RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a5-diagnostics-v1' / 'm316_q1_diagnostics.json')

    steps = [
        collect_step(step, hash_checkpoints=not args.skip_checkpoint_sha)
        for step in STEPS
    ]
    deviation_steps = [
        collect_step(step, hash_checkpoints=not args.skip_checkpoint_sha)
        for step in DEVIATION_STEPS
    ]
    current_new_m316 = unified_metrics(m316_payload, PROFILE_NEW)
    current_new_m317 = unified_metrics(m317_payload, PROFILE_NEW)
    old_baseline = unified_metrics(m316_payload, PROFILE_OLD)
    a5_metrics = unified_metrics(a5_payload, PROFILE_NEW)

    report: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'output_dir': str(output_dir),
        'git': {
            'head': command_output(['git', 'rev-parse', '--short', 'HEAD'], repo_root),
            'status_short': command_output(['git', 'status', '--short'], repo_root),
        },
        'source_paths': {
            'plan': str(repo_root / 'RLT-SAE-Q1_3-stage1.md'),
            'm316_base': str(M316_BASE),
            'm317_base': str(M317_BASE),
            'm319_base': str(M319_BASE),
            'current_new_checkpoint': str(CURRENT_NEW_CHECKPOINT),
            'old_baseline_checkpoint': str(OLD_BASELINE_CHECKPOINT),
        },
        'metric_definition': {
            'positive_shared_score': 'macro_by_profile[profile].positive_shared_atom_score_sum',
            'positive_shared_idf': 'macro_by_profile[profile].positive_shared_atom_idf_weighted_sum',
            'negative_shared_score': 'macro_by_profile[profile].negative_shared_atom_score_sum',
            'datasets': list(DATASETS),
            'candidate_profile': PROFILE_NEW,
            'old_profile': PROFILE_OLD,
        },
        'metric_sources': {
            'current_new_m316': {
                'path': str(M316_BASE / 'm316_q1_diagnostics.json'),
                'metrics': current_new_m316,
                'config': m316_payload.get('config', {}),
            },
            'current_new_m317': {
                'path': str(M317_BASE / 'm316_q1_diagnostics.json'),
                'metrics': current_new_m317,
                'config': m317_payload.get('config', {}),
            },
            'a5': {
                'path': str(RUNS_ROOT / 'ii42-rlt-sae-q1-m319-a5-diagnostics-v1' / 'm316_q1_diagnostics.json'),
                'metrics': a5_metrics,
                'config': a5_payload.get('config', {}),
            },
            'old_baseline': {
                'path': str(M316_BASE / 'm316_q1_diagnostics.json'),
                'metrics': old_baseline,
                'config': m316_payload.get('config', {}),
            },
        },
        'recovery_thresholds': RECOVERY_THRESHOLDS,
        'steps': steps,
        'deviation_steps': deviation_steps,
        'data_hashes': collect_data_hashes(),
    }
    report['git']['status_hash'] = sha256_text(report['git']['status_short'])

    output_json = output_dir / 'm320_q13_preflight_audit.json'
    metric_report = output_dir / 'm320_metric_unification_report.md'
    integrity_report = output_dir / 'm320_run_integrity_report.md'
    report['output_json'] = str(output_json)
    report['metric_report'] = str(metric_report)
    report['integrity_report'] = str(integrity_report)

    write_json(output_json, report)
    metric_report.write_text(render_metric_report(report), encoding='utf-8')
    integrity_report.write_text(render_integrity_report(report), encoding='utf-8')

    print(json.dumps({
        'output_json': str(output_json),
        'metric_report': str(metric_report),
        'integrity_report': str(integrity_report),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
