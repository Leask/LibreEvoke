#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s48-package-v1'
DEFAULT_RETRIEVER = (
    RUNS_ROOT
    / 'ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1'
    / 'bm25sae_stagea_step4000.pt'
)
DEFAULT_HEAD = (
    RUNS_ROOT
    / 'rankstage-l2-s31-mixed7-hotpotqa-transformer-v1'
    / 'ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z'
    / 'rankstage_l2_atom_transformer_best.pt'
)
DEFAULT_GATE = (
    RUNS_ROOT
    / 'rankstage-l2-s34-s36-ood-closure-v1'
    / 'ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z'
    / 'hidden_gate_scale0p75_checkpoint.pt'
)
DEFAULT_S47 = (
    RUNS_ROOT
    / 'rankstage-l2-s34-s36-ood-closure-v1'
    / 'ii42-rankstage-l2-s47-s44b-hidden-gate-threshold-sweep_20260708T111706Z'
    / 'rankstage_l2_atom_hidden_gate_eval_summary.json'
)
DEFAULT_S47B = (
    RUNS_ROOT
    / 'rankstage-l2-s34-s36-ood-closure-v1'
    / 'ii42-rankstage-l2-s47b-s44b-hidden-gate-q1-threshold-sweep_20260708T112243Z'
    / 'rankstage_l2_atom_hidden_gate_eval_summary.json'
)
DEFAULT_S46A = (
    RUNS_ROOT
    / 'rankstage-l2-s34-s36-ood-closure-v1'
    / 'ii42-rankstage-l2-s46a-s44b-hidden-gate-external-broad_20260708T111119Z'
    / 'rankstage_l2_atom_hidden_gate_eval_summary.json'
)
DEFAULT_S45 = (
    RUNS_ROOT
    / 'rankstage-l2-s34-s36-ood-closure-v1'
    / 'ii42-rankstage-l2-s45-s44b-hidden-gate-q1-closure_20260708T105528Z'
    / 'rankstage_l2_atom_hidden_gate_eval_summary.json'
)
DEFAULT_S57 = (
    RUNS_ROOT
    / 'rankstage-l2-s34-s36-ood-closure-v1'
    / 'ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_20260708T135943Z'
    / 'rankstage_l2_atom_hidden_gate_eval_summary.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a reusable RankStage-L2 atom hidden-gate package manifest.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--package-id', default='rankstage_l2_s48_s44b_hidden_gate_v1')
    parser.add_argument('--retriever-checkpoint', type=Path, default=DEFAULT_RETRIEVER)
    parser.add_argument('--head-checkpoint', type=Path, default=DEFAULT_HEAD)
    parser.add_argument('--gate-checkpoint', type=Path, default=DEFAULT_GATE)
    parser.add_argument('--threshold', type=float, default=0.15)
    parser.add_argument('--conservative-threshold', type=float, default=0.99)
    parser.add_argument('--scale', type=float, default=0.75)
    parser.add_argument('--scalar-ablation', default='bm25')
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--s47-summary', type=Path, default=DEFAULT_S47)
    parser.add_argument('--s47b-summary', type=Path, default=DEFAULT_S47B)
    parser.add_argument('--s46a-summary', type=Path, default=DEFAULT_S46A)
    parser.add_argument('--s45-summary', type=Path, default=DEFAULT_S45)
    parser.add_argument('--s57-summary', type=Path, default=DEFAULT_S57)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def policy(summary: dict[str, Any], name: str) -> dict[str, Any]:
    try:
        return summary['policies'][name]
    except KeyError as exc:
        available = sorted(summary.get('policies', {}))
        raise KeyError(f'missing policy {name!r}; available={available}') from exc


def compact_policy(row: dict[str, Any]) -> dict[str, Any]:
    all_row = row['all']
    return {
        'rows': int(all_row['rows']),
        'mean_delta_ndcg@20': float(all_row['mean_delta_ndcg@20']),
        'negative_rows': int(all_row['negative_rows']),
        'teacher_capture_rate_ndcg@20': float(all_row['teacher_capture_rate_ndcg@20']),
        'rank1_demotion_rate': float(all_row['rank1_demotion_rate']),
        'large_loss_rate': float(all_row['large_loss_rate']),
        'selected_scale_counts': row.get('selected_scale_counts', {}),
    }


def comparison(summary: dict[str, Any], gate_name: str) -> dict[str, Any]:
    return {
        'gate': compact_policy(policy(summary, gate_name)),
        'fixed_scale_0p50': compact_policy(policy(summary, 'fixed_scale_0p50')),
        'fixed_scale_0p75': compact_policy(policy(summary, 'fixed_scale_0p75')),
        'fixed_scale_1p00': compact_policy(policy(summary, 'fixed_scale_1p00')),
    }


def threshold_policy_name(threshold: float) -> str:
    threshold_key = str(f'{float(threshold):.2f}').replace('.', 'p')
    return f'loaded_hidden_gate_scale0p75_t{threshold_key}'


def command_lines_for_runtime(runtime: dict[str, Any], *, run_tag: str) -> dict[str, str]:
    eval_common = (
        'python3 scripts/eval_rankstage_l2_atom_hidden_gate.py \\\n'
        f'  --gate-checkpoint {runtime["gate_checkpoint"]} \\\n'
        '  --candidate-root /path/to/candidate_root \\\n'
        '  --output-dir /path/to/output_dir \\\n'
        f'  --run-name {run_tag}_eval \\\n'
        f'  --candidate-k {runtime["candidate_k"]} \\\n'
        '  --eval-batch-size 512 \\\n'
        '  --scale 0.00 --scale 0.50 --scale 0.75 --scale 1.00 \\\n'
        f'  --gate-threshold {runtime["threshold"]:.2f} \\\n'
        '  --device cuda'
    )
    apply_common = (
        'python3 scripts/apply_rankstage_l2_atom_hidden_gate.py \\\n'
        f'  --gate-checkpoint {runtime["gate_checkpoint"]} \\\n'
        '  --candidate-root /path/to/candidate_root \\\n'
        '  --output-dir /path/to/output_dir \\\n'
        f'  --run-name {run_tag}_apply \\\n'
        f'  --candidate-k {runtime["candidate_k"]} \\\n'
        '  --eval-batch-size 512 \\\n'
        f'  --scale {runtime["scale"]:.2f} \\\n'
        f'  --gate-threshold {runtime["threshold"]:.2f} \\\n'
        '  --device cuda'
    )
    export_common = (
        'python3 scripts/export_rankstage_l2_apply_reordered_candidate_roots.py \\\n'
        '  --apply-rows /path/to/apply_output/rankstage_l2_atom_hidden_gate_apply_rows.jsonl \\\n'
        '  --output-root /path/to/reordered_candidate_roots_output \\\n'
        '  --run-name rankstage_l2_s50_reordered_roots \\\n'
        '  --sidecar-mode symlink'
    )
    return {
        'eval_candidate_root': eval_common,
        'apply_candidate_root': apply_common,
        'export_reordered_candidate_roots': export_common,
        'docker_gpu0_eval': (
            'docker run --rm --gpus "device=0" --ipc=host --shm-size 8g \\\n'
            '  -e CUDA_VISIBLE_DEVICES=0 -e NVIDIA_VISIBLE_DEVICES=0 \\\n'
            '  -e PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src \\\n'
            '  -v /home/huoju/leask:/home/huoju/leask \\\n'
            '  -v /home/huoju/Work/II-42-dev:/home/huoju/Work/II-42-dev \\\n'
            '  -w /home/huoju/Work/II-42-dev nvcr.io/nvidia/pytorch:26.03-py3 \\\n'
            + eval_common
        ),
        'docker_gpu0_apply': (
            'docker run --rm --gpus "device=0" --ipc=host --shm-size 8g \\\n'
            '  -e CUDA_VISIBLE_DEVICES=0 -e NVIDIA_VISIBLE_DEVICES=0 \\\n'
            '  -e PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src \\\n'
            '  -v /home/huoju/leask:/home/huoju/leask \\\n'
            '  -v /home/huoju/Work/II-42-dev:/home/huoju/Work/II-42-dev \\\n'
            '  -w /home/huoju/Work/II-42-dev nvcr.io/nvidia/pytorch:26.03-py3 \\\n'
            + apply_common
        ),
        'export_after_apply': export_common,
    }


def command_lines(package: dict[str, Any]) -> dict[str, str]:
    return command_lines_for_runtime(package['runtime'], run_tag='rankstage_l2_s58_quality_default')


def render_markdown(package: dict[str, Any]) -> str:
    evidence = package['evidence']
    profiles = package.get('profiles', {})
    lines = [
        f"# {package['package_id']}",
        '',
        f"- generated_at: `{package['generated_at']}`",
        f"- status: `{package['status']}`",
        '',
        '## Runtime',
        '',
        f"- retriever: `{package['runtime']['retriever_checkpoint']}`",
        f"- rerank_head: `{package['runtime']['head_checkpoint']}`",
        f"- gate: `{package['runtime']['gate_checkpoint']}`",
        f"- scalar_ablation: `{package['runtime']['scalar_ablation']}`",
        f"- scale: `{package['runtime']['scale']}`",
        f"- threshold: `{package['runtime']['threshold']}`",
        '',
        '## Profiles',
        '',
        '| profile | threshold | S57 broad ΔNDCG@20 | negative rows | rank1 demotion | large loss |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for profile_name, profile in profiles.items():
        row = profile.get('evidence', {}).get('s57_broad')
        if row:
            lines.append(
                f"| {profile_name} | {profile['threshold']:.2f} | "
                f"{row['mean_delta_ndcg@20']:+.6f} | {row['negative_rows']} | "
                f"{row['rank1_demotion_rate']:.4f} | {row['large_loss_rate']:.4f} |"
            )
    lines.extend(
        [
            '',
            '## Evidence',
            '',
            '| eval | policy | rows | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for eval_name, block in evidence.items():
        for policy_name, row in block['policies'].items():
            lines.append(
                f"| {eval_name} | {policy_name} | {row['rows']} | "
                f"{row['mean_delta_ndcg@20']:+.6f} | {row['negative_rows']} | "
                f"{row['rank1_demotion_rate']:.4f} | {row['large_loss_rate']:.4f} |"
            )
    lines.extend(
        [
            '',
            '## Eval Command',
            '',
            '```bash',
            package['commands']['eval_candidate_root'],
            '```',
            '',
            '## Apply Command',
            '',
            '```bash',
            package['commands']['apply_candidate_root'],
            '```',
            '',
            '## Export Reordered Candidate Roots',
            '',
            '```bash',
            package['commands']['export_reordered_candidate_roots'],
            '```',
            '',
            '## Conservative Apply Command',
            '',
            '```bash',
            package['profiles']['conservative_noharm']['commands']['apply_candidate_root'],
            '```',
            '',
            '## Notes',
            '',
        ],
    )
    for note in package['notes']:
        lines.append(f'- {note}')
    lines.append('')
    return '\n'.join(lines)


def build_package(args: argparse.Namespace) -> dict[str, Any]:
    gate_policy = threshold_policy_name(float(args.threshold))
    conservative_policy = threshold_policy_name(float(args.conservative_threshold))
    s47 = read_json(args.s47_summary)
    s47b = read_json(args.s47b_summary)
    s46a = read_json(args.s46a_summary)
    s45 = read_json(args.s45_summary)
    s57 = read_json(args.s57_summary)
    runtime = {
        'retriever_checkpoint': str(args.retriever_checkpoint),
        'head_checkpoint': str(args.head_checkpoint),
        'gate_checkpoint': str(args.gate_checkpoint),
        'scalar_ablation': str(args.scalar_ablation),
        'scale': float(args.scale),
        'threshold': float(args.threshold),
        'candidate_k': int(args.candidate_k),
        'gate_policy_name': gate_policy,
    }
    conservative_runtime = dict(runtime)
    conservative_runtime.update(
        {
            'threshold': float(args.conservative_threshold),
            'gate_policy_name': conservative_policy,
        },
    )
    package = {
        'package_id': str(args.package_id),
        'status': 'research_candidate_ready_for_eval_package',
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'runtime': runtime,
        'profiles': {
            'quality_default': {
                'description': 'Mean-quality default selected by S47/S57 broad threshold sweeps.',
                'threshold': float(args.threshold),
                'runtime': runtime,
                'evidence': {
                    's47_broad': compact_policy(policy(s47, gate_policy)),
                    's47b_q1_closure': compact_policy(policy(s47b, gate_policy)),
                    's57_broad': compact_policy(policy(s57, gate_policy)),
                },
                'commands': command_lines_for_runtime(
                    runtime,
                    run_tag='rankstage_l2_s58_quality_default',
                ),
            },
            'conservative_noharm': {
                'description': 'More conservative admission profile; lower mean gain but fewer negative/large-loss rows in S57 broad.',
                'threshold': float(args.conservative_threshold),
                'runtime': conservative_runtime,
                'evidence': {
                    's57_broad': compact_policy(policy(s57, conservative_policy)),
                },
                'commands': command_lines_for_runtime(
                    conservative_runtime,
                    run_tag='rankstage_l2_s58_conservative_noharm',
                ),
            },
        },
        'source_summaries': {
            's45_q1_closure_default_threshold': str(args.s45_summary),
            's46a_external_broad_default_threshold': str(args.s46a_summary),
            's47_external_broad_threshold_sweep': str(args.s47_summary),
            's47b_q1_closure_threshold_sweep': str(args.s47b_summary),
            's57_external_broad_threshold_revisit': str(args.s57_summary),
        },
        'evidence': {
            's47_broad_threshold_0p15': {
                'summary': str(args.s47_summary),
                'policies': comparison(s47, gate_policy),
            },
            's47b_q1_closure_threshold_0p15': {
                'summary': str(args.s47b_summary),
                'policies': comparison(s47b, gate_policy),
            },
            's46a_broad_checkpoint_threshold_0p10': {
                'summary': str(args.s46a_summary),
                'policies': comparison(s46a, 'loaded_hidden_gate_scale0p75'),
            },
            's45_q1_closure_checkpoint_threshold_0p10': {
                'summary': str(args.s45_summary),
                'policies': comparison(s45, 'loaded_hidden_gate_scale0p75'),
            },
            's57_broad_threshold_revisit': {
                'summary': str(args.s57_summary),
                'policies': {
                    'quality_default_t0p15': compact_policy(policy(s57, gate_policy)),
                    'conservative_noharm_t0p99': compact_policy(
                        policy(s57, conservative_policy),
                    ),
                    'fixed_scale_0p50': compact_policy(policy(s57, 'fixed_scale_0p50')),
                    'fixed_scale_0p75': compact_policy(policy(s57, 'fixed_scale_0p75')),
                    'fixed_scale_1p00': compact_policy(policy(s57, 'fixed_scale_1p00')),
                },
            },
        },
        'contracts': {
            'input': 'candidate root with candidate_rows.jsonl, queries.jsonl, documents.jsonl, embeddings, bm25_scores, dense_scores, labels for eval',
            'apply_outputs': 'row-level gate/order JSONL plus candidate-level final score/rank JSONL',
            'reordered_candidate_root_outputs': 'candidate_roots/<bank>/candidate_rows.jsonl with candidate_doc_ids and all aligned full-length list fields reordered; queries/documents sidecars may be symlinked',
            'runtime_safe_gate_inputs': 'S31 atom-transformer hidden/slate representation plus score-shape features; no qrel or teacher labels at inference',
            'gpu_policy': 'GPU0 only in provided run scripts; set docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0',
            'candidate_depth': int(args.candidate_k),
        },
        'notes': [
            'This package is an eval/apply research package, not a public API freeze.',
            'The quality-default deployment threshold is 0.15, overriding the checkpoint threshold 0.10.',
            'The conservative no-harm profile uses threshold 0.99 and should be selected explicitly.',
            'The rerank head and retriever remain frozen; only admission chooses no-op vs scale=0.75.',
            'For stricter no-harm, threshold 0.99 reduces negative and large-loss rows in S57 broad at lower mean gain.',
            'Text-only roots without embeddings must be embedded before this atom package can run.',
        ],
    }
    package['commands'] = command_lines(package)
    return package


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in [
        args.retriever_checkpoint,
        args.head_checkpoint,
        args.gate_checkpoint,
        args.s47_summary,
        args.s47b_summary,
        args.s46a_summary,
        args.s45_summary,
        args.s57_summary,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    package = build_package(args)
    manifest_path = args.output_dir / 'rankstage_l2_atom_hidden_gate_package_manifest.json'
    report_path = args.output_dir / 'rankstage_l2_atom_hidden_gate_package_report.md'
    command_path = args.output_dir / 'eval_candidate_root_example.sh'
    apply_command_path = args.output_dir / 'apply_candidate_root_example.sh'
    conservative_eval_command_path = (
        args.output_dir / 'eval_candidate_root_conservative_noharm_example.sh'
    )
    conservative_apply_command_path = (
        args.output_dir / 'apply_candidate_root_conservative_noharm_example.sh'
    )
    export_command_path = args.output_dir / 'export_reordered_candidate_roots_example.sh'
    write_json(manifest_path, package)
    report_path.write_text(render_markdown(package), encoding='utf-8')
    command_path.write_text(
        '#!/usr/bin/env bash\nset -Eeuo pipefail\n\n'
        + package['commands']['eval_candidate_root']
        + '\n',
        encoding='utf-8',
    )
    command_path.chmod(0o755)
    apply_command_path.write_text(
        '#!/usr/bin/env bash\nset -Eeuo pipefail\n\n'
        + package['commands']['apply_candidate_root']
        + '\n',
        encoding='utf-8',
    )
    apply_command_path.chmod(0o755)
    conservative_eval_command_path.write_text(
        '#!/usr/bin/env bash\nset -Eeuo pipefail\n\n'
        + package['profiles']['conservative_noharm']['commands']['eval_candidate_root']
        + '\n',
        encoding='utf-8',
    )
    conservative_eval_command_path.chmod(0o755)
    conservative_apply_command_path.write_text(
        '#!/usr/bin/env bash\nset -Eeuo pipefail\n\n'
        + package['profiles']['conservative_noharm']['commands']['apply_candidate_root']
        + '\n',
        encoding='utf-8',
    )
    conservative_apply_command_path.chmod(0o755)
    export_command_path.write_text(
        '#!/usr/bin/env bash\nset -Eeuo pipefail\n\n'
        + package['commands']['export_reordered_candidate_roots']
        + '\n',
        encoding='utf-8',
    )
    export_command_path.chmod(0o755)
    print(
        json.dumps(
            {
                'manifest': str(manifest_path),
                'package_id': package['package_id'],
                'report': str(report_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
