#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run local base-vs-diff M310B hard-surface evaluation over '
            'prepared official roots with embedded documents/queries.'
        ),
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='arguana,fiqa,nfcorpus,scidocs,scifact,trec-covid,quora',
    )
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--diff-checkpoint', type=Path, required=True)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--candidate-k', type=int, default=300)
    parser.add_argument('--latent-weight', type=float, default=0.35)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--encode-batch-size', type=int, default=4096)
    parser.add_argument('--zscore-bm25-weights', default='0.35,0.40,0.45,0.50')
    parser.add_argument('--repo-root', type=Path, default=Path.cwd())
    parser.add_argument(
        '--diffsae-src',
        type=Path,
        default=Path('/home/adam/src/codex-diffsae/src'),
    )
    parser.add_argument('--skip-existing', action='store_true')
    return parser.parse_args()


def run(cmd: list[str], *, env: dict[str, str], log_path: Path) -> None:
    print('+ ' + ' '.join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as handle:
        subprocess.run(
            cmd,
            check=True,
            env=env,
            stderr=subprocess.STDOUT,
            stdout=handle,
        )


def valid_surface(root: Path) -> bool:
    return (
        (root / 'posting_surface.jsonl').is_file()
        and (root / 'posting_surface_summary.json').is_file()
    )


def valid_eval(root: Path) -> bool:
    return (root / 'm310_eval.json').is_file()


def main() -> int:
    args = parse_args()
    datasets = [item.strip() for item in args.datasets.split(',') if item.strip()]
    checkpoints = {
        'base_m190': args.base_checkpoint,
        'diff_query': args.diff_checkpoint,
    }
    for name, checkpoint in checkpoints.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(f'{name} checkpoint: {checkpoint}')

    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    current_pythonpath = env.get('PYTHONPATH')
    pythonpath_parts = [
        str(args.repo_root / 'scripts'),
        str(args.diffsae_src),
    ]
    if current_pythonpath:
        pythonpath_parts.append(current_pythonpath)
    env['PYTHONPATH'] = ':'.join(pythonpath_parts)

    args.output_root.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        dataset_root = args.data_root / dataset
        for required in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
            path = dataset_root / required
            if not path.is_file():
                raise FileNotFoundError(path)

    for variant, checkpoint in checkpoints.items():
        for dataset in datasets:
            dataset_root = args.data_root / dataset
            out = args.output_root / variant / dataset
            out.mkdir(parents=True, exist_ok=True)
            if not (args.skip_existing and valid_surface(out)):
                run(
                    [
                        sys.executable,
                        str(args.repo_root / 'scripts/research_sae_m307_build_posting_surface.py'),
                        '--dataset',
                        dataset,
                        '--dataset-root',
                        str(dataset_root),
                        '--qrels-path',
                        str(dataset_root / 'quality_qrels.json'),
                        '--checkpoint',
                        str(checkpoint),
                        '--output-root',
                        str(out),
                        '--max-queries',
                        str(args.max_queries),
                        '--candidate-k',
                        str(args.candidate_k),
                        '--bm25-candidate-k',
                        str(args.candidate_k),
                        '--sae-candidate-k',
                        str(args.candidate_k),
                        '--latent-candidate-k',
                        str(args.candidate_k),
                        '--latent-fused-candidate-k',
                        str(args.candidate_k),
                        '--latent-weight',
                        str(args.latent_weight),
                        '--no-force-positives',
                        '--doc-batch-size',
                        str(args.doc_batch_size),
                        '--encode-batch-size',
                        str(args.encode_batch_size),
                        '--device',
                        args.device,
                    ],
                    env=env,
                    log_path=out / 'build.stdout',
                )
            else:
                print(f'[skip] surface exists: {out}', flush=True)

            if not (args.skip_existing and valid_eval(out)):
                run(
                    [
                        sys.executable,
                        str(args.repo_root / 'scripts/research_sae_m310_latent_bm25_canary.py'),
                        '--surface-root',
                        str(out),
                        '--output-json',
                        str(out / 'm310_eval.json'),
                        '--zscore-bm25-weights',
                        args.zscore_bm25_weights,
                        '--strict',
                    ],
                    env=env,
                    log_path=out / 'm310_eval.stdout',
                )
            else:
                print(f'[skip] eval exists: {out / "m310_eval.json"}', flush=True)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
