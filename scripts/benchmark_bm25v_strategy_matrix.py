#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_oracle as oracle


REPO_ROOT = Path(__file__).resolve().parents[1]
HYBRID_SCRIPT = REPO_ROOT / 'scripts' / 'benchmark_bm25v_hivf_hybrid.py'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-strategy-matrix-current.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a BM25v strategy matrix over lexical upper models.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=(
            oracle.DEFAULT_FIXTURE_DIR /
            'beir-scifact-bge-m3' /
            'docs.jsonl'
        ),
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=(
            oracle.DEFAULT_FIXTURE_DIR /
            'beir-scifact-bge-m3' /
            'queries.jsonl'
        ),
    )
    parser.add_argument('--docs', type=int, default=500)
    parser.add_argument('--query-limit', type=int, default=10)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument(
        '--config',
        default='4x2x16',
        help='Single branchxdepthxleaf_size config for matrix runs.',
    )
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--term-shards', type=int, default=64)
    parser.add_argument('--term-family-buckets', type=int, default=128)
    parser.add_argument('--upper-family-buckets', type=int, default=128)
    parser.add_argument('--upper-topn', type=int, default=64)
    parser.add_argument('--query-label-overlap', type=int, default=1)
    parser.add_argument('--query-label-min-idf', type=float, default=4.0)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def git_text(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ['git', *args],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ''
    return completed.stdout.strip()


def run_hybrid(args: argparse.Namespace, output: Path, **kwargs: str) -> dict[str, Any]:
    command = [
        sys.executable,
        str(HYBRID_SCRIPT),
        '--fixture-docs',
        str(args.fixture_docs),
        '--fixture-queries',
        str(args.fixture_queries),
        '--docs',
        str(args.docs),
        '--query-limit',
        str(args.query_limit),
        '--k',
        str(args.k),
        '--configs',
        args.config,
        '--iterations',
        str(args.iterations),
        '--term-shards',
        str(args.term_shards),
        '--term-family-buckets',
        str(args.term_family_buckets),
        '--upper-family-buckets',
        str(args.upper_family_buckets),
        '--upper-topn',
        str(args.upper_topn),
        '--query-label-overlap',
        str(args.query_label_overlap),
        '--query-label-min-idf',
        str(args.query_label_min_idf),
        '--repeats',
        str(args.repeats),
        '--output',
        str(output),
    ]
    for name, value in kwargs.items():
        command.extend((f'--{name.replace("_", "-")}', value))

    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(output.read_text(encoding='utf-8'))
    return {
        'stdout': completed.stdout,
        'payload': payload,
    }


def extract_summary(group: str, label: str, payload: dict[str, Any]) -> dict[str, Any]:
    config = payload['configs'][0]
    metadata = config['metadata']
    lexical = metadata['lexical_upper_metadata']
    term_centric = lexical.get('term_centric_postings', {})
    executor = config['executor']
    quality = config['quality']
    return {
        'group': group,
        'label': label,
        'layout': config['config']['layout_mode'],
        'scheduler': config['config']['source_scheduler_mode'],
        'lexical_upper_mode': config['config']['lexical_upper_mode'],
        'mean_query_ms': config['query_ms']['mean_ms'],
        'mean_scored_documents': executor['mean_scored_documents'],
        'mean_scored_doc_ratio': executor['mean_scored_doc_ratio'],
        'mean_nodes_popped': executor['mean_nodes_popped'],
        'mean_leaves_opened': executor['mean_leaves_opened'],
        'bound_certified_count': executor['bound_certified_count'],
        'all_nodes_scored_count': executor['all_nodes_scored_count'],
        'recall_at_k': quality['recall_at_k'],
        'oracle_miss_count': quality['oracle_miss_count'],
        'ndcg_at_k': quality['ndcg_at_k'],
        'full_node_term_entries': lexical['total_entries'],
        'full_node_term_bytes': (
            lexical['compact_u32_f32_bytes_excluding_vocab']
        ),
        'term_centric_total_postings': term_centric.get('total_postings'),
        'term_centric_total_bytes': term_centric.get(
            'fixed_u32_f32_total_bytes_excluding_vocab'
        ),
        'term_centric_delta_varint_total_bytes': term_centric.get(
            'delta_varint_node_f32_total_bytes_excluding_vocab'
        ),
        'term_centric_delta_varint_saving_ratio': term_centric.get(
            'delta_varint_total_saving_ratio'
        ),
        'term_centric_mean_query_postings': term_centric.get(
            'mean_query_postings_accessed'
        ),
        'term_centric_mean_query_access_bytes': term_centric.get(
            'mean_query_fixed_access_bytes_excluding_vocab'
        ),
        'term_centric_p95_query_access_bytes': term_centric.get(
            'p95_query_fixed_access_bytes_excluding_vocab'
        ),
        'term_centric_mean_query_delta_varint_access_bytes': term_centric.get(
            'mean_query_delta_varint_access_bytes_excluding_vocab'
        ),
        'term_centric_p95_query_delta_varint_access_bytes': term_centric.get(
            'p95_query_delta_varint_access_bytes_excluding_vocab'
        ),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    hivf.parse_config(args.config)
    started = time.perf_counter()
    runs: list[dict[str, Any]] = []
    dataset: dict[str, Any] | None = None

    lexical_models = (
        'node-exact',
        'term-centric-exact',
        'topn-residual',
        'family',
        'workload-exact-family',
        'half-workload-exact-family',
    )
    source_schedulers = (
        'fused_upper',
        'lexical_first',
        'vector_first',
        'query_match_first',
        'source_balanced',
        'bm25_dominance_first',
    )
    layouts = (
        'vector_hivf',
        'adaptive_field_term_family_hivf',
        'workload_adaptive_field_term_family_hivf',
        'value_adaptive_field_term_family_hivf',
        'overlap_field_term_family_hivf',
        'workload_overlap_field_term_family_hivf',
        'workload_query_field_term_family_hivf',
        'query_field_term_hivf',
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        for mode in lexical_models:
            print(f'lexical_upper={mode}', flush=True)
            result = run_hybrid(
                args,
                root / f'lexical-{mode}.json',
                layout_mode='adaptive_field_term_family_hivf',
                source_scheduler_mode='fused_upper',
                lexical_upper_mode=mode,
            )
            if dataset is None:
                dataset = result['payload'].get('dataset')
            runs.append(
                extract_summary(
                    'lexical_upper_model',
                    mode,
                    result['payload'],
                )
            )

        for scheduler in source_schedulers:
            print(f'source_scheduler={scheduler}', flush=True)
            result = run_hybrid(
                args,
                root / f'scheduler-{scheduler}.json',
                layout_mode='adaptive_field_term_family_hivf',
                source_scheduler_mode=scheduler,
                lexical_upper_mode='term-centric-exact',
            )
            if dataset is None:
                dataset = result['payload'].get('dataset')
            runs.append(
                extract_summary(
                    'source_scheduler',
                    scheduler,
                    result['payload'],
                )
            )

        for layout in layouts:
            print(f'layout={layout}', flush=True)
            result = run_hybrid(
                args,
                root / f'layout-{layout}.json',
                layout_mode=layout,
                source_scheduler_mode='fused_upper',
                lexical_upper_mode='term-centric-exact',
            )
            if dataset is None:
                dataset = result['payload'].get('dataset')
            runs.append(
                extract_summary(
                    'field_term_layout',
                    layout,
                    result['payload'],
                )
            )

    payload = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'elapsed_ms': (time.perf_counter() - started) * 1000.0,
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'parameters': {
            'docs': args.docs,
            'query_limit': args.query_limit,
            'k': args.k,
            'config': args.config,
            'iterations': args.iterations,
            'term_shards': args.term_shards,
            'term_family_buckets': args.term_family_buckets,
            'upper_family_buckets': args.upper_family_buckets,
            'upper_topn': args.upper_topn,
            'query_label_overlap': args.query_label_overlap,
            'query_label_min_idf': args.query_label_min_idf,
            'repeats': args.repeats,
        },
        'dataset': dataset,
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'system': platform.system(),
            'release': platform.release(),
            'python': platform.python_version(),
        },
        'runs': runs,
    }
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'runs': runs,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
