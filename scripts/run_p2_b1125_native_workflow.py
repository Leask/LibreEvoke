#!/usr/bin/env python3
"""Build, publish, and evaluate the native P2 b1.125 product route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import psycopg
from psycopg import sql


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_DIR = Path(
    '/Volumes/Betty/Tmp/ii42-p2-runtime/semantic-v1',
)
DEFAULT_MODEL_PATH = Path('/Volumes/Betty/Tmp/ii42-p2-runtime/model')
DEFAULT_MODEL_ROOT = Path('/Volumes/Betty/Tmp/ii42-p2-model-checkouts')
DEFAULT_OUTPUT_ROOT = Path('runs/p2_product_v1')

DATASETS: dict[str, dict[str, str]] = {
    'nfcorpus': {
        'source_table': 'ii42_m1933.nfcorpus_atoms',
        'lexical_vocabulary': (
            'runs/m1930_lexical_posting_cache_v1/nfcorpus/'
            'nfcorpus.lexical.tokens.json'
        ),
        'query_atoms': (
            'runs/m1933_selected_native_v1/queries/nfcorpus.jsonl'
        ),
        'source_manifest': (
            'runs/m1933_selected_native_v1/manifests/nfcorpus.json'
        ),
    },
    'scifact': {
        'source_table': 'ii42_m1933.scifact_atoms',
        'lexical_vocabulary': (
            'runs/m1930_lexical_posting_cache_v1/scifact/'
            'scifact.lexical.tokens.json'
        ),
        'query_atoms': (
            'runs/m1933_selected_native_v1/queries/scifact.jsonl'
        ),
        'source_manifest': (
            'runs/m1933_selected_native_v1/manifests/scifact.json'
        ),
    },
    'scidocs': {
        'source_table': 'ii42_m1934.scidocs_atoms',
        'lexical_vocabulary': (
            'runs/m1934_fixed_budget_unseen_v1/lexical/scidocs/'
            'scidocs.lexical.tokens.json'
        ),
        'query_atoms': (
            'runs/m1934_fixed_budget_unseen_v1/native/queries/'
            'scidocs.jsonl'
        ),
        'source_manifest': (
            'runs/m1934_fixed_budget_unseen_v1/native/manifests/'
            'scidocs.json'
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument(
        '--dataset',
        action='append',
        choices=tuple(DATASETS),
        dest='datasets',
    )
    parser.add_argument(
        '--semantic-runtime-dir',
        type=Path,
        default=DEFAULT_RUNTIME_DIR,
    )
    parser.add_argument(
        '--model-path',
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        '--model-root',
        type=Path,
        default=DEFAULT_MODEL_ROOT,
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--warmup-queries', type=int, default=10)
    parser.add_argument('--impact-head-size', type=int, default=1024)
    parser.add_argument('--force-export', action='store_true')
    parser.add_argument('--recreate-index', action='store_true')
    parser.add_argument(
        '--release-validation',
        action='store_true',
        help='Run a fresh Python FP32 oracle and full native parity gate.',
    )
    parser.add_argument('--skip-evaluation', action='store_true')
    parser.add_argument('--skip-matrix', action='store_true')
    return parser.parse_args()


def run_logged(argv: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stage = log_path.stem
    started_at = time.monotonic()
    print(f'[p2] start {stage}: {log_path}', flush=True)
    with log_path.open('w', encoding='utf-8') as handle:
        handle.write('+ ' + ' '.join(argv) + '\n')
        handle.flush()
        try:
            subprocess.run(
                argv,
                cwd=REPO_ROOT,
                check=True,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError:
            elapsed = time.monotonic() - started_at
            print(
                f'[p2] failed {stage} after {elapsed:.1f}s; '
                f'see {log_path}',
                flush=True,
            )
            raise
    elapsed = time.monotonic() - started_at
    print(f'[p2] complete {stage} in {elapsed:.1f}s', flush=True)


def ensure_runtime(args: argparse.Namespace) -> None:
    runtime_files = (
        args.semantic_runtime_dir / 'semantic_query_compiler.onnx',
        args.semantic_runtime_dir / 'semantic_runtime.json',
        args.semantic_runtime_dir / 'tokenizer.json',
        args.semantic_runtime_dir / 'vocab.json',
        args.semantic_runtime_dir / 'merges.txt',
    )
    if not args.force_export and all(path.is_file() for path in runtime_files):
        print(
            f'[p2] reuse semantic runtime: {args.semantic_runtime_dir}',
            flush=True,
        )
        return
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    command = [
        sys.executable,
        'scripts/export_p2_b1125_onnx.py',
        '--model-path',
        str(args.model_path),
        '--output',
        str(args.semantic_runtime_dir),
        '--overwrite',
    ]
    run_logged(command, args.output_root / 'logs/export_onnx.log')


def export_query_texts(
    dsn: str,
    *,
    dataset: str,
    output: Path,
) -> int:
    print(f'[p2] export query text: {dataset}', flush=True)
    with psycopg.connect(
        dsn,
        autocommit=True,
        connect_timeout=10,
        application_name='ii42_p2_native_workflow',
        options='-c statement_timeout=60000',
    ) as conn:
        rows = conn.execute(
            """
            SELECT query_id, text_content
            FROM ii42_beir15.queries AS query
            WHERE dataset = %s
              AND EXISTS (
                  SELECT 1
                  FROM ii42_beir15.qrels AS qrel
                  WHERE qrel.dataset = query.dataset
                    AND qrel.query_id = query.query_id
                    AND qrel.score > 0
              )
            ORDER BY query_id
            """,
            (dataset,),
        ).fetchall()
    if not rows:
        raise ValueError(f'{dataset}: no evaluable query text rows')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for query_id, text in rows:
            handle.write(json.dumps({
                'id': str(query_id),
                'text': str(text),
            }, sort_keys=True) + '\n')
    print(
        f'[p2] exported {len(rows)} query rows: {output}',
        flush=True,
    )
    return len(rows)


def names(dataset: str) -> dict[str, str]:
    return {
        'generation_id': f'{dataset}_p2_native_v1',
        'index_name': f'docs_{dataset}_p2_native_v1_idx',
        'model_id': f'ii42_p2_m1934_b1125_{dataset}_native_v1',
    }


def deployment_is_ready(
    status: dict[str, Any],
    *,
    expected_model_id: str,
) -> bool:
    required = (
        'atom_query_ready',
        'generation_ready',
        'runtime_ready',
        'scoring_ready',
        'text_query_ready',
    )
    runtime = status.get('runtime_status', {}).get('runtime', {})
    index_status = status.get('index_status', {})
    return (
        all(status.get(key) is True for key in required)
        and index_status.get('is_compatible') is True
        and runtime.get('model_id') == expected_model_id
    )


def load_deployment_status(
    dsn: str,
    *,
    index_regclass: str,
) -> dict[str, Any] | None:
    with psycopg.connect(
        dsn,
        autocommit=True,
        connect_timeout=10,
        application_name='ii42_p2_native_workflow',
        options='-c statement_timeout=60000',
    ) as conn:
        row = conn.execute(
            'SELECT to_regclass(%s)',
            (index_regclass,),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        status_row = conn.execute(
            'SELECT ii42_model_deployment_status(%s::regclass)',
            (index_regclass,),
        ).fetchone()
    if status_row is None or not isinstance(status_row[0], dict):
        raise RuntimeError(f'invalid deployment status: {index_regclass}')
    return status_row[0]


def relation_count(
    dsn: str,
    relation: str,
) -> int | None:
    schema, separator, table = relation.partition('.')
    if not separator or not schema or not table:
        raise ValueError(f'expected schema-qualified relation: {relation}')
    with psycopg.connect(
        dsn,
        autocommit=True,
        connect_timeout=10,
        application_name='ii42_p2_native_workflow',
        options='-c statement_timeout=60000',
    ) as conn:
        exists = conn.execute(
            'SELECT to_regclass(%s)',
            (relation,),
        ).fetchone()
        if exists is None or exists[0] is None:
            return None
        row = conn.execute(
            sql.SQL('SELECT count(*) FROM {}.{}').format(
                sql.Identifier(schema),
                sql.Identifier(table),
            ),
        ).fetchone()
    if row is None:
        raise RuntimeError(f'cannot count source relation: {relation}')
    return int(row[0])


def source_route(query_atoms: Path) -> str:
    with query_atoms.open(encoding='utf-8') as handle:
        first = json.loads(next(handle))
    metadata = first.get('metadata', {})
    route = metadata.get('route')
    if not isinstance(route, str) or not route:
        raise ValueError(f'missing source route: {query_atoms}')
    return route


def ensure_source_surface(
    args: argparse.Namespace,
    *,
    dataset: str,
) -> None:
    config = DATASETS[dataset]
    manifest_path = REPO_ROOT / config['source_manifest']
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    contract = manifest.get('contract')
    if not isinstance(contract, dict):
        raise ValueError(f'invalid source manifest: {manifest_path}')
    source_table = config['source_table']
    source_rows = relation_count(args.dsn, source_table)
    expected_rows = int(manifest.get('stats', {}).get('document_count', -1))
    if source_rows == expected_rows and expected_rows > 0:
        print(
            f'[p2] reuse source surface: {source_table} ({source_rows} rows)',
            flush=True,
        )
        return
    if source_rows not in (None, 0):
        raise RuntimeError(
            f'{source_table}: partial source has {source_rows} rows; '
            f'expected {expected_rows}',
        )

    query_atoms = REPO_ROOT / config['query_atoms']
    command = [
        sys.executable,
        'scripts/prepare_m1916_sparse_npz_pg.py',
        '--dsn',
        args.dsn,
        '--documents',
        contract['documents']['path'],
        '--queries',
        contract['queries']['path'],
        '--document-ids',
        contract['document_ids']['path'],
        '--query-ids',
        contract['query_ids']['path'],
        '--dataset',
        dataset,
        '--route',
        source_route(query_atoms),
        '--base-schema',
        contract['base_schema'],
        '--base-doc-table',
        contract['base_doc_table'],
        '--atom-relation',
        contract['atom_relation'],
        '--postings-relation',
        contract['postings_relation'],
        '--query-output',
        str(query_atoms),
        '--manifest-output',
        str(manifest_path),
        '--document-id-prefix',
        contract['document_id_prefix'],
        '--query-id-prefix',
        contract['query_id_prefix'],
        '--tablespace',
        contract['tablespace'],
        '--replace-empty',
    ]
    run_logged(
        command,
        args.output_root / f'logs/{dataset}_restore_source.log',
    )


def publish_dataset(
    args: argparse.Namespace,
    *,
    dataset: str,
    query_input: Path,
) -> dict[str, Any]:
    config = DATASETS[dataset]
    resolved = names(dataset)
    model_path = args.model_root / resolved['model_id']
    index_regclass = f'ii42_beir15.{resolved["index_name"]}'
    if not args.recreate_index and (model_path / 'manifest.json').is_file():
        status = load_deployment_status(
            args.dsn,
            index_regclass=index_regclass,
        )
        if status is not None and deployment_is_ready(
            status,
            expected_model_id=resolved['model_id'],
        ):
            print(
                f'[p2] reuse ready deployment: {index_regclass}',
                flush=True,
            )
            return {
                'dataset': dataset,
                'index_regclass': index_regclass,
                'model_path': model_path,
                'query_input': query_input,
            }

    ensure_source_surface(args, dataset=dataset)
    for key in ('lexical_vocabulary', 'query_atoms', 'source_manifest'):
        path = REPO_ROOT / config[key]
        if not path.is_file():
            raise FileNotFoundError(path)
    command = [
        sys.executable,
        'scripts/publish_p2_b1125_to_ii42_pg.py',
        '--dsn',
        args.dsn,
        '--dataset',
        dataset,
        '--source-table',
        config['source_table'],
        '--lexical-vocabulary',
        config['lexical_vocabulary'],
        '--query-atoms',
        config['query_atoms'],
        '--source-manifest',
        config['source_manifest'],
        '--semantic-runtime-dir',
        str(args.semantic_runtime_dir),
        '--model-root',
        str(args.model_root),
        '--model-id',
        resolved['model_id'],
        '--index-name',
        resolved['index_name'],
        '--generation-id',
        resolved['generation_id'],
        '--impact-head-size',
        str(args.impact_head_size),
        '--publish',
        '--output',
        str(args.output_root / f'publish/{dataset}_native_v1.json'),
    ]
    if (model_path / 'manifest.json').is_file():
        command.append('--reuse-checkout')
    if args.recreate_index:
        command.append('--recreate-index')
    run_logged(
        command,
        args.output_root / f'logs/{dataset}_publish_native_v1.log',
    )
    result = {
        'dataset': dataset,
        'index_regclass': index_regclass,
        'model_path': model_path,
        'query_input': query_input,
    }
    return result


def evaluate_dataset(
    args: argparse.Namespace,
    deployment: dict[str, Any],
) -> None:
    dataset = deployment['dataset']
    command = [
        sys.executable,
        'scripts/evaluate_p2_product_pg.py',
        '--dsn',
        args.dsn,
        '--dataset',
        dataset,
        '--index-regclass',
        deployment['index_regclass'],
        '--query-atoms-jsonl',
        str(deployment['query_input']),
        '--native-text-query',
        '--candidate-k',
        str(args.candidate_k),
        '--warmup-queries',
        str(args.warmup_queries),
        '--output-json',
        str(args.output_root / f'eval_native/{dataset}.json'),
        '--output-md',
        str(args.output_root / f'eval_native/{dataset}.md'),
    ]
    run_logged(
        command,
        args.output_root / f'logs/{dataset}_eval_native_v1.log',
    )


def validate_python_oracle(
    args: argparse.Namespace,
    deployment: dict[str, Any],
) -> None:
    dataset = deployment['dataset']
    oracle_path = args.output_root / f'runtime_oracle/{dataset}_fp32.jsonl'
    summary_path = args.output_root / f'runtime_oracle/{dataset}_fp32.json'
    compile_command = [
        sys.executable,
        'scripts/compile_p2_b1125_query.py',
        '--checkout',
        str(deployment['model_path']),
        '--input-jsonl',
        str(deployment['query_input']),
        '--model-path',
        str(args.model_path),
        '--device',
        'cpu',
        '--output',
        str(oracle_path),
        '--summary-output',
        str(summary_path),
    ]
    run_logged(
        compile_command,
        args.output_root / f'logs/{dataset}_oracle_fp32.log',
    )
    parity_command = [
        sys.executable,
        'scripts/validate_p2_native_runtime_parity.py',
        '--dsn',
        args.dsn,
        '--model-path',
        str(deployment['model_path']),
        '--expected-jsonl',
        str(oracle_path),
        '--output',
        str(args.output_root / f'runtime_native/{dataset}_fp32_parity.json'),
    ]
    run_logged(
        parity_command,
        args.output_root / f'logs/{dataset}_parity_fp32.log',
    )


def summarize_matrix(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        'scripts/summarize_p2_product_matrix.py',
        '--publish-dir',
        str(args.output_root / 'publish'),
        '--publish-suffix',
        '_native_v1',
        '--eval-dir',
        str(args.output_root / 'eval_native'),
        '--query-mode',
        'native_text',
        '--output-json',
        str(args.output_root / 'matrix_native.json'),
        '--output-md',
        str(args.output_root / 'matrix_native.md'),
    ]
    run_logged(command, args.output_root / 'logs/matrix_native.log')


def main() -> int:
    args = parse_args()
    selected = args.datasets or list(DATASETS)
    print(
        f'[p2] workflow datasets={",".join(selected)} '
        f'release_validation={args.release_validation}',
        flush=True,
    )
    ensure_runtime(args)
    deployments: list[dict[str, Any]] = []
    for dataset in selected:
        query_input = (
            args.output_root / f'runtime_queries/input/{dataset}.jsonl'
        )
        query_count = export_query_texts(
            args.dsn,
            dataset=dataset,
            output=query_input,
        )
        deployment = publish_dataset(
            args,
            dataset=dataset,
            query_input=query_input,
        )
        deployments.append(deployment)
        if not args.skip_evaluation:
            evaluate_dataset(args, deployment)
        if args.release_validation:
            validate_python_oracle(args, deployment)
        print(
            f'{dataset}: ready ({query_count} queries, '
            f'{deployment["index_regclass"]})',
            flush=True,
        )
    if (
        not args.skip_matrix
        and not args.skip_evaluation
        and set(selected) == set(DATASETS)
    ):
        summarize_matrix(args)
        print(f'matrix: {args.output_root / "matrix_native.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
