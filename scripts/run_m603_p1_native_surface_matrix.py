#!/usr/bin/env python3
"""Run an M603 P1 fixed-alpha matrix through native II-42 SQL.

The script orchestrates existing product surfaces only:

1. load P1 atom JSONL into a PostgreSQL atom table;
2. publish it through ii42_model_generation_upsert_from_table, or keep it
   table-backed for large official surfaces;
3. query with ii42_model_query_atoms or table-backed atom scoring;
4. aggregate dataset summaries into a surface matrix.

It intentionally does not implement an alternative scorer or index lifecycle.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from evaluate_p1_native_atoms_pg import (
    evaluate as evaluate_native_atoms,
    render_markdown as render_eval_markdown,
)
from publish_p1_atoms_to_ii42_pg import (
    DEFAULT_BASE_SCHEMA,
    DEFAULT_DSN,
    DEFAULT_MODEL_ROOT,
    DEFAULT_P1_SCHEMA,
    alpha_label,
    load_atom_table,
    resolved_names,
    run_publish,
    safe_name,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m603-p1-native-matrix')
DEFAULT_ALPHAS = '0.10,0.125'
DEFAULT_DOC_ATOM_PATTERN = '{dataset}/documents.p1_atoms.jsonl'
DEFAULT_QUERY_ATOM_PATTERN = '{dataset}/queries.p1_atoms.jsonl'
DEFAULT_DENSE_RANKING_PATTERN = '{dataset}/dense_rankings.jsonl'
METRIC_KEYS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
    'candidate_upper_bound',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run native P1 fixed-alpha matrix via II-42 SQL.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--surface', default='shared15')
    parser.add_argument('--source-prefix', default='P1')
    parser.add_argument('--zero-source-name', default='M549U')
    parser.add_argument('--datasets', default='')
    parser.add_argument('--doc-atom-root', type=Path, required=True)
    parser.add_argument('--query-atom-root', type=Path)
    parser.add_argument('--doc-atom-pattern', default=DEFAULT_DOC_ATOM_PATTERN)
    parser.add_argument(
        '--query-atom-pattern',
        default=DEFAULT_QUERY_ATOM_PATTERN,
    )
    parser.add_argument('--dense-ranking-root', type=Path)
    parser.add_argument(
        '--dense-ranking-pattern',
        default=DEFAULT_DENSE_RANKING_PATTERN,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--alphas', default=DEFAULT_ALPHAS)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--p1-schema', default=DEFAULT_P1_SCHEMA)
    parser.add_argument('--model-root', type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument('--atom-space', default='p1_m549u_signed_coordinate_v1')
    parser.add_argument('--impact-head-size', type=int, default=128)
    parser.add_argument('--semantic-atom-source', type=int, default=1)
    parser.add_argument('--semantic-atom-scale', type=float, default=1.0)
    parser.add_argument('--query-mode', choices=('atom', 'hybrid'), default='hybrid')
    parser.add_argument(
        '--semantic-backend',
        choices=(
            'model',
            'table',
            'postings',
            'postings_head',
            'generation_shards',
        ),
        default='model',
    )
    parser.add_argument('--ensure-atom-gin-index', action='store_true')
    parser.add_argument('--ensure-atom-postings-table', action='store_true')
    parser.add_argument('--ensure-atom-postings-head-table', action='store_true')
    parser.add_argument('--atom-index-tablespace', default='')
    parser.add_argument('--atom-postings-table', default='')
    parser.add_argument('--atom-postings-head-table', default='')
    parser.add_argument('--postings-head-size', type=int, default=128)
    parser.add_argument('--postings-head-atom-batch-size', type=int, default=512)
    parser.add_argument('--generation-table', default='ii42_p1.generations')
    parser.add_argument('--generation-ids', default='')
    parser.add_argument('--generation-id-file', type=Path)
    parser.add_argument(
        '--table-backend-shared-alpha',
        default='',
        help=(
            'For table semantic backend, resolve the atom table with this '
            'alpha for all evaluated alpha values. This avoids duplicating '
            'large atom tables when only fusion weights differ.'
        ),
    )
    parser.add_argument('--bm25-index-pattern', default='{doc_table}_bm25_idx')
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--fusion', default='score')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--query-id-field', default='id')
    parser.add_argument('--query-ids-file', type=Path)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--skip-missing', action='store_true')
    parser.add_argument('--reuse-existing-output', action='store_true')
    parser.add_argument('--append-atoms', action='store_true')
    parser.add_argument('--reuse-loaded-atom-table', action='store_true')
    parser.add_argument('--skip-empty-atoms', action='store_true')
    parser.add_argument('--skip-build-plan', action='store_true')
    parser.add_argument('--reuse-checkout', action='store_true')
    parser.add_argument('--recreate-index', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--json-name', default='')
    parser.add_argument('--report-name', default='')
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_alphas(value: str) -> list[float]:
    alphas = [float(item) for item in parse_csv(value)]
    if not alphas:
        raise ValueError('--alphas must not be empty')
    return alphas


def qident(name: str) -> sql.Identifier:
    return sql.Identifier(name)


def fetch_indexed_datasets(
    *,
    dsn: str,
    base_schema: str,
) -> list[str]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            sql.SQL("""
                SELECT dataset
                FROM {}.dataset_manifest
                WHERE status = 'indexed'
                ORDER BY dataset
            """).format(qident(base_schema)),
        ).fetchall()
    return [str(row[0]) for row in rows]


def fetch_doc_tables(
    *,
    dsn: str,
    base_schema: str,
    datasets: list[str],
) -> dict[str, str]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            sql.SQL("""
                SELECT dataset, table_name
                FROM {}.dataset_manifest
                WHERE dataset = ANY(%s)
            """).format(qident(base_schema)),
            (datasets,),
        ).fetchall()
    mapping = {str(row[0]): str(row[1]) for row in rows}
    missing = sorted(set(datasets) - set(mapping))
    if missing:
        raise ValueError(f'datasets missing from manifest: {missing}')
    return mapping


def format_path(
    root: Path,
    pattern: str,
    *,
    alpha: float,
    dataset: str,
    surface: str,
) -> Path:
    rendered = pattern.format(
        alpha=f'{alpha:.8g}',
        alpha_label=alpha_label(alpha),
        dataset=dataset,
        surface=surface,
    )
    path = Path(rendered)
    if path.is_absolute():
        return path
    return root / path


def source_name(
    alpha: float,
    *,
    source_prefix: str = 'P1',
    zero_source_name: str = 'M549U',
) -> str:
    if abs(alpha) <= 1.0e-12:
        return zero_source_name
    return f'{source_prefix}-{alpha_label(alpha)}'


def bm25_index_name(args: argparse.Namespace, dataset: str, doc_table: str) -> str:
    return f'{args.base_schema}.' + args.bm25_index_pattern.format(
        dataset=dataset,
        doc_table=doc_table,
        safe_dataset=safe_name(dataset),
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def numeric_mean(values: list[Any]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, int | float) and value is not None
    ]
    if not numeric:
        return None
    return sum(numeric) / float(len(numeric))


def macro_by_source(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row['source']), []).append(row)

    macro: dict[str, dict[str, Any]] = {}
    for source, source_rows in grouped.items():
        summary: dict[str, Any] = {
            'dataset_count': len(source_rows),
            'query_count': sum(
                int(row['summary'].get('query_count', 0))
                for row in source_rows
            ),
        }
        for key in METRIC_KEYS:
            summary[key] = numeric_mean([
                row['summary'].get(key)
                for row in source_rows
            ])
        macro[source] = summary
    return macro


def recommendation(
    macro: dict[str, dict[str, Any]],
    *,
    source_prefix: str = 'P1',
) -> str:
    a010_label = f'{source_prefix}-a010'
    a0125_label = f'{source_prefix}-a0125'
    a010 = macro.get(a010_label)
    a0125 = macro.get(a0125_label)
    if a010 is None or a0125 is None:
        return 'keep P1-a010 as frozen default; fixed-alpha evidence incomplete.'

    ndcg_better = (
        float(a0125.get('ndcg_at_10') or 0.0)
        > float(a010.get('ndcg_at_10') or 0.0)
    )
    recall_ok = (
        float(a0125.get('recall_at_100') or 0.0)
        >= float(a010.get('recall_at_100') or 0.0)
    )
    mrr_ok = (
        float(a0125.get('mrr_at_20') or 0.0)
        >= float(a010.get('mrr_at_20') or 0.0)
    )
    if ndcg_better and recall_ok and mrr_ok:
        return f'promote {a0125_label} as fixed candidate on this surface.'
    return f'keep {a010_label} as frozen default on this surface.'


def metric_cell(value: Any) -> str:
    if value is None:
        return '-'
    return f'{float(value):.6f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M603 P1 Native Fixed-Alpha Matrix',
        '',
        f"- Surface: `{payload['surface']}`",
        f"- Datasets: `{', '.join(payload['datasets'])}`",
        f"- Alphas: `{payload['config']['alphas']}`",
        f"- Recommendation: {payload['recommendation']}",
        '',
        '## Macro',
        '',
        '| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@100 | CUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['macro'].items():
        lines.append(
            f'| `{source}` | {row["dataset_count"]} | '
            f'{row["query_count"]} | '
            f'{metric_cell(row.get("ndcg_at_10"))} | '
            f'{metric_cell(row.get("map_at_100"))} | '
            f'{metric_cell(row.get("recall_at_100"))} | '
            f'{metric_cell(row.get("mrr_at_20"))} | '
            f'{metric_cell(row.get("dense_overlap_at_100"))} | '
            f'{metric_cell(row.get("candidate_upper_bound"))} |'
        )

    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Source | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@100 | CUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['rows']:
        summary = row['summary']
        lines.append(
            f'| `{row["dataset"]}` | `{row["source"]}` | '
            f'{summary.get("query_count", 0)} | '
            f'{metric_cell(summary.get("ndcg_at_10"))} | '
            f'{metric_cell(summary.get("map_at_100"))} | '
            f'{metric_cell(summary.get("recall_at_100"))} | '
            f'{metric_cell(summary.get("mrr_at_20"))} | '
            f'{metric_cell(summary.get("dense_overlap_at_100"))} | '
            f'{metric_cell(summary.get("candidate_upper_bound"))} |'
        )

    lines.extend([
        '',
        '## Audit Boundary',
        '',
        '- Native path only: atom load -> model-backed or table-backed '
        'semantic query; hybrid mode additionally uses native BM25 candidates '
        'and `ii42_hybrid_fuse_candidates`.',
        '- Fixed alpha only; no learned gate, no alpha tuning.',
        '- Missing atom files are blockers unless `--skip-missing` is set.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def publish_args(
    args: argparse.Namespace,
    *,
    alpha: float,
    atom_jsonl: Path,
    dataset: str,
) -> argparse.Namespace:
    return argparse.Namespace(
        alpha=alpha,
        append_atoms=args.append_atoms,
        atom_jsonl=atom_jsonl,
        atom_space=args.atom_space,
        atom_table='',
        base_schema=args.base_schema,
        dataset=dataset,
        dsn=args.dsn,
        generation_id='',
        impact_head_size=args.impact_head_size,
        index_name='',
        model_id='',
        model_root=args.model_root,
        output=None,
        p1_schema=args.p1_schema,
        publish=not args.plan_only,
        recreate_index=args.recreate_index,
        reuse_checkout=args.reuse_checkout,
        reuse_loaded_atom_table=args.reuse_loaded_atom_table,
        semantic_atom_scale=args.semantic_atom_scale,
        semantic_atom_source=args.semantic_atom_source,
        skip_build_plan=args.skip_build_plan,
        skip_empty_atoms=args.skip_empty_atoms,
    )


def load_table_payload(
    args: argparse.Namespace,
    *,
    alpha: float,
    atom_jsonl: Path,
    dataset: str,
) -> dict[str, Any]:
    p_args = publish_args(
        args,
        alpha=alpha,
        atom_jsonl=atom_jsonl,
        dataset=dataset,
    )
    if args.table_backend_shared_alpha:
        p_args.alpha = float(args.table_backend_shared_alpha)
    names = resolved_names(p_args)
    if not args.reuse_loaded_atom_table:
        load_atom_table(p_args, names['atom_table'])
    return {
        'alpha': alpha,
        'atom_jsonl': str(atom_jsonl),
        'atom_table': f'{args.p1_schema}.{names["atom_table"]}',
        'build_plan': {
            'can_publish': None,
            'plan_only': False,
            'skipped': True,
            'validation': 'table-backed evaluator',
        },
        'dataset': dataset,
        'deployment_status': {},
        'generation_id': names['generation_id'],
        'index_name': '',
        'model_id': names['model_id'],
        'model_path': '',
        'published': False,
        'semantic_backend': args.semantic_backend,
    }


def planned_publish_payload(
    args: argparse.Namespace,
    *,
    alpha: float,
    atom_jsonl: Path,
    dataset: str,
) -> dict[str, Any]:
    p_args = publish_args(
        args,
        alpha=alpha,
        atom_jsonl=atom_jsonl,
        dataset=dataset,
    )
    names = resolved_names(p_args)
    return {
        'alpha': alpha,
        'atom_jsonl': str(atom_jsonl),
        'atom_table': f'{args.p1_schema}.{names["atom_table"]}',
        'build_plan': {
            'can_publish': None,
            'plan_only': True,
        },
        'dataset': dataset,
        'deployment_status': {},
        'generation_id': names['generation_id'],
        'index_name': f'{args.base_schema}.{names["index_name"]}',
        'model_id': names['model_id'],
        'model_path': str(args.model_root / names['model_id']),
        'published': False,
    }


def eval_args(
    args: argparse.Namespace,
    *,
    alpha: float,
    bm25_index_regclass: str,
    dense_ranking_jsonl: Path | None,
    doc_atom_table: str,
    docs_table: str,
    index_regclass: str,
    query_atoms_jsonl: Path,
    dataset: str,
) -> argparse.Namespace:
    return argparse.Namespace(
        base_schema=args.base_schema,
        atom_index_tablespace=args.atom_index_tablespace,
        atom_postings_head_table=args.atom_postings_head_table,
        atom_postings_table=args.atom_postings_table,
        bm25_candidate_k=args.bm25_candidate_k,
        bm25_index_regclass=bm25_index_regclass,
        bm25_normalizer=args.bm25_normalizer,
        bm25_weight=alpha,
        dataset=dataset,
        dense_ranking_jsonl=dense_ranking_jsonl,
        doc_atom_table=doc_atom_table,
        docs_table=docs_table,
        dsn=args.dsn,
        ensure_atom_gin_index=args.ensure_atom_gin_index,
        ensure_atom_postings_head_table=args.ensure_atom_postings_head_table,
        ensure_atom_postings_table=args.ensure_atom_postings_table,
        fusion=args.fusion,
        generation_id_file=getattr(args, 'generation_id_file', None),
        generation_ids=getattr(args, 'generation_ids', ''),
        generation_table=getattr(args, 'generation_table', 'ii42_p1.generations'),
        index_regclass=index_regclass,
        k=args.k,
        limit_queries=args.limit_queries,
        output_json=None,
        output_md=None,
        query_mode=args.query_mode,
        query_atoms_jsonl=query_atoms_jsonl,
        query_id_field=args.query_id_field,
        query_ids_file=args.query_ids_file,
        relevance_trace_output_jsonl=None,
        postings_head_atom_batch_size=args.postings_head_atom_batch_size,
        postings_head_size=args.postings_head_size,
        rrf_k=args.rrf_k,
        semantic_backend=args.semantic_backend,
        semantic_candidate_k=args.semantic_candidate_k,
        semantic_normalizer=args.semantic_normalizer,
        semantic_weight=max(0.0, 1.0 - alpha),
    )


def maybe_dense_path(
    args: argparse.Namespace,
    *,
    alpha: float,
    dataset: str,
) -> Path | None:
    if args.dense_ranking_root is None:
        return None
    path = format_path(
        args.dense_ranking_root,
        args.dense_ranking_pattern,
        alpha=alpha,
        dataset=dataset,
        surface=args.surface,
    )
    return path if path.exists() else None


def run_dataset_alpha(
    args: argparse.Namespace,
    *,
    alpha: float,
    dataset: str,
    doc_table: str,
) -> dict[str, Any] | None:
    query_root = args.query_atom_root or args.doc_atom_root
    doc_atoms = format_path(
        args.doc_atom_root,
        args.doc_atom_pattern,
        alpha=alpha,
        dataset=dataset,
        surface=args.surface,
    )
    query_atoms = format_path(
        query_root,
        args.query_atom_pattern,
        alpha=alpha,
        dataset=dataset,
        surface=args.surface,
    )
    missing = [
        str(path)
        for path in (doc_atoms, query_atoms)
        if not path.exists()
    ]
    source = source_name(
        alpha,
        source_prefix=args.source_prefix,
        zero_source_name=args.zero_source_name,
    )
    unit_dir = args.output_root / args.surface / dataset / source
    if args.plan_only:
        publish_payload = planned_publish_payload(
            args,
            alpha=alpha,
            atom_jsonl=doc_atoms,
            dataset=dataset,
        )
        return {
            'alpha': alpha,
            'atom_jsonl': str(doc_atoms),
            'bm25_index_name': bm25_index_name(args, dataset, doc_table),
            'dataset': dataset,
            'doc_table': f'{args.base_schema}.{doc_table}',
            'eval_json': None,
            'index_name': publish_payload['index_name'],
            'missing': missing,
            'publish_json': None,
            'query_atoms_jsonl': str(query_atoms),
            'source': source,
            'status': 'planned',
            'summary': {'query_count': 0},
        }
    if missing:
        if args.skip_missing:
            return {
                'alpha': alpha,
                'dataset': dataset,
                'missing': missing,
                'source': source,
                'status': 'missing',
            }
        raise FileNotFoundError('missing atom JSONL: ' + ', '.join(missing))

    publish_json = unit_dir / 'publish.json'
    eval_json = unit_dir / 'eval.json'
    if (
        args.reuse_existing_output
        and not args.plan_only
        and publish_json.exists()
        and eval_json.exists()
    ):
        eval_payload = json.loads(eval_json.read_text(encoding='utf-8'))
        publish_payload = json.loads(publish_json.read_text(encoding='utf-8'))
        return {
            'alpha': alpha,
            'atom_jsonl': str(doc_atoms),
            'dataset': dataset,
            'eval_json': str(eval_json),
            'index_name': publish_payload['index_name'],
            'publish_json': str(publish_json),
            'query_atoms_jsonl': str(query_atoms),
            'source': source,
            'status': 'ok',
            'summary': eval_payload['summary'],
        }

    if args.semantic_backend in {
        'table',
        'postings',
        'postings_head',
        'generation_shards',
    }:
        publish_payload = load_table_payload(
            args,
            alpha=alpha,
            atom_jsonl=doc_atoms,
            dataset=dataset,
        )
    else:
        publish_payload = run_publish(
            publish_args(
                args,
                alpha=alpha,
                atom_jsonl=doc_atoms,
                dataset=dataset,
            ),
        )
    if args.plan_only:
        summary = {'query_count': 0}
        eval_payload = None
    else:
        eval_payload = evaluate_native_atoms(
            eval_args(
                args,
                alpha=alpha,
                bm25_index_regclass=bm25_index_name(args, dataset, doc_table),
                dense_ranking_jsonl=maybe_dense_path(
                    args,
                    alpha=alpha,
                    dataset=dataset,
                ),
                doc_atom_table=publish_payload['atom_table'],
                docs_table=f'{args.base_schema}.{doc_table}',
                index_regclass=publish_payload.get('index_name') or '',
                query_atoms_jsonl=query_atoms,
                dataset=dataset,
            ),
        )
        summary = eval_payload['summary']

    write_json(unit_dir / 'publish.json', publish_payload)
    if eval_payload is not None:
        write_json(unit_dir / 'eval.json', eval_payload)
        render_eval_markdown(unit_dir / 'eval.md', eval_payload)

    return {
        'alpha': alpha,
        'atom_jsonl': str(doc_atoms),
        'dataset': dataset,
        'eval_json': str(unit_dir / 'eval.json') if eval_payload else None,
        'index_name': publish_payload['index_name'],
        'publish_json': str(unit_dir / 'publish.json'),
        'query_atoms_jsonl': str(query_atoms),
        'source': source,
        'status': 'ok',
        'summary': summary,
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    alphas = parse_alphas(args.alphas)
    datasets = parse_csv(args.datasets)
    if not datasets:
        datasets = fetch_indexed_datasets(
            dsn=args.dsn,
            base_schema=args.base_schema,
        )
    if not datasets:
        raise ValueError('no datasets were selected')
    doc_tables = fetch_doc_tables(
        dsn=args.dsn,
        base_schema=args.base_schema,
        datasets=datasets,
    )

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for dataset in datasets:
        for alpha in alphas:
            row = run_dataset_alpha(
                args,
                alpha=alpha,
                dataset=dataset,
                doc_table=doc_tables[dataset],
            )
            if row is None:
                continue
            if row.get('status') in {'ok', 'planned'}:
                rows.append(row)
            else:
                skipped.append(row)

    macro = macro_by_source(rows)
    return {
        'config': {
            'alphas': alphas,
            'base_schema': args.base_schema,
            'doc_atom_pattern': args.doc_atom_pattern,
            'doc_atom_root': str(args.doc_atom_root),
            'atom_index_tablespace': args.atom_index_tablespace or None,
            'atom_postings_head_table': args.atom_postings_head_table or None,
            'atom_postings_table': args.atom_postings_table or None,
            'k': args.k,
            'limit_queries': args.limit_queries,
            'generation_id_file': (
                str(args.generation_id_file)
                if args.generation_id_file is not None else None
            ),
            'generation_ids': args.generation_ids or None,
            'generation_table': args.generation_table,
            'p1_schema': args.p1_schema,
            'plan_only': bool(args.plan_only),
            'query_mode': args.query_mode,
            'query_atom_pattern': args.query_atom_pattern,
            'query_atom_root': str(args.query_atom_root or args.doc_atom_root),
            'query_ids_file': (
                str(args.query_ids_file)
                if args.query_ids_file is not None else None
            ),
            'reuse_loaded_atom_table': bool(args.reuse_loaded_atom_table),
            'semantic_backend': args.semantic_backend,
            'source_prefix': args.source_prefix,
            'postings_head_size': args.postings_head_size,
            'postings_head_atom_batch_size': args.postings_head_atom_batch_size,
            'table_backend_shared_alpha': args.table_backend_shared_alpha or None,
            'zero_source_name': args.zero_source_name,
            'skip_build_plan': bool(args.skip_build_plan),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': datasets,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'macro': macro,
        'manifest': {
            'native_path': (
                'load atoms -> model-backed or table-backed semantic query -> '
                'native hybrid fuse'
            ),
            'schema': 'm603_p1_native_fixed_alpha_matrix_v1',
            'source_boundary': 'fixed P1 alpha only; no learned gate',
        },
        'recommendation': recommendation(
            macro,
            source_prefix=args.source_prefix,
        ),
        'rows': rows,
        'skipped': skipped,
        'surface': args.surface,
    }


def main() -> int:
    args = parse_args()
    payload = build_payload(args)
    json_name = args.json_name or f'm603_p1_native_{args.surface}_matrix.json'
    report_name = args.report_name or f'm603_p1_native_{args.surface}_matrix.md'
    json_path = args.output_root / json_name
    report_path = args.output_root / report_name
    write_json(json_path, payload)
    render_markdown(report_path, payload)
    print(json.dumps({
        'json': str(json_path),
        'macro': payload['macro'],
        'recommendation': payload['recommendation'],
        'report': str(report_path),
        'rows': len(payload['rows']),
        'skipped': len(payload['skipped']),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
