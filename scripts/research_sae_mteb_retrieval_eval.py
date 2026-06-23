#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence


DEFAULT_BENCHMARK = 'MTEB(eng, v2)'
DEFAULT_EMBED_MODEL = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_K_VALUES = (1, 3, 5, 10, 20, 100, 1000)
DEFAULT_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run local MTEB retrieval evaluation through the existing '
            'SAE full-corpus evaluator. This is intended for local training '
            'iteration, not official MTEB submission.'
        ),
    )
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--benchmark', default=DEFAULT_BENCHMARK)
    parser.add_argument(
        '--tasks',
        nargs='+',
        default=[],
        help='Optional explicit MTEB task names. Defaults to benchmark Retrieval tasks.',
    )
    parser.add_argument('--task-limit', type=int, default=0)
    parser.add_argument('--splits', nargs='+', default=[])
    parser.add_argument('--subsets', nargs='+', default=[])
    parser.add_argument('--list-tasks', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument(
        '--skip-prepare',
        action='store_true',
        help='Reuse existing materialized task roots.',
    )
    parser.add_argument('--run-embedding', action='store_true')
    parser.add_argument('--run-eval', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--force-embed', action='store_true')
    parser.add_argument('--force-eval', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--num-proc', type=int, default=None)

    parser.add_argument('--id-prefix', default='mteb-eng-v2')
    parser.add_argument('--namespace-ids', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-text-chars', type=int, default=0)
    parser.add_argument('--min-text-chars', type=int, default=0)
    parser.add_argument('--max-eval-queries', type=int, default=0)
    parser.add_argument('--query-sample-seed', type=int, default=130)

    parser.add_argument('--python', default=sys.executable)
    parser.add_argument(
        '--embedding-script',
        type=Path,
        default=Path('scripts/research_sae_m130_st_embed_jsonl.py'),
    )
    parser.add_argument(
        '--eval-script',
        type=Path,
        default=Path('scripts/research_sae_m110_full_corpus_index_eval.py'),
    )
    parser.add_argument(
        '--checkpoint-scales-script',
        type=Path,
        default=Path('scripts/research_sae_checkpoint_scales.py'),
    )

    parser.add_argument('--model-id', default=DEFAULT_EMBED_MODEL)
    parser.add_argument('--embedding-device', default='cuda')
    parser.add_argument('--doc-embed-batch-size', type=int, default=8)
    parser.add_argument('--query-embed-batch-size', type=int, default=32)
    parser.add_argument('--encode-buffer-size', type=int, default=0)
    parser.add_argument('--normalize-embeddings', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--embed-max-seq-length', type=int, default=0)
    parser.add_argument('--embed-max-text-chars', type=int, default=0)

    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--eval-device', default='cuda')
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--eval-doc-batch-size', type=int, default=2048)
    parser.add_argument('--eval-query-batch-size', type=int, default=64)
    parser.add_argument(
        '--bm25-cache-root',
        type=Path,
        default=None,
        help=(
            'Optional directory for per-task m110 BM25 index caches. Cache '
            'filenames are derived from the materialized task unit directory.'
        ),
    )
    parser.add_argument('--skip-sae', action='store_true')
    parser.add_argument('--no-checkpoint-scales', action='store_true')
    parser.add_argument('--score-fusion-sae-weight', type=float, default=None)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=None)
    parser.add_argument('--score-fusion-dense-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-sae-fusion-mode',
        choices=['additive', 'residual', 'excess', 'checkpoint'],
        default='checkpoint',
    )
    parser.add_argument('--bm25-sae-fixed-policy', action='append', default=[])
    parser.add_argument('--allow-missing-rankings', action='store_true')
    parser.add_argument('--sources', nargs='+', default=list(DEFAULT_SOURCES))
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[mteb_eval] {message}', flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def jsonl_row_count(path: Path) -> int:
    return sum(1 for _row in read_jsonl(path))


def embedded_output_complete(input_path: Path, output_path: Path) -> bool:
    if not output_path.exists():
        return False
    try:
        input_count = jsonl_row_count(input_path)
        output_count = jsonl_row_count(output_path)
    except Exception as exc:  # noqa: BLE001
        log(f'embedding output needs resume; failed to inspect {output_path}: {exc}')
        return False
    return output_count >= input_count


def safe_name(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value).strip('_') or 'default'


def compact_text(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(jsonable(value), ensure_ascii=False, sort_keys=True)
    return re.sub(r'\s+', ' ', text.replace('\x00', ' ')).strip()


def truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(key): jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [jsonable(item) for item in value]
        return str(value)


def row_id(row: dict[str, Any]) -> str:
    value = row.get('id', row.get('_id'))
    if value is None:
        raise ValueError(f'Missing id/_id field in row: {row}')
    return str(value)


def row_text(row: dict[str, Any], *, is_query: bool, max_chars: int) -> str:
    text = compact_text(row.get('text', row.get('query', '')))
    instruction = compact_text(row.get('instruction'))
    title = compact_text(row.get('title'))
    parts: list[str] = []
    if instruction:
        parts.append(instruction)
    if title and not is_query and not text.lower().startswith(title.lower()):
        parts.append(title)
    if text:
        parts.append(text)
    return truncate_text('\n'.join(parts), max_chars)


def namespaced_id(
    *,
    raw_id: str,
    prefix: str,
    task_name: str,
    subset: str,
    split: str,
    kind: str,
    enabled: bool,
) -> str:
    if not enabled:
        return raw_id
    return f'{prefix}:{task_name}:{subset}:{split}:{kind}:{raw_id}'


def load_mteb_tasks(args: argparse.Namespace) -> list[Any]:
    try:
        import mteb
    except ImportError as exc:
        raise SystemExit(
            'The mteb package is required. Install in the eval environment, '
            'for example: pip install mteb'
        ) from exc

    if args.tasks:
        tasks = list(mteb.get_tasks(tasks=args.tasks))
    else:
        benchmark = mteb.get_benchmark(args.benchmark)
        if hasattr(mteb, 'filter_tasks'):
            tasks = list(mteb.filter_tasks(benchmark, task_types=['Retrieval']))
        else:
            benchmark_tasks = list(getattr(benchmark, 'tasks', benchmark))
            tasks = [
                task for task in benchmark_tasks
                if getattr(task.metadata, 'type', None) == 'Retrieval'
            ]
    if args.task_limit > 0:
        tasks = tasks[:args.task_limit]
    return tasks


def task_name(task: Any) -> str:
    metadata = getattr(task, 'metadata', None)
    return str(getattr(metadata, 'name', task.__class__.__name__))


def task_main_score(task: Any) -> str:
    metadata = getattr(task, 'metadata', None)
    value = getattr(metadata, 'main_score', None) or 'ndcg_at_10'
    return normalize_metric_name(str(value))


def normalize_metric_name(value: str) -> str:
    text = value.strip().lower()
    text = text.replace('@', '_at_')
    text = text.replace('-', '_')
    text = re.sub(r'[^a-z0-9_]+', '_', text)
    text = re.sub(r'_+', '_', text).strip('_')
    aliases = {
        'ndcg_10': 'ndcg_at_10',
        'map_100': 'map_at_100',
        'recall_100': 'recall_at_100',
        'mrr_10': 'mrr_at_10',
    }
    return aliases.get(text, text)


def ensure_task_loaded(task: Any, *, num_proc: int | None) -> None:
    if not getattr(task, 'data_loaded', False):
        task.load_data(num_proc=num_proc)
    converter = getattr(task, 'convert_v1_dataset_format_to_v2', None)
    if callable(converter):
        converter(num_proc=num_proc)


def iter_task_data(
    task: Any,
    *,
    selected_splits: set[str],
    selected_subsets: set[str],
) -> Iterable[tuple[str, str, dict[str, Any]]]:
    dataset = getattr(task, 'dataset')
    for subset, split_map in dataset.items():
        subset_name = str(subset)
        if selected_subsets and subset_name not in selected_subsets:
            continue
        for split, split_data in split_map.items():
            split_name = str(split)
            if selected_splits and split_name not in selected_splits:
                continue
            yield subset_name, split_name, split_data


def output_root_for_unit(
    work_root: Path,
    *,
    task_name_: str,
    subset: str,
    split: str,
) -> Path:
    base = safe_name(task_name_)
    suffix_parts = []
    if subset != 'default':
        suffix_parts.append(safe_name(subset))
    if split != 'test':
        suffix_parts.append(safe_name(split))
    if suffix_parts:
        base = f'{base}__{"__".join(suffix_parts)}'
    return work_root / 'tasks' / base


def prepare_unit(
    *,
    args: argparse.Namespace,
    task: Any,
    subset: str,
    split: str,
    split_data: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    name = task_name(task)
    corpus = split_data['corpus']
    queries = split_data['queries']
    qrels_raw = split_data['relevant_docs']

    doc_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    doc_id_map: dict[str, str] = {}
    query_id_map: dict[str, str] = {}

    for row in corpus:
        row_dict = dict(row)
        raw = row_id(row_dict)
        text = row_text(row_dict, is_query=False, max_chars=args.max_text_chars)
        if len(text) < args.min_text_chars:
            continue
        mapped = namespaced_id(
            raw_id=raw,
            prefix=args.id_prefix,
            task_name=name,
            subset=subset,
            split=split,
            kind='d',
            enabled=args.namespace_ids,
        )
        doc_id_map[raw] = mapped
        doc_rows.append(
            {
                'id': mapped,
                'metadata': {
                    'mteb_raw_id': raw,
                    'mteb_split': split,
                    'mteb_subset': subset,
                    'mteb_task': name,
                },
                'text': text,
            },
        )

    qrel_query_ids = {str(query_id) for query_id in qrels_raw}
    for row in queries:
        row_dict = dict(row)
        raw = row_id(row_dict)
        if raw not in qrel_query_ids:
            continue
        text = row_text(row_dict, is_query=True, max_chars=args.max_text_chars)
        if len(text) < args.min_text_chars:
            continue
        mapped = namespaced_id(
            raw_id=raw,
            prefix=args.id_prefix,
            task_name=name,
            subset=subset,
            split=split,
            kind='q',
            enabled=args.namespace_ids,
        )
        query_id_map[raw] = mapped
        query_rows.append(
            {
                'id': mapped,
                'metadata': {
                    'mteb_raw_id': raw,
                    'mteb_split': split,
                    'mteb_subset': subset,
                    'mteb_task': name,
                },
                'text': text,
            },
        )

    qrels: dict[str, dict[str, float]] = {}
    dropped_query_qrels = 0
    dropped_doc_qrels = 0
    for raw_query_id, docs in qrels_raw.items():
        query_id = query_id_map.get(str(raw_query_id))
        if query_id is None:
            dropped_query_qrels += len(docs)
            continue
        for raw_doc_id, score_value in docs.items():
            score = float(score_value)
            if score <= 0.0:
                continue
            doc_id = doc_id_map.get(str(raw_doc_id))
            if doc_id is None:
                dropped_doc_qrels += 1
                continue
            current = qrels.setdefault(query_id, {}).get(doc_id)
            if current is None or score > current:
                qrels[query_id][doc_id] = score

    if args.max_eval_queries > 0 and len(qrels) > args.max_eval_queries:
        rng = random.Random(args.query_sample_seed)
        sampled = set(rng.sample(sorted(qrels), k=args.max_eval_queries))
        qrels = {query_id: values for query_id, values in qrels.items() if query_id in sampled}
        query_rows = [row for row in query_rows if row['id'] in sampled]

    if not doc_rows:
        raise ValueError(f'{name}/{subset}/{split}: no documents after filtering')
    if not qrels:
        raise ValueError(f'{name}/{subset}/{split}: no positive qrels after filtering')
    qrel_query_set = set(qrels)
    query_rows = [row for row in query_rows if row['id'] in qrel_query_set]

    output_root.mkdir(parents=True, exist_ok=True)
    documents_count = write_jsonl(output_root / 'documents.input.jsonl', doc_rows)
    queries_count = write_jsonl(output_root / 'queries.input.jsonl', query_rows)
    write_json(output_root / 'quality_qrels.json', qrels)
    summary = {
        'benchmark': args.benchmark,
        'documents': documents_count,
        'dropped_doc_qrels': dropped_doc_qrels,
        'dropped_query_qrels': dropped_query_qrels,
        'id_prefix': args.id_prefix,
        'main_score': task_main_score(task),
        'max_eval_queries': args.max_eval_queries,
        'max_text_chars': args.max_text_chars,
        'namespace_ids': args.namespace_ids,
        'output_root': str(output_root),
        'qrel_queries': len(qrels),
        'qrels': sum(len(row) for row in qrels.values()),
        'queries': queries_count,
        'query_sample_seed': args.query_sample_seed,
        'split': split,
        'subset': subset,
        'task': name,
    }
    write_json(output_root / 'mteb_retrieval_prepare_summary.json', summary)
    return summary


def existing_unit_summary(output_root: Path) -> dict[str, Any]:
    summary_path = output_root / 'mteb_retrieval_prepare_summary.json'
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    return read_json(summary_path)


def command_text(argv: Sequence[str]) -> str:
    return ' '.join(str(part) for part in argv)


def run_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    dry_run: bool,
) -> None:
    log(command_text(argv))
    if dry_run:
        return
    subprocess.run([str(part) for part in argv], cwd=cwd, check=True)


def embed_unit(args: argparse.Namespace, *, repo_root: Path, output_root: Path) -> None:
    docs_done = embedded_output_complete(
        output_root / 'documents.input.jsonl',
        output_root / 'documents.jsonl',
    )
    queries_done = embedded_output_complete(
        output_root / 'queries.input.jsonl',
        output_root / 'queries.jsonl',
    )
    if docs_done and queries_done and not args.force_embed:
        log(f'skip embedding {output_root}; outputs already exist')
        return

    common = [
        args.python,
        str(args.embedding_script),
        '--model-id',
        args.model_id,
        '--device',
        args.embedding_device,
        '--resume',
        '--progress-every',
        '1000',
    ]
    if args.encode_buffer_size > 0:
        common += ['--encode-buffer-size', str(args.encode_buffer_size)]
    if args.normalize_embeddings:
        common.append('--normalize')
    if args.trust_remote_code:
        common.append('--trust-remote-code')
    if args.embed_max_seq_length > 0:
        common += ['--max-seq-length', str(args.embed_max_seq_length)]
    if args.embed_max_text_chars > 0:
        common += ['--max-text-chars', str(args.embed_max_text_chars)]

    if args.force_embed or not docs_done:
        run_command(
            [
                *common,
                '--input',
                str(output_root / 'documents.input.jsonl'),
                '--output',
                str(output_root / 'documents.jsonl'),
                '--batch-size',
                str(args.doc_embed_batch_size),
            ],
            cwd=repo_root,
            dry_run=args.dry_run,
        )
    if args.force_embed or not queries_done:
        run_command(
            [
                *common,
                '--input',
                str(output_root / 'queries.input.jsonl'),
                '--output',
                str(output_root / 'queries.jsonl'),
                '--batch-size',
                str(args.query_embed_batch_size),
            ],
            cwd=repo_root,
            dry_run=args.dry_run,
        )


def checkpoint_scales(
    args: argparse.Namespace,
    *,
    repo_root: Path,
) -> tuple[float, float]:
    if args.score_fusion_sae_weight is not None and args.score_fusion_bm25_weight is not None:
        return args.score_fusion_sae_weight, args.score_fusion_bm25_weight
    if args.no_checkpoint_scales or args.checkpoint is None:
        return (
            args.score_fusion_sae_weight
            if args.score_fusion_sae_weight is not None
            else 1.0,
            args.score_fusion_bm25_weight
            if args.score_fusion_bm25_weight is not None
            else 1.0,
        )

    completed = subprocess.run(
        [
            args.python,
            str(args.checkpoint_scales_script),
            str(args.checkpoint),
        ],
        cwd=repo_root,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    parts = completed.stdout.strip().split()
    if len(parts) != 2:
        raise ValueError(
            f'Unexpected checkpoint scale output: {completed.stdout!r}',
        )
    return float(parts[0]), float(parts[1])


def eval_unit(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    output_root: Path,
    sae_weight: float,
    bm25_weight: float,
) -> None:
    eval_dir = output_root / 'eval'
    eval_json = eval_dir / 'm110_full_corpus_index_eval.json'
    rankings_jsonl = eval_dir / 'm110_full_corpus_rankings.jsonl'
    if eval_json.exists() and rankings_jsonl.exists() and not args.force_eval:
        log(f'skip eval {output_root}; outputs already exist')
        return
    if not args.skip_sae and args.checkpoint is None:
        raise ValueError('--checkpoint is required unless --skip-sae is set')

    argv = [
        args.python,
        str(args.eval_script),
        '--corpus-root',
        str(output_root),
        '--output-dir',
        str(eval_dir),
        '--write-rankings',
        '--top-k',
        str(args.top_k),
        '--doc-batch-size',
        str(args.eval_doc_batch_size),
        '--query-batch-size',
        str(args.eval_query_batch_size),
        '--device',
        args.eval_device,
        '--score-fusion-sae-weight',
        str(sae_weight),
        '--score-fusion-bm25-weight',
        str(bm25_weight),
        '--score-fusion-dense-weight',
        str(args.score_fusion_dense_weight),
        '--bm25-sae-fusion-mode',
        args.bm25_sae_fusion_mode,
        '--doc-active-k',
        str(args.doc_active_k),
        '--query-active-k',
        str(args.query_active_k),
        '--max-df-ratio',
        str(args.max_df_ratio),
    ]
    if args.checkpoint is not None:
        argv += ['--checkpoint', str(args.checkpoint)]
    if args.bm25_cache_root is not None:
        argv += [
            '--bm25-cache',
            str(args.bm25_cache_root / f'{safe_name(output_root.name)}.pkl'),
        ]
    if args.skip_sae:
        argv.append('--skip-sae')
    for policy in args.bm25_sae_fixed_policy:
        argv += ['--bm25-sae-fixed-policy', policy]
    run_command(argv, cwd=repo_root, dry_run=args.dry_run)


def read_rankings(path: Path) -> dict[str, dict[str, list[tuple[str, float]]]]:
    by_source: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(dict)
    for row in read_jsonl(path):
        query_id = str(row['query_id'])
        for key, value in row.items():
            if key in {'query_id', 'query_text', 'relevant'}:
                continue
            if not isinstance(value, list):
                continue
            pairs: list[tuple[str, float]] = []
            for item in value:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    pairs.append((str(item[0]), float(item[1])))
            by_source[key][query_id] = pairs
    return by_source


def average(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 5) if values else 0.0


def score_ranking(
    *,
    ranking: Sequence[tuple[str, float]],
    qrels: dict[str, float],
    k_values: Sequence[int],
) -> dict[str, float]:
    relevant = {doc_id: float(score) for doc_id, score in qrels.items() if float(score) > 0.0}
    rel_count = len(relevant)
    ordered_docs = [doc_id for doc_id, _score in ranking]
    ideal_scores = sorted(relevant.values(), reverse=True)
    output: dict[str, float] = {}

    for k in k_values:
        top_docs = ordered_docs[:k]
        hits = 0
        precision_sum = 0.0
        dcg = 0.0
        rr = 0.0
        for rank, doc_id in enumerate(top_docs, start=1):
            rel = relevant.get(doc_id, 0.0)
            if rel > 0.0:
                hits += 1
                precision_sum += hits / rank
                if rr == 0.0:
                    rr = 1.0 / rank
            dcg += rel / math.log2(rank + 1)
        idcg = sum(
            score / math.log2(rank + 1)
            for rank, score in enumerate(ideal_scores[:k], start=1)
        )
        output[f'ndcg_at_{k}'] = dcg / idcg if idcg > 0.0 else 0.0
        output[f'map_at_{k}'] = precision_sum / rel_count if rel_count else 0.0
        output[f'recall_at_{k}'] = hits / rel_count if rel_count else 0.0
        output[f'precision_at_{k}'] = hits / k if k else 0.0
        output[f'mrr_at_{k}'] = rr
        output[f'hit_rate_at_{k}'] = 1.0 if hits else 0.0
    output['accuracy'] = output.get('recall_at_1', 0.0)
    return output


def score_source(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    k_values: Sequence[int],
    allow_missing: bool,
) -> dict[str, Any] | None:
    query_scores: list[dict[str, float]] = []
    missing: list[str] = []
    non_empty = False
    for query_id, rel in qrels.items():
        ranking = rankings.get(query_id)
        if ranking is None:
            missing.append(query_id)
            if not allow_missing:
                continue
            ranking = []
        if ranking:
            non_empty = True
        query_scores.append(
            score_ranking(ranking=ranking, qrels=rel, k_values=k_values),
        )
    if missing and not allow_missing:
        raise ValueError(
            f'Rankings missing {len(missing)} qrels-backed queries; '
            f'first missing query: {missing[0]}',
        )
    if not non_empty:
        return None

    metric_names = sorted(query_scores[0])
    return {
        'metrics': {
            name: average([row[name] for row in query_scores])
            for name in metric_names
        },
        'missing_queries': len(missing),
        'queries': len(query_scores),
    }


def score_unit(
    *,
    args: argparse.Namespace,
    summary: dict[str, Any],
    output_root: Path,
) -> dict[str, Any] | None:
    rankings_path = output_root / 'eval' / 'm110_full_corpus_rankings.jsonl'
    if not rankings_path.exists():
        log(f'skip scoring {output_root}; missing {rankings_path}')
        return None
    qrels = read_json(output_root / 'quality_qrels.json')
    by_source = read_rankings(rankings_path)
    source_scores: dict[str, Any] = {}
    requested = set(args.sources)
    requested.update(
        source for source in by_source
        if source.startswith('bm25_sae_policy_')
    )
    for source in sorted(requested):
        if source not in by_source:
            continue
        scored = score_source(
            rankings=by_source[source],
            qrels=qrels,
            k_values=DEFAULT_K_VALUES,
            allow_missing=args.allow_missing_rankings,
        )
        if scored is not None:
            source_scores[source] = scored

    payload = {
        'main_score': summary.get('main_score') or 'ndcg_at_10',
        'output_root': str(output_root),
        'sources': source_scores,
        'split': summary['split'],
        'subset': summary['subset'],
        'task': summary['task'],
    }
    write_json(output_root / 'eval' / 'mteb_retrieval_scores.json', payload)
    return payload


def summarize_scores(unit_scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    task_source_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    unit_rows: list[dict[str, Any]] = []
    for unit in unit_scores:
        main_score = normalize_metric_name(unit.get('main_score') or 'ndcg_at_10')
        for source, source_payload in unit['sources'].items():
            metrics = source_payload['metrics']
            if main_score not in metrics:
                main_score = 'ndcg_at_10'
            value = float(metrics.get(main_score, 0.0))
            task_source_values[unit['task']][source].append(value)
            unit_rows.append(
                {
                    'main_metric': main_score,
                    'main_score': value,
                    'source': source,
                    'split': unit['split'],
                    'subset': unit['subset'],
                    'task': unit['task'],
                    'metrics': metrics,
                },
            )

    task_rows: list[dict[str, Any]] = []
    benchmark_values: dict[str, list[float]] = defaultdict(list)
    for task, sources in sorted(task_source_values.items()):
        for source, values in sorted(sources.items()):
            value = average(values)
            benchmark_values[source].append(value)
            task_rows.append(
                {
                    'main_score': value,
                    'source': source,
                    'task': task,
                    'units': len(values),
                },
            )

    source_macro = {
        source: {
            'main_score': average(values),
            'tasks': len(values),
        }
        for source, values in sorted(benchmark_values.items())
    }
    return {
        'source_macro': source_macro,
        'task_rows': task_rows,
        'unit_rows': unit_rows,
    }


def fmt_float(value: Any) -> str:
    if value is None:
        return 'pending'
    return f'{float(value):.5f}'


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# MTEB Retrieval Local Matrix',
        '',
        f"Benchmark: `{payload['config']['benchmark']}`",
        f"Generated at: `{payload['created_at']}`",
        '',
        'This report is for local model iteration only. It scores rankings '
        'from the project SAE evaluator with MTEB-style graded qrels.',
        '',
        '## Macro Mean',
        '',
        '| Source | Main score | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in payload['summary']['source_macro'].items():
        lines.append(
            f"| `{source}` | {fmt_float(row['main_score'])} | {row['tasks']} |",
        )

    lines.extend([
        '',
        '## Task Mean',
        '',
        '| Task | Source | Main score | Units |',
        '| --- | --- | ---: | ---: |',
    ])
    for row in payload['summary']['task_rows']:
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{fmt_float(row['main_score'])} | {row['units']} |",
        )

    lines.extend([
        '',
        '## Unit Detail',
        '',
        '| Task | Subset | Split | Source | Main | NDCG@10 | MAP@100 | R@100 | MRR@10 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        metrics = row['metrics']
        lines.append(
            f"| `{row['task']}` | `{row['subset']}` | `{row['split']}` | "
            f"`{row['source']}` | {fmt_float(row['main_score'])} | "
            f"{fmt_float(metrics.get('ndcg_at_10'))} | "
            f"{fmt_float(metrics.get('map_at_100'))} | "
            f"{fmt_float(metrics.get('recall_at_100'))} | "
            f"{fmt_float(metrics.get('mrr_at_10'))} |",
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    args.work_root.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        args.skip_prepare = True
        args.run_embedding = False
        args.run_eval = False

    tasks: list[Any] = []
    if args.list_tasks or not args.skip_prepare:
        tasks = load_mteb_tasks(args)
    if args.list_tasks:
        for task in tasks:
            print(task_name(task))
        return 0

    selected_splits = set(args.splits)
    selected_subsets = set(args.subsets)
    unit_summaries: list[tuple[Path, dict[str, Any]]] = []
    if not args.skip_prepare:
        for task in tasks:
            name = task_name(task)
            log(f'loading {name}')
            ensure_task_loaded(task, num_proc=args.num_proc)
            for subset, split, split_data in iter_task_data(
                task,
                selected_splits=selected_splits,
                selected_subsets=selected_subsets,
            ):
                output_root = output_root_for_unit(
                    args.work_root,
                    task_name_=name,
                    subset=subset,
                    split=split,
                )
                log(f'prepare {name}/{subset}/{split} -> {output_root}')
                summary = prepare_unit(
                    args=args,
                    task=task,
                    subset=subset,
                    split=split,
                    split_data=split_data,
                    output_root=output_root,
                )
                unit_summaries.append((output_root, summary))
    else:
        requested_task_names = set(args.tasks)
        for task_dir in sorted((args.work_root / 'tasks').glob('*')):
            if task_dir.is_dir():
                summary = existing_unit_summary(task_dir)
                if requested_task_names and (
                    summary['task'] not in requested_task_names
                    and task_dir.name not in requested_task_names
                ):
                    continue
                unit_summaries.append((task_dir, summary))

    if args.prepare_only:
        log(f'prepared {len(unit_summaries)} task units under {args.work_root}')
        return 0

    if args.run_embedding:
        for output_root, _summary in unit_summaries:
            embed_unit(args, repo_root=repo_root, output_root=output_root)

    sae_weight, bm25_weight = checkpoint_scales(args, repo_root=repo_root)
    if args.run_eval:
        for output_root, _summary in unit_summaries:
            eval_unit(
                args,
                repo_root=repo_root,
                output_root=output_root,
                sae_weight=sae_weight,
                bm25_weight=bm25_weight,
            )

    unit_scores = [
        scored
        for output_root, summary in unit_summaries
        if (scored := score_unit(args=args, summary=summary, output_root=output_root))
        is not None
    ]
    report_dir = args.work_root / '_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'config': {
            'benchmark': args.benchmark,
            'bm25_cache_root': str(args.bm25_cache_root) if args.bm25_cache_root else None,
            'bm25_weight': bm25_weight,
            'checkpoint': str(args.checkpoint) if args.checkpoint else None,
            'max_eval_queries': args.max_eval_queries,
            'model_id': args.model_id,
            'sae_weight': sae_weight,
            'sources': args.sources,
            'tasks': (
                [task_name(task) for task in tasks]
                if tasks
                else sorted({summary['task'] for _root, summary in unit_summaries})
            ),
            'top_k': args.top_k,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize_scores(unit_scores),
        'units': unit_scores,
    }
    write_json(report_dir / 'mteb_retrieval_scores.json', payload)
    render_markdown(payload, report_dir / 'mteb_retrieval_scores.md')
    print(json.dumps(payload['summary']['source_macro'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
