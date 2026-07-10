#!/usr/bin/env python3
"""Evaluate an external SPLARE checkpoint on official II-42 roots.

The encoder writes resumable sparse JSONL artifacts. Evaluation then builds a
real in-memory inverted index and scores only documents reached through query
postings. No BEIR qrels are visible to encoding or candidate generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA = 'm1510_external_splare_control_v1'
METRIC_NAMES = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
    'candidate_upper_bound_all_touched',
)
QUALITY_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--backbone', default='google/gemma-2-2b')
    parser.add_argument('--adapter-path', type=Path, required=True)
    parser.add_argument('--sae-path', type=Path, required=True)
    parser.add_argument('--tokenizer-path', type=Path)
    parser.add_argument('--baseline-matrix', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--layer', type=int, default=18)
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--doc-top-k', type=int, default=400)
    parser.add_argument('--query-top-k', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--latent-chunk-size', type=int, default=4096)
    parser.add_argument('--retrieval-k', type=int, default=1000)
    parser.add_argument('--max-docs', type=int, default=0)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--mode',
        choices=('all', 'encode', 'evaluate'),
        default='all',
    )
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path, limit: int = 0) -> Iterator[dict[str, Any]]:
    seen = 0
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if limit > 0 and seen >= limit:
                return
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            seen += 1


def count_jsonl(path: Path, limit: int = 0) -> int:
    return sum(1 for _ in iter_jsonl(path, limit))


def canonical_doc_id(dataset: str, doc_id: str) -> str:
    prefix = f'beir15:{dataset}:d:'
    if doc_id.startswith(prefix):
        return doc_id
    return prefix + doc_id


def row_text(row: dict[str, Any]) -> str:
    return str(row.get('text') or '').strip()


def batches(
    rows: Iterable[dict[str, Any]],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def repair_and_count_jsonl(path: Path) -> int:
    """Truncate an interrupted final JSONL line and return valid row count."""
    if not path.exists():
        return 0
    valid_end = 0
    count = 0
    with path.open('rb') as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            try:
                row = json.loads(line)
                if not {'id', 'dimensions', 'weights'} <= row.keys():
                    break
                if len(row['dimensions']) != len(row['weights']):
                    break
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                break
            valid_end = handle.tell()
            count += 1
    if valid_end != path.stat().st_size:
        with path.open('r+b') as handle:
            handle.truncate(valid_end)
    return count


def validate_resume_manifest(
    manifest_path: Path,
    expected: dict[str, Any],
    output_path: Path,
) -> None:
    if not output_path.exists() and not manifest_path.exists():
        return
    if not manifest_path.exists():
        raise RuntimeError(f'resume manifest missing for {output_path}')
    observed = json.loads(manifest_path.read_text(encoding='utf-8'))
    if observed.get('config') != expected:
        raise RuntimeError(
            f'stale or incompatible sparse artifact: {output_path}'
        )


class SplareEncoder:
    """Gemma + frozen Gemma Scope SAE + independently trained LoRA."""

    def __init__(
        self,
        *,
        backbone: str,
        adapter_path: Path,
        sae_path: Path,
        tokenizer_path: Path | None,
        device: str,
        layer: int,
        max_length: int,
        latent_chunk_size: int,
    ) -> None:
        import torch
        import torch.nn.functional as functional
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.functional = functional
        self.device = torch.device(device)
        self.layer = layer
        self.max_length = max_length
        self.latent_chunk_size = latent_chunk_size

        tokenizer_source = str(tokenizer_path or adapter_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        backbone_model = AutoModel.from_pretrained(
            backbone,
            torch_dtype=dtype,
            attn_implementation='eager',
            local_files_only=True,
        )
        if hasattr(backbone_model.config, 'use_cache'):
            backbone_model.config.use_cache = False
        for module in backbone_model.modules():
            if hasattr(module, 'is_causal'):
                module.is_causal = False
        self.model = PeftModel.from_pretrained(
            backbone_model,
            str(adapter_path),
            local_files_only=True,
        ).to(self.device).eval()

        with np.load(sae_path) as params:
            weight = torch.from_numpy(params['W_enc']).T.contiguous()
            bias = torch.from_numpy(params['b_enc']).contiguous()
            threshold = torch.from_numpy(params['threshold']).contiguous()
        self.weight = weight.to(self.device, dtype=dtype)
        self.bias = bias.to(self.device, dtype=dtype)
        self.threshold = threshold.to(self.device, dtype=dtype)
        self.latent_size = int(self.bias.shape[0])

    def encode(self, texts: Sequence[str], top_k: int) -> list[dict[str, Any]]:
        torch = self.torch
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        ).to(self.device)
        with torch.inference_mode():
            output = self.model(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask'],
                output_hidden_states=True,
            )
            hidden = output.hidden_states[self.layer]
            mask = encoded['attention_mask'].unsqueeze(-1).bool()
            best_values = torch.empty(
                (hidden.shape[0], 0),
                device=self.device,
                dtype=hidden.dtype,
            )
            best_indices = torch.empty(
                (hidden.shape[0], 0),
                device=self.device,
                dtype=torch.long,
            )
            nonzero = torch.zeros(
                hidden.shape[0],
                device=self.device,
                dtype=torch.long,
            )
            for start in range(0, self.latent_size, self.latent_chunk_size):
                end = min(start + self.latent_chunk_size, self.latent_size)
                pre = hidden @ self.weight[start:end].T + self.bias[start:end]
                active = self.functional.relu(pre) * (
                    pre > self.threshold[start:end]
                )
                pooled = torch.log1p(active).masked_fill(~mask, 0.0).amax(1)
                nonzero += (pooled > 0).sum(dim=1)
                chunk_k = min(top_k, end - start)
                values, indices = torch.topk(pooled, chunk_k, dim=1)
                indices = indices + start
                merged_values = torch.cat((best_values, values), dim=1)
                merged_indices = torch.cat((best_indices, indices), dim=1)
                keep_k = min(top_k, merged_values.shape[1])
                best_values, selection = torch.topk(
                    merged_values,
                    keep_k,
                    dim=1,
                )
                best_indices = torch.gather(merged_indices, 1, selection)

        rows: list[dict[str, Any]] = []
        for index in range(len(texts)):
            values = best_values[index].float().cpu().numpy()
            dimensions = best_indices[index].cpu().numpy()
            keep = values > 0.0
            rows.append(
                {
                    'dimensions': dimensions[keep].astype(int).tolist(),
                    'weights': values[keep].astype(float).tolist(),
                    'raw_nonzero': int(nonzero[index].item()),
                }
            )
        return rows


def encoding_config(
    *,
    input_path: Path,
    args: argparse.Namespace,
    kind: str,
    top_k: int,
) -> dict[str, Any]:
    adapter_model = args.adapter_path / 'adapter_model.safetensors'
    return {
        'schema': SCHEMA,
        'kind': kind,
        'input': file_signature(input_path),
        'backbone': args.backbone,
        'adapter': file_signature(adapter_model),
        'sae': file_signature(args.sae_path),
        'layer': args.layer,
        'max_length': args.max_length,
        'top_k': top_k,
        'limit': args.max_docs if kind == 'documents' else args.max_queries,
    }


def encode_file(
    *,
    encoder: SplareEncoder,
    dataset: str,
    kind: str,
    input_path: Path,
    output_path: Path,
    top_k: int,
    limit: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    manifest_path = output_path.with_suffix('.manifest.json')
    config = encoding_config(
        input_path=input_path,
        args=args,
        kind=kind,
        top_k=top_k,
    )
    validate_resume_manifest(manifest_path, config, output_path)
    completed = repair_and_count_jsonl(output_path)
    total = count_jsonl(input_path, limit)
    if completed > total:
        raise RuntimeError(f'{output_path} has more rows than its input')
    if completed == total and total > 0:
        return {
            'output': str(output_path),
            'encoded_rows': completed,
            'total_rows': total,
            'resumed': completed > 0,
            'complete': True,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_rows = iter_jsonl(input_path, limit)
    for _ in range(completed):
        next(source_rows)
    started_at = time.monotonic()
    mode = 'a' if completed else 'w'
    with output_path.open(mode, encoding='utf-8') as handle:
        for batch in batches(source_rows, args.batch_size):
            sparse_rows = encoder.encode([row_text(row) for row in batch], top_k)
            for source, sparse in zip(batch, sparse_rows, strict=True):
                row_id = str(source['id'])
                if kind == 'documents':
                    row_id = canonical_doc_id(dataset, row_id)
                payload = {'id': row_id, **sparse}
                handle.write(json.dumps(payload, separators=(',', ':')) + '\n')
            handle.flush()
            completed += len(batch)
            write_json(
                manifest_path,
                {
                    'config': config,
                    'encoded_rows': completed,
                    'total_rows': total,
                    'complete': False,
                },
            )
            elapsed = max(time.monotonic() - started_at, 1.0e-9)
            rate = (completed or 1) / elapsed
            print(
                f'[{dataset}/{kind}] {completed}/{total} '
                f'last_session_rate={rate:.2f}/s',
                flush=True,
            )
    write_json(
        manifest_path,
        {
            'config': config,
            'encoded_rows': completed,
            'total_rows': total,
            'complete': completed == total,
        },
    )
    return {
        'output': str(output_path),
        'encoded_rows': completed,
        'total_rows': total,
        'resumed': mode == 'a',
        'complete': completed == total,
    }


@dataclass
class PostingIndex:
    doc_ids: list[str]
    doc_ordinals: dict[str, int]
    postings: dict[int, tuple[np.ndarray, np.ndarray]]
    active_counts: list[int]
    raw_nonzero_counts: list[int]
    total_postings: int


def build_posting_index(path: Path) -> PostingIndex:
    doc_ids: list[str] = []
    dimensions: dict[int, tuple[list[int], list[float]]] = {}
    active_counts: list[int] = []
    raw_nonzero_counts: list[int] = []
    for doc_ordinal, row in enumerate(iter_jsonl(path)):
        doc_ids.append(str(row['id']))
        row_dimensions = [int(value) for value in row['dimensions']]
        row_weights = [float(value) for value in row['weights']]
        active_counts.append(len(row_dimensions))
        raw_nonzero_counts.append(int(row.get('raw_nonzero', len(row_dimensions))))
        for dimension, weight in zip(
            row_dimensions,
            row_weights,
            strict=True,
        ):
            ordinal_list, weight_list = dimensions.setdefault(
                dimension,
                ([], []),
            )
            ordinal_list.append(doc_ordinal)
            weight_list.append(weight)
    postings = {
        dimension: (
            np.asarray(ordinal_list, dtype=np.int32),
            np.asarray(weight_list, dtype=np.float32),
        )
        for dimension, (ordinal_list, weight_list) in dimensions.items()
    }
    return PostingIndex(
        doc_ids=doc_ids,
        doc_ordinals={doc_id: index for index, doc_id in enumerate(doc_ids)},
        postings=postings,
        active_counts=active_counts,
        raw_nonzero_counts=raw_nonzero_counts,
        total_postings=sum(len(posting[0]) for posting in postings.values()),
    )


def rank_query(
    index: PostingIndex,
    dimensions: Sequence[int],
    weights: Sequence[float],
    retrieval_k: int,
) -> tuple[list[str], dict[str, int], set[str]]:
    ordinal_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    touched_postings = 0
    for dimension, query_weight in zip(dimensions, weights, strict=True):
        posting = index.postings.get(int(dimension))
        if posting is None:
            continue
        ordinals, doc_weights = posting
        touched_postings += len(ordinals)
        ordinal_parts.append(ordinals)
        score_parts.append(doc_weights * float(query_weight))
    if not ordinal_parts:
        return [], {'touched_postings': 0, 'touched_docs': 0}, set()
    ordinals = np.concatenate(ordinal_parts)
    contributions = np.concatenate(score_parts)
    unique_ordinals, inverse = np.unique(ordinals, return_inverse=True)
    scores = np.bincount(inverse, weights=contributions)
    keep = min(retrieval_k, len(scores))
    if keep < len(scores):
        selected = np.argpartition(-scores, keep - 1)[:keep]
    else:
        selected = np.arange(len(scores))
    order = np.lexsort((unique_ordinals[selected], -scores[selected]))
    ranked_ordinals = unique_ordinals[selected[order]]
    ranked_ids = [index.doc_ids[int(value)] for value in ranked_ordinals]
    touched_ids = {index.doc_ids[int(value)] for value in unique_ordinals}
    return (
        ranked_ids,
        {
            'touched_postings': touched_postings,
            'touched_docs': len(unique_ordinals),
        },
        touched_ids,
    )


def dcg(relevances: Sequence[float]) -> float:
    return sum(
        ((2.0**relevance) - 1.0) / math.log2(rank + 2.0)
        for rank, relevance in enumerate(relevances)
    )


def query_metrics(
    ranked_ids: Sequence[str],
    touched_ids: set[str],
    qrel: dict[str, float],
    candidate_k: int,
) -> dict[str, float]:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    observed = [qrel.get(doc_id, 0.0) for doc_id in ranked_ids[:10]]
    ideal = sorted((qrel[doc_id] for doc_id in relevant), reverse=True)[:10]
    ndcg = dcg(observed) / dcg(ideal) if ideal and dcg(ideal) > 0 else 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_ids[:100], start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    denominator = min(len(relevant), 100)
    average_precision = precision_sum / denominator if denominator else 0.0
    recall = len(set(ranked_ids[:100]) & relevant) / len(relevant)
    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(ranked_ids[:20], start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break
    candidate_upper_bound = (
        len(set(ranked_ids[:candidate_k]) & relevant) / len(relevant)
    )
    all_touched_upper_bound = len(touched_ids & relevant) / len(relevant)
    return {
        'ndcg_at_10': ndcg,
        'map_at_100': average_precision,
        'recall_at_100': recall,
        'mrr_at_20': reciprocal_rank,
        'candidate_upper_bound': candidate_upper_bound,
        'candidate_upper_bound_all_touched': all_touched_upper_bound,
    }


def percentile(values: Sequence[int | float], quantile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile))


def index_statistics(index: PostingIndex, artifact_path: Path) -> dict[str, Any]:
    dfs = sorted(
        (len(posting[0]) for posting in index.postings.values()),
        reverse=True,
    )
    head_count = max(1, math.ceil(len(dfs) * 0.01)) if dfs else 0
    head_share = sum(dfs[:head_count]) / index.total_postings if dfs else 0.0
    doc_count = len(index.doc_ids)
    return {
        'doc_count': doc_count,
        'unique_dimensions': len(index.postings),
        'total_postings': index.total_postings,
        'active_mean': statistics.fmean(index.active_counts),
        'active_p95': percentile(index.active_counts, 95),
        'raw_nonzero_mean': statistics.fmean(index.raw_nonzero_counts),
        'max_df': dfs[0] if dfs else 0,
        'max_df_ratio': dfs[0] / doc_count if dfs and doc_count else 0.0,
        'head_1pct_posting_share': head_share,
        'estimated_packed_posting_bytes': (
            index.total_postings * 8 + (len(index.postings) + 1) * 8
        ),
        'jsonl_bytes': artifact_path.stat().st_size,
    }


def evaluate_dataset(
    *,
    dataset: str,
    data_dir: Path,
    output_dir: Path,
    retrieval_k: int,
) -> dict[str, Any]:
    document_path = output_dir / 'documents.splare.jsonl'
    query_path = output_dir / 'queries.splare.jsonl'
    qrels = json.loads(
        (data_dir / 'quality_qrels.json').read_text(encoding='utf-8')
    )
    index_started = time.monotonic()
    index = build_posting_index(document_path)
    index_seconds = time.monotonic() - index_started

    query_rows: list[dict[str, Any]] = []
    retrieval_seconds: list[float] = []
    touched_postings: list[int] = []
    touched_docs: list[int] = []
    for query in iter_jsonl(query_path):
        query_id = str(query['id'])
        qrel = qrels.get(query_id)
        if not qrel:
            continue
        started = time.monotonic()
        ranking, costs, touched = rank_query(
            index,
            query['dimensions'],
            query['weights'],
            retrieval_k,
        )
        elapsed = time.monotonic() - started
        retrieval_seconds.append(elapsed)
        touched_postings.append(costs['touched_postings'])
        touched_docs.append(costs['touched_docs'])
        query_rows.append(
            {
                'query_id': query_id,
                'metrics': query_metrics(ranking, touched, qrel, retrieval_k),
                **costs,
                'retrieval_seconds': elapsed,
            }
        )
    if not query_rows:
        raise RuntimeError(f'no qrels-bearing queries evaluated for {dataset}')
    summary = {
        name: statistics.fmean(row['metrics'][name] for row in query_rows)
        for name in METRIC_NAMES
    }
    summary.update(
        {
            'query_count': len(query_rows),
            'index_build_seconds': index_seconds,
            'retrieval_seconds_total': sum(retrieval_seconds),
            'retrieval_ms_mean': 1000.0 * statistics.fmean(retrieval_seconds),
            'retrieval_ms_p95': 1000.0 * percentile(retrieval_seconds, 95),
            'touched_postings_mean': statistics.fmean(touched_postings),
            'touched_postings_p95': percentile(touched_postings, 95),
            'touched_docs_mean': statistics.fmean(touched_docs),
            'touched_docs_p95': percentile(touched_docs, 95),
        }
    )
    result = {
        'schema': SCHEMA,
        'dataset': dataset,
        'source': 'SPLARE-independent-reproduction',
        'retrieval_k': retrieval_k,
        'summary': summary,
        'index': index_statistics(index, document_path),
        'query_rows': query_rows,
    }
    write_json(output_dir / 'eval.json', result)
    return result


def baseline_rows(
    matrix_path: Path | None,
    datasets: set[str],
) -> list[dict[str, Any]]:
    if matrix_path is None:
        return []
    matrix = json.loads(matrix_path.read_text(encoding='utf-8'))
    wanted_sources = {'BM25', 'dense', 'M549U', 'P1-a0125'}
    return [
        row
        for row in matrix.get('rows', [])
        if row.get('dataset') in datasets and row.get('source') in wanted_sources
    ]


def render_report(matrix: dict[str, Any]) -> str:
    lines = [
        '# M1510 External Sparse Retrieval Control',
        '',
        'This is an external-truth control. SPLARE uses an independent public',
        'reproduction because the paper authors have not released a checkpoint.',
        'No qrels are used by encoding, posting construction, or candidate',
        'generation. P1 rows are seen-regression references.',
        '',
        '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in matrix['rows']:
        summary = row['summary']
        lines.append(
            '| {dataset} | {source} | {ndcg:.4f} | {map_:.4f} | '
            '{recall:.4f} | {mrr:.4f} | {cub:.4f} |'.format(
                dataset=row['dataset'],
                source=row['source'],
                ndcg=float(summary.get('ndcg_at_10', 0.0)),
                map_=float(summary.get('map_at_100', 0.0)),
                recall=float(summary.get('recall_at_100', 0.0)),
                mrr=float(summary.get('mrr_at_20', 0.0)),
                cub=float(summary.get('candidate_upper_bound', 0.0)),
            )
        )
    lines.extend(
        [
            '',
            '## Cost Surface',
            '',
            '| Dataset | Postings | Max DF ratio | Head 1% share | '
            'Touched postings/query | Retrieval ms/query |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in matrix['rows']:
        if row['source'] != 'SPLARE-independent-reproduction':
            continue
        summary = row['summary']
        index = row['index']
        lines.append(
            '| {dataset} | {postings} | {max_df:.4f} | {head:.4f} | '
            '{touch:.0f} | {latency:.3f} |'.format(
                dataset=row['dataset'],
                postings=index['total_postings'],
                max_df=index['max_df_ratio'],
                head=index['head_1pct_posting_share'],
                touch=summary['touched_postings_mean'],
                latency=summary['retrieval_ms_mean'],
            )
        )
    gate = matrix['gate_analysis']
    lines.extend(
        [
            '',
            '## Gate',
            '',
            f"Decision: **{gate['decision']}**",
            '',
            '| Dataset | All quality >= dense | All quality >= P1 | '
            'Full-touch cost collapse |',
            '| --- | --- | --- | --- |',
        ]
    )
    for row in gate['datasets']:
        lines.append(
            '| {dataset} | {dense} | {p1} | {cost} |'.format(
                dataset=row['dataset'],
                dense='yes' if row['all_quality_ge_dense'] else 'no',
                p1='yes' if row['all_quality_ge_p1'] else 'no',
                cost='yes' if row['full_touch_cost_collapse'] else 'no',
            )
        )
    return '\n'.join(lines) + '\n'


def gate_analysis(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(row['dataset'], {})[row['source']] = row
    dataset_rows: list[dict[str, Any]] = []
    passed = 0
    cost_failures = 0
    for dataset, sources in by_dataset.items():
        external = sources.get('SPLARE-independent-reproduction')
        if external is None:
            continue
        dense = sources.get('dense')
        p1 = sources.get('P1-a0125')

        def deltas(reference: dict[str, Any] | None) -> dict[str, float]:
            if reference is None:
                return {}
            return {
                metric: (
                    float(external['summary'][metric])
                    - float(reference['summary'][metric])
                )
                for metric in QUALITY_METRICS
            }

        dense_deltas = deltas(dense)
        p1_deltas = deltas(p1)
        touched_ratio = (
            float(external['summary']['touched_docs_mean'])
            / float(external['index']['doc_count'])
        )
        cost_failure = (
            float(external['index']['max_df_ratio']) >= 0.99
            and touched_ratio >= 0.95
        )
        all_dense = bool(dense_deltas) and all(
            value >= 0.0 for value in dense_deltas.values()
        )
        all_p1 = bool(p1_deltas) and all(
            value >= 0.0 for value in p1_deltas.values()
        )
        if all_dense and all_p1 and not cost_failure:
            passed += 1
        if cost_failure:
            cost_failures += 1
        dataset_rows.append(
            {
                'dataset': dataset,
                'dense_deltas': dense_deltas,
                'p1_deltas': p1_deltas,
                'all_quality_ge_dense': all_dense,
                'all_quality_ge_p1': all_p1,
                'touched_doc_ratio': touched_ratio,
                'full_touch_cost_collapse': cost_failure,
            }
        )
    if passed >= 2:
        decision = 'continue_splare_like_pooled_branch'
    elif cost_failures >= 2:
        decision = 'stop_pooled_branch_consider_grouped_posting'
    else:
        decision = 'do_not_scale_require_more_external_evidence'
    return {
        'required_dataset_passes': 2,
        'dataset_passes': passed,
        'cost_failure_datasets': cost_failures,
        'decision': decision,
        'datasets': sorted(dataset_rows, key=lambda row: row['dataset']),
    }


def build_matrix(
    results: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rows = [
        {
            'dataset': result['dataset'],
            'source': result['source'],
            'split': 'external_control',
            'summary': result['summary'],
            'index': result['index'],
        }
        for result in results
    ]
    rows.extend(baseline_rows(args.baseline_matrix, set(args.datasets)))
    matrix = {
        'schema': SCHEMA,
        'datasets': list(args.datasets),
        'is_full_corpus': args.max_docs == 0 and args.max_queries == 0,
        'artifact_provenance': {
            'checkpoint': 'independent SPLARE reproduction',
            'adapter_path': str(args.adapter_path),
            'adapter_sha256': sha256_file(
                args.adapter_path / 'adapter_model.safetensors'
            ),
            'backbone': args.backbone,
            'sae_path': str(args.sae_path),
            'sae_sha256': sha256_file(args.sae_path),
            'official_checkpoint_available': False,
        },
        'rows': rows,
    }
    matrix['gate_analysis'] = gate_analysis(rows)
    return matrix


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    encoder: SplareEncoder | None = None
    if args.mode in {'all', 'encode'}:
        encoder = SplareEncoder(
            backbone=args.backbone,
            adapter_path=args.adapter_path,
            sae_path=args.sae_path,
            tokenizer_path=args.tokenizer_path,
            device=args.device,
            layer=args.layer,
            max_length=args.max_length,
            latent_chunk_size=args.latent_chunk_size,
        )
    results: list[dict[str, Any]] = []
    for dataset in args.datasets:
        data_dir = args.data_root / dataset
        output_dir = args.output_root / dataset
        output_dir.mkdir(parents=True, exist_ok=True)
        if encoder is not None:
            encode_file(
                encoder=encoder,
                dataset=dataset,
                kind='documents',
                input_path=data_dir / 'documents.input.jsonl',
                output_path=output_dir / 'documents.splare.jsonl',
                top_k=args.doc_top_k,
                limit=args.max_docs,
                args=args,
            )
            encode_file(
                encoder=encoder,
                dataset=dataset,
                kind='queries',
                input_path=data_dir / 'queries.input.jsonl',
                output_path=output_dir / 'queries.splare.jsonl',
                top_k=args.query_top_k,
                limit=args.max_queries,
                args=args,
            )
        if args.mode in {'all', 'evaluate'}:
            results.append(
                evaluate_dataset(
                    dataset=dataset,
                    data_dir=data_dir,
                    output_dir=output_dir,
                    retrieval_k=args.retrieval_k,
                )
            )
    if results:
        matrix = build_matrix(results, args)
        write_json(args.output_root / 'm1510_external_sparse_matrix.json', matrix)
        (args.output_root / 'm1510_external_sparse_report.md').write_text(
            render_report(matrix),
            encoding='utf-8',
        )


if __name__ == '__main__':
    main()
