#!/usr/bin/env python3
"""M562 query-focused attention-head probe.

This is not a posting encoder training run.  It is the routing gate before a
true DREAM-style attention-injection experiment.

DREAM's useful signal depends on injecting retriever scores into attention heads
that already route query tokens toward relevant candidate documents.  M553/M561
only distilled frozen-LM likelihoods outside the LLM computation.  This probe
checks whether our prompt, corpus rows, and small frozen LM expose any
query-focused heads before we spend compute on differentiable injection.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    top_indices,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import parse_csv
from research_sae_m551_dream_lite_posting import (
    safe_normalize,
    sample_candidate_negatives,
    sample_rows,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m562-attention-head-probe')
DEFAULT_TASKS = 'FiQA2018,SCIDOCS,TRECCOVID'


@dataclass(frozen=True)
class PromptExample:
    input_ids: torch.Tensor
    doc_spans: list[tuple[int, int]]
    query_span: tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe frozen-LM query-focused retrieval heads.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--lm-model', default='distilgpt2')
    parser.add_argument('--lm-cache-dir', type=Path, default=None)
    parser.add_argument('--teacher-pool-k', type=int, default=8)
    parser.add_argument('--random-negatives', type=int, default=8)
    parser.add_argument('--max-probe-groups', type=int, default=24)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--max-doc-tokens', type=int, default=48)
    parser.add_argument('--max-query-tokens', type=int, default=32)
    parser.add_argument('--max-target-tokens', type=int, default=64)
    parser.add_argument('--baseline-query', default='N/A')
    parser.add_argument('--top-heads', type=int, default=16)
    parser.add_argument('--seed', type=int, default=562)
    parser.add_argument('--json-name', default='m562_attention_head_probe.json')
    parser.add_argument('--report-name', default='m562_attention_head_probe.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m562] {message}', flush=True)


def load_lm(args: argparse.Namespace) -> tuple[Any, Any, torch.device]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {}
    if args.lm_cache_dir is not None:
        kwargs['cache_dir'] = str(args.lm_cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.lm_model, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.lm_model,
        attn_implementation='eager',
        **kwargs,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model, device


def encode_limited(
    tokenizer: Any,
    text: str,
    *,
    max_tokens: int,
) -> list[int]:
    if max_tokens <= 0:
        return tokenizer.encode(str(text), add_special_tokens=False)
    return tokenizer.encode(
        str(text).replace('\n', ' '),
        add_special_tokens=False,
        truncation=True,
        max_length=max_tokens,
    )


def build_prompt_example(
    *,
    tokenizer: Any,
    doc_texts: Sequence[str],
    query_text: str,
    target_text: str,
    args: argparse.Namespace,
) -> PromptExample:
    tokens: list[int] = []
    doc_spans: list[tuple[int, int]] = []
    for index, doc_text in enumerate(doc_texts):
        prefix = f'Document {index + 1}: '
        prefix_ids = encode_limited(tokenizer, prefix, max_tokens=0)
        doc_ids = encode_limited(
            tokenizer,
            doc_text,
            max_tokens=args.max_doc_tokens,
        )
        suffix_ids = encode_limited(tokenizer, '\n', max_tokens=0)
        start = len(tokens) + len(prefix_ids)
        end = start + len(doc_ids)
        tokens.extend(prefix_ids)
        tokens.extend(doc_ids)
        tokens.extend(suffix_ids)
        doc_spans.append((start, end))
    query_prefix_ids = encode_limited(tokenizer, 'Query: ', max_tokens=0)
    query_ids = encode_limited(
        tokenizer,
        query_text,
        max_tokens=args.max_query_tokens,
    )
    target_prefix_ids = encode_limited(tokenizer, '\nTarget: ', max_tokens=0)
    target_ids = encode_limited(
        tokenizer,
        target_text,
        max_tokens=args.max_target_tokens,
    )
    query_start = len(tokens) + len(query_prefix_ids)
    query_end = query_start + len(query_ids)
    tokens.extend(query_prefix_ids)
    tokens.extend(query_ids)
    tokens.extend(target_prefix_ids)
    tokens.extend(target_ids)
    if not tokens:
        raise ValueError('empty prompt')
    return PromptExample(
        input_ids=torch.tensor(tokens, dtype=torch.long)[None, :],
        doc_spans=doc_spans,
        query_span=(query_start, query_end),
    )


def attention_doc_mass(
    *,
    model: Any,
    device: torch.device,
    example: PromptExample,
) -> np.ndarray:
    input_ids = example.input_ids.to(device)
    with torch.no_grad():
        output = model(input_ids=input_ids, output_attentions=True, use_cache=False)
    if output.attentions is None:
        raise RuntimeError('model did not return attentions')
    query_start, query_end = example.query_span
    if query_end <= query_start:
        raise ValueError('empty query span')
    layers = []
    for layer_attention in output.attentions:
        # [batch, heads, query, key] -> [heads, query, key]
        attention = layer_attention[0].detach().float().cpu()
        head_rows = []
        query_attention = attention[:, query_start:query_end, :]
        for doc_start, doc_end in example.doc_spans:
            if doc_end <= doc_start:
                head_rows.append(torch.zeros(attention.shape[0]))
                continue
            mass = query_attention[:, :, doc_start:doc_end].sum(dim=-1).mean(dim=-1)
            head_rows.append(mass)
        layers.append(torch.stack(head_rows, dim=1).numpy())
    return np.stack(layers, axis=0).astype(np.float32)


def single_positive_ndcg(rank: int, *, k: int = 10) -> float:
    if rank >= k:
        return 0.0
    return float(1.0 / np.log2(rank + 2.0))


def summarize_head_scores(
    examples: list[dict[str, Any]],
    *,
    top_heads: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not examples:
        return [], []
    shape = examples[0]['adjusted_mass'].shape
    layers, heads, _docs = shape
    rows = []
    for layer_index in range(layers):
        for head_index in range(heads):
            ranks = []
            top1 = []
            ndcg10 = []
            positive_delta = []
            for example in examples:
                values = example['adjusted_mass'][layer_index, head_index]
                positive_index = int(example['positive_local_index'])
                order = np.argsort(-values)
                rank = int(np.where(order == positive_index)[0][0])
                ranks.append(rank)
                top1.append(1.0 if rank == 0 else 0.0)
                ndcg10.append(single_positive_ndcg(rank))
                positive_delta.append(float(values[positive_index]))
            rows.append({
                'head': int(head_index),
                'layer': int(layer_index),
                'mean_mrr': round(
                    float(np.mean([1.0 / (rank + 1.0) for rank in ranks])),
                    6,
                ),
                'mean_ndcg10': round(float(np.mean(ndcg10)), 6),
                'mean_positive_delta': round(float(np.mean(positive_delta)), 6),
                'mean_rank': round(float(np.mean(ranks)), 6),
                'top1_rate': round(float(np.mean(top1)), 6),
            })
    ranked = sorted(
        rows,
        key=lambda row: (
            -float(row['mean_ndcg10']),
            -float(row['mean_mrr']),
            float(row['mean_rank']),
            int(row['layer']),
            int(row['head']),
        ),
    )
    return rows, ranked[:top_heads]


def collect_probe_examples(
    *,
    documents: Any,
    queries: Any,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    doc_matrix = safe_normalize(documents.matrix.copy())
    query_matrix = safe_normalize(queries.matrix.copy())
    query_indices = np.arange(len(queries.ids), dtype=np.int64)
    if args.max_probe_groups > 0 and len(query_indices) > args.max_probe_groups:
        query_indices = np.asarray(
            sorted(
                rng.choice(
                    query_indices,
                    size=args.max_probe_groups,
                    replace=False,
                ).tolist(),
            ),
            dtype=np.int64,
        )
    examples = []
    negative_args = argparse.Namespace(
        hard_negative_pool_k=0,
        hard_negative_ratio=0.0,
        negative_mode='random',
    )
    for query_index in query_indices.tolist():
        scores = doc_matrix @ query_matrix[int(query_index)]
        positives = top_indices(scores, top_k=args.teacher_pool_k)
        if len(positives) == 0:
            continue
        positive_doc = int(positives[0])
        teacher_set = {int(index) for index in positives.tolist()}
        negatives = sample_candidate_negatives(
            scores=scores,
            doc_count=len(documents.ids),
            excluded=teacher_set,
            count=args.random_negatives,
            args=negative_args,
            rng=rng,
        )
        selected = np.asarray(
            positives.tolist() + negatives,
            dtype=np.int64,
        )
        positive_local = int(np.where(selected == positive_doc)[0][0])
        examples.append({
            'candidate_indices': selected,
            'positive_doc_index': positive_doc,
            'positive_local_index': positive_local,
            'query_index': int(query_index),
        })
    return examples


def run_task(
    *,
    task_root: Path,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_root.name))
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    documents = sample_rows(documents, limit=args.doc_limit, rng=rng)
    queries = sample_rows(queries, limit=args.query_limit, rng=rng)
    examples = collect_probe_examples(
        documents=documents,
        queries=queries,
        args=args,
        rng=rng,
    )
    log(
        f'{task_root.name}: docs={len(documents.ids)} '
        f'queries={len(queries.ids)} examples={len(examples)}',
    )
    measured_examples = []
    for index, example in enumerate(examples):
        selected = example['candidate_indices']
        selected_texts = [documents.texts[int(doc_index)] for doc_index in selected]
        positive_doc = int(example['positive_doc_index'])
        target_text = documents.texts[positive_doc]
        query_text = queries.texts[int(example['query_index'])]
        prompt = build_prompt_example(
            tokenizer=tokenizer,
            doc_texts=selected_texts,
            query_text=query_text,
            target_text=target_text,
            args=args,
        )
        baseline = build_prompt_example(
            tokenizer=tokenizer,
            doc_texts=selected_texts,
            query_text=args.baseline_query,
            target_text=target_text,
            args=args,
        )
        mass = attention_doc_mass(model=model, device=device, example=prompt)
        baseline_mass = attention_doc_mass(
            model=model,
            device=device,
            example=baseline,
        )
        measured_examples.append({
            'adjusted_mass': mass - baseline_mass,
            'candidate_count': int(len(selected)),
            'positive_doc_id': documents.ids[positive_doc],
            'positive_doc_index': positive_doc,
            'positive_local_index': int(example['positive_local_index']),
            'query_id': queries.ids[int(example['query_index'])],
            'query_index': int(example['query_index']),
        })
        if (index + 1) % 8 == 0:
            log(f'{task_root.name}: probed {index + 1}/{len(examples)}')
    head_rows, top_heads = summarize_head_scores(
        measured_examples,
        top_heads=args.top_heads,
    )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'example_count': len(measured_examples),
        'head_count': len(head_rows),
        'task': task_root.name,
        'top_heads': top_heads,
    }


def aggregate_top_heads(units: Sequence[dict[str, Any]], top_heads: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['top_heads']:
            grouped.setdefault((int(row['layer']), int(row['head'])), []).append(row)
    aggregated = []
    for (layer, head), rows in grouped.items():
        aggregated.append({
            'head': head,
            'layer': layer,
            'mean_mrr': round(float(np.mean([row['mean_mrr'] for row in rows])), 6),
            'mean_ndcg10': round(
                float(np.mean([row['mean_ndcg10'] for row in rows])),
                6,
            ),
            'mean_rank': round(
                float(np.mean([row['mean_rank'] for row in rows])),
                6,
            ),
            'task_hits': len(rows),
            'top1_rate': round(float(np.mean([row['top1_rate'] for row in rows])), 6),
        })
    return sorted(
        aggregated,
        key=lambda row: (
            -float(row['mean_ndcg10']),
            -float(row['mean_mrr']),
            -int(row['task_hits']),
            int(row['layer']),
            int(row['head']),
        ),
    )[:top_heads]


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M562 DREAM Attention-Head Probe',
        '',
        'M562 is a routing gate before true DREAM-style attention injection.',
        'It checks whether a frozen LM already contains query-focused heads',
        'that route query-token attention toward dense-top candidate documents',
        'under our candidate-document prompt.',
        '',
        'This is intentionally not a training result. If this probe cannot find',
        'heads with usable dense-top preference, then expensive score-injection',
        'training is unlikely to be informative with this judge/prompt.',
        '',
        '## Config',
        '',
        f"- LM model: `{payload['config']['lm_model']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher pool k: `{payload['config']['teacher_pool_k']}`",
        f"- Random negatives: `{payload['config']['random_negatives']}`",
        f"- Max probe groups/task: `{payload['config']['max_probe_groups']}`",
        f"- Baseline query: `{payload['config']['baseline_query']}`",
        '',
        '## Global Top Heads',
        '',
        '| Layer | Head | NDCG@10 | MRR | Top1 | Mean Rank | Task Hits |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['summary']['global_top_heads']:
        lines.append(
            f"| {row['layer']} | {row['head']} | "
            f"{row['mean_ndcg10']:.6f} | {row['mean_mrr']:.6f} | "
            f"{row['top1_rate']:.6f} | {row['mean_rank']:.6f} | "
            f"{row['task_hits']} |",
        )
    lines.extend([
        '',
        '## Per Task Top Heads',
        '',
    ])
    for unit in payload['units']:
        lines.extend([
            f"### `{unit['task']}`",
            '',
            '| Layer | Head | NDCG@10 | MRR | Top1 | Mean Rank |',
            '| ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row in unit['top_heads']:
            lines.append(
                f"| {row['layer']} | {row['head']} | "
                f"{row['mean_ndcg10']:.6f} | {row['mean_mrr']:.6f} | "
                f"{row['top1_rate']:.6f} | {row['mean_rank']:.6f} |",
            )
        lines.append('')
    lines.extend([
        '## Continue Gate',
        '',
        'Continue to a differentiable score-injection canary only if at least',
        'one global head has non-random preference for the dense-top candidate',
        'across multiple tasks. A practical bar for the first pass is:',
        '',
        '- `task_hits >= 2`',
        '- `mean_ndcg10 >= 0.40`',
        '- `mean_mrr >= 0.25`',
        '',
        'If this gate fails, stop DREAM-attention work for this judge/prompt and',
        'return to the M555 encoder/posting baseline instead of doing more',
        'likelihood-blend proxy sweeps.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tokenizer, model, device = load_lm(args)
    tasks = parse_csv(args.tasks)
    units = [
        run_task(
            task_root=args.shared_root / task,
            tokenizer=tokenizer,
            model=model,
            device=device,
            args=args,
        )
        for task in tasks
    ]
    payload = {
        'config': {
            'baseline_query': args.baseline_query,
            'doc_limit': int(args.doc_limit),
            'lm_cache_dir': (
                None if args.lm_cache_dir is None else str(args.lm_cache_dir)
            ),
            'lm_model': args.lm_model,
            'max_doc_tokens': int(args.max_doc_tokens),
            'max_probe_groups': int(args.max_probe_groups),
            'max_query_tokens': int(args.max_query_tokens),
            'max_target_tokens': int(args.max_target_tokens),
            'query_limit': int(args.query_limit),
            'random_negatives': int(args.random_negatives),
            'seed': int(args.seed),
            'teacher_pool_k': int(args.teacher_pool_k),
            'tasks': tasks,
            'top_heads': int(args.top_heads),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'device': str(device),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'global_top_heads': aggregate_top_heads(units, args.top_heads),
        },
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
