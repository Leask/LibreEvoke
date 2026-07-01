#!/usr/bin/env python3
"""M528 frozen raw-denseout posting route gate.

M527 showed that raw AutoModel mean dense already preserves most active signed
posting coordinates against the materialized dense surface.  M528 therefore
tests the simplest route path before more training:

    text -> frozen PPLX AutoModel mean dense -> support=dense -> posting route

No encoder/head/LoRA training is performed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m511_lora_route_gate as m511
import research_sae_m520_support_target_ablation as m520
import research_sae_m526_corpus_posting_teacher_fit as m526
from research_sae_m393_mteb_tail_bm25_eval import write_json
from research_sae_m506_pplx_posting_adapter import parse_csv


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m528-raw-denseout-route-gate')
DEFAULT_JSON_NAME = 'm528_raw_denseout_route_gate.json'
DEFAULT_REPORT_NAME = 'm528_raw_denseout_route_gate.md'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--raw-source-name',
        default='m528_raw_denseout_candidates',
    )
    local_args, remaining = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m511.parse_args()
    finally:
        sys.argv = old_argv

    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m511.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name == m511.DEFAULT_JSON_NAME
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name == m511.DEFAULT_REPORT_NAME
        else args.report_name
    )
    args.raw_source_name = local_args.raw_source_name
    return args


def log(message: str) -> None:
    print(f'[m528] {message}', flush=True)


def build_identity_model(
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[m526.DenseOutputPostingEncoder, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **m509.tokenizer_load_kwargs(args),
    )
    load_kwargs = m509.model_load_kwargs(args)
    try:
        base_model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        base_model = AutoModel.from_pretrained(args.model_name, **load_kwargs)
    m509.configure_trainable_layers(base_model, 0)
    model = m526.DenseOutputPostingEncoder(
        base_model=base_model,
        dense_dims=dense_dims,
        posting_init_identity=True,
    )
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, tokenizer, {
        'adapter': 'none',
        'dense_head': 'identity',
        'posting_head': 'identity',
        'trainable_parameters': sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def rename_raw_sources(
    units: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    old_prefix = 'm511_lora_support_candidates_p'
    new_prefix = f'{args.raw_source_name}_p'
    output = []
    for unit in units:
        copied = dict(unit)
        sources = {}
        for source, row in unit['sources'].items():
            if source.startswith(old_prefix):
                suffix = source[len(old_prefix):]
                sources[f'{new_prefix}{suffix}'] = row
            else:
                sources[source] = row
        copied['sources'] = sources
        output.append(copied)
    return output


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M528 Raw Denseout Route Gate',
        '',
        'M528 evaluates a frozen text path with no LoRA/head training:',
        '',
        '```text',
        'text -> PPLX AutoModel mean dense -> support=dense -> posting route',
        '```',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Route doc limit: `{payload['config']['route_doc_limit']}`",
        f"- Prefixes: `{payload['config']['route_prefixes']}`",
        f"- Model revision: `{payload['config']['model_revision']}`",
        '',
        '## Macro Route Metrics',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Dense O@100 | Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: -float(item[1].get('ndcg_at_10', 0.0)),
    ):
        lines.append(
            f"| `{source}` | "
            f"{float(row['ndcg_at_10']):.5f} | "
            f"{float(row['recall_at_100']):.5f} | "
            f"{float(row['mrr_at_20']):.5f} | "
            f"{float(row['map_at_100']):.5f} | "
            f"{float(row['overlap_vs_teacher_at_100']):.5f} | "
            f"{float(row['candidate_recall_at_100']):.5f} | "
            f"{float(row['touched_ratio']):.5f} |",
        )
    lines.extend([
        '',
        '## Representation Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | '
        'Query Support Cos | Doc Active Jaccard | Query Active Jaccard |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_support_cosine']):.5f} | "
            f"{float(row['query_support_cosine']):.5f} | "
            f"{float(row['doc_support_active_jaccard']):.5f} | "
            f"{float(row['query_support_active_jaccard']):.5f} |",
        )
    lines.extend(['', '## Training', '', f"`{payload['training']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        m520.build_dense_signed_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'build frozen raw-denseout model dense_dims={dense_dims}')
    model, tokenizer, training = build_identity_model(args, dense_dims)
    units = [
        m511.evaluate_route_task(
            task,
            root,
            task_index=index,
            target=targets[index],
            model=model,
            tokenizer=tokenizer,
            args=args,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    units = rename_raw_sources(units, args=args)
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'raw_source_name': args.raw_source_name,
            'route_doc_limit': args.route_doc_limit,
            'route_mode': 'full' if args.route_doc_limit <= 0 else 'route_subset',
            'route_prefixes': parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': m511.summarize_payload(units),
        'training': training,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
