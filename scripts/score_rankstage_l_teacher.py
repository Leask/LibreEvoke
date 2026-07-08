#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, TextIO, Sequence

from rankstage_l_common import (
    BEIR_OFFICIAL_ROOT,
    dataset_dir_name,
    dataset_from_id,
    parse_beir15_id,
    raw_id,
    read_jsonl,
    split_for_query,
    stable_bucket,
    write_json,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l-p2-teacher-bakeoff-v1')
DEFAULT_M150_ROOT = Path('/home/huoju/leask/runs/m150-beir-full-pplx')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Score RankStage-L B800 top-k candidates with a cross-encoder teacher.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'all'), default='validation')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--max-queries-per-surface', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument(
        '--global-pair-batching',
        action='store_true',
        help=(
            'Score pending query/document pairs in query chunks with one global '
            'length-sorted pair queue instead of scoring each query separately.'
        ),
    )
    parser.add_argument('--global-pair-query-chunk-size', type=int, default=512)
    parser.add_argument(
        '--pair-batch-token-budget',
        type=int,
        default=0,
        help=(
            'Optional true token-budget cap for global causal pair batches. '
            'When positive, batches are capped by both --batch-size and this '
            'sum of padded prompt token lengths.'
        ),
    )
    parser.add_argument(
        '--backend',
        choices=(
            'auto',
            'sequence_classification',
            'causal_yes_no',
            'vllm_causal_yes_no',
            'mxbai_logit_score',
            'sentence_transformers',
        ),
        default='auto',
    )
    parser.add_argument(
        '--query-instruction',
        default='Given a web search query, retrieve relevant passages that answer the query',
    )
    parser.add_argument('--beir-root', type=Path, default=BEIR_OFFICIAL_ROOT)
    parser.add_argument('--m150-root', type=Path, default=DEFAULT_M150_ROOT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-fp16', action='store_true')
    parser.add_argument(
        '--torch-dtype',
        choices=('float16', 'bfloat16', 'float32', 'auto'),
        default='float16',
        help='Model dtype for torch backends. --no-fp16 forces float32 for backward compatibility.',
    )
    parser.add_argument(
        '--attn-implementation',
        choices=('auto', 'sdpa', 'flash_attention_2', 'eager'),
        default='auto',
        help='Optional transformers attention implementation override.',
    )
    parser.add_argument('--pad-to-multiple-of', type=int, default=8)
    parser.add_argument('--length-sorted-batches', action='store_true', default=True)
    parser.add_argument('--no-length-sorted-batches', dest='length_sorted_batches', action='store_false')
    parser.add_argument('--vllm-gpu-memory-utilization', type=float, default=0.90)
    parser.add_argument('--vllm-max-model-len', type=int, default=0)
    parser.add_argument('--vllm-logprobs', type=int, default=2)
    parser.add_argument('--vllm-yes-no-logit-bias', type=float, default=100.0)
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Append to existing score files and skip (surface, query_id) rows already present.',
    )
    parser.add_argument(
        '--flush-every',
        type=int,
        default=1,
        help='Flush streaming score files every N newly scored queries.',
    )
    parser.add_argument(
        '--missing-doc-action',
        choices=('skip_query', 'low_score'),
        default='skip_query',
        help='If low_score, score available docs and assign --missing-doc-low-score to missing docs.',
    )
    parser.add_argument('--missing-doc-low-score', type=float, default=-1.0e6)
    parser.add_argument('--write-long-scores', action='store_true', default=True)
    parser.add_argument('--no-write-long-scores', dest='write_long_scores', action='store_false')
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def selected_rows(args: argparse.Namespace, manifest: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    rows: list[tuple[str, dict[str, Any]]] = []
    for surface, info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        surface_rows: list[dict[str, Any]] = []
        for row in read_jsonl(Path(info['candidate_rows'])):
            if should_include(row, args.split):
                surface_rows.append(row)
        surface_rows.sort(key=lambda row: (stable_bucket(str(row.get('query_id') or '')), str(row.get('query_id') or '')))
        if args.max_queries_per_surface > 0:
            surface_rows = surface_rows[: args.max_queries_per_surface]
        rows.extend((surface, row) for row in surface_rows)
    return rows


def wanted_ids(
    rows: Sequence[tuple[str, dict[str, Any]]],
    *,
    top_k: int,
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    query_ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    doc_ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    query_ids_by_surface: dict[str, set[str]] = defaultdict(set)
    doc_ids_by_surface: dict[str, set[str]] = defaultdict(set)
    for surface, row in rows:
        query_id = str(row.get('query_id') or '')
        dataset = dataset_from_id(query_id)
        query_ids_by_dataset[dataset].add(query_id)
        query_ids_by_surface[surface].add(query_id)
        for doc_id in [str(value) for value in row.get('candidate_doc_ids') or []][:top_k]:
            doc_ids_by_dataset[dataset_from_id(doc_id)].add(doc_id)
            doc_ids_by_surface[surface].add(doc_id)
    return query_ids_by_dataset, doc_ids_by_dataset, query_ids_by_surface, doc_ids_by_surface


def row_text(row: dict[str, Any], *, is_doc: bool) -> str:
    if not is_doc:
        return str(row.get('text') or row.get('query') or '')
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or row.get('contents') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def scan_official_queries(
    *,
    root: Path,
    dataset: str,
    wanted: set[str],
) -> dict[str, str]:
    output: dict[str, str] = {}
    path = root / dataset_dir_name(dataset) / 'queries.jsonl'
    if not path.is_file():
        return output
    raw_wanted = {raw_id(value): value for value in wanted}
    for row in read_jsonl(path):
        rid = str(row.get('_id') or row.get('id') or '')
        full = raw_wanted.get(rid)
        if full is not None:
            text = row_text(row, is_doc=False)
            if text:
                output[full] = text
        if len(output) == len(wanted):
            break
    return output


def scan_official_docs(
    *,
    root: Path,
    dataset: str,
    wanted: set[str],
) -> dict[str, str]:
    output: dict[str, str] = {}
    path = root / dataset_dir_name(dataset) / 'corpus.jsonl'
    if not path.is_file():
        return output
    raw_wanted = {raw_id(value): value for value in wanted}
    for row in read_jsonl(path):
        rid = str(row.get('_id') or row.get('id') or '')
        full = raw_wanted.get(rid)
        if full is not None:
            text = row_text(row, is_doc=True)
            if text:
                output[full] = text
        if len(output) == len(wanted):
            break
    return output


def scan_m150_rows(
    *,
    root: Path,
    dataset: str,
    name: str,
    wanted: set[str],
    is_doc: bool,
) -> dict[str, str]:
    output: dict[str, str] = {}
    path = root / dataset_dir_name(dataset) / name
    if not path.is_file():
        return output
    for row in read_jsonl(path):
        rid = str(row.get('id') or row.get('_id') or '')
        if rid in wanted:
            text = row_text(row, is_doc=is_doc)
            if text:
                output[rid] = text
        if len(output) == len(wanted):
            break
    return output


def scan_surface_rows(
    *,
    root: Path,
    name: str,
    wanted: set[str],
    is_doc: bool,
) -> dict[str, str]:
    output: dict[str, str] = {}
    path = root / name
    if not path.is_file():
        return output
    raw_wanted = {raw_id(value): value for value in wanted}
    for row in read_jsonl(path):
        rid = str(row.get('id') or row.get('_id') or '')
        full = rid if rid in wanted else raw_wanted.get(rid)
        if full is not None:
            text = row_text(row, is_doc=is_doc)
            if text:
                output[full] = text
        if len(output) == len(wanted):
            break
    return output


def load_surface_texts(
    *,
    surface_roots: dict[str, Path],
    query_ids_by_surface: dict[str, set[str]],
    doc_ids_by_surface: dict[str, set[str]],
    query_texts: dict[str, str],
    doc_texts: dict[str, str],
) -> dict[str, Any]:
    coverage: dict[str, Any] = {}
    for surface, root in sorted(surface_roots.items()):
        q_missing = set(query_ids_by_surface.get(surface, set())) - set(query_texts)
        d_missing = set(doc_ids_by_surface.get(surface, set())) - set(doc_texts)
        q_found = (
            scan_surface_rows(root=root, name='queries.jsonl', wanted=q_missing, is_doc=False)
            if q_missing else {}
        )
        query_texts.update(q_found)
        d_missing_after_queries = d_missing
        d_found = (
            scan_surface_rows(
                root=root,
                name='documents.jsonl',
                wanted=d_missing_after_queries,
                is_doc=True,
            )
            if d_missing_after_queries else {}
        )
        doc_texts.update(d_found)
        coverage[surface] = {
            'root': str(root),
            'wanted_missing_queries_before_surface_fallback': len(q_missing),
            'found_queries': len(q_found),
            'wanted_missing_docs_before_surface_fallback': len(d_missing),
            'found_docs': len(d_found),
            'missing_query_sample': sorted(q_missing - set(q_found))[:5],
            'missing_doc_sample': sorted(d_missing - set(d_found))[:5],
        }
    return coverage


def load_texts(
    *,
    rows: Sequence[tuple[str, dict[str, Any]]],
    top_k: int,
    beir_root: Path,
    m150_root: Path,
    surface_roots: dict[str, Path],
    prefer_surface_roots: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    (
        query_ids_by_dataset,
        doc_ids_by_dataset,
        query_ids_by_surface,
        doc_ids_by_surface,
    ) = wanted_ids(rows, top_k=top_k)
    query_texts: dict[str, str] = {}
    doc_texts: dict[str, str] = {}
    coverage: dict[str, Any] = {
        'wanted_queries': sum(len(values) for values in query_ids_by_dataset.values()),
        'wanted_docs': sum(len(values) for values in doc_ids_by_dataset.values()),
        'by_dataset': {},
    }
    if prefer_surface_roots:
        coverage['surface_root_prefill'] = load_surface_texts(
            surface_roots=surface_roots,
            query_ids_by_surface=query_ids_by_surface,
            doc_ids_by_surface=doc_ids_by_surface,
            query_texts=query_texts,
            doc_texts=doc_texts,
        )
    datasets = sorted(set(query_ids_by_dataset) | set(doc_ids_by_dataset))
    for dataset in datasets:
        all_q_wanted = query_ids_by_dataset.get(dataset, set())
        all_d_wanted = doc_ids_by_dataset.get(dataset, set())
        q_wanted = all_q_wanted - set(query_texts)
        d_wanted = all_d_wanted - set(doc_texts)
        q_found = scan_official_queries(root=beir_root, dataset=dataset, wanted=q_wanted)
        missing_queries = q_wanted - set(q_found)
        if missing_queries:
            q_found.update(
                scan_m150_rows(
                    root=m150_root,
                    dataset=dataset,
                    name='queries.jsonl',
                    wanted=missing_queries,
                    is_doc=False,
                )
            )
        d_found = scan_official_docs(root=beir_root, dataset=dataset, wanted=d_wanted)
        missing_docs = d_wanted - set(d_found)
        if missing_docs and (m150_root / dataset_dir_name(dataset) / 'documents.jsonl').is_file():
            d_found.update(
                scan_m150_rows(
                    root=m150_root,
                    dataset=dataset,
                    name='documents.jsonl',
                    wanted=missing_docs,
                    is_doc=True,
                )
            )
        query_texts.update(q_found)
        doc_texts.update(d_found)
        coverage['by_dataset'][dataset] = {
            'wanted_queries': len(all_q_wanted),
            'found_queries': len(all_q_wanted & set(query_texts)),
            'wanted_docs': len(all_d_wanted),
            'found_docs': len(all_d_wanted & set(doc_texts)),
            'missing_query_sample': sorted(all_q_wanted - set(query_texts))[:5],
            'missing_doc_sample': sorted(all_d_wanted - set(doc_texts))[:5],
        }
    if not prefer_surface_roots:
        coverage['surface_root_fallback'] = load_surface_texts(
            surface_roots=surface_roots,
            query_ids_by_surface=query_ids_by_surface,
            doc_ids_by_surface=doc_ids_by_surface,
            query_texts=query_texts,
            doc_texts=doc_texts,
        )
    else:
        coverage['surface_root_fallback'] = {}
    coverage['found_queries'] = len(query_texts)
    coverage['found_docs'] = len(doc_texts)
    return query_texts, doc_texts, coverage


class TeacherModel:
    def __init__(self, args: argparse.Namespace) -> None:
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.torch = torch
        self.backend = args.backend
        is_vllm_backend = self.backend == 'vllm_causal_yes_no'
        self.device = args.device
        if not is_vllm_backend:
            self.device = args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu'
        if not is_vllm_backend and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(args.model_path),
            local_files_only=True,
            trust_remote_code=bool(args.trust_remote_code),
        )
        self.pad_to_multiple_of = args.pad_to_multiple_of if args.pad_to_multiple_of > 0 else None
        self.torch_dtype = None if is_vllm_backend else self._resolve_torch_dtype(args)
        self.vllm_dtype = self._resolve_vllm_dtype(args)
        model_kwargs: dict[str, Any] = {
            'local_files_only': True,
            'trust_remote_code': bool(args.trust_remote_code),
        }
        if self.torch_dtype is not None:
            model_kwargs['torch_dtype'] = self.torch_dtype
        if args.attn_implementation != 'auto':
            model_kwargs['attn_implementation'] = args.attn_implementation
        if self.backend == 'auto':
            config = AutoConfig.from_pretrained(
                str(args.model_path),
                local_files_only=True,
                trust_remote_code=bool(args.trust_remote_code),
            )
            architectures = ' '.join(str(value) for value in getattr(config, 'architectures', []) or [])
            if (args.model_path / '1_LogitScore' / 'config.json').is_file():
                self.backend = 'mxbai_logit_score'
            elif 'CausalLM' in architectures or 'Qwen' in architectures:
                self.backend = 'causal_yes_no'
            else:
                self.backend = 'sequence_classification'
        self.prompt_instruction = 'cross-encoder query/document relevance score; no extra prompt'
        self.truncation_strategy = f'tokenizer pair truncation max_length={args.max_length}'
        self.vllm_sampling_params = None
        if self.backend == 'sentence_transformers':
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(
                str(args.model_path),
                device=self.device,
                local_files_only=True,
                trust_remote_code=bool(args.trust_remote_code),
                max_length=args.max_length,
            )
        elif self.backend == 'sequence_classification':
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(args.model_path),
                **model_kwargs,
            )
        elif self.backend in ('causal_yes_no', 'vllm_causal_yes_no', 'mxbai_logit_score'):
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = 'left'
            if self.backend == 'mxbai_logit_score':
                logit_config = json.loads(
                    (args.model_path / '1_LogitScore' / 'config.json').read_text(encoding='utf-8')
                )
                self.true_token_id = int(logit_config['true_token_id'])
                self.false_token_id = int(logit_config['false_token_id'])
                self.prompt_instruction = (
                    'mxbai chat_template query/document relevance prompt; score=log P(1) over {0,1}'
                )
                self.mxbai_prefix = (
                    '<|im_start|>system\n'
                    'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n'
                    '<|im_start|>user\n'
                )
                self.mxbai_suffix = '<|im_end|>\n<|im_start|>assistant\n'
                self.mxbai_task = (
                    'You are a search relevance expert who evaluates how well documents match search queries. '
                    'For each query-document pair, carefully analyze the semantic relationship between them, '
                    'then provide your binary relevance judgment (0 for not relevant, 1 for relevant).\n'
                    'Relevance:'
                )
                self.truncation_strategy = (
                    f'causal prompt middle truncation max_length={args.max_length}; suffix preserved'
                )
            else:
                self.true_token_id = self._single_token_id('yes')
                self.false_token_id = self._single_token_id('no')
                self.query_instruction = args.query_instruction
                self.causal_prefix = (
                    '<|im_start|>system\n'
                    'Judge whether the Document meets the requirements based on the Query '
                    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
                    '<|im_end|>\n'
                    '<|im_start|>user\n'
                )
                self.causal_suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                self.prompt_instruction = (
                    f'qwen yes/no relevance prompt; score=log P(yes) over {{no,yes}}; '
                    f'instruction={args.query_instruction}'
                )
                self.truncation_strategy = (
                    f'causal prompt middle truncation max_length={args.max_length}; suffix preserved'
                )
            if self.backend == 'vllm_causal_yes_no':
                from vllm import LLM, SamplingParams
                from vllm.sampling_params import StructuredOutputsParams

                max_model_len = args.vllm_max_model_len if args.vllm_max_model_len > 0 else args.max_length + 1
                self.model = LLM(
                    model=str(args.model_path),
                    tokenizer=str(args.model_path),
                    tokenizer_mode='auto',
                    trust_remote_code=bool(args.trust_remote_code),
                    tensor_parallel_size=1,
                    dtype=self.vllm_dtype,
                    gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                    max_model_len=max_model_len,
                    seed=0,
                )
                self.vllm_sampling_params = SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    logprobs=args.vllm_logprobs,
                    flat_logprobs=True,
                    structured_outputs=StructuredOutputsParams(choice=['no', 'yes']),
                    detokenize=False,
                )
                self.prompt_instruction = (
                    f'vllm qwen yes/no relevance prompt; score=log P(yes) over {{no,yes}} '
                    f'from structured choice logprobs; '
                    f'instruction={args.query_instruction}'
                )
                self.truncation_strategy = (
                    f'vllm causal prompt token-id middle truncation max_length={args.max_length}; '
                    'suffix preserved; max_tokens=1; structured_choice={no,yes}'
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(args.model_path),
                    **model_kwargs,
                )
        else:
            raise ValueError(f'unsupported backend: {self.backend}')
        if self.backend not in ('sentence_transformers', 'vllm_causal_yes_no'):
            self.model.to(self.device)
            if hasattr(self.model, 'config'):
                self.model.config.use_cache = False
            self.model.eval()
        self.max_length = args.max_length
        self.batch_size = args.batch_size
        self.pair_batch_token_budget = int(args.pair_batch_token_budget)
        self.length_sorted_batches = bool(args.length_sorted_batches)

    def _resolve_torch_dtype(self, args: argparse.Namespace) -> Any | None:
        torch = self.torch
        if self.device == 'cpu':
            return torch.float32
        if args.no_fp16:
            return torch.float32
        if args.torch_dtype == 'float16':
            return torch.float16
        if args.torch_dtype == 'bfloat16':
            return torch.bfloat16
        if args.torch_dtype == 'float32':
            return torch.float32
        if args.torch_dtype == 'auto':
            if torch.cuda.is_available() and getattr(torch.cuda, 'is_bf16_supported', lambda: False)():
                return torch.bfloat16
            return torch.float16
        raise ValueError(f'unsupported torch dtype: {args.torch_dtype}')

    def _resolve_vllm_dtype(self, args: argparse.Namespace) -> str:
        if args.no_fp16 or args.torch_dtype == 'float32':
            return 'float32'
        if args.torch_dtype == 'bfloat16':
            return 'bfloat16'
        if args.torch_dtype == 'auto':
            return 'auto'
        return 'float16'

    def _single_token_id(self, text: str) -> int:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            token_ids = self.tokenizer.encode(' ' + text, add_special_tokens=False)
        if not token_ids:
            raise ValueError(f'could not encode token {text!r}')
        return int(token_ids[-1])

    def _causal_middle(self, query_text: str, doc_text: str) -> str:
        return (
            f'<Instruct>: {self.query_instruction}\n'
            f'<Query>: {query_text}\n'
            f'<Document>: {doc_text}'
        )

    def _causal_input_ids(
        self,
        middle_texts: Sequence[str],
        *,
        prefix: str,
        suffix: str,
    ) -> list[list[int]]:
        prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
        middle_max_length = self.max_length - len(prefix_tokens) - len(suffix_tokens)
        if middle_max_length <= 0:
            raise ValueError(
                f'max_length={self.max_length} is too small for causal prompt '
                f'prefix/suffix tokens={len(prefix_tokens) + len(suffix_tokens)}'
            )
        encoded = self.tokenizer(
            list(middle_texts),
            padding=False,
            truncation=True,
            max_length=middle_max_length,
            add_special_tokens=False,
        )
        input_ids = [
            prefix_tokens + list(token_ids) + suffix_tokens
            for token_ids in encoded['input_ids']
        ]
        return input_ids

    def _encoded_causal_batch(
        self,
        middle_texts: Sequence[str],
        *,
        prefix: str,
        suffix: str,
    ) -> dict[str, Any]:
        input_ids = self._causal_input_ids(middle_texts, prefix=prefix, suffix=suffix)
        return self.tokenizer.pad(
            {'input_ids': input_ids},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors='pt',
            max_length=self.max_length,
        )

    def _encoded_causal_input_id_batch(
        self,
        input_ids: Sequence[Sequence[int]],
    ) -> dict[str, Any]:
        return self.tokenizer.pad(
            {'input_ids': [list(value) for value in input_ids]},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors='pt',
            max_length=self.max_length,
        )

    def score(self, query_text: str, doc_texts: Sequence[str]) -> list[float]:
        if self.backend == 'sentence_transformers':
            return self._score_sentence_transformers(query_text, doc_texts)
        if self.backend == 'mxbai_logit_score':
            return self._score_mxbai_logit_score(query_text, doc_texts)
        if self.backend == 'causal_yes_no':
            return self._score_causal_yes_no(query_text, doc_texts)
        if self.backend == 'vllm_causal_yes_no':
            return self._score_vllm_causal_yes_no(query_text, doc_texts)
        return self._score_sequence_classification(query_text, doc_texts)

    def supports_global_pair_scoring(self) -> bool:
        return self.backend in {
            'causal_yes_no',
            'mxbai_logit_score',
            'sequence_classification',
            'sentence_transformers',
        }

    def score_pairs(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
        *,
        progress_label: str = '',
        progress_every: int = 0,
    ) -> list[float]:
        if len(query_texts) != len(doc_texts):
            raise ValueError('query_texts/doc_texts length mismatch')
        if not query_texts:
            return []
        if self.backend == 'causal_yes_no':
            return self._score_causal_yes_no_pairs(
                query_texts,
                doc_texts,
                progress_label=progress_label,
                progress_every=progress_every,
            )
        if self.backend == 'mxbai_logit_score':
            return self._score_mxbai_logit_pairs(
                query_texts,
                doc_texts,
                progress_label=progress_label,
                progress_every=progress_every,
            )
        if self.backend == 'sequence_classification':
            return self._score_sequence_classification_pairs(
                query_texts,
                doc_texts,
                progress_label=progress_label,
                progress_every=progress_every,
            )
        if self.backend == 'sentence_transformers':
            return self._score_sentence_transformer_pairs(query_texts, doc_texts)
        raise ValueError(f'global pair batching is not supported for backend={self.backend}')

    def _batch_doc_indexes(self, doc_texts: Sequence[str]) -> list[list[int]]:
        indexes = list(range(len(doc_texts)))
        if self.length_sorted_batches:
            indexes.sort(key=lambda index: len(doc_texts[index]))
        return [
            indexes[start : start + self.batch_size]
            for start in range(0, len(indexes), self.batch_size)
        ]

    def _batch_pair_indexes(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
    ) -> list[list[int]]:
        indexes = list(range(len(query_texts)))
        if self.length_sorted_batches:
            indexes.sort(key=lambda index: len(query_texts[index]) + len(doc_texts[index]))
        return [
            indexes[start : start + self.batch_size]
            for start in range(0, len(indexes), self.batch_size)
        ]

    def _batch_prompt_input_ids(
        self,
        input_ids: Sequence[Sequence[int]],
    ) -> list[list[int]]:
        indexes = list(range(len(input_ids)))
        if self.length_sorted_batches:
            indexes.sort(key=lambda index: len(input_ids[index]))
        if self.pair_batch_token_budget <= 0:
            return [
                indexes[start : start + self.batch_size]
                for start in range(0, len(indexes), self.batch_size)
            ]

        batches: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for index in indexes:
            length = max(1, len(input_ids[index]))
            if (
                current
                and (
                    len(current) >= self.batch_size
                    or current_tokens + length > self.pair_batch_token_budget
                )
            ):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(index)
            current_tokens += length
        if current:
            batches.append(current)
        return batches

    def _print_pair_progress(
        self,
        *,
        progress_label: str,
        progress_every: int,
        processed: int,
        total: int,
    ) -> None:
        if progress_every <= 0 or processed <= 0:
            return
        if processed % progress_every != 0 and processed != total:
            return
        print(json.dumps({
            'global_pair_batching': progress_label,
            'pairs_scored': processed,
            'pairs_total': total,
        }, sort_keys=True), flush=True)

    def _score_sentence_transformer_pairs(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
    ) -> list[float]:
        pairs = list(zip(query_texts, doc_texts))
        values = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if getattr(values, 'ndim', 1) == 2 and values.shape[-1] > 1:
            values = values[:, -1]
        else:
            values = values.reshape(-1)
        return [float(value) for value in values.tolist()]

    def _score_sequence_classification_pairs(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
        *,
        progress_label: str,
        progress_every: int,
    ) -> list[float]:
        scores: list[float] = [0.0] * len(query_texts)
        torch = self.torch
        processed = 0
        for batch_indexes in self._batch_pair_indexes(query_texts, doc_texts):
            encoded = self.tokenizer(
                [query_texts[index] for index in batch_indexes],
                [doc_texts[index] for index in batch_indexes],
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt',
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded).logits
            if logits.ndim == 2 and logits.shape[-1] > 1:
                batch_scores = logits[:, -1]
            else:
                batch_scores = logits.reshape(-1)
            for index, value in zip(batch_indexes, batch_scores.detach().float().cpu().tolist()):
                scores[index] = float(value)
            processed += len(batch_indexes)
            self._print_pair_progress(
                progress_label=progress_label,
                progress_every=progress_every,
                processed=processed,
                total=len(query_texts),
            )
        return scores

    def _score_binary_causal_pairs(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
        *,
        middle_fn: Any,
        prefix: str,
        suffix: str,
        progress_label: str,
        progress_every: int,
    ) -> list[float]:
        scores: list[float] = [0.0] * len(query_texts)
        torch = self.torch
        processed = 0
        input_ids = self._causal_input_ids(
            [middle_fn(query_text, doc_text) for query_text, doc_text in zip(query_texts, doc_texts)],
            prefix=prefix,
            suffix=suffix,
        )
        for batch_indexes in self._batch_prompt_input_ids(input_ids):
            encoded = self._encoded_causal_input_id_batch(
                [input_ids[index] for index in batch_indexes],
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                try:
                    output = self.model(**encoded, use_cache=False, logits_to_keep=1)
                except TypeError:
                    output = self.model(**encoded, use_cache=False)
                logits = output.logits[:, -1, :]
            yes_no_logits = logits[:, [self.false_token_id, self.true_token_id]]
            batch_scores = torch.log_softmax(yes_no_logits.float(), dim=-1)[:, 1]
            for index, value in zip(batch_indexes, batch_scores.detach().cpu().tolist()):
                scores[index] = float(value)
            processed += len(batch_indexes)
            self._print_pair_progress(
                progress_label=progress_label,
                progress_every=progress_every,
                processed=processed,
                total=len(query_texts),
            )
        return scores

    def _score_causal_yes_no_pairs(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
        *,
        progress_label: str,
        progress_every: int,
    ) -> list[float]:
        return self._score_binary_causal_pairs(
            query_texts,
            doc_texts,
            middle_fn=self._causal_middle,
            prefix=self.causal_prefix,
            suffix=self.causal_suffix,
            progress_label=progress_label,
            progress_every=progress_every,
        )

    def _score_mxbai_logit_pairs(
        self,
        query_texts: Sequence[str],
        doc_texts: Sequence[str],
        *,
        progress_label: str,
        progress_every: int,
    ) -> list[float]:
        return self._score_binary_causal_pairs(
            query_texts,
            doc_texts,
            middle_fn=self._mxbai_middle,
            prefix=self.mxbai_prefix,
            suffix=self.mxbai_suffix,
            progress_label=progress_label,
            progress_every=progress_every,
        )

    def _score_sentence_transformers(self, query_text: str, doc_texts: Sequence[str]) -> list[float]:
        pairs = [(query_text, doc_text) for doc_text in doc_texts]
        values = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if getattr(values, 'ndim', 1) == 2 and values.shape[-1] > 1:
            values = values[:, -1]
        else:
            values = values.reshape(-1)
        return [float(value) for value in values.tolist()]

    def _score_sequence_classification(self, query_text: str, doc_texts: Sequence[str]) -> list[float]:
        scores: list[float] = [0.0] * len(doc_texts)
        torch = self.torch
        for batch_indexes in self._batch_doc_indexes(doc_texts):
            batch_docs = [doc_texts[index] for index in batch_indexes]
            batch_queries = [query_text] * len(batch_docs)
            encoded = self.tokenizer(
                batch_queries,
                batch_docs,
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt',
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded).logits
            if logits.ndim == 2 and logits.shape[-1] > 1:
                batch_scores = logits[:, -1]
            else:
                batch_scores = logits.reshape(-1)
            for index, value in zip(batch_indexes, batch_scores.detach().float().cpu().tolist()):
                scores[index] = float(value)
        return scores

    def _score_causal_yes_no(self, query_text: str, doc_texts: Sequence[str]) -> list[float]:
        scores: list[float] = [0.0] * len(doc_texts)
        torch = self.torch
        for batch_indexes in self._batch_doc_indexes(doc_texts):
            batch_docs = [doc_texts[index] for index in batch_indexes]
            encoded = self._encoded_causal_batch(
                [self._causal_middle(query_text, doc_text) for doc_text in batch_docs],
                prefix=self.causal_prefix,
                suffix=self.causal_suffix,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                try:
                    output = self.model(**encoded, use_cache=False, logits_to_keep=1)
                except TypeError:
                    output = self.model(**encoded, use_cache=False)
                logits = output.logits[:, -1, :]
            yes_no_logits = logits[:, [self.false_token_id, self.true_token_id]]
            batch_scores = torch.log_softmax(yes_no_logits.float(), dim=-1)[:, 1]
            for index, value in zip(batch_indexes, batch_scores.detach().cpu().tolist()):
                scores[index] = float(value)
        return scores

    def _score_vllm_causal_yes_no(self, query_text: str, doc_texts: Sequence[str]) -> list[float]:
        if self.vllm_sampling_params is None:
            raise RuntimeError('vLLM sampling params are not initialized')
        scores: list[float] = [0.0] * len(doc_texts)
        for batch_indexes in self._batch_doc_indexes(doc_texts):
            batch_docs = [doc_texts[index] for index in batch_indexes]
            input_ids = self._causal_input_ids(
                [self._causal_middle(query_text, doc_text) for doc_text in batch_docs],
                prefix=self.causal_prefix,
                suffix=self.causal_suffix,
            )
            prompts = [{'prompt_token_ids': token_ids} for token_ids in input_ids]
            outputs = self.model.generate(
                prompts,
                self.vllm_sampling_params,
                use_tqdm=False,
            )
            for index, output in zip(batch_indexes, outputs):
                if not output.outputs or not output.outputs[0].logprobs:
                    raise RuntimeError('vLLM did not return generated-token logprobs')
                logprob_map = output.outputs[0].logprobs
                yes_logprob = self._extract_logprob(logprob_map, self.true_token_id)
                no_logprob = self._extract_logprob(logprob_map, self.false_token_id)
                score = self._binary_log_softmax_yes(no_logprob=no_logprob, yes_logprob=yes_logprob)
                scores[index] = score
        return scores

    def _binary_log_softmax_yes(self, *, no_logprob: float, yes_logprob: float) -> float:
        pivot = max(no_logprob, yes_logprob)
        denominator = pivot + math.log(math.exp(no_logprob - pivot) + math.exp(yes_logprob - pivot))
        return yes_logprob - denominator

    def _extract_logprob(self, logprob_map: Any, token_id: int) -> float:
        if hasattr(logprob_map, 'token_ids') and hasattr(logprob_map, 'logprobs'):
            for candidate_id, logprob in zip(logprob_map.token_ids, logprob_map.logprobs):
                if int(candidate_id) == token_id:
                    return float(logprob)
        value = None
        if hasattr(logprob_map, 'get'):
            value = logprob_map.get(token_id)
            if value is None:
                value = logprob_map.get(str(token_id))
        elif isinstance(logprob_map, Sequence) and logprob_map:
            first = logprob_map[0]
            if hasattr(first, 'get'):
                value = first.get(token_id)
                if value is None:
                    value = first.get(str(token_id))
        if value is None:
            raise RuntimeError(
                f'token_id={token_id} missing from vLLM logprobs; '
                f'type={type(logprob_map).__name__}; sample={str(logprob_map)[:500]}'
            )
        if hasattr(value, 'logprob'):
            return float(value.logprob)
        if isinstance(value, dict) and 'logprob' in value:
            return float(value['logprob'])
        return float(value)

    def _mxbai_middle(self, query_text: str, doc_text: str) -> str:
        return (
            f'query: {query_text}\n'
            f'document: {doc_text}\n'
            f'{self.mxbai_task}'
        )

    def _score_mxbai_logit_score(self, query_text: str, doc_texts: Sequence[str]) -> list[float]:
        scores: list[float] = [0.0] * len(doc_texts)
        torch = self.torch
        for batch_indexes in self._batch_doc_indexes(doc_texts):
            batch_docs = [doc_texts[index] for index in batch_indexes]
            encoded = self._encoded_causal_batch(
                [self._mxbai_middle(query_text, doc_text) for doc_text in batch_docs],
                prefix=self.mxbai_prefix,
                suffix=self.mxbai_suffix,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded, use_cache=False).logits[:, -1, :]
            binary_logits = logits[:, [self.false_token_id, self.true_token_id]]
            batch_scores = torch.log_softmax(binary_logits.float(), dim=-1)[:, 1]
            for index, value in zip(batch_indexes, batch_scores.detach().cpu().tolist()):
                scores[index] = float(value)
        return scores


def teacher_ranks(scores: Sequence[float], doc_ids: Sequence[str]) -> list[int]:
    order = list(range(len(scores)))
    order.sort(key=lambda index: (-float(scores[index]), index))
    ranks = [0] * len(scores)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks


def output_paths(args: argparse.Namespace) -> tuple[str, Path, Path, Path, Path, Path]:
    subset = f'q{args.max_queries_per_surface}' if args.max_queries_per_surface > 0 else 'qall'
    label = f'{args.model_id}_top{args.top_k}_{args.split}_{subset}_smoke'.replace('/', '_')
    scores_path = args.output_root / f'{label}.scores.jsonl'
    long_path = args.output_root / f'{label}.scores_long.jsonl'
    summary_path = args.output_root / f'{label}.summary.json'
    report_path = args.output_root / f'{label}.report.md'
    progress_path = args.output_root / f'{label}.progress.json'
    return label, scores_path, long_path, summary_path, report_path, progress_path


def row_key(surface: str, query_id: str) -> tuple[str, str]:
    return surface, query_id


def load_completed_score_keys(path: Path) -> tuple[set[tuple[str, str]], Counter[str], dict[str, Any]]:
    keys: set[tuple[str, str]] = set()
    surface_counts: Counter[str] = Counter()
    valid_lines: list[str] = []
    info: dict[str, Any] = {
        'resume_scores_path': str(path),
        'resume_file_exists': path.is_file(),
        'resume_existing_scored_queries': 0,
        'resume_duplicate_rows': 0,
        'resume_malformed_rows': 0,
        'resume_first_row': None,
        'resume_repaired_scores_file': False,
    }
    if not path.is_file():
        return keys, surface_counts, info
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                info['resume_malformed_rows'] += 1
                info.setdefault('resume_malformed_samples', []).append(line_no)
                continue
            surface = str(row.get('surface') or '')
            query_id = str(row.get('query_id') or '')
            if not surface or not query_id:
                info['resume_malformed_rows'] += 1
                info.setdefault('resume_malformed_samples', []).append(line_no)
                continue
            key = row_key(surface, query_id)
            if key in keys:
                info['resume_duplicate_rows'] += 1
                continue
            keys.add(key)
            valid_lines.append(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            surface_counts[surface] += 1
            if info['resume_first_row'] is None:
                info['resume_first_row'] = {
                    'surface': surface,
                    'query_id': query_id,
                    'model_id': row.get('model_id'),
                    'backend': row.get('backend'),
                    'rerank_depth': row.get('rerank_depth'),
                    'prompt_instruction': row.get('prompt_instruction'),
                    'truncation_strategy': row.get('truncation_strategy'),
                }
    info['resume_existing_scored_queries'] = len(keys)
    info['resume_malformed_samples'] = info.get('resume_malformed_samples', [])[:20]
    if info['resume_malformed_rows'] or info['resume_duplicate_rows']:
        path.write_text(''.join(valid_lines), encoding='utf-8')
        info['resume_repaired_scores_file'] = True
    return keys, surface_counts, info


def ensure_jsonl_append_boundary(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open('rb') as handle:
        handle.seek(-1, os.SEEK_END)
        last_byte = handle.read(1)
    if last_byte != b'\n':
        with path.open('a', encoding='utf-8') as handle:
            handle.write('\n')


def flush_score_files(
    *,
    score_handle: TextIO,
    long_handle: TextIO | None,
    progress_path: Path,
    diagnostics: dict[str, Any],
    force: bool = False,
) -> None:
    flush_every = max(1, int(diagnostics.get('flush_every', 1)))
    new_count = int(diagnostics.get('scored_queries_new', 0))
    if not force and new_count % flush_every != 0:
        return
    score_handle.flush()
    if long_handle is not None:
        long_handle.flush()
    write_json(progress_path, {
        'updated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'diagnostics': diagnostics,
    })


def write_scored_query_row(
    *,
    args: argparse.Namespace,
    model: TeacherModel,
    model_info: dict[str, Any],
    score_handle: TextIO,
    long_handle: TextIO | None,
    surface: str,
    row_index: int,
    query_id: str,
    docs: Sequence[str],
    scores: Sequence[float],
) -> None:
    ranks = teacher_ranks(scores, docs)
    score_row = {
        'surface': surface,
        'query_id': query_id,
        'model_id': args.model_id,
        'model_path': str(args.model_path),
        'backend': model.backend,
        'rerank_depth': len(docs),
        'candidate_doc_ids': list(docs),
        'scores': [float(value) for value in scores],
        'teacher_ranks': ranks,
        'prompt_instruction': model.prompt_instruction,
        'truncation_strategy': model.truncation_strategy,
        'torch_dtype': model_info['torch_dtype'],
        'vllm_dtype': model_info['vllm_dtype'],
        'attn_implementation': args.attn_implementation,
        'length_sorted_batches': model_info['length_sorted_batches'],
        'row_index': row_index,
        'global_pair_batched': bool(args.global_pair_batching),
    }
    score_handle.write(json.dumps(score_row, ensure_ascii=False, sort_keys=True) + '\n')
    if long_handle is not None:
        for original_rank, (doc_id, score, teacher_rank) in enumerate(
            zip(docs, scores, ranks),
            start=1,
        ):
            long_handle.write(json.dumps({
                'surface': surface,
                'query_id': query_id,
                'doc_id': doc_id,
                'model_id': args.model_id,
                'backend': model.backend,
                'score': float(score),
                'original_rank': original_rank,
                'teacher_rank': teacher_rank,
                'rerank_depth': len(docs),
                'global_pair_batched': bool(args.global_pair_batching),
            }, ensure_ascii=False, sort_keys=True) + '\n')


def apply_scored_query(
    *,
    args: argparse.Namespace,
    model: TeacherModel,
    model_info: dict[str, Any],
    score_handle: TextIO,
    long_handle: TextIO | None,
    progress_path: Path,
    diagnostics: dict[str, Any],
    completed_keys: set[tuple[str, str]],
    surface: str,
    row_index: int,
    query_id: str,
    docs: Sequence[str],
    scores: Sequence[float],
) -> None:
    write_scored_query_row(
        args=args,
        model=model,
        model_info=model_info,
        score_handle=score_handle,
        long_handle=long_handle,
        surface=surface,
        row_index=row_index,
        query_id=query_id,
        docs=docs,
        scores=scores,
    )
    completed_keys.add(row_key(surface, query_id))
    diagnostics['scored_queries'] += 1
    diagnostics['scored_queries_new'] += 1
    diagnostics['scored_pairs_new'] += len(docs)
    diagnostics['surface_counts'][surface] += 1
    if row_index % 25 == 0:
        print(json.dumps({
            'progress_rows_seen': row_index,
            'scored_queries': diagnostics['scored_queries'],
            'scored_queries_new': diagnostics['scored_queries_new'],
            'resume_skipped_queries': diagnostics['resume_skipped_queries'],
            'surface': surface,
        }, sort_keys=True), flush=True)
    flush_score_files(
        score_handle=score_handle,
        long_handle=long_handle,
        progress_path=progress_path,
        diagnostics=diagnostics,
    )


def score_global_pair_chunk(
    *,
    args: argparse.Namespace,
    model: TeacherModel,
    model_info: dict[str, Any],
    score_handle: TextIO,
    long_handle: TextIO | None,
    progress_path: Path,
    diagnostics: dict[str, Any],
    completed_keys: set[tuple[str, str]],
    pending_items: list[dict[str, Any]],
    chunk_index: int,
) -> float:
    if not pending_items:
        return 0.0
    pair_query_texts: list[str] = []
    pair_doc_texts: list[str] = []
    pair_targets: list[tuple[int, int]] = []
    for item_index, item in enumerate(pending_items):
        for doc_pos, doc_id in enumerate(item['docs']):
            if doc_id in item['preset_scores']:
                continue
            pair_query_texts.append(item['query_text'])
            pair_doc_texts.append(item['doc_texts'][doc_pos])
            pair_targets.append((item_index, doc_pos))

    chunk_started = time.perf_counter()
    pair_scores = model.score_pairs(
        pair_query_texts,
        pair_doc_texts,
        progress_label=f'chunk_{chunk_index}',
        progress_every=max(1, args.batch_size * 250),
    )
    for (item_index, doc_pos), score in zip(pair_targets, pair_scores):
        pending_items[item_index]['scores'][doc_pos] = float(score)

    for item in pending_items:
        for doc_pos, doc_id in enumerate(item['docs']):
            if item['scores'][doc_pos] is None:
                item['scores'][doc_pos] = float(item['preset_scores'][doc_id])
        scores = [float(value) for value in item['scores']]
        apply_scored_query(
            args=args,
            model=model,
            model_info=model_info,
            score_handle=score_handle,
            long_handle=long_handle,
            progress_path=progress_path,
            diagnostics=diagnostics,
            completed_keys=completed_keys,
            surface=item['surface'],
            row_index=item['row_index'],
            query_id=item['query_id'],
            docs=item['docs'],
            scores=scores,
        )

    elapsed = time.perf_counter() - chunk_started
    print(json.dumps({
        'global_pair_chunk': chunk_index,
        'queries': len(pending_items),
        'pairs': len(pair_query_texts),
        'elapsed_sec': elapsed,
        'pairs_per_second': float(len(pair_query_texts)) / elapsed if elapsed > 0.0 else 0.0,
        'queries_per_second': float(len(pending_items)) / elapsed if elapsed > 0.0 else 0.0,
        'scored_queries': diagnostics['scored_queries'],
        'scored_queries_new': diagnostics['scored_queries_new'],
    }, sort_keys=True), flush=True)
    return elapsed


def score_rows(
    *,
    args: argparse.Namespace,
    rows: Sequence[tuple[str, dict[str, Any]]],
    query_texts: dict[str, str],
    doc_texts: dict[str, str],
    scores_path: Path,
    long_path: Path,
    progress_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    completed_keys: set[tuple[str, str]] = set()
    completed_surface_counts: Counter[str] = Counter()
    resume_info: dict[str, Any] = {
        'resume_scores_path': str(scores_path),
        'resume_file_exists': False,
        'resume_existing_scored_queries': 0,
        'resume_duplicate_rows': 0,
        'resume_malformed_rows': 0,
        'resume_first_row': None,
        'resume_malformed_samples': [],
    }
    if args.resume:
        completed_keys, completed_surface_counts, resume_info = load_completed_score_keys(scores_path)
        if args.write_long_scores:
            ensure_jsonl_append_boundary(long_path)
    else:
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        if long_path.exists():
            long_path.unlink()
    model_load_started = time.perf_counter()
    model = TeacherModel(args)
    model_load_seconds = time.perf_counter() - model_load_started
    diagnostics: dict[str, Any] = {
        'input_queries': len(rows),
        'scored_queries': len(completed_keys),
        'scored_queries_new': 0,
        'scored_pairs_new': 0,
        'resume_skipped_queries': 0,
        'missing_query_text': 0,
        'missing_doc_text_queries': 0,
        'missing_doc_text_total': 0,
        'missing_doc_low_score_queries': 0,
        'missing_doc_low_score_total': 0,
        'missing_query_samples': [],
        'missing_doc_samples': [],
        'surface_counts': Counter(completed_surface_counts),
        'flush_every': max(1, args.flush_every),
        'scores_path': str(scores_path),
        'long_scores_path': str(long_path) if args.write_long_scores else None,
        'global_pair_batching_requested': bool(args.global_pair_batching),
        'global_pair_batched': False,
        'global_pair_query_chunk_size': int(args.global_pair_query_chunk_size),
        'resume': resume_info,
        'timing': {
            'model_load_seconds': model_load_seconds,
        },
    }
    score_mode = 'a' if args.resume else 'w'
    long_handle: TextIO | None = None
    model_info = {
        'actual_backend': model.backend,
        'prompt_instruction': model.prompt_instruction,
        'truncation_strategy': model.truncation_strategy,
        'torch_dtype': str(model.torch_dtype).replace('torch.', '') if model.torch_dtype is not None else None,
        'vllm_dtype': model.vllm_dtype,
        'attn_implementation': args.attn_implementation,
        'pad_to_multiple_of': model.pad_to_multiple_of,
        'length_sorted_batches': model.length_sorted_batches,
        'global_pair_batching_requested': bool(args.global_pair_batching),
        'global_pair_query_chunk_size': int(args.global_pair_query_chunk_size),
        'vllm_gpu_memory_utilization': args.vllm_gpu_memory_utilization,
        'vllm_max_model_len': args.vllm_max_model_len if args.vllm_max_model_len > 0 else None,
        'vllm_logprobs': args.vllm_logprobs,
        'vllm_yes_no_logit_bias': args.vllm_yes_no_logit_bias,
    }
    if args.global_pair_batching and not model.supports_global_pair_scoring():
        raise ValueError(f'--global-pair-batching is not supported for backend={model.backend}')
    global_pair_active = bool(args.global_pair_batching)
    diagnostics['global_pair_batched'] = global_pair_active
    query_score_seconds: list[float] = []
    global_pair_chunk_seconds: list[float] = []
    scoring_loop_started = time.perf_counter()
    with scores_path.open(score_mode, encoding='utf-8') as score_handle:
        if args.write_long_scores:
            long_handle = long_path.open(score_mode, encoding='utf-8')
        try:
            if global_pair_active:
                pending_items: list[dict[str, Any]] = []
                chunk_index = 0
                chunk_size = max(1, int(args.global_pair_query_chunk_size))
                for row_index, (surface, row) in enumerate(rows, start=1):
                    query_id = str(row.get('query_id') or '')
                    key = row_key(surface, query_id)
                    if key in completed_keys:
                        diagnostics['resume_skipped_queries'] += 1
                        continue
                    docs = [str(value) for value in row.get('candidate_doc_ids') or []][: args.top_k]
                    query_text = query_texts.get(query_id)
                    if not query_text:
                        diagnostics['missing_query_text'] += 1
                        diagnostics['missing_query_samples'].append({'surface': surface, 'query_id': query_id})
                        continue
                    missing_docs = [doc_id for doc_id in docs if doc_id not in doc_texts]
                    if missing_docs:
                        diagnostics['missing_doc_text_queries'] += 1
                        diagnostics['missing_doc_text_total'] += len(missing_docs)
                        diagnostics['missing_doc_samples'].append({
                            'surface': surface,
                            'query_id': query_id,
                            'missing_doc_ids': missing_docs[:5],
                        })
                        if args.missing_doc_action == 'skip_query':
                            continue
                        diagnostics['missing_doc_low_score_queries'] += 1
                        diagnostics['missing_doc_low_score_total'] += len(missing_docs)
                    preset_scores = {
                        doc_id: float(args.missing_doc_low_score)
                        for doc_id in missing_docs
                    }
                    pending_items.append({
                        'surface': surface,
                        'row_index': row_index,
                        'query_id': query_id,
                        'query_text': query_text,
                        'docs': docs,
                        'doc_texts': [
                            doc_texts.get(doc_id, '')
                            for doc_id in docs
                        ],
                        'scores': [None] * len(docs),
                        'preset_scores': preset_scores,
                    })
                    if len(pending_items) >= chunk_size:
                        chunk_index += 1
                        global_pair_chunk_seconds.append(score_global_pair_chunk(
                            args=args,
                            model=model,
                            model_info=model_info,
                            score_handle=score_handle,
                            long_handle=long_handle,
                            progress_path=progress_path,
                            diagnostics=diagnostics,
                            completed_keys=completed_keys,
                            pending_items=pending_items,
                            chunk_index=chunk_index,
                        ))
                        pending_items = []
                if pending_items:
                    chunk_index += 1
                    global_pair_chunk_seconds.append(score_global_pair_chunk(
                        args=args,
                        model=model,
                        model_info=model_info,
                        score_handle=score_handle,
                        long_handle=long_handle,
                        progress_path=progress_path,
                        diagnostics=diagnostics,
                        completed_keys=completed_keys,
                        pending_items=pending_items,
                        chunk_index=chunk_index,
                    ))
            else:
                for row_index, (surface, row) in enumerate(rows, start=1):
                    query_id = str(row.get('query_id') or '')
                    key = row_key(surface, query_id)
                    if key in completed_keys:
                        diagnostics['resume_skipped_queries'] += 1
                        continue
                    docs = [str(value) for value in row.get('candidate_doc_ids') or []][: args.top_k]
                    query_text = query_texts.get(query_id)
                    if not query_text:
                        diagnostics['missing_query_text'] += 1
                        diagnostics['missing_query_samples'].append({'surface': surface, 'query_id': query_id})
                        continue
                    missing_docs = [doc_id for doc_id in docs if doc_id not in doc_texts]
                    if missing_docs:
                        diagnostics['missing_doc_text_queries'] += 1
                        diagnostics['missing_doc_text_total'] += len(missing_docs)
                        diagnostics['missing_doc_samples'].append({
                            'surface': surface,
                            'query_id': query_id,
                            'missing_doc_ids': missing_docs[:5],
                        })
                        if args.missing_doc_action == 'skip_query':
                            continue
                    query_score_started = time.perf_counter()
                    if missing_docs and args.missing_doc_action == 'low_score':
                        diagnostics['missing_doc_low_score_queries'] += 1
                        diagnostics['missing_doc_low_score_total'] += len(missing_docs)
                        available_docs = [doc_id for doc_id in docs if doc_id in doc_texts]
                        available_scores = (
                            model.score(query_text, [doc_texts[doc_id] for doc_id in available_docs])
                            if available_docs else []
                        )
                        available_by_doc = dict(zip(available_docs, available_scores))
                        scores = [
                            available_by_doc.get(doc_id, float(args.missing_doc_low_score))
                            for doc_id in docs
                        ]
                    else:
                        scores = model.score(query_text, [doc_texts[doc_id] for doc_id in docs])
                    query_elapsed = time.perf_counter() - query_score_started
                    query_score_seconds.append(query_elapsed)
                    apply_scored_query(
                        args=args,
                        model=model,
                        model_info=model_info,
                        score_handle=score_handle,
                        long_handle=long_handle,
                        progress_path=progress_path,
                        diagnostics=diagnostics,
                        completed_keys=completed_keys,
                        surface=surface,
                        row_index=row_index,
                        query_id=query_id,
                        docs=docs,
                        scores=scores,
                    )
        finally:
            if long_handle is not None:
                long_handle.close()
            flush_score_files(
                score_handle=score_handle,
                long_handle=None,
                progress_path=progress_path,
                diagnostics=diagnostics,
                force=True,
            )
    scoring_loop_seconds = time.perf_counter() - scoring_loop_started
    diagnostics['surface_counts'] = dict(sorted(diagnostics['surface_counts'].items()))
    diagnostics['missing_query_samples'] = diagnostics['missing_query_samples'][:20]
    diagnostics['missing_doc_samples'] = diagnostics['missing_doc_samples'][:20]
    diagnostics['timing'] = {
        **diagnostics.get('timing', {}),
        'scoring_loop_seconds': scoring_loop_seconds,
        'scoring_query_seconds_p50': percentile(query_score_seconds, 0.50),
        'scoring_query_seconds_p95': percentile(query_score_seconds, 0.95),
        'scoring_query_seconds_max': max(query_score_seconds) if query_score_seconds else 0.0,
        'global_pair_chunk_seconds_total': float(sum(global_pair_chunk_seconds)),
        'global_pair_chunk_seconds_p50': percentile(global_pair_chunk_seconds, 0.50),
        'global_pair_chunk_seconds_p95': percentile(global_pair_chunk_seconds, 0.95),
        'new_queries_per_second': (
            float(diagnostics['scored_queries_new']) / scoring_loop_seconds
            if scoring_loop_seconds > 0.0 else 0.0
        ),
        'new_pairs_per_second': (
            float(diagnostics['scored_pairs_new']) / scoring_loop_seconds
            if scoring_loop_seconds > 0.0 else 0.0
        ),
    }
    return diagnostics, model_info


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def render_markdown(summary: dict[str, Any]) -> str:
    timing = summary['diagnostics'].get('timing', {})
    lines = [
        f"# RankStage-L Teacher Scores: {summary['model_id']}",
        '',
        f"- Generated at: `{summary['generated_at']}`",
        f"- Split: `{summary['split']}`",
        f"- Top-k: `{summary['top_k']}`",
        f"- Input queries: `{summary['diagnostics']['input_queries']}`",
        f"- Scored queries: `{summary['diagnostics']['scored_queries']}`",
        f"- New query throughput: `{timing.get('new_queries_per_second', 0.0):.4f}` q/s",
        f"- New pair throughput: `{timing.get('new_pairs_per_second', 0.0):.4f}` pair/s",
        f"- Model load seconds: `{timing.get('model_load_seconds', 0.0):.3f}`",
        f"- Scoring loop seconds: `{timing.get('scoring_loop_seconds', 0.0):.3f}`",
        f"- Missing query text: `{summary['diagnostics']['missing_query_text']}`",
        f"- Missing doc-text queries: `{summary['diagnostics']['missing_doc_text_queries']}`",
        '',
        '## Text Coverage',
        '',
        '```json',
        json.dumps(summary['text_coverage'], indent=2, sort_keys=True),
        '```',
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.global_pair_query_chunk_size <= 0:
        raise ValueError('--global-pair-query-chunk-size must be positive')
    if args.pair_batch_token_budget < 0:
        raise ValueError('--pair-batch-token-budget must be non-negative')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    args.output_root.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = selected_rows(args, manifest)
    label, scores_path, long_path, summary_path, report_path, progress_path = output_paths(args)
    query_texts, doc_texts, text_coverage = load_texts(
        rows=rows,
        top_k=args.top_k,
        beir_root=args.beir_root,
        m150_root=args.m150_root,
        surface_roots={
            surface: Path(info['root'])
            for surface, info in manifest.get('surfaces', {}).items()
        },
    )
    diagnostics, model_info = score_rows(
        args=args,
        rows=rows,
        query_texts=query_texts,
        doc_texts=doc_texts,
        scores_path=scores_path,
        long_path=long_path,
        progress_path=progress_path,
    )
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'model_id': args.model_id,
        'model_path': str(args.model_path),
        'requested_backend': args.backend,
        'actual_backend': model_info.get('actual_backend'),
        'split': args.split,
        'surfaces': args.surface or sorted(manifest['surfaces']),
        'top_k': args.top_k,
        'max_queries_per_surface': args.max_queries_per_surface,
        'batch_size': args.batch_size,
        'max_length': args.max_length,
        'torch_dtype': model_info.get('torch_dtype'),
        'vllm_dtype': model_info.get('vllm_dtype'),
        'attn_implementation': model_info.get('attn_implementation'),
        'pad_to_multiple_of': model_info.get('pad_to_multiple_of'),
        'length_sorted_batches': model_info.get('length_sorted_batches'),
        'vllm_gpu_memory_utilization': model_info.get('vllm_gpu_memory_utilization'),
        'vllm_max_model_len': model_info.get('vllm_max_model_len'),
        'vllm_logprobs': model_info.get('vllm_logprobs'),
        'vllm_yes_no_logit_bias': model_info.get('vllm_yes_no_logit_bias'),
        'resume_enabled': bool(args.resume),
        'flush_every': max(1, args.flush_every),
        'scores_path': str(scores_path),
        'long_scores_path': str(long_path) if args.write_long_scores else None,
        'progress_path': str(progress_path),
        'diagnostics': diagnostics,
        'text_coverage': text_coverage,
    }
    write_json(summary_path, summary)
    report_path.write_text(
        render_markdown(summary) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
