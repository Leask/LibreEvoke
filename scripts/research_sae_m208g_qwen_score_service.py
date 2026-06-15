#!/usr/bin/env python3

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import time
from typing import Any


DEFAULT_INSTRUCTION = (
    'Given a web search query, retrieve relevant passages that answer the query'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Serve local Qwen reranker scores over HTTP.')
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--model-name', default='')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18082)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m208g_qwen_service] {message}', file=sys.stderr, flush=True)


class QwenCausalReranker:
    def __init__(
        self,
        *,
        model_path: Path,
        device: str,
        max_length: int,
        instruction: str,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.max_length = max_length
        self.instruction = instruction
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            padding_side='left',
            local_files_only=True,
        )
        dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=dtype,
            local_files_only=True,
        ).to(self.device).eval()
        self.token_false_id, self.token_true_id = self.resolve_logit_token_ids(
            model_path,
        )
        self.prefix = (
            '<|im_start|>system\n'
            'Judge whether the Document meets the requirements based on the Query '
            'and the Instruct provided. Note that the answer can only be "yes" '
            'or "no".<|im_end|>\n<|im_start|>user\n'
        )
        self.suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.prefix_tokens = self.tokenizer.encode(
            self.prefix,
            add_special_tokens=False,
        )
        self.suffix_tokens = self.tokenizer.encode(
            self.suffix,
            add_special_tokens=False,
        )

    def resolve_logit_token_ids(self, model_path: Path) -> tuple[int, int]:
        logit_config_path = model_path / '1_LogitScore' / 'config.json'
        if logit_config_path.exists():
            config = json.loads(logit_config_path.read_text(encoding='utf-8'))
            false_id = config.get('false_token_id')
            true_id = config.get('true_token_id')
            if isinstance(false_id, int) and isinstance(true_id, int):
                return false_id, true_id

        false_tokens = self.tokenizer.encode('no', add_special_tokens=False)
        true_tokens = self.tokenizer.encode('yes', add_special_tokens=False)
        if not false_tokens or not true_tokens:
            raise ValueError('failed to resolve Qwen yes/no logit token ids')
        return int(false_tokens[-1]), int(true_tokens[-1])

    def format_pair(self, query: str, doc: str) -> str:
        return (
            f'<Instruct>: {self.instruction}\n'
            f'<Query>: {query}\n'
            f'<Document>: {doc}'
        )

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        texts = [self.format_pair(query, doc) for query, doc in pairs]
        max_body = max(
            8,
            self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
        )
        inputs = self.tokenizer(
            texts,
            padding=False,
            truncation='longest_first',
            return_attention_mask=False,
            max_length=max_body,
        )
        for index, ids in enumerate(inputs['input_ids']):
            inputs['input_ids'][index] = self.prefix_tokens + ids + self.suffix_tokens
        padded = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors='pt',
            max_length=self.max_length,
        )
        padded = {key: value.to(self.device) for key, value in padded.items()}
        with self.torch.no_grad():
            logits = self.model(**padded).logits[:, -1, :].float()
            true_scores = logits[:, self.token_true_id]
            false_scores = logits[:, self.token_false_id]
            return (true_scores - false_scores).detach().cpu().tolist()


class ScoreState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.started_at = time.time()
        self.requests = 0
        self.pairs = 0
        self.errors = 0
        self.total_score_ms = 0.0
        log(f'loading model name={args.model_name} path={args.model_path}')
        self.reranker = QwenCausalReranker(
            model_path=args.model_path,
            device=args.device,
            max_length=args.max_length,
            instruction=args.instruction,
        )
        log('model loaded')

    def score(self, pairs: list[dict[str, Any]], batch_size: int | None) -> dict[str, Any]:
        start = time.perf_counter()
        resolved_batch = batch_size or self.args.batch_size
        scored: list[dict[str, Any]] = []
        for offset in range(0, len(pairs), resolved_batch):
            batch = pairs[offset:offset + resolved_batch]
            model_pairs = [
                (
                    str(item.get('query') or item.get('query_text') or ''),
                    str(item.get('document') or item.get('doc_text') or ''),
                )
                for item in batch
            ]
            values = self.reranker.score(model_pairs)
            for item, value in zip(batch, values):
                scored.append({
                    'query_id': item.get('query_id'),
                    'doc_id': item.get('doc_id'),
                    'score': float(value),
                })
        latency_ms = (time.perf_counter() - start) * 1000.0
        self.requests += 1
        self.pairs += len(pairs)
        self.total_score_ms += latency_ms
        return {
            'batch_size': resolved_batch,
            'latency_ms': latency_ms,
            'model_name': self.args.model_name,
            'model_path': str(self.args.model_path),
            'pairs': len(pairs),
            'scores': scored,
        }

    def health(self) -> dict[str, Any]:
        average_ms = self.total_score_ms / self.requests if self.requests else 0.0
        return {
            'average_score_request_ms': average_ms,
            'batch_size': self.args.batch_size,
            'errors': self.errors,
            'max_length': self.args.max_length,
            'model_name': self.args.model_name,
            'model_path': str(self.args.model_path),
            'pairs': self.pairs,
            'ready': True,
            'requests': self.requests,
            'uptime_seconds': time.time() - self.started_at,
        }


def read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    raw_len = handler.headers.get('Content-Length') or '0'
    length = int(raw_len)
    if length <= 0:
        return {}
    body = handler.rfile.read(length)
    return json.loads(body.decode('utf-8'))


def write_json(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, sort_keys=True).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(state: ScoreState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == '/health':
                write_json(self, 200, state.health())
                return
            write_json(self, 404, {'error': 'not_found'})

        def do_POST(self) -> None:
            if self.path != '/score':
                write_json(self, 404, {'error': 'not_found'})
                return
            try:
                payload = read_body(self)
                pairs = payload.get('pairs')
                if not isinstance(pairs, list):
                    raise ValueError('payload must contain a pairs list')
                if not pairs:
                    write_json(self, 200, state.score([], payload.get('batch_size')))
                    return
                for index, item in enumerate(pairs):
                    if not isinstance(item, dict):
                        raise ValueError(f'pair at index {index} is not an object')
                    query = item.get('query') or item.get('query_text')
                    doc = item.get('document') or item.get('doc_text')
                    if query is None or doc is None:
                        raise ValueError(f'pair at index {index} lacks query/document text')
                write_json(self, 200, state.score(pairs, payload.get('batch_size')))
            except Exception as exc:  # pragma: no cover - server guardrail
                state.errors += 1
                log(f'error: {exc!r}')
                write_json(self, 400, {'error': str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            log(format % args)

    return Handler


def main() -> int:
    args = parse_args()
    state = ScoreState(args)
    server = HTTPServer((args.host, args.port), make_handler(state))
    log(f'listening host={args.host} port={args.port}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log('shutting down')
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
