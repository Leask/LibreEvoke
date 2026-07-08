#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


DEFAULT_MODELS = [
    'mixedbread-ai/mxbai-rerank-large-v2',
    'Qwen/Qwen3-Reranker-0.6B',
    'Qwen/Qwen3-Reranker-4B',
    'Qwen/Qwen3-Reranker-8B',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Download RankStage-L teacher model snapshots into a HF cache.'
    )
    parser.add_argument('--cache-dir', type=Path, default=Path('/data/public/models/huggingface/hub'))
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--model-id', action='append', default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('HF_HOME', str(args.cache_dir.parent))
    os.environ.setdefault('HUGGINGFACE_HUB_CACHE', str(args.cache_dir))
    models = args.model_id or DEFAULT_MODELS
    rows: list[dict[str, Any]] = []
    for model_id in models:
        started = dt.datetime.now(dt.timezone.utc).isoformat()
        print(json.dumps({'event': 'download_start', 'model_id': model_id, 'started_at': started}), flush=True)
        snapshot = snapshot_download(
            repo_id=model_id,
            cache_dir=str(args.cache_dir),
            resume_download=True,
        )
        row = {
            'model_id': model_id,
            'snapshot_path': snapshot,
            'started_at': started,
            'finished_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        print(json.dumps({'event': 'download_done', **row}, sort_keys=True), flush=True)
        rows.append(row)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps({'models': rows}, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
