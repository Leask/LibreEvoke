#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import time
from typing import Any
from typing import List
from typing import Union

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel


DEFAULT_MODEL = 'Snowflake/snowflake-arctic-embed-m-v2.0'
DEFAULT_MAX_BATCH = 64


class EmbedRequest(BaseModel):
    inputs: Union[str, List[str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='TEI-compatible Snowflake embedding server for local MPS.'
    )
    parser.add_argument('--model', default=os.environ.get('MODEL_ID', DEFAULT_MODEL))
    parser.add_argument('--device', default=os.environ.get('DEVICE', 'auto'))
    parser.add_argument(
        '--max-batch-size',
        type=int,
        default=int(os.environ.get('MAX_BATCH_SIZE', str(DEFAULT_MAX_BATCH))),
    )
    return parser.parse_known_args()[0]


def resolve_device(device: str) -> str:
    if device != 'auto':
        return device
    import torch

    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def load_model(model_id: str, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    os.environ.setdefault('XFORMERS_DISABLED', '1')
    kwargs = {
        'device': device,
        'trust_remote_code': True,
        'config_kwargs': {'use_memory_efficient_attention': False},
    }
    try:
        return SentenceTransformer(
            model_id,
            model_kwargs={'attn_implementation': 'eager'},
            **kwargs,
        )
    except TypeError:
        return SentenceTransformer(model_id, **kwargs)


ARGS = parse_args()
DEVICE = resolve_device(ARGS.device)
STARTED = time.perf_counter()
MODEL = load_model(ARGS.model, DEVICE)
LOAD_SECONDS = time.perf_counter() - STARTED

app = FastAPI()


@app.get('/health')
def health() -> dict[str, Any]:
    return {
        'ok': True,
        'model': ARGS.model,
        'device': DEVICE,
        'load_seconds': LOAD_SECONDS,
        'max_batch_size': ARGS.max_batch_size,
    }


@app.post('/embed')
def embed(request: EmbedRequest) -> JSONResponse:
    inputs = request.inputs
    if isinstance(inputs, str):
        texts = [inputs]
    else:
        texts = inputs
    if not texts:
        raise HTTPException(status_code=400, detail='inputs cannot be empty')
    if len(texts) > ARGS.max_batch_size:
        raise HTTPException(
            status_code=422,
            detail=(
                f'batch size {len(texts)} > maximum allowed batch size '
                f'{ARGS.max_batch_size}'
            ),
        )
    safe_texts = [text if text.strip() else ' ' for text in texts]
    started = time.perf_counter()
    vectors = MODEL.encode(
        safe_texts,
        batch_size=len(safe_texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).tolist()
    elapsed = time.perf_counter() - started
    return JSONResponse(
        vectors,
        headers={
            'x-compute-type': f'mps-compatible;device={DEVICE}',
            'x-total-time': f'{elapsed:.6f}',
        },
    )
