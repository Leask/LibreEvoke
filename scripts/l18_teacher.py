"""Blind title-only teacher scores on the previously exposed ESCI replay."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l14_data import bounds, inputs
from l14_teacher import REV, prompt, verify
from l15_slates import DATA, OLD, OUT, receipt
from l16_teacher import assess

SHIFT = Path('../shift-v15')
CHUNK = 256
LIMIT = 2048


def run():
    idle()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check(not (OUT / 'teacher.json').exists(), 'Frozen')
    with chdir(SHIFT):
        path = DATA / 'eval.npz'
        sha = digest(path)
        check(sha == receipt('data')['sha']['eval'], 'Replay')
        with np.load(path) as z:
            ids = z['ids'][:LIMIT]
    with chdir(OLD):
        db = inputs()
        ix = list(bounds('eval'))
        check(len(ix) == LIMIT, 'Replay order')
    check(ids.shape == (LIMIT, 20) and ids.min() >= 0, 'Incomplete')
    folder = (Path('../models/Qwen/Qwen3-Reranker-0.6B') / REV).resolve()
    verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    model, info = AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), 'Weight mismatch')
    idle()
    model = model.to('cuda').eval()
    stats = {}
    for a in range(0, LIMIT, CHUNK):
        dest = DATA / f'eval-{a}.npy'
        check(not dest.exists(), 'Existing scores')
        started = time.monotonic()
        batch = ids[a:a + CHUNK]
        pairs = [prompt(db['q'][ix[a + i]], db['d'][j])
                 for i, row in enumerate(batch) for j in row]
        score = assess(pairs, model, tokenizer).reshape(batch.shape)
        np.save(dest, score)
        stats[dest.name] = dict(seconds=time.monotonic() - started, sha=digest(dest))
        print(a + len(batch), stats[dest.name])
    bind(OUT / 'teacher.json', dict(files=stats, panel=sha, code=digest(Path(__file__)),
                                    revision=REV, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    run()
