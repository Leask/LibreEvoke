"""Separate title evidence effects from batched query cost (post-decision)."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_eval import compare
from l13_scores import order, unchanged
from l14_data import bounds, inputs
from l14_teacher import REV, prompt, verify
from l15_slates import DATA, OLD, OUT, receipt
from l16_eval import quality
from l18_features import slates
from l18_swap import BLOCK, LOCK
from l18_train import load


def study(name, record):
    path = DATA / f'{name}-swap.npz'
    check(digest(path) == record['sha'], 'Intervention')
    ds, _, t = load(name)
    with np.load(path) as z:
        ix = z['ix']
        subset = {k: x[ix] for k, x in ds.items()}
        check(np.array_equal(z['ids'], subset['ids']), 'Intervention order')
        base = quality(subset, unchanged(subset))
        values = {k: quality(subset, order(v, z['ids'])) for k, v in
                  [('raw', t[ix]), ('within', z['within']), ('across', z['across'])]}
        short = {k: v[:BLOCK] for k, v in subset.items()}
        repeat = quality(short, order(z['rerun'], short['ids']))
    contrasts = {k: compare(subset, v, base) for k, v in values.items()}
    for a, b in [('raw', 'within'), ('within', 'across'), ('raw', 'across')]:
        contrasts[a + ':' + b] = compare(subset, values[a], values[b])
    return dict(contrasts=contrasts, n=int((subset['ideal'] > 0).sum()),
                repeat=compare(short, repeat, values['raw'][:BLOCK]))


def latency():
    idle()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ids = slates('eval')
    with chdir(OLD):
        db = inputs()
        queries = [db['q'][i] for i in bounds('eval')]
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
    rng = np.random.default_rng(1811)
    timings = {5: [], 10: [], 20: []}
    for i, idx in enumerate(rng.choice(len(ids), 68, replace=False)):
        for k in rng.permutation(list(timings)):
            torch.cuda.synchronize()
            started = time.perf_counter_ns()
            pairs = [prompt(queries[idx], db['d'][j]) for j in ids[idx, :k]]
            single(pairs, model, tokenizer)
            torch.cuda.synchronize()
            if i >= 4:
                timings[k].append((time.perf_counter_ns() - started) / 1.e6)
    return {str(k): dict(ms=v, percentiles=np.percentile(v, [50, 90]).tolist())
            for k, v in timings.items()}


@torch.inference_mode()
def single(pairs, model, tokenizer):
    # A constant score is valid for a single list; assess() checks whole shards.
    from l14_teacher import PREFIX, SUFFIX

    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    seq = [prefix + t + suffix for t in
           tokenizer(pairs, add_special_tokens=False, truncation=False).input_ids]
    batch = tokenizer.pad({'input_ids': seq}, return_tensors='pt', padding=True).to('cuda')
    logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    yes, no = [tokenizer.convert_tokens_to_ids(k) for k in ('yes', 'no')]
    values = (logits[:, yes] - logits[:, no]).cpu().numpy()
    check(np.isfinite(values).all(), 'Request')
    return np.argsort(-values, kind='stable')


if __name__ == '__main__':
    swap = receipt('swap')
    check(digest(OUT / 'lock.json') == LOCK and swap['audit'] == digest(OUT / 'audit.json'),
          'Expected completed replay')
    files = {name: study(name, info) for name, info in swap['files'].items()}
    bind(OUT / 'stress.json', dict(files=files, code=digest(Path(__file__)),
                                   swap=digest(OUT / 'swap.json')))
    times = latency()
    bind(OUT / 'latency.json', dict(groups=times, stress=digest(OUT / 'stress.json'),
                                    revision=REV, device=torch.cuda.get_device_name()))
    print({k: v['percentiles'] for k, v in times.items()})
