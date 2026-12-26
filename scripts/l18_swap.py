"""Post-replay title intervention. No labels, IDs or query terms changed."""

from collections import Counter
from contextlib import chdir
from pathlib import Path
import re
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l14_data import bounds, inputs
from l14_features import words
from l14_teacher import REV, prompt, verify
from l15_slates import DATA, OLD, OUT, receipt
from l16_teacher import assess
from l18_features import slates, texts
from l18_train import margins

LOCK = '9302d263d3a8b3a262ea8cb1aae3db7ae6fda0e66bb0729e56f9afd287dbc101'
BLOCK = 128


def intervene(query, titles, seed):
    """Preserve matched surface strings, their positions and all whitespace."""
    rng = np.random.default_rng(seed)
    q = set(words(query))
    matches = [list(re.finditer(r'\S+', s)) for s in titles]
    positions = [[m.span() for m in row if not q.intersection(words(m.group()))]
                 for row in matches]
    groups = [[s[a:b] for a, b in spans] for s, spans in zip(titles, positions)]
    pool = [w for row in groups for w in row]
    local = [row.copy() for row in groups]
    for row in local:
        rng.shuffle(row)
    global_words = pool.copy()
    rng.shuffle(global_words)

    def rebuild(tokens):
        it = iter(tokens)
        result = []
        for s, spans in zip(titles, positions):
            end = 0
            out = []
            for a, b in spans:
                out.extend([s[end:a], next(it)])
                end = b
            result.append(''.join([*out, s[end:]]))
        check(next(it, None) is None, 'Extra words')
        return result

    within = rebuild([w for row in local for w in row])
    across = rebuild(global_words)
    check(Counter(' '.join(across).split()) == Counter(' '.join(titles).split()), 'Lexicon')
    return within, across, len(pool), sum(map(len, matches))


def probe(name, model, tokenizer):
    ids = slates(name)
    if name == 'eval':
        with chdir(OLD):
            db = inputs()
            queries = [db['q'][k] for k in bounds('eval')]
            docs = db['d']
        selected = np.sort(np.random.default_rng(1802).choice(len(ids), 768, replace=False))
    else:
        queries, docs, _ = texts(name, ids)
        selected = np.arange(len(ids))
    start = time.monotonic()
    cached = margins(name)
    rows, counts = [], np.zeros(2, dtype='int64')
    for a in range(0, len(selected), BLOCK):
        ix = selected[a:a + BLOCK]
        batches = [[], []]
        repeat = []
        for i in ix:
            titles = [docs[j] for j in ids[i]]
            q = queries[i]
            within, across, n, total = intervene(q, titles, 1802 + int(i))
            counts += (n, total)
            if a == 0:
                repeat.extend(prompt(q, d) for d in titles)
            for batch, variant in zip(batches, (within, across)):
                batch.extend(prompt(q, d) for d in variant)
        if repeat:
            scores = assess(repeat, model, tokenizer).reshape(len(ix), 20)
            ref = cached[ix]
            rerun = dict(mae=float(abs(scores - ref).mean()), n=len(ix))
        rows.append(np.stack([assess(batch, model, tokenizer).reshape(len(ix), 20)
                              for batch in batches]))
        print(name, a + len(ix))
    dest = DATA / f'{name}-swap.npz'
    check(not dest.exists(), 'Existing intervention')
    within, across = np.concatenate(rows, 1)
    np.savez_compressed(dest, ix=selected, ids=ids[selected], within=within, across=across,
                        rerun=scores)
    return dict(n=len(selected), tokens=counts.tolist(), rerun=rerun,
                seconds=time.monotonic() - start, sha=digest(dest))


def run():
    idle()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check(digest(OUT / 'lock.json') == LOCK and receipt('audit')['lock'] == LOCK, 'Protocol')
    check(not (OUT / 'swap.json').exists(), 'Already scored')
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
    files = {k: probe(k, model, tokenizer) for k in ('eval', 'wands')}
    bind(OUT / 'swap.json', dict(files=files, revision=REV, code=digest(Path(__file__)),
                                 audit=digest(OUT / 'audit.json')))


if __name__ == '__main__':
    run()
