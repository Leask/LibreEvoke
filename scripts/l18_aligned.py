"""Post-hoc clean control with identical query groups to the intervention."""

from contextlib import chdir
from pathlib import Path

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
from l16_teacher import assess
from l18_features import texts
from l18_ridge import columns, score, standard
from l18_swap import BLOCK
from l18_train import STATES, load


def rerun(name, model, tokenizer):
    path = DATA / f'{name}-swap.npz'
    check(digest(path) == receipt('swap')['files'][name]['sha'], 'Intervention')
    with np.load(path) as z:
        ix, ids = z['ix'], z['ids']
        if name == 'eval':
            with chdir(OLD):
                db = inputs()
                queries = [db['q'][i] for i in bounds(name)]
                docs = db['d']
        else:
            queries, docs, _ = texts(name, ids)
        chunks = [z['rerun']]
        for j in range(BLOCK, len(ids), BLOCK):
            batch = [prompt(queries[i], docs[d])
                     for i, row in zip(ix[j:j + BLOCK], ids[j:j + BLOCK], strict=True)
                     for d in row]
            chunks.append(assess(batch, model, tokenizer).reshape(-1, 20))
    dest = DATA / f'{name}-aligned.npy'
    check(not dest.exists(), 'Clean scores exist')
    np.save(dest, np.vstack(chunks))
    print(name, len(ix))
    return digest(dest)


def replay(name):
    ds, data, teacher = load(name)
    with np.load(DATA / f'{name}-swap.npz') as z:
        ix = z['ix']
        sub = {k: v[ix] for k, v in ds.items()}
        ids = sub['ids']
        check(np.array_equal(ids, z['ids']), 'Alignment')
        clean = np.load(DATA / f'{name}-aligned.npy')
        rows = dict(raw=teacher[ix], clean=clean, within=z['within'], across=z['across'])
        results = {k: quality(sub, order(v, ids)) for k, v in rows.items()}
    results['base'] = quality(sub, unchanged(sub))
    fields = {k: v[ix] for k, v in data.items()}
    for k, spec in [('L-H', 'XL'), ('LQ-H', 'XLQ'), ('repeat', 'XLQ')]:
        key = 'LQ-H' if k == 'repeat' else k
        path = STATES / (key + '.npz')
        check(digest(path) == receipt('lock')['states'][key], key)
        if k == 'repeat':
            fields['q'] = standard(clean.astype('d'))[..., None]
        with np.load(path) as z:
            delta = score(columns(fields, spec), z)
        results[k] = quality(sub, order(sub['start'] + delta, ids))
    pairs = [('clean', arm) for arm in ('base', 'raw', 'within', 'across')]
    pairs.extend([('LQ-H', 'L-H'), ('repeat', 'L-H'), ('repeat', 'LQ-H')])
    return {a + ':' + b: compare(sub, results[a], results[b]) for a, b in pairs}


if __name__ == '__main__':
    idle()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check(digest(OUT / 'swap.json') == receipt('stress')['swap'], 'Stress drift')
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
    files = {k: rerun(k, model, tokenizer) for k in ('eval', 'wands')}
    del model
    values = {k: replay(k) for k in files}
    bind(OUT / 'aligned.json', dict(code=digest(Path(__file__)), files=files, panels=values,
                                    stress=digest(OUT / 'stress.json')))
