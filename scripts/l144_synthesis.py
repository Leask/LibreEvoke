"""Compile projected synthetic-query directions without adding a posting."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l11_metrics import cut
from l136_imprint import budget, dense_row, move

SEED = 14401
SKETCHES = ('learned', 'prefix', 'flipped', 'distinct', 'random')
ARMS = (*SKETCHES, 'one', 'opposite', 'noise')


def encode(rows, model, tok):
    import torch

    order = np.argsort(list(map(len, rows)), kind='stable')
    prefix = model.settings['prompts']['query']
    batches = []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            texts = [prefix + rows[j] for j in order[i:i + 16]]
            data = tok(texts, padding=True, truncation=False, return_tensors='pt').to('cuda')
            check(data.input_ids.shape[1] <= 8192, 'Context size')
            value = model(input_ids=data.input_ids, attention_mask=data.attention_mask,
                          task='query')['sentence_embedding'].float().cpu().numpy()
            batches.append(sparse.csr_matrix(value))
    q = cut(sparse.vstack(batches, format='csr')[np.argsort(order)], 64)
    q.data = q.data.astype('e').astype(float)
    check((np.diff(q.indptr) == 64).all() and np.isfinite(q.data).all()
          and (q.data > 0.).all(), 'Short sketch')
    return q


def compile_codes(qs, d, peer, block):
    rng = np.random.default_rng(SEED + block)
    w, row, col = dense_row(d)
    targets = {k: (q - q[peer]).tocsr() for k, q in qs.items()}
    targets['one'] = qs['learned']
    targets['opposite'] = -targets['learned']
    limit = budget(w)
    ties = rng.random(w.shape)
    result, acts = {}, {}
    for k in ARMS:
        if k == 'noise':
            g = rng.normal(size=w.shape)
        else:
            g = np.zeros_like(w)
            g[row, col] = np.asarray(targets[k][row, d.indices]).ravel()
        active = ((g != 0.) & (w > 0.)).any(1)
        step = move(w, g, ties, limit)
        step[~active] = 0.
        model = d.copy()
        model.data += step[row, col]
        check((model.data > 0.).all() and np.isfinite(model.data).all(), 'Lost atom')
        result[k], acts[k] = model, int(active.sum())
    return result, acts
