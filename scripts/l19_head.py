"""Independent sparse impact head. Neither side ever sees its partner."""

from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn

from l1_encode import check, digest
from l11_metrics import cut, lexical
from l15_slates import DATA, receipt
from l19_context import SPEC, WIDTH, corpus

STATES = Path('states')
ARMS = ('H', 'T', 'R', 'N', 'A')


def blocks(name, role):
    manifest = receipt(name)
    check(manifest['model'] == SPEC['sha256'], 'Model drift')
    for key, rec in sorted(manifest['files'].items()):
        if not key.startswith(name + '-' + role + '-'):
            continue
        path = DATA / key
        check(rec['code'] == digest(Path(__file__).with_name('l19_context.py')), 'Extractor')
        check(digest(path) == rec['sha'], key)
        with np.load(path, allow_pickle=False) as z:
            yield dict(z)


def bank(name, role):
    rows, hidden, attrs, origins = [], [], [], []
    offset = 0
    for z in blocks(name, role):
        rows.append(sparse.csr_matrix((z['values'].astype('f'), z['ids'], z['ptr']),
                                      shape=(len(z['ptr']) - 1, WIDTH)))
        hidden.append(z['context'])
        attrs.append(z['info'])
        origins.append(offset + z['origins'])
        offset += len(z['context'])
    base = sparse.vstack(rows, format='csr')
    check(base.has_canonical_format and (base.data > 0).all(), 'Sparse data')
    return base, np.concatenate(origins), np.vstack(attrs), np.vstack(hidden)


def bm25(name, selected):
    questions, docs = corpus(name)
    return lexical([dict(text=questions[k]) for k in selected], [dict(text=v) for v in docs])


def features(store, role, ix):
    x, origin, info, hidden = store
    context = hidden[origin[ix]].astype('f')
    stats = info[ix].astype('f')
    strength = np.log(x.data[ix]) / 4.
    task = np.full(len(strength), 1. if role == 'query' else -1., dtype='f')
    return np.column_stack([context, stats, strength, task])


def network():
    model = nn.Sequential(nn.Linear(102, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))
    nn.init.zeros_(model[-1].weight)
    return model


def adjust(model, vectors, arm):
    if arm == 'A':
        vectors = torch.cat([torch.zeros_like(vectors[:, :96]), vectors[:, 96:]], dim=1)
    return 1. + .25 * model(vectors).squeeze(-1).tanh()


def with_weights(base, weights):
    data = weights.astype('e').astype('f')
    check((data > 0.).all() and np.isfinite(data).all(), 'Support changed')
    return sparse.csr_matrix((data, base.indices, base.indptr), shape=base.shape)


@torch.inference_mode()
def emit(store, role, models, device):
    """Transient context ends here. Online scoring consumes CSR weights only."""
    base = store[0]
    values = {k: np.empty_like(base.data) for k in models}
    for a in range(0, base.nnz, 131072):
        ix = slice(a, a + 131072)
        feat = torch.as_tensor(features(store, role, ix), device=device)
        original = torch.as_tensor(base.data[ix], device=device)
        batch = torch.stack([original * adjust(m, feat, k.split('-')[0])
                             for k, m in models.items()]).cpu().numpy()
        for k, v in zip(values, batch, strict=True):
            values[k][ix] = v
    return {k: with_weights(base, v) for k, v in values.items()}


def supports(q, d, ids):
    """Indices into each encoder's own posting bank, only for training loss."""
    def indexed(x):
        out = x.astype('int32')
        out.data = 1 + np.arange(x.nnz, dtype='int32')
        return out

    qr = indexed(q)[np.repeat(np.arange(len(ids)), ids.shape[1])]
    dr = indexed(d)[ids.ravel()]
    left = qr.multiply(dr.astype(bool)).tocsr()
    right = dr.multiply(qr.astype(bool)).tocsr()
    left.sort_indices()
    right.sort_indices()
    check(np.array_equal(left.indptr, right.indptr) and
          np.array_equal(left.indices, right.indices), 'Atom alignment')
    return left.data - 1, right.data - 1, left.indptr


def truncate(query):
    return cut(query, 32)
