"""Capture unprojected peak states for fixed-support FIT-only learning."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC, batch
from l123_run import prepare
from l126_witness import texts
from l153_run import identity
from l154_run import data
from l167_basis import transfer, validate

PARENT = '36336167d809c70bf6a80e2f5cc681dd2c494906744515e5b1ba616c1cb40b77'


def config():
    files = ['l1-67-basis.md', 'l167_basis.py', 'l167_run.py', 'test_l167.py']
    check(digest(Path('../neighbors-v166b/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, model=SPEC['sha256'])


@torch.inference_mode()
def gather(matrix, ids, raw, side, model, tok):
    proj = torch.eye(768, device='cuda')
    order = np.argsort([len(raw[i]) for i in ids], kind='stable')
    pointer = np.full(matrix.nnz, -1, dtype=np.int32)
    seen = np.zeros(len(ids), dtype=bool)
    owners, states = [], []
    count = 0
    for a in range(0, len(ids), 16):
        j = order[a:a + 16]
        check(not seen[j].any(), 'Repeated inputs')
        seen[j] = True
        old = matrix[j]
        strings = [raw[i] for i in ids[j]]
        x, peaks, _, h = batch(strings, side, model, tok, proj)
        ix, owner, hidden = transfer(old, x, peaks, h[:, :768])
        owners.append(j[owner].astype(np.int32))
        states.append(hidden)
        ix[ix >= 0] += count
        count += len(hidden)
        for i, k in enumerate(j):
            pointer[matrix.indptr[k]:matrix.indptr[k + 1]] = ix[old.indptr[i]:old.indptr[i + 1]]
        if a % 8192 == 0:
            print(side, a, len(ids), count)
    check(seen.all(), 'Missing inputs')
    return pointer, np.concatenate(owners), np.vstack(states)


def run(small, mode):
    idle()
    db = prepare()
    q, d, _, keys = data(db)
    original, queries, titles = texts(db)
    rows = np.unique(db['dual'][db['block'][db['dual'][:, 0]] == 1]) if small else np.arange(len(keys))
    idle()
    model, tok = load_model()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    start = time.monotonic()
    for j, (side, matrix, raw) in enumerate([('query', q, queries), ('document', d, titles)]):
        idx = np.unique(keys[rows, j])
        ids = np.unique(original[rows, j])
        check(np.array_equal(ids[np.searchsorted(idx, keys[rows, j])], original[rows, j]), 'ID map')
        x = matrix[idx]
        before = identity(x)
        pos, owner, h = gather(x, ids, raw, side, model, tok)
        result = validate(x, pos, owner, h)
        check(identity(x) == before, 'Posting mutation')
        check(min(result['support'], result['mass']) >= .99, 'Coverage')
        path = DATA / (mode + '-' + side + '.npz')
        with path.open('xb') as f:
            np.savez(f, ids=ids, pos=pos, owner=owner, h=h)
        print(side, result)
        out[side] = dict(result, source=before, sha=digest(path), size=path.stat().st_size)
    return dict(features=out, seconds=time.monotonic() - start, peak=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists() and not list(DATA.glob(mode + '-*.npz')), 'Existing data')
    setup = config()
    if mode == 'fit':
        sm = receipt('smoke')
        check(sm['config'] == setup, 'Smoke mismatch')
        for role, info in sm['features'].items():
            check(info['sha'] == digest(DATA / ('smoke-' + role + '.npz')), 'Smoke integrity')
    bind(dest, dict(config=setup, **run(mode == 'smoke', mode)))


if __name__ == '__main__':
    main()
