"""Verify a lexical bridge from frozen contextual states, before fitting."""

import argparse
from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import US
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l115_run import inputs
from l123_run import prepare
from l129_fields import FIELDS, catalog
from l149_role import predict, roles
from l149_run import evidence
from l153_run import identity
from l154_run import LEX
from l164_run import panel
from l194_wordstate import encode, inventory

PARENT = '07d210bb3f0d5f97cfc2a53540fd84e03ad6fb468e21757d242c37a8e36a4c8d'


def config():
    files = ['l1-94-wordstate.md', 'l194_wordstate.py', 'l194_run.py', 'test_l194.py']
    check(digest(Path('../oraclehit-v193/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, model=SPEC['sha256'], lexical=LEX)


def documents(db, small):
    keys, _, by = panel(db)
    with chdir('../exchange-v115'):
        src, f, raw, _, all_docs = inputs()
    q = src[2][0]
    path, names, titles, vocab = catalog(raw['edges'].astype(int), q, all_docs)
    ids = np.unique(db['ids'])
    if small:
        ix = db['dual'][db['block'][db['dual'][:, 0]] == 1]
        ids = np.unique(db['ids'][ix])
    check(len(ids) == (222 if small else 44477), 'FIT inventory')
    d = all_docs[ids].tocsr()
    check(d.has_canonical_format and (d.data > 0.).all(), 'Invalid postings')
    chosen = {names[j]: i for i, j in enumerate(ids)}
    table = pq.read_table(path, columns=['product_id'] + FIELDS, use_threads=False,
                          filters=US[:1] + [('product_id', 'in', list(chosen))])
    role = np.full((d.nnz, 3), -1, dtype='i')
    for pid, *fields in zip(*table.to_pydict().values(), strict=True):
        j = chosen.pop(pid)
        part = slice(*d.indptr[j:j + 2])
        code = roles(titles[ids[j]], fields)
        mapped = {vocab[t]: r for t, r in code.items() if t in vocab}
        if d.indptr[j] != d.indptr[j + 1]:
            role[part] = [mapped[c] for c in d.indices[part]]
    check(not chosen and (role >= 0).all(), 'Missing role')
    selected = np.flatnonzero(np.isin(keys[:, 1], ids))
    local = keys[selected].copy()
    local[:, 1] = np.searchsorted(ids, local[:, 1])
    row, pos, term = inventory(q, d, local, float(f['alpha']))
    row = selected[row]
    base = np.bincount(row, term * d.data[pos], minlength=len(keys))
    check(np.allclose(base[selected], db['bm'][selected], atol=1.e-10, rtol=0.), 'BM25 drift')
    old = evidence(db)[:4]
    for fold in np.unique(db['block'][selected]):
        w = np.asarray(by[str(fold)]['learned']['weights'])
        ref = predict(len(keys), *old, w)
        new = predict(len(keys), row, d.data[pos].astype(float), term, role[pos], w)
        held = selected[db['block'][selected] == fold]
        check(np.allclose(new[held], ref[held], atol=1.e-10, rtol=0.), 'Role drift')
    return ids, titles, vocab, d, dict(ids=ids, role=role, row=row, pos=pos, term=term)


def run(small, mode):
    idle()
    db = prepare()
    ids, titles, vocab, d, saved = documents(db, small)
    idle()
    model, tok = load_model()
    order = np.argsort([len(titles[j]) for j in ids], kind='stable')
    start = time.monotonic()
    h = np.zeros((d.nnz, 768), dtype='e')
    count = np.full(d.nnz, -1, dtype='i')
    for step in range(0, len(ids), 16):
        j = order[step:step + 16]
        words = [titles[k] for k in ids[j]]
        block = d[j]
        rep, n = encode(words, block, model, tok, vocab)
        for i, k in enumerate(j):
            a, b = slice(*d.indptr[k:k + 2]), slice(*block.indptr[i:i + 2])
            h[a], count[a] = rep[b], n[b]
        if step % 8192 == 0:
            print(step, len(ids))
    check((count >= 0).all(), 'Missing slots')
    pos = saved['pos']
    impact = saved['term'] * d.data[pos]
    coverage = float((count > 0).mean())
    mass = float(impact[count[pos] > 0].sum() / impact.sum())
    print('coverage', coverage, mass)
    check(coverage >= .75 and mass >= .85, 'Coverage gate')
    path = DATA / (mode + '-document.npz')
    with path.open('xb') as file:
        np.savez(file, h=h, count=count, **saved)
    report = dict(items=len(ids), slots=int(d.nnz), matched=len(pos), missing=int((count == 0).sum()),
                  multiple=int((count > 1).sum()), coverage=coverage, mass=mass,
                  source=identity(d), sha=digest(path), size=path.stat().st_size)
    return dict(features=dict(document=report), seconds=time.monotonic() - start,
                peak=torch.cuda.max_memory_allocated())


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
