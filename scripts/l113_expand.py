"""Encode only the additional train titles. Never refit lexical statistics."""

from collections import Counter
from contextlib import chdir
from pathlib import Path
import re

import numpy as np
from scipy import sparse
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l19_context import CHUNK, SPEC, encode
from l110_fresh import fingerprint
from l111_pairs import lexical
from l113_split import CROSS, catalog


def extension(qtext, old, new):
    """Extend document rows under the exact L1.11 token IDs and avgdl."""
    vocab = {}

    def tokens(text):
        return Counter(re.findall(r'\w+', text.casefold()))

    total = 0
    for i, text in enumerate(old + qtext):
        counts = tokens(text)
        if i < len(old):
            total += sum(counts.values())
        for word in counts:
            vocab.setdefault(word, len(vocab))
    mean = max(total / len(old), 1.)
    rows, cols, values = [], [], []
    for i, text in enumerate(old + new):
        c = tokens(text)
        norm = 1.2 * (.25 + .75 * sum(c.values()) / mean)
        for word, count in c.items():
            if word in vocab:
                rows.append(i)
                cols.append(vocab[word])
                values.append(count * 2.2 / (count + norm))
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(old) + len(new), len(vocab)), dtype='f')


def main():
    torch.set_num_threads(1)
    idle()
    inv = receipt('inventory')
    check(inv['code'] == digest(Path(__file__).with_name('l113_split.py')), 'Selector')
    e, g, rows, fam, n, extra, query, old = catalog()
    check(fingerprint(extra) == inv['titles'] and n == inv['size'], 'Title order')
    with np.load(DATA / 'splits.npz', allow_pickle=False) as z:
        for key, arr in [('edges', e), ('g', g), ('family', fam), ('rows', rows)]:
            check(np.array_equal(z[key], arr), key)
    with chdir(CROSS):
        _, bm = lexical()
    words = extension(query, old, extra)
    diff = words[:n] - bm
    check(not diff.nnz or abs(diff.data).max() < 5.e-7, 'BM25 mismatch')
    print('Checked original lexical rows', n, 'additional titles', len(extra))
    meta = dict(code=digest(Path(__file__)), inventory=digest(OUT / 'inventory.json'),
                model=SPEC['sha256'], chunk=CHUNK)
    bind(OUT / 'source.json', meta)
    idle()
    model, tok = load_model()
    proj = torch.from_numpy(np.random.default_rng(1901).standard_normal((768, 48)).astype('f')).cuda()
    blocks = []
    for first in range(0, len(extra), CHUNK):
        chunk = extra[first:first + CHUNK]
        path = DATA / f'block-{first:06}.npz'
        seal = OUT / f'block-{first:06}.json'
        if not path.exists():
            z = encode(chunk, 'document', model, tok, proj)
            block = sparse.csr_matrix((z['values'].astype('f'), z['ids'], z['ptr']),
                                      shape=(len(chunk), 32768))
            check(block.has_canonical_format and (block.data > 0.).all(), 'Invalid block')
            sparse.save_npz(path, block)
        else:
            check(seal.exists(), 'Unsealed block')
        bind(seal, dict(sha=digest(path), titles=fingerprint(chunk)))
        blocks.append(path.name)
        print(first + len(chunk), len(extra))
    dst = DATA / 'lexical.npz'
    if not dst.exists():
        sparse.save_npz(dst, words[n:])
    index = {k: digest(DATA / k) for k in blocks + [dst.name]}
    bind(OUT / 'extra.json', dict(**meta, files=index))


if __name__ == '__main__':
    main()
