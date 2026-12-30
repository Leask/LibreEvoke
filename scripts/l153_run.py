"""Read-only SlideOn peak replay over historical FIT title strings."""

import argparse
import hashlib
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
from l153_locator import align, locate, stats

PARENT = '8aed5137e10b54cc6e95d8e6d5f6d737c5be9228bf6c26d7722f19d3eedcc7c4'


def config():
    files = ['l1-53-locator.md', 'l153_locator.py', 'l153_run.py', 'test_l153.py']
    check(digest(Path('../votes-v152/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, model=SPEC['sha256'])


def identity(doc):
    h = hashlib.sha256()
    for a in (doc.indptr, doc.indices, doc.data):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@torch.inference_mode()
def one(text, doc, model, tok, proj):
    prefix = model.settings['prompts']['document']
    data = tok([prefix + t for t in text], padding=True, truncation=False,
               return_offsets_mapping=True, return_tensors='np')
    mask = data.attention_mask.astype(bool) & ~np.isin(data.input_ids, model.config.skip_token_ids or [])
    offsets = data.offset_mapping
    role = np.concatenate([locate(s, len(prefix), row[use])
                           for s, row, use in zip(text, offsets, mask, strict=True)])
    x, origin, _, _ = batch(text, 'document', model, tok, proj)
    check(len(origin) == x.nnz and origin.max() < len(role), 'Invalid offsets')
    owners = np.repeat(np.arange(len(text)), mask.sum(1))
    check(np.array_equal(owners[origin], np.repeat(np.arange(len(text)), np.diff(x.indptr))),
          'Owner mismatch')
    return align(doc, x, role[origin])


def run(mode, path):
    idle()
    db = prepare()
    _, _, titles = texts(db)
    idx = db['dual'][db['block'][db['dual'][:, 0]] == 1]
    ids = np.unique(db['ids'][idx] if mode == 'smoke' else db['ids'])
    check(len(ids) == (222 if mode == 'smoke' else 44477), 'Inventory')
    doc = db['docs'][ids]
    idle()
    model, tok = load_model()
    check(tok.is_fast, 'Offset mapping unavailable')
    proj = torch.from_numpy(np.random.default_rng(1901).standard_normal((768, 48)).astype('f')).cuda()
    order = np.argsort([len(titles[j]) for j in ids], kind='stable')
    roles = np.full(doc.nnz, 255, np.uint8)
    start = time.monotonic()
    for a in range(0, len(ids), 16):
        j = order[a:a + 16]
        block = doc[j]
        answer = one([titles[i] for i in ids[j]], block, model, tok, proj)
        for i, k in enumerate(j):
            roles[doc.indptr[k]:doc.indptr[k + 1]] = answer[block.indptr[i]:block.indptr[i + 1]]
        if a % 4096 == 0:
            print(a, len(ids), round(time.monotonic() - start, 2))
    score = stats(doc, roles)
    print(score)
    with path.open('xb') as stream:
        np.savez_compressed(stream, ids=ids, roles=roles)
    return dict(results=score, doc=identity(doc), data=digest(path),
                seconds=time.monotonic() - start, peak=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    path = DATA / (mode + '.npz')
    check(not dest.exists() and not path.exists(), 'Already run')
    setup = config()
    if mode == 'fit':
        sm = receipt('smoke')
        check(sm['config'] == setup and sm['results']['eligible'], 'Pilot not qualified')
        check(sm['data'] == digest(DATA / 'smoke.npz'), 'Pilot drift')
    bind(dest, dict(config=setup, **run(mode, path)))


if __name__ == '__main__':
    main()
