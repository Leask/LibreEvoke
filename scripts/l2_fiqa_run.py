"""Frozen FiQA TRAIN inputs; all artifacts remain on the research node."""

import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa import CACHE, MANIFEST, SEED, bm25, compact, documents, source

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OLD = ROOT.parent / 'L1'
PINS = {
    'l1_encode': '3017e96ead32cb7fc6befcd16b90f9f9b24730f3f43b38ad44bc3923a67e128b',
    'l11_metrics': 'fba2344da5eb0f88512b04d0932e48b5dfb9a79d961b01936c2a7a2fde1829a8',
    'l12_witness': 'f8a11a88e8a724cac42a903f41eb46deca6bdf631032b0e2f6f1fbb51601cd8c',
    'l13_data': '0b9febc623f2a10ce04b0cf90834efc6fe4b49e4d21377b1abf7fb6c5963b9af',
}


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
    return digest(path)


def parent(name, sha):
    d = ROOT / 'results' / name
    check(not (d / 'failure.json').exists() and digest(d / 'receipt.json') == sha
          and json.loads((d / 'done.json').read_text())['receipt'] == sha, 'Parent')
    r = json.loads((d / 'receipt.json').read_text())
    check(digest(d / 'lock.json') == r['lock'], 'Parent lock')
    for file, h in r.get('files', {}).items():
        check(digest(d / file) == h, 'Artifact: ' + file)
    return d, r


def matrix(path, x):
    with path.open('xb') as f:
        sparse.save_npz(f, x, compressed=False)
    return digest(path)


def cos(a, b):
    def dot(x, y):
        return np.asarray(x.astype(float).multiply(y).sum(axis=1)).ravel()

    return float(np.min(dot(a, b) / np.sqrt(dot(a, a) * dot(b, b))))


def encode(out, qs, docs, patched, d):
    from contextlib import chdir
    import torch
    import l12_witness as witness

    check(digest(Path(witness.__file__)) == PINS['l12_witness'], 'Witness')
    witness.idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    with chdir(OLD / 'code'):
        model, tok = witness.load_model()
    check(not any(model.config.tokenizer_settings.get(k + '_prefix') for k in ('query', 'document')),
          'Role changed')
    test = np.r_[np.setdiff1d(np.arange(len(docs)), patched)[:8], patched[:8]]
    chunks, owner, prefix = [], [], {}
    with torch.no_grad():
        probe = sparse.vstack([witness.capture(model, tok, [docs[i]], 'document')[0] for i in test])
        anchor = cos(probe, d[test])
        check(anchor >= .99, 'Document replay')
        for n in (32, 256, 4096):
            for i in range(len(chunks) * 16, n, 16):
                batch = qs[i:i + 16]
                v, w, _ = witness.capture(model, tok, batch, 'query')
                check((w.data > 0).all() and np.array_equal(v.indices, w.indices), 'Winner')
                chunks.append(v)
                owner.append(w)
            q = sparse.vstack(chunks, format='csr')
            win = sparse.vstack(owner, format='csr')
            if n == 32:
                one = sparse.vstack([witness.capture(model, tok, [s], 'query')[0] for s in qs[:8]])
                query_anchor = cos(q[:8], one)
                check(query_anchor >= .99, 'Query replay')
            for m, (old_q, old_w) in prefix.items():
                check((q[:m] != old_q).nnz == (win[:m] != old_w).nnz == 0, 'Prefix')
            prefix[n] = q, win
            print('Verified query prefix', n, flush=True)
    q = compact(q, 64)
    check(np.array_equal(q.indices, win.indices) and np.array_equal(q.indptr, win.indptr),
          'FP16 changed support')
    return q, win, dict(query_min_cos=query_anchor, doc_min_cos=anchor,
                        peak_bytes=torch.cuda.max_memory_allocated())


def prepare(out):
    qs, pos, docs, comp, held, patch, replacement = source(OLD)
    roles = dict(fit=int((~held).sum()), readout=int(held.sum()),
                 readout_components=len(set(comp[held])), components=len(set(comp)))
    print('Identity', roles, flush=True)
    files = {'roles.json': save(out / 'roles.json', dict(
        positives=pos, component=comp.tolist(), held=held.tolist()))}
    d = documents(OLD, patch, replacement)
    print('Document restoration', d.shape, d.nnz, flush=True)
    q, win, stats = encode(out, qs, docs, patch, d)
    lq, ld = bm25(qs, docs)
    for name, x in [('q', q), ('d', d), ('win', win), ('lq', lq), ('ld', ld)]:
        files[name + '.npz'] = matrix(out / (name + '.npz'), x)
    return dict(files=files, cache=CACHE, manifest=MANIFEST,
                summary=dict(**roles, **stats, queries=len(qs), documents=len(docs),
                             patched=len(patch), semantic=d.nnz, lexical=ld.nnz,
                             query=q.nnz, lexical_query=lq.nnz))


def run(stage, fn, gpu=False):
    name, = sys.argv[1:]
    check(os.environ['CUDA_VISIBLE_DEVICES'] == ('0' if gpu else '-1'), 'Binding')
    check(name.isalnum() and name == CODE.name, 'Name')
    with (ROOT / 'gpu0.lock').open('r') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
            for k, h in PINS.items():
                if k in sys.modules:
                    check(digest(Path(sys.modules[k].__file__)) == h, k)
            meta = dict(stage=stage, run=name, seed=SEED, code=code, deps=PINS)
            meta['lock'] = save(out / 'lock.json', meta)
            result = fn(out)
            sha = save(out / 'receipt.json', dict(**meta, **result, seconds=time.monotonic() - start))
            save(out / 'done.json', dict(receipt=sha))
            print(sha, result['summary'])
        except BaseException:
            save(out / 'failure.json', dict(traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    run('L2.39a-source', prepare, gpu=True)
