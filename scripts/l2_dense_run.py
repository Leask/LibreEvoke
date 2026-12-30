"""One offline WeMM reference pass on the exposed L2.2 JP panel."""

import argparse
import fcntl
import os
from pathlib import Path
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_encode import PINS, probe, wem
from l11_metrics import cut
from l12_witness import idle
import l2_screen as base
from l2_dense import blend, compare, cosine, coverage, units
from l2_metrics import describe
from l2_probe_run import BUDGET, SOURCE, parent, read

FACTOR = base.ROOT / 'results/c01'
RECEIPT = 'b75a156e58f9f6a52821c6a6780946d262abf3f43f3ae4d675507cd313f65420'
PINS_SHA = 'ee36e27f5fca0f9601494109d606bd1f3a545961a9b398e235cc9e306bab60fb'
LOADER = 'a52c7d4710691e9c4cf1920e79889d7d94a7d40e9c2517caca0885c1dc872b3c'
BATCH, STEP, FIT, TOTAL = 8, 32, 1536, 2048


def prepare(out):
    check(read(FACTOR / 'done.json')['receipt'] == digest(FACTOR / 'receipt.json')
          == RECEIPT and not (FACTOR / 'failure.json').exists(), 'Factorial receipt')
    rc = read(FACTOR / 'receipt.json')
    check(digest(FACTOR / 'lock.json') == rc['lock'], 'Factorial lock')
    sha, jp, prev = parent()
    check(sha == '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6',
          'Budget receipt')
    cfg = base.setup()
    for key in ('roster', 'rows', 'source', 'torch', 'numpy'):
        check(prev[key] == cfg[key], 'Input drift: ' + key)
    for name in ('l2_screen.py', 'l2_budget.py', 'l2_metrics.py', 'l11_metrics.py',
                 'l13_data.py', 'l1_encode.py', 'l12_witness.py'):
        check(cfg['code'][name] == prev['code'][name], name)
    check(digest(PINS) == PINS_SHA and digest(Path(wem.__code__.co_filename)) == LOADER,
          'Checkpoint loader')
    check(cfg['transformers'] == '5.11.0', 'WeMM environment')
    base.save(out / 'lock.json', dict(parent=RECEIPT, budget=sha, config=cfg,
                                     pins=PINS_SHA, model='9B', batch=BATCH, step=STEP,
                                     fit=FIT, total=TOTAL, market='jp'))
    qs, ds, sizes, y = base.panel('jp', TOTAL, cfg)
    start = sizes[:FIT].sum()
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as data:
        check(np.array_equal(y, data['grade']) and np.array_equal(sizes, data['length']),
              'Source rows')
        teacher, blank = data['teacher'], data['blank']
    lexical = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)
    cal = jp['calibration']
    ref = []
    support = sparse.load_npz(BUDGET / 'jp-multi-q.npz')
    docs = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz'), jp['cap'])
    for row, item in ((slice(0, FIT), slice(0, start)), (slice(FIT, TOTAL), slice(start, None))):
        raw, _ = describe(support[row], docs[item], sizes[row])
        ref.append(raw / cal['scale']['matched'] + cal['alpha'] * lexical[item] / cal['scale']['lexical'])
    scores = {}
    for name in ('zero', 'A', 'D'):
        path = FACTOR / (name + '.npz')
        check(digest(path) == rc['stats'][name]['scores'], 'Factorial scores')
        with np.load(path, allow_pickle=False) as data:
            scores[name] = data['mixed']
    check(np.array_equal(scores['zero'], ref[1]), 'Frozen reference drift')
    return qs, ds, sizes, y, lexical, teacher, blank, ref[0], scores


def encode(encoder, texts, role):
    order = np.argsort([len(t) for t in texts], kind='stable')
    parts = []
    for i in range(0, len(order), BATCH):
        rows = [texts[k] for k in order[i:i + BATCH]]
        parts.append(encoder(rows, role))
    vectors = units(np.vstack(parts)[np.argsort(order)])
    check(vectors.shape == (len(texts), 4096) and vectors.dtype == np.float32, 'Shape')
    return vectors


def run(out):
    qs, ds, sizes, y, lex, teacher, blank, ref, scores = prepare(out)
    check(torch.cuda.mem_get_info()[0] > 21 * 2**30, 'Insufficient free VRAM')
    print('Verified controls, loading WeMM')
    encoder = wem(base.OLD / 'text-v1/models/9B', '9B')
    stability = probe(encoder, BATCH)
    print('Batch probe', stability)
    base.save(out / 'probe.json', stability)
    files, pieces = {}, []
    offset = 0
    t0 = time.monotonic()
    for i in range(0, TOTAL, STEP):
        lengths = sizes[i:i + STEP]
        end = offset + lengths.sum()
        q = encode(encoder, qs[i:i + STEP], 'query')
        d = encode(encoder, ds[offset:end], 'document')
        cosine_scores = cosine(q, d, lengths)
        check(np.std(cosine_scores) > 0., 'Degenerate chunk')
        path = out / f'vectors-{i:04d}.npz'
        with path.open('xb') as f:
            np.savez(f, q=q, d=d, scores=cosine_scores)
        files[path.name] = digest(path)
        base.save(path.with_suffix('.json'), dict(sha=files[path.name], rows=STEP,
                                                  titles=len(d), start=int(offset),
                                                  elapsed=time.monotonic() - t0))
        pieces.append(cosine_scores)
        offset = end
        print('Encoded', i + STEP, 'lists', offset, 'titles', time.monotonic() - t0)
    check(offset == len(ds), 'Incomplete embeddings')
    dense = np.concatenate(pieces).astype(float)
    mixed, calibration = blend(dense, lex, y, sizes, FIT)
    n = sizes[:FIT].sum()
    other = dict(teacher=teacher[:n], blank=blank[:n], dense=dense[:n], lexical=lex[:n])
    fit = coverage(ref, other, y[:n], sizes[:FIT])
    scores.update(dense=dense[n:], dense_mix=mixed[n:], teacher=teacher[n:], lexical=lex[n:])
    dev = compare(scores, y[n:], sizes[FIT:])
    old = read(FACTOR / 'receipt.json')['metrics']
    for name in ('zero', 'A', 'D'):
        check(np.allclose(dev['metrics'][name], old[name]['mixed'], rtol=0., atol=1.e-12),
              'Different DEV panel')
    with (out / 'scores.npz').open('xb') as f:
        np.savez(f, dense=dense, dense_mix=mixed)
    return dict(files=files, probe=stability, calibration=calibration, fit=fit, dev=dev,
                scores=digest(out / 'scores.npz'), encode_elapsed=time.monotonic() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Run or GPU')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            idle()
            torch.set_num_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            values = run(out)
            base.save(out / 'receipt.json', dict(
                **values, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
