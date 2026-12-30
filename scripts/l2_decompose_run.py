"""Post-hoc decomposition only; do not select an arm on this result."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_allocate import compress
from l2_decompose import parts
from l2_probe_run import BUDGET, parent, read
import l2_screen as base

FIT = 1536


def market(loc, cfg, saved, report):
    _, docs, sizes, _ = base.panel(loc, FIT, cfg)
    info = read(BUDGET / 'receipt.json')['markets'][loc]
    check(info['cap'] == {'jp': 348, 'es': 271}[loc], 'Changed cap')
    c = info['calibration']
    q = sparse.load_npz(BUDGET / (loc + '-multi-q.npz'))[:FIT]
    d = cut(sparse.load_npz(BUDGET / (loc + '-multi-d.npz'))[:len(docs)], info['cap'])
    arms, budget = compress(q, d)
    check(budget == report['budget'], 'Allocation drift')
    results = {}
    for name in ('Energy', 'Cap', 'Equal', 'Sham'):
        changes = d.astype(float) - arms[name].astype(float)
        split = parts(q, changes / c['scale']['matched'], sizes)
        for key, arr in split.items():
            saved[loc + '_' + name + '_' + key] = arr
        row = {key: float(arr.mean()) for key, arr in split.items()}
        check(abs(np.sqrt(row['slate']) - report['stats'][name]['rms']) < 1.e-5, 'Score mismatch')
        for kind in ('pool', 'slate'):
            row[kind + '_cross'] = row[kind] - row[kind + '_diag']
        results[name] = row
    return results


def run(out):
    sha, _, cfg = parent()
    check(sha == '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6', 'Budget')
    for key, h in cfg['source'].items():
        check(digest(base.raw(key)) == h, 'TRAIN provenance')
    saved = {}
    p = base.ROOT / 'results' / 'z1901'
    src = '0761ecffb33098d281c4bec854426af3fbd6fbaeb16e0074f692f7019058f9f5'
    check(read(p / 'done.json')['receipt'] == digest(p / 'receipt.json') == src
          and not (p / 'failure.json').exists(), 'Allocation parent')
    r = read(p / 'receipt.json')
    check(r['parent'] == sha and r['scores'] == digest(p / 'scores.npz'), 'Provenance')
    markets = {loc: market(loc, cfg, saved, r['markets'][loc]) for loc in ('jp', 'es')}
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    return dict(checks=dict(replay=True), markets=markets, parent=src,
                scores=digest(out / 'scores.npz'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = run(out)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            print(json.dumps(dict(checks=report['checks'], receipt=sig)), flush=True)
            base.save(out / 'done.json', dict(receipt=sig))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
