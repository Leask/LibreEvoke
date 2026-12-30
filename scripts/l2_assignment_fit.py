"""L2.7c: replay the final adapters on exactly the original 199 strict TRAIN rows."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import controls, C_SHA
from l2_angle_run import score
from l2_assignment import ARMS, signals, summarize
from l2_boundaries import boundaries
import l2_factor_run as f
from l2_fit import panel
from l2_fit_run import restore
from l2_probe import attach
from l2_probe_run import read, SEED
import l2_screen as base

PARENTS = {
    'a701': '9e08adf8764d8617f32b78f4998992112bb817cd96d77765127c66b68ce5af40',
    'va701': 'ba574830b2c2d0a2332e7ccf3b3f33196229faa111d215681b3d5e4de10ddf40',
    't01': '2f015a0168959c2497e8989a6018665df1d6bea4a9564557bed702dfe6ed984e',
}


def artifacts():
    for key, sha in PARENTS.items():
        p = base.ROOT / 'results' / key
        check(not (p / 'failure.json').exists() and
              digest(p / 'receipt.json') == read(p / 'done.json')['receipt'] == sha, key)
    p = base.ROOT / 'results/a701'
    rc = read(p / 'receipt.json')
    audit = read(p.parent / 'va701/receipt.json')
    check(PARENTS['a701'] == audit['parent'] and digest(p / 'lock.json') == rc['lock']
          and digest(p / 'preflight.json') == rc['checks'], 'Source')
    for k, h in audit['code'].items():
        check(digest(base.CODE / k) == h, k)
    old = p.parent / 't01'
    info = read(old / 'receipt.json')
    check(info['control'] == C_SHA and digest(old / 'fit.npz') == info['scores'], 'parent FIT')
    with np.load(old / 'fit.npz', allow_pickle=False) as data:
        scores = {k: data[k] for k in ['zero', 'C']}
    return p, rc, scores


def measure(rows, grade, scores):
    sizes = np.array([b - a for _, a, b in rows])
    y = np.concatenate([grade[a:b] for _, a, b in rows])
    zero = scores['zero']
    cuts = boundaries(zero, y, sizes)
    result = {}
    for name, z in scores.items():
        stats = panel(zero, z, y, sizes)
        diff = boundaries(z, y, sizes) - cuts
        check(abs(stats['ndcg'] - (cuts + diff).sum(1).mean()) < 1.e-12, 'Prefix drift')
        values = [signals(z[b - n:b].astype(float), y[b - n:b])[1]
                  for b, n in zip(sizes.cumsum(), sizes, strict=True)]
        summary = summarize(values)
        check(abs(stats['ndcg'] + summary['regret'] - 1.) < 1.e-12, 'Regret')
        result[name] = dict(panel=stats, signal=summary, prefix=diff.mean(0).tolist())
    return result


@torch.no_grad()
def run(out):
    p, rc, scores = artifacts()
    db = f.prepare(out)
    lock = read(out / 'lock.json')
    controls(lock)
    check(lock['training_rows'] == read(p / 'lock.json')['training_rows'], 'Training rows')
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    cache = {}

    def predict(build=False):
        return np.concatenate([sum(score(model, tok, db, cache, row, build)).cpu().numpy()
                               for row in db['rows']])

    check(np.array_equal(scores['zero'], predict(True)), 'Zero drift')
    for name in ARMS:
        manifest = p / (name + '.json')
        check(digest(manifest) == rc['files'][name], name)
        restore(blocks, p / name / 'weights.npz', read(manifest)['files']['weights.npz'])
        scores[name] = predict()
    report = measure(db['rows'], db['grade'], scores)
    check(report['zero']['signal'] == rc['screen'], 'Initial signals')
    with (out / 'fit.npz').open('xb') as stream:
        np.savez(stream, **{k: scores[k] for k in ARMS})
    return dict(arms=report, parents=PARENTS, scores=digest(out / 'fit.npz'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU or name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
