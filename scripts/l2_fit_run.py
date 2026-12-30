"""L2.3d: matched-budget fit checks on recurring TRAIN lists."""

import argparse
from copy import deepcopy
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import CONTROL, C_SHA, controls
from l2_angle_run import score, training_panel
import l2_factor_run as f
from l2_fit import ARMS, gates, panel, panels, schedule
from l2_probe import attach
from l2_probe_run import read, SEED
import l2_screen as base

PREV = base.ROOT / 'results/s01'
S_SHA = '36401ad9bc4d3b8df02c46ee0f53d62d153c1e482fb846b3a24693181c2eafb7'


def parent(db, out):
    check(digest(PREV / 'receipt.json') == S_SHA == read(PREV / 'done.json')['receipt']
          and not (PREV / 'failure.json').exists(), 's01 receipt')
    prev = read(PREV / 'receipt.json')
    check(digest(PREV / 'plan.json') == prev['plan']
          and digest(PREV / 'lock.json') == prev['lock'], 's01 plan')
    arrays, first = controls(read(out / 'lock.json'))
    n = int(db['lengths'][:f.DEV].sum())
    x = arrays['zero']['mixed']
    dev = {}
    for key in ('C', 'P', 'R'):
        if key == 'C':
            z = arrays[key]['mixed']
        else:
            path = PREV / key / 'C.npz'
            check(digest(path) == prev['stats'][key]['scores'], 'Parent scores')
            with np.load(path, allow_pickle=False) as scores:
                z = scores['mixed']
        item = panel(x, z, db['grade'][n:], db['lengths'][f.DEV:])
        check(np.allclose([item['ndcg'], item['accuracy']], prev['metrics'][key]['mixed'],
                          rtol=0., atol=1.e-12), 'DEV drift')
        dev[key] = item
    return prev, first, dev


def restore(blocks, path, checksum):
    check(digest(path) == checksum, 'Adapter file')
    with np.load(path, allow_pickle=False) as data:
        weights = {k: torch.from_numpy(data[k]) for k in data.files}
    blocks.load_state_dict(weights, strict=True)


def experiment(out):
    db = f.prepare(out)
    prev, human, dev = parent(db, out)
    check(len(db['rows']) == 199, 'Changed FIT rows')
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    cache = {}

    @torch.no_grad()
    def predict(build=False):
        return [sum(score(model, tok, db, cache, row, build)).cpu().numpy() for row in db['rows']]

    zero = predict(True)
    check(training_panel(db, zero) == read(PREV / 'plan.json')['initial'], 'Zero FIT drift')
    restore(blocks, PREV / 'P/weights.npz', prev['stats']['P']['weights'])
    projection = predict()
    check(training_panel(db, projection) == prev['stats']['P']['fit'], 'P FIT drift')
    restore(blocks, CONTROL / 'C-weights.npz', read(CONTROL / 'receipt.json')['stats']['C']['weights'])
    rows, grade = db['rows'], db['grade']
    scores = dict(zero=zero, C=predict(), P=projection)
    print('Replayed original zero and P and recovered C')
    evidence = {}
    for name in ARMS:
        planned, target, changed = schedule(rows, grade, name)
        blocks.load_state_dict(initial)
        losses, first = f.train(model, tok, blocks, dict(db, rows=planned, grade=target), cache, 'C')
        check((first == human) == (name != 'Shuffle'), 'First step ' + name)
        check(len(losses) == 200 and [r[0] for r in losses] == [r[0] for r in planned], 'Dose')
        series = np.array([r[1] for r in losses]).reshape(10, 20).mean(axis=1)
        scores[name] = predict()
        item = dict(changed=changed, first=first, history=series.tolist())
        if name == 'Shuffle':
            item['permutation'] = {
                k: panels(rows, target, zero, scores[k])['twenty'] for k in ('zero', name)}
        evidence[name] = item
        base.save(out / (name + '.json'), dict(losses=losses, summary=item))
        print(name, item)
    path = out / 'fit.npz'
    with path.open('xb') as file:
        np.savez(file, **{k: np.concatenate(v) for k, v in scores.items()})
    results = {k: panels(rows, grade, zero, v) for k, v in scores.items()}
    return dict(angles=S_SHA, control=C_SHA, evidence=evidence, scores=digest(path),
                dev=dev, panels=results, gates=gates(results),
                logs={k: digest(out / (k + '.json')) for k in ARMS})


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
            result = experiment(out)
            base.save(out / 'receipt.json', dict(
                **result, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
