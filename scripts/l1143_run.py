"""Frozen, offline-only score extraction on the two development rosters."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l14_teacher import REV, prompt
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l16_teacher import assess
from l110_fresh import fingerprint
from l126_witness import replay, teacher
from l1132_anchorbank import roster
from l1132_run import metadata
from l1139_reciprocal import ARMS
from l1140_run import source
from l1142_run import LOCK
from l1143_witnessgap import conditional, transfer

PARENT = 'gaptest-v1142'
INPUTS = dict(LOCK)
INPUTS[PARENT] = 'c895890b85b1e19326234cabc4367c21bbc3673d03304186a056be1fb4917dd7'
INPUTS['witness-v126'] = 'ca1cf130caa88c0b789e29e22b467740542c624ee41865279fe728fc3b3a9fd0'
INPUTS['banks-v1131'] = '32b81cafdb2f553f0f521c5766ebb8ba2be615128d30ec4ad959c3dfe347806d'


def config():
    files = ['l1-143-witnessgap.md', 'l1143_witnessgap.py', 'l1143_run.py', 'test_l1143.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=REV, block=32)


@torch.inference_mode()
def encode(mode):
    small = mode == 'smoke'
    banks = roster()
    if small:
        banks = [bank[:32] for bank in banks]
    names, titles = metadata(banks)
    model, tok = teacher()
    results, values = {}, {}
    for k, bank in zip('ab', banks, strict=True):
        rows = [prompt(names[q], titles[p][:500]) for q, ids in bank for p in ids]
        scores = []
        for j in range(0, len(rows), 256):
            scores.append(assess(rows[j:j + 256], model, tok))
            if not j:
                diag = replay(scores[0][:128], assess(rows[:128][::-1], model, tok)[::-1])
                if not small:
                    old = receipt('smoke')['scores']['info'][k]
                    file = DATA / ('smoke-' + k + '.npy')
                    check(digest(file) == old['sha'], 'Pilot file')
                    check(fingerprint(rows[:256]) == old['text'], 'Pilot text')
                    check(np.array_equal(np.load(file, allow_pickle=False), scores[0]),
                          'Pilot scores')
            if j % 2048 == 0:
                print(k, j, diag, flush=True)
        out = np.concatenate(scores)
        check(out.shape == (len(rows),) and np.isfinite(out).all(), 'Output')
        path = DATA / (mode + '-' + k + '.npy')
        with path.open('xb') as f:
            np.save(f, out, allow_pickle=False)
        results[k] = dict(sha=digest(path), text=fingerprint(rows), n=len(out), replay=diag)
        values[k] = out
    return results, values


def parent(name):
    return json.loads((Path('..') / name / 'results/fit.json').read_text())['scores']


def evaluate(values):
    old = parent('ranknull-v1141')
    prior = parent(PARENT)['history']
    path = Path('../ranknull-v1141/data/fit.npz')
    check(digest(path) == old['data'], 'Rank file')
    rows = list(source())
    history = {}
    with np.load(path, allow_pickle=False) as z:
        for i in range(5):
            banks = {}
            for k, y, panels, v, _ in rows:
                s = np.vstack([v[1, i, ARMS.index('soft')], values[k]])
                key = k + str(i)
                sample = conditional(s, panels['matched'], z[key + 'rank'], z[key + 'sign'])
                banks[k] = y, panels, s, sample
            record = {}
            for a, b in ('ab', 'ba'):
                direction = a + '_to_' + b
                prev = prior[str(i)]['transfer'][direction]
                record[direction] = transfer(banks[a], banks[b], prev)
            history[str(i)] = record
    return history


def trace(config, history):
    from clearml import Task

    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.143 Witness gap',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(config)
        for i, fold in history.items():
            for key, row in fold.items():
                for arm, stats in row['overall']['arms'].items():
                    for metric in ('acc', 'ndcg'):
                        name = key + '_' + metric
                        expected.setdefault(name + '-' + arm, []).append(stats[metric])
                        task.get_logger().report_scalar(name, arm, stats[metric], iteration=int(i))
    finally:
        task.close()
    return verify_trace(dict(losses=expected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    torch.set_num_threads(1)
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    idle()
    info, values = encode(mode)
    scores = dict(info=info, peak=torch.cuda.max_memory_allocated())
    extra = {}
    if mode == 'fit':
        history = evaluate(values)
        scores.update(history=history, passed=all(v['passed'] for fold in history.values()
                                                 for v in fold.values()))
        extra = dict(smoke=digest(OUT / 'smoke.json'), trace=trace(setup, history))
        print('passed', scores['passed'])
    bind(dest, dict(config=setup, scores=scores, **extra))


if __name__ == '__main__':
    main()
