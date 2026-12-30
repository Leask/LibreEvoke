"""CPU replay of the L2.3d scores, training exposure and decision."""

import argparse
import json

import numpy as np

from l1_encode import check, digest
from l2_angle_audit import independent, valid_run
from l2_angle_parent import controls, C_SHA
from l2_fit import ARMS, PANELS, gates, panels, schedule
from l2_fit_run import PREV, S_SHA
from l2_probe_run import SOURCE, read, parent
import l2_screen as base


def verify_fit(rows, y, data, results):
    sizes = np.array([b - a for _, a, b in rows])
    check(set(data) == {'zero', 'C', 'P', *ARMS} and set(data) == set(results)
          and all(v.shape == (int(sum(sizes)),) for v in data.values()), 'Incomplete panels')
    parts = {k: np.split(v, sizes.cumsum()[:-1]) for k, v in data.items()}
    for arm, scores in parts.items():
        r = panels(rows, y, parts['zero'], scores)
        check(r == results[arm], 'FIT drift: ' + arm)
        for name, (i, j) in PANELS.items():
            ref = r[name]
            score = np.concatenate(scores[i:j])
            grade = np.concatenate([y[a:b] for _, a, b in rows[i:j]])
            estimate = independent(score, grade, sizes[i:j])
            check(np.allclose(estimate, [ref['ndcg'], ref['accuracy']], rtol=0., atol=1.e-12),
                  'Independent rank mismatch')
    return parts


def audit(name):
    check(name.isalnum(), 'Bad run name')
    out = base.ROOT / 'results' / name
    rc = valid_run(out)
    lock = read(out / 'lock.json')
    rows = lock['training_rows']
    parent()
    _, human = controls(lock)
    check(rc['angles'] == digest(PREV / 'receipt.json') == S_SHA
          and rc['control'] == C_SHA, 'Parent mismatch')
    code = {k: v for k, v in lock['config']['code'].items() if k.startswith(('l2', 'test_l2'))}
    for k, v in code.items():
        check(digest(base.CODE / k) == v, 'Code mismatch: ' + k)
    check(digest(out / 'fit.npz') == rc['scores'], 'FIT file')
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as x:
        y = x['grade']
    with np.load(out / 'fit.npz', allow_pickle=False) as x:
        parts = verify_fit(rows, y, dict(x), rc['panels'])
    for arm in ARMS:
        plan, target, changed = schedule(rows, y, arm)
        path = out / (arm + '.json')
        check(digest(path) == rc['logs'][arm], 'Loss log mismatch')
        info = read(path)
        trace, item = info['losses'], info['summary']
        check([r[0] for r in trace] == [r[0] for r in plan] and len(plan) == 200
              and [r[3] for r in trace] == [0] * 200, 'Wrong schedule or censored posting')
        curve = np.array([r[1] for r in trace]).reshape(10, 20).mean(axis=1)
        check(item == rc['evidence'][arm] and item['changed'] == changed
              and item['history'] == curve.tolist()
              and (item['first'] == human) == (arm != 'Shuffle'), 'Update mismatch')
        if arm == 'Shuffle':
            for key in ['zero', arm]:
                p = panels(rows, target, parts['zero'], parts[key])['twenty']
                check(item['permutation'][key] == p, 'Shuffled target comparison')
    check(gates(rc['panels']) == rc['gates'], 'Gate mismatch')
    return dict(receipt=digest(out / 'receipt.json'), code=code, **rc)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('run')
    print(json.dumps(audit(cli.parse_args().run), sort_keys=True, allow_nan=False))
