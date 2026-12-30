"""Read-only CPU verification of JP diagnostics. Not an independent dataset."""

import argparse
import json

import numpy as np

from l1_encode import check, digest
from l2_angle import ARMS, summarize
from l2_angle_parent import controls, DENSE, C_SHA, read_dense
from l2_angle_run import references
from l2_dense import compare, coverage
from l2_local_run import inputs
from l2_probe_run import read, SOURCE
import l2_screen as base


def independent(scores, labels, sizes):
    """Compute expected gain by occupied rank, not by grouped sorted gains."""
    check(scores.shape == labels.shape == (int(sizes.sum()),) and np.isfinite(scores).all(),
          'Score shape or nonfinite')
    ndcg, acc = [], []
    for end, n in zip(sizes.cumsum(), sizes):
        y = labels[end - n:end]
        s = scores[end - n:end]
        g = np.choose(y, [0., .01, .1, 1.])
        discounts = np.zeros(n)
        discounts[:10] = np.log(2.) / np.log(2. + np.arange(min(10, n)))
        first = (s[:, None] < s).sum(axis=1)
        tied = (s[:, None] == s).sum(axis=1)
        c = np.r_[0., np.cumsum(discounts)]
        ideal = discounts @ np.sort(g)[::-1]
        actual = g @ ((c[first + tied] - c[first]) / tied)
        ndcg.append(actual / ideal if ideal > 0 else 0.)
        i, j = np.where(y[:, None] > y)
        if i.size:
            wins = np.count_nonzero(s[i] > s[j])
            ties = np.count_nonzero(s[i] == s[j])
            acc.append((2 * wins + ties) / (2 * i.size))
    return float(np.mean(ndcg)), float(np.mean(acc))


def score_check(ref, scores, grade, sizes):
    for k, z in scores.items():
        actual = independent(z, grade, sizes)
        check(np.allclose(actual, ref[k], rtol=0, atol=1.e-12), 'Tie or metric drift: ' + k)


def valid_run(path):
    check(not (path / 'failure.json').exists() and
          read(path / 'done.json')['receipt'] == digest(path / 'receipt.json'),
          'Failure or incomplete run')
    rc = read(path / 'receipt.json')
    check(rc['lock'] == digest(path / 'lock.json'), 'Bad invocation')
    return rc


def verify_rows(data, observed):
    check(len(observed) == 199 and [r[0] for r in observed] == [r[0] for r in data],
          'Missing or reordered loss')
    values = np.array(observed)
    check(values.shape == (199, 3) and np.isfinite(values).all()
          and (values[:, 1] >= 0).all() and (values[:, 2] > 1.e-6).all(), 'Bad training row')


def audit_dense():
    rc = valid_run(DENSE)
    frozen, channels, grades, lengths = inputs()
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as src:
        sizes, y, teacher = src['length'], src['grade'], src['teacher']
    n = int(lengths.sum())
    check(np.array_equal(y[:n], grades) and np.array_equal(sizes[:1536], lengths), 'FIT alignment')
    dense, mix, sha = read_dense(dict(lengths=sizes, grade=y))
    fit = coverage(frozen, dict(teacher=channels['teacher'], blank=channels['blank'],
                                dense=dense[:n], lexical=channels['lexical']), grades, lengths)
    check(fit == rc['fit'], 'Conditional coverage')
    root = DENSE.parent / 'c01'
    old = valid_run(root)
    check(digest(root / 'receipt.json') == C_SHA, 'c01 provenance')
    lex = np.load(DENSE.parent / 'b01/jp-lexical.npy', allow_pickle=False)
    scores = dict(dense=dense[n:], dense_mix=mix[n:], teacher=teacher[n:], lexical=lex[n:])
    for arm in ('zero', 'A', 'D'):
        path = root / (arm + '.npz')
        check(digest(path) == old['stats'][arm]['scores'], 'c01 DEV scores')
        with np.load(path, allow_pickle=False) as arrays:
            scores[arm] = arrays['mixed']
    check(compare(scores, y[n:], sizes[1536:]) == rc['dev'], 'Dense contrasts')
    score_check(rc['dev']['metrics'], scores, y[n:], sizes[1536:])
    return sha, dense, mix, y, sizes


def audit_child(name, parent, dense, mixed, y, sizes):
    check(name.isalnum(), 'Bad child')
    p = DENSE.parent / name
    rc = valid_run(p)
    lock = read(p / 'lock.json')
    protocol = p / 'control/lock.json'
    check(lock['dense'] == parent and lock['control'] == C_SHA and lock['protocol'] == digest(protocol)
          and lock['arms'] == list(ARMS) and lock['shuffle'] == 23001, 'Wrong controls')
    cfg = read(protocol)
    for k, h in cfg['config']['code'].items():
        file = base.CODE / k
        if k.startswith('l2_') and k.endswith('.py'):
            check(digest(file) == h, 'Source mismatch ' + k)
    arrays, first = controls(cfg)
    check(first == rc['raw_first'] and digest(p / 'zero.npz') == rc['zero']['scores'],
          'Baseline replay')
    with np.load(p / 'zero.npz', allow_pickle=False) as z:
        check(all(np.array_equal(z[k], v) for k, v in arrays['zero'].items()), 'DEV zero')
    plan = read(p / 'plan.json')
    rows = read(p / 'rows.json')
    check(digest(p / 'plan.json') == rc['plan'] and plan['rows'] == digest(p / 'rows.json')
          and len(rows) == 199 and sum(r['changed'] > 0 for r in rows) == plan['changed'],
          'Weight plan')
    check(all(abs(r['f2'] - r['p2'] - r['radial2']) <= 1.e-8 * max(1., r['f2'])
              for r in rows), 'Projection')
    n = int(sizes[:1536].sum())
    for arm in ARMS:
        path = p / arm
        info = read(path / 'arm.json')
        stats = rc['stats'][arm]
        check(info['stats'] == stats and digest(path / 'arm.json') == rc['files'][arm]
              and digest(path / 'weights.npz') == stats['weights']
              and digest(path / 'C.npz') == stats['scores'], 'Arm integrity ' + arm)
        verify_rows(cfg['training_rows'], info['history'])
        with np.load(path / 'weights.npz', allow_pickle=False) as w:
            check(sum(m.size for m in w.values()) == 11264
                  and all(np.isfinite(m).all() for m in w.values()), 'Adapter')
        with np.load(path / 'C.npz', allow_pickle=False) as a:
            arrays[arm] = dict(a)
    summary = summarize(arrays, rc['stats'], y[n:], sizes[1536:], plan['changed'])
    summary.update(references(arrays, dense, mixed, sizes, y))
    check(all(rc[k] == v for k, v in summary.items()), 'Candidate contrasts or gates')
    for role in ('semantic', 'mixed'):
        score_check({a: m[role] for a, m in rc['metrics'].items()},
                    {a: d[role] for a, d in arrays.items()}, y[n:], sizes[1536:])
    return digest(p / 'receipt.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--child')
    child = parser.parse_args().child
    result = audit_dense()
    print(json.dumps(dict(dense=result[0], child=audit_child(child, *result) if child else None)))
