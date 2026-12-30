"""L2.87: excluded-query audit on the exposed Bengali FIT only."""

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

SOURCE = 'd00c1e71bdc1dbbcd173b43f5db4f1820d538c982466410e1d2896eb46d8f831'
NAMES = ('Hybrid', 'Token', 'Human', 'WrongBand', 'Band')
AXES = ('head', 'boundary', 'positive_head', 'positive_boundary')


def compare(teacher, students, npos):
    """Rows: four historical slates. Columns: positives, head, boundary."""
    if npos < 1 or teacher.shape != (4, npos + 32):
        raise ValueError('Expected positives and four paired slates')
    if students.ndim != 3 or students.shape[1:] != teacher.shape:
        raise ValueError('Unpaired scores')
    if not np.isfinite(teacher).all() or not np.isfinite(students).all():
        raise ValueError('Invalid score')
    i, j = np.triu_indices(16, 1)
    p, u = np.indices((npos, 16)).reshape(2, -1)
    inside = [(i + k, j + k) for k in (npos, npos + 16)]
    links = [(p, u + k) for k in (npos, npos + 16)]
    agreement, ties, wins = [], [], []
    for left, right in inside + links:
        target = np.sign(teacher[:, left] - teacher[:, right])
        observed = np.sign(students[:, :, left] - students[:, :, right])
        count = np.count_nonzero(target, axis=1)
        if not count.all():
            raise ValueError('Undefined teacher comparison')
        concordance = .5 + .5 * (target * observed).sum(2) / count
        agreement.append(concordance.mean(1))
        ties.append(int(target.size - count.sum()))
        wins.append(float(((target > 0).sum(1) / count).mean()))
    return np.stack(agreement, axis=1), np.array(ties), wins[2:]


def check_folds(fold, group, sides):
    if set(fold) != set(range(5)) or len(group) != len(fold):
        raise ValueError('Missing fold')
    expected = np.tile(np.arange(5), (len(fold), 1))
    np.testing.assert_array_equal(np.sort(np.column_stack((sides, fold)), axis=1), expected)
    for label in np.unique(group):
        if len(set(fold[group == label])) != 1:
            raise ValueError('Component crosses a fold')


def replay(archive, report, group, draws):
    from l2_projection_band_eval import decision
    from l2_projection_budget import interval
    from l2_projection_reduce import fingerprint

    for name, pin in report['table_sha'].items():
        if fingerprint([archive[name]]) != pin:
            raise ValueError('Table drift: ' + name)
    for name, row in report['differences'].items():
        actual = interval(archive['Band'] - archive[name], group, draws)
        for key, value in row.items():
            for stat, target in value.items():
                np.testing.assert_allclose(actual[key][stat], target, atol=1.e-12, rtol=0.)
    if decision(report['differences']) != report['summary'] or report['summary']['advance']:
        raise ValueError('Wrong branch')


def experiment():
    from l2_fiqa_run import parent
    from l2_projection_audit import fitted
    from l2_projection_band import candidates
    from l2_guard_eval import FIELDS
    from l2_projection_budget import interval
    from l2_projection_eval import movement, restore
    from l2_projection_fit import load
    from l2_projection_match import RETRIEVAL

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU only')
    start = time.monotonic()
    dest, meta = parent('w8505', SOURCE)
    pin, _, model, fit, folder, teacher = fitted()
    prior, _ = parent('p7503', RETRIEVAL)
    anchor, old = restore()
    if pin != SOURCE or anchor != fit['anchor']:
        raise ValueError('Lineage')
    q, rows, known, views, split = load()
    fold, group = split['fold'], split['group']
    z, h, docs, lexical, tv, dv = candidates(rows, folder, teacher['summary']['added'], q)
    check_folds(fold, group, z['sides'])
    if len(fold) != 531 or len(set(group)) != 243 or meta['bootstrap_seed'] != 28201:
        raise ValueError('Population')
    draws = np.random.default_rng(28201).integers(243, size=(4096, 243))
    weights = q.data.astype(float).reshape(-1, 64)
    shifts = [np.zeros_like(weights)]
    with np.load(dest / 'retrieval.npz', allow_pickle=False) as new, np.load(
            prior / 'retrieval.npz', allow_pickle=False) as previous:
        replay(new, meta, group, draws)
        for source in (new, previous, model, old):
            np.testing.assert_array_equal(source['fold'], fold)
        for source in (new, previous, model):
            np.testing.assert_array_equal(source['group'], group)
        strict = np.stack([new[k][:, 3] for k in NAMES], axis=1)
        for name in NAMES[1:]:
            historic = name in ('Human', 'Token')
            x = movement(name, views, fold, weights, old if historic else model)
            np.testing.assert_array_equal(x, (previous if historic else new)['shift_' + name])
            shifts.append(x)
    shifts = np.stack(shifts)
    results, ties, teacher_wins = [], [], []
    for i, (own, grades) in enumerate(known):
        pos, neg = own[grades == 1], own[grades == 0]
        slates = z['selected'][i]
        if not len(pos) or not len(neg) or len(pos) + len(neg) != len(own):
            raise ValueError('Missing binary labels')
        if np.isin(slates, own).any() or any(len(set(s)) != 32 for s in slates):
            raise ValueError('Not unjudged or duplicate')
        take = np.r_[pos, neg, slates.ravel()]
        local = docs[take][:, q[i:i + 1].indices].toarray()
        pred = ((1. + shifts[:, i]) * weights[i]) @ local.T + lexical[i, take]
        np.testing.assert_allclose(pred[0], h[i, take], atol=1.e-12, rtol=0.)
        n = len(pos)
        diff = pred[:, :n, None] - pred[:, None, n:len(own)]
        observed = .5 + .5 * np.sign(diff).mean((1, 2))
        np.testing.assert_allclose(observed, strict[i], atol=1.e-12, rtol=0.)
        slots = np.column_stack((np.tile(np.arange(n), (4, 1)),
                                 len(own) + np.arange(128).reshape(4, 32)))
        t = dv[take] @ tv[i]
        agree, missing, rate = compare(t[slots], pred[:, slots], n)
        results.append(agree)
        ties.append(missing)
        teacher_wins.append(rate)
    values = np.stack(results, axis=1)
    contrasts = {}
    for name, v in zip(NAMES[:-1], values[:-1], strict=True):
        ci = interval(values[-1] - v, group, draws)
        contrasts[name] = {a: ci[f] for a, f in zip(AXES, FIELDS, strict=True)}
    return dict(parent=SOURCE, stage='L2.87-excluded-query', seed=28201,
                questions=len(fold), groups=len(set(group)), axes=AXES,
                means=dict(zip(NAMES, values.mean(1).tolist(), strict=True)),
                contrasts=contrasts, teacher_ties=np.sum(ties, axis=0).tolist(),
                teacher_positive_wins=np.mean(teacher_wins, axis=0).tolist(),
                seconds=time.monotonic() - start)


if __name__ == '__main__':
    import fcntl

    from l2_fiqa_run import ROOT
    from l2_teacher_panel import offline

    with (ROOT / 'gpu0.lock').open('r') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        report = experiment()
        report['script'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        print(json.dumps(report, sort_keys=True, allow_nan=False))
