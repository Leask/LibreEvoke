"""L2.3d: disjoint fit diagnostics, not a new sampling protocol."""

import numpy as np

from l2_metrics import evaluate

ARMS = {'Four': 4, 'Twenty': 20, 'Shuffle': 20}
PANELS = {'first': (0, 4), 'next': (4, 20), 'twenty': (0, 20), 'rest': (20, 199)}


def schedule(rows, grade, arm):
    n = ARMS[arm]
    if len(rows) != 199 or len({i for i, _, _ in rows}) != 199:
        raise ValueError('Unexpected strict roster')
    target = grade.copy()
    rng = np.random.default_rng(23004)
    changed = 0
    if arm == 'Shuffle':
        for _, a, b in rows[:n]:
            target[a:b] = rng.permutation(grade[a:b])
            changed += int(np.any(target[a:b] != grade[a:b]))
        if not changed:
            raise ValueError('Shuffle inactive')
    return rows[:n] * (200 // n), target, changed


def panel(start, finish, grade, sizes):
    """Strict pair events are averaged within list before aggregating."""
    if start.shape != grade.shape or not np.isfinite(start).all():
        raise ValueError('Bad baseline')
    metrics = evaluate(finish, grade, sizes)
    rows = []
    for end, n in zip(sizes.cumsum(), sizes):
        index = slice(end - n, end)
        y = grade[index]
        i, j = np.where(y[:, None] > y)
        if not i.size:
            continue
        z = finish[index].astype(float)
        old = start[index].astype(float)
        gap = z[i] - z[j]
        change = .5 * (np.sign(gap) - np.sign(old[i] - old[j]))
        rows.append([np.logaddexp(0., -gap).mean(), np.maximum(change, 0.).mean(),
                     np.maximum(-change, 0.).mean(), np.std(z)])
    if not rows:
        raise ValueError('No strict pairs')
    loss, fixed, broken, rms = np.mean(rows, axis=0).tolist()
    acc = float(np.nanmean(metrics[:, 1]))
    origin = np.nanmean(evaluate(start, grade, sizes)[:, 1])
    if not np.isclose(acc - origin, fixed - broken, rtol=0., atol=1.e-12):
        raise ValueError('Inconsistent strict pairs')
    return dict(lists=len(sizes), strict_lists=len(rows), loss=loss, fixed=fixed,
                broken=broken, rms=rms, accuracy=acc, ndcg=float(metrics[:, 0].mean()))


def panels(rows, grade, start, finish):
    if len(rows) != 199:
        raise ValueError('Missing list')
    out = {}
    for name, (lo, hi) in PANELS.items():
        group = rows[lo:hi]
        lengths = np.array([b - a for _, a, b in group])
        y = np.concatenate([grade[a:b] for _, a, b in group])
        out[name] = panel(np.concatenate(start[lo:hi]), np.concatenate(finish[lo:hi]), y, lengths)
        if out[name]['strict_lists'] != hi - lo:
            raise ValueError('No strict pairs on a training row')
    return out


def gates(data):
    def clears(arm, name):
        a, b = data[arm][name], data['zero'][name]
        return (a['loss'] <= .90 * b['loss'] and a['accuracy'] - b['accuracy'] >= .02
                and a['ndcg'] - b['ndcg'] >= .005)

    gap = data['Twenty']['twenty']['accuracy'] - data['Shuffle']['twenty']['accuracy']
    rest = all(data['Twenty']['rest'][key] - data['zero']['rest'][key] >= -.002
               for key in ('accuracy', 'ndcg'))
    return dict(four=clears('Four', 'first'), twenty=clears('Twenty', 'twenty') and gap >= .02,
                shuffle_gap=gap, rest=rest)
