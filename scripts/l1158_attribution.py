"""Integrate conditional action policies; independent draws across queries."""

import numpy as np

from l1_encode import check

ARMS = ('live', 'uniform', 'outgoing', 'incoming', 'update', 'nearest')
FIELDS = ('n', 'groups', 'links')


def sides(owner, base, swapped, rows, choice):
    """Probabilities of positive and negative signs; leave ties out."""
    out = np.empty((len(rows), rows.shape[1] // 2, len(ARMS), 2))
    for start in range(0, len(rows), 4096):
        sl = slice(start, start + 4096)
        edge = rows[sl]
        ids = owner[edge[:, ::2]]
        check(np.array_equal(ids, owner[edge[:, 1::2]]), 'Mismatched side')
        if ids.shape[1] == 2:
            check((ids[:, 0] != ids[:, 1]).all(), 'Dependent draws')
        for side in range(ids.shape[1]):
            i, j = edge[:, 2 * side:2 * side + 2].T
            old = np.sign(base[i] - base[j])
            actions = np.sign(swapped[i] - swapped[j])
            select = choice[ids[:, side]]
            fixed = select < 0
            x, y = np.divmod(select, 8)
            r = np.arange(len(edge))
            for b, sign in enumerate((1, -1)):
                m = (actions == sign).reshape(-1, 8, 8)
                data = out[sl, side, :, b]
                data[:, 0] = old == sign
                data[:, 1] = m.mean((1, 2))
                data[:, 2] = m[r, x, :].mean(1)
                data[:, 3] = m[r, :, y].mean(1)
                data[:, 4] = m[r, x, y]
                data[:, 5] = m[:, 7, 0]
                data[fixed] = data[fixed, :1]
    return out


def expected(owner, base, swapped, rows, choice, groups, links):
    p = sides(owner, base, swapped, rows, choice)
    check(np.max(p.sum(3)) <= 1., 'Sign mass')
    w, loss = np.prod(p, axis=1).transpose(2, 0, 1)
    g, ix, count = np.unique(groups[rows[:, 0]], return_inverse=True, return_counts=True)
    names, cluster, extent = np.unique(links[g], return_inverse=True, return_counts=True)
    result = {}
    for arm, win, lose in zip(ARMS, w.T, loss.T):
        stats = []
        for y in (win, win - lose):
            comp = np.bincount(ix, weights=y) / count
            linked = np.bincount(cluster, weights=comp) / extent
            stats.append([float(y.sum()), float(comp.mean()), float(linked.mean())])
        result[arm] = stats
    return dict(n=len(rows), groups=len(g), links=len(names), arms=result)


def pooled(parts):
    sizes = np.asarray([[part[k] for k in FIELDS] for part in parts])
    info = dict(zip(FIELDS, sizes.sum(0).tolist()))
    weight = sizes / sizes.sum(0)
    weight[:, 0] = 1.
    arms = {}
    for name in ARMS:
        values = np.asarray([part['arms'][name] for part in parts])
        arms[name] = (weight[:, None, :] * values).sum(0).tolist()
    return dict(**info, arms=arms)


def decompose(table):
    t = {k: np.asarray(v) for k, v in table['arms'].items()}
    common = t['uniform'] - t['live']
    total = t['update'] - t['uniform']
    contrast = t['incoming'] - t['outgoing']
    incoming = .5 * (total + contrast)
    outgoing = .5 * (total - contrast)
    check(np.allclose(common + incoming + outgoing, t['update'] - t['live']), 'Identity')
    return dict(common=common.tolist(), incoming=incoming.tolist(), outgoing=outgoing.tolist(),
                adjacent=(t['update'] - t['nearest']).tolist())


def traffic(q, cols, choice, rows, df):
    active = rows[choice[rows] >= 0]
    x, y = np.divmod(choice[active], 8)
    before = int(df[q[rows].indices].sum())
    old = df[cols[active, :8]]
    new = df[cols[active, 8:]]
    i = np.arange(len(x))
    info = dict(live=before, uniform=before + (new.sum() - old.sum()) / 8.,
                outgoing=before + new.sum() / 8. - old[i, x].sum(),
                incoming=before + new[i, y].sum() - old.sum() / 8.,
                update=before + new[i, y].sum() - old[i, x].sum(),
                nearest=before + new[:, 0].sum() - old[:, 7].sum())
    return {k: float(v) for k, v in info.items()}
