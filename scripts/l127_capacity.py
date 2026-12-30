"""Per-rectangle ceiling for removing fully shared wrong-side collisions."""

from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT
from l115_run import inputs
from l123_bias import balance
from l123_run import margins, prepare, universe

PARENT = '1f83c1634ec14a38b0b1f4aacdd5b59803c4c52162f19e927e12a5565c08ba82'


def common(q, d, edge):
    """COO incidence plus the two wrong-side impacts for each shared slot."""
    q0, q1, a, b = edge.T
    all_hits, pairs = [], []
    for start in range(0, len(q0), 1024):
        sel = slice(start, start + 1024)
        x = q[q0[sel]].astype(float).multiply(q[q1[sel]].astype(float))
        y = d[a[sel]].astype(float).multiply(d[b[sel]].astype(float))
        z = x.multiply(y).tocoo()
        if not z.nnz:
            continue
        idx, slot = start + z.row, z.col

        def get(m, i):
            return np.asarray(m[i[idx], slot], dtype=float).ravel()

        all_hits.append(np.column_stack([idx, slot]))
        pairs.append(np.column_stack([get(q, q0) * get(d, b), get(q, q1) * get(d, a)]))
    if not all_hits:
        return np.empty((0, 2), int), np.empty((0, 2))
    return np.vstack(all_hits), np.vstack(pairs)


def evidence(hits, group, fit, width):
    row, slot = hits.T
    keys = np.column_stack([slot, group[row]])
    unique = np.unique(keys[fit[row]], axis=0)
    return np.bincount(unique[:, 0], minlength=width)


def measure(m, group, hits, gains, use):
    row, slot = hits[use].T
    better = m.copy()
    np.add.at(better, row, gains[use])
    before = (m > 0.).all(1)
    after = (better > 0.).all(1)
    solo = np.unique(row[(m[row] + gains[use] > 0.).all(1)])
    newly = after & ~before
    check(not (before & ~after).any(), 'Oracle lost a hit')
    return dict(slots=len(row), atoms=len(np.unique(slot)), covered=len(np.unique(row)),
                wins=int(after.sum()), saved=int(newly.sum()), single=int(newly[solo].sum()),
                gain=float(balance(group) @ newly))


def load():
    check(digest(Path('../interval-v125/results/fit.json')) == PARENT, 'Parent drift')
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, docs, _ = inputs()
    edge = raw['edges'].astype(int)
    pairs, _, _ = universe(raw['rows'], edge)
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Misaligned pairs')
    ix = db['dual'][:, 0]
    return db, src[0][0], docs, edge, pairs, db['group'][ix], db['block'][ix]


def main():
    path = OUT / 'capacity.json'
    check(not path.exists(), 'Existing capacity')
    db, q, d, edge, pairs, group, block = load()
    hits, gains = common(q, d, edge)
    m = margins(db['sem'] + db['bm'], db['dual'])
    check((m > 0.).all(1).sum() == 3040, 'Base')
    depth = np.zeros(len(hits), int)
    for k in range(5):
        n = evidence(hits, group, block != k, q.shape[1])
        pick = block[hits[:, 0]] == k
        depth[pick] = n[hits[pick, 1]]
    results = {str(t): measure(m, group, hits, gains, depth >= t) for t in (0, 1, 4, 8)}
    print(results)
    files = ['l1-27-capacity.md', 'l127_capacity.py', 'test_l127.py']
    bind(path, dict(parent=PARENT, results=results, files={
        name: digest(Path(__file__).with_name(name)) for name in files}))


if __name__ == '__main__':
    main()
