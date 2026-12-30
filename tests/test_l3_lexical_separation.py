"""Independent replay of the work-area split, on already exposed FIT only."""

from pathlib import Path
import json
import unittest

import numpy as np

import l3_lexical_priority as p


def components(groups, count, cost, delta):
    """Use ascending score groups. Rows: draws inclusive of the point."""
    def reduce(values):
        return np.array([np.bincount(groups, weights=values * row) for row in count])

    work = reduce(cost)
    total = work.sum(axis=1)
    above = work[:, ::-1].cumsum(axis=1)[:, ::-1] - work
    below = work.cumsum(axis=1) - work
    centered = (below - above) / (2 * total[:, None])
    n = count.sum(axis=1)
    extra = (centered * reduce(1.)).sum(axis=1) / n
    net = np.stack([(centered * reduce(y)).sum(axis=1) / n for y in delta.T], axis=1)
    volume = (extra / n)[:, None] * (count @ delta)
    return np.column_stack((.5 + extra, volume, net - volume))


def replay(table, seed):
    roots, semantic, full, cost, signals = table
    delta = full - semantic
    # The archive has at most one doublet; map root draws back to all rows.
    unique = sorted(set(roots))
    ids = np.searchsorted(unique, roots)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(len(unique), size=(p.DRAWS, len(unique)), dtype=np.int32)
    groups = [np.searchsorted(np.unique(x), x) for x in signals]
    values = []
    for a in range(0, len(draws), 128):
        block = draws[a:a + 128]
        counts = np.zeros((len(block), len(unique)), dtype=np.int32)
        np.add.at(counts, (np.arange(len(block))[:, None], block), 1)
        counts = counts[:, ids]
        if a == 0:
            counts = np.vstack((np.ones(len(cost), dtype=np.int32), counts))
        values.append(np.stack([components(g, counts, cost, delta) for g in groups]))
    result = np.concatenate(values, axis=1)
    assert result.shape == (4, p.DRAWS + 1, 5)
    return result, p.digest(draws.tobytes())


def describe(x):
    return np.column_stack((x[0], np.quantile(x[1:], [.025, .975], axis=0).T)).tolist()


def recover(fetch):
    """Verify the same publication before reading the verified raw bytes."""
    raw = Path(p.PRIOR).read_bytes()
    assert p.digest(raw) == p.PIN
    source = json.loads(raw)
    assert json.loads(fetch('done.json')) == {'receipt': source['receipt']}
    assert p.digest(fetch('receipt.json')) == source['receipt']
    reports = {}
    for name, (_, _, seed) in p.SOURCES.items():
        table = p.checked(fetch(name + '.npz'), name, source)
        result, sha = replay(table, seed)
        delta = table[2] - table[1]
        signs = np.where(abs(delta) > 1e-9, np.sign(delta), 0.)
        near = np.logical_and(delta != 0., signs == 0)
        safe = (signs <= 0).all(axis=1) & (signs < 0).any(axis=1)
        reports[name] = dict(
            draws=sha, tiny=near.sum(axis=0).tolist(), safe_at_tol=int(safe.sum()),
            sae_at_tol=int((signs[:, 0] < 0).sum()), orders={
                k: dict(share_volume_selection=describe(y),
                        combined=describe(y[:, 1:3] + y[:, 3:]))
                for k, y in zip(p.NAMES, result, strict=True)
            },
        )
    return reports


class TestSeparation(unittest.TestCase):
    def test_constant_effect_only_volume(self):
        # Switching a cheap item first raises activation under equal spend.
        x = components(np.array([1, 0]), np.ones((1, 2)), np.array([1, 3]),
                       np.array([[-.4, .2], [-.4, .2]]))
        np.testing.assert_allclose(x[0], [.625, -.05, .025, 0., 0.], atol=1e-14)

    def test_crossover_only_selection(self):
        x = components(np.array([0, 1]), np.ones((1, 2)), np.array([1, 1]),
                       np.array([[-.4, .2], [.4, -.2]]))
        np.testing.assert_allclose(x[0], [.5, 0., 0., .1, -.05], atol=1e-14)

    def test_missing_groups_and_ties(self):
        counts = np.array([[2, 0, 0, 1], [1, 2, 1, 1], [0, 1, 2, 0]])
        cost = np.array([10, 1, 0, 6])
        g = np.array([1, 0, 2, 1])
        delta = np.array([[.1, .3], [-.1, .2], [0., 0.], [.3, -.5]])
        expected = p.integrate(p.ranks(g, cost), cost, delta, counts)
        got = components(g, counts, cost, delta)
        np.testing.assert_allclose(got[:, 1:3] + got[:, 3:], expected[:, 0], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
