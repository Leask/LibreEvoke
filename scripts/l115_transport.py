"""Post-hoc: compare continuous bounds at identical transport caps."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l115_bounds import relax
from l115_repeats import RUN
from l115_score import verified


def transport(q, x):
    """At most the largest mass any one pair can transfer per query."""
    caps = q * .25
    amount = np.partition(caps, -2, axis=1)[:, -2, None]

    def receive(value):
        order = np.argsort(-value, axis=1)
        capacity = np.take_along_axis(caps, order, 1)
        before = capacity.cumsum(1) - capacity
        take = np.clip(amount - before, 0., capacity)
        return (take * np.take_along_axis(value, order, 1)).sum(1)

    # The two tails fit inside total capacity. If a coordinate occurs
    # in both, cancelling its common mass leaves the objective unchanged.
    return receive(x) + receive(-x)


def main():
    path = RUN / 'transport.json'
    check(not path.exists(), 'Existing transport bound')
    f = verified()
    previous = json.loads((RUN / 'geometry.json').read_text())
    check(digest(Path(__file__).with_name('l115_bounds.py')) == previous['code'], 'Bound code')
    q = f['q'][f['row']]
    x = f['x'] / q
    one, full, _ = relax(q, x)
    limited = transport(q, x)
    check((one <= limited + 1.e-12).all() and (limited <= full + 1.e-12).all(), 'Budget')
    gap = np.einsum('ij,ij->i', x, q) + f['alpha'] * f['lex'].ravel()
    base = (gap > 0.).reshape(-1, 2).all(1)
    _, inv, n = np.unique(f['g'], return_inverse=True, return_counts=True)
    result = {}
    for key, delta in [('one', one), ('limited', limited), ('balanced', full)]:
        ok = (gap + delta > 0.).reshape(-1, 2).all(1) & ~base
        gain = (np.bincount(inv, weights=ok) / n).mean()
        result[key] = dict(extra=int(ok.sum()), gain=float(gain))
        if key != 'limited':
            check(result[key]['extra'] == previous['bounds'][key]['extra'], 'Control drift')
    bind(path, dict(code=digest(Path(__file__)), geometry=digest(RUN / 'geometry.json'), bounds=result))
    print(result)


if __name__ == '__main__':
    main()
