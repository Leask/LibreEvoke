"""Post-fit check: KKT at zero and scale sensitivity, not a new fit."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import margins, prepare
from l124_lexical import REG, dataset, objective
from l124_run import config, features

PARENT = '98e2b8453f9625f91aa383650543f7887bd7cada0be2e17d3458949215efb1b7'


def diagnose(db, x, hold):
    panels = []
    for name in ('dual', 'ordinary'):
        idx = db[name]
        block = db['block'][idx[:, 0]]
        group = db['group'][idx[:, 0]]
        m = np.stack([margins(v, idx) for v in x[:, :3].T], axis=2)
        panels.append(dataset(m, group, block != hold))
    zero = np.zeros(2)
    loss, grad = objective(zero, panels)
    fd = [(objective(step, panels)[0] - loss) / 1.e-6 for step in np.eye(2) * 1.e-6]
    check(np.allclose(grad, fd, atol=1.e-6), 'Real gradient mismatch')
    # Score rescaling preserves strict wins, but not the surrogate.
    scaled = [(m * .5, w) for m, w in panels]
    half = objective(zero, scaled)[0]
    matched = [(m.copy(), w) for m, w in panels]
    for m, w in matched:
        m[:, :, 1:] -= m[:, :, :1]
    mix = objective(zero, matched)[1]
    return dict(loss=loss, half=half, gradient=grad.tolist(), finite=fd,
                matched=mix.tolist(), semantic=float(grad[0] - mix[0]),
                unregularized=(grad + 2. * REG).tolist())


if __name__ == '__main__':
    check(config() == receipt('lock') and digest(OUT / 'fit.json') == PARENT, 'Source drift')
    db = prepare()
    x = features(db)
    rows = [diagnose(db, x, i) for i in range(5)]
    for row in rows:
        print(row)
    bind(OUT / 'gradient.json', dict(rows=rows, parent=PARENT, source=digest(Path(__file__))))
