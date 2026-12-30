"""L2.3e: fixed-dose comparisons for five preordered blocks."""

import numpy as np

from l2_fit import panel


def compare(offered, initial, interleaved, first):
    if (set(offered) != {1, 2, 3, 4} or len(initial) != 5 or len(interleaved) != 5
            or not all(len(v) == 5 for v in offered.values())):
        raise ValueError('Incomplete block comparisons')
    base = np.array([p['loss'] for p in initial])
    own = np.array([first] + [offered[i][i]['loss'] for i in range(1, 5)])
    mixed = np.array([p['loss'] for p in interleaved])
    changes = [(p['loss'] / base[j] - 1., p['accuracy'] - initial[j]['accuracy'])
               for i, targets in offered.items() for j, p in enumerate(targets) if i != j]
    if not (np.isfinite([base, own, mixed]).all() and (base > 0).all()
            and np.isfinite(changes).all() and len(changes) == 16):
        raise ValueError('Invalid comparisons')
    cost, acc = np.mean(changes, axis=0).tolist()
    deficit = (mixed - own) / base
    loss = (base - own) / base
    return dict(isolation=loss.tolist(), deficit=deficit.tolist(), foreign_loss=cost,
                foreign_accuracy=acc, own_ok=bool(loss.mean() >= .10),
                interleaving=bool(deficit.mean() >= .01 and (deficit > 0).sum() >= 4),
                conflict=cost >= .005 and acc <= -.002)


def analyze(y, sizes, data, trace):
    if (len(sizes) != 20 or not (sizes > 0).all() or sizes.sum() != len(y)
            or set(data) != {'zero', 'Twenty', 'Shuffle', '1', '2', '3', '4'}
            or any(z.shape != y.shape for z in data.values()) or len(trace) != 200):
        raise ValueError('Unexpected panel')
    ends = np.r_[0, sizes.reshape(5, 4).sum(axis=1).cumsum()]

    def blocks(z):
        results = []
        for j in range(5):
            s = slice(ends[j], ends[j + 1])
            results.append(panel(data['zero'][s], z[s], y[s], sizes[4 * j:4 * j + 4]))
        if any(v['strict_lists'] != 4 for v in results):
            raise ValueError('Expected strict lists')
        return results

    table = {k: blocks(v) for k, v in data.items()}
    if not np.isclose(table['zero'][0]['loss'], np.mean([r[1] for r in trace[:4]]),
                      rtol=0., atol=1.e-6):
        raise ValueError('Different initial loss')
    first = float(np.mean([r[1] for r in trace[40:44]]))
    offered = {i: table[str(i)] for i in range(1, 5)}
    stats = compare(offered, table['zero'], table['Twenty'], first)
    return dict(table=table, first=first, stats=stats)
