"""Explain saved strictly ordered human pair flips, including ties."""

import numpy as np

from l2_metrics import delta


def decompose(b, a, t):
    if (b.ndim != 1 or a.shape != b.shape or t.shape != b.shape or not len(b)
            or not np.isfinite([b, a, t]).all()):
        raise ValueError('Invalid margins')
    r, move = t - b, a - b
    harm = .5 * (np.sign(b) - np.sign(a))
    close = np.abs(b) < np.median(np.abs(b))
    benefit = 2. * r * move - move ** 2
    out = dict(before=np.mean(r ** 2), after=np.mean((a - t) ** 2),
               signal=np.mean(2. * r * move), penalty=np.mean(move ** 2),
               correct_benefit=np.mean(benefit * (t > 0.)), loss=harm.mean())
    for label, part in [('all', np.ones_like(close)), ('close', close)]:
        for state, ok in [('right', t > 0.), ('tie', t == 0.), ('wrong', t < 0.)]:
            mask = part & ok
            for kind, x in [('damage', harm), ('rescue', -harm)]:
                out['_'.join([label, state, kind])] = (np.maximum(x, 0.) * mask).mean()
        out[label + '_net'] = (part * harm).mean()
    return out


def evaluate(data, arm):
    rows = []
    y = data['grade']
    sizes = data['sizes']
    if sizes.sum() != len(y) or not (sizes > 0).all():
        raise ValueError('Ragged input')
    pairs = 0
    for pos, (n, end) in enumerate(zip(sizes, sizes.cumsum(), strict=True)):
        s = slice(end - n, end)
        i, j = np.where(y[s][:, None] > y[s])
        pairs += len(i)
        margins = []
        for k in ('zero', arm, 'teacher_mix'):
            z = data[k + '_local'][s].astype(float)
            margins.append(z[i] - z[j])
        row = decompose(*margins)
        expected = data['zero_strict'][pos] - data[arm + '_strict'][pos]
        if abs(row['loss'] - expected) > 1.e-12 or not np.isfinite(expected):
            raise ValueError('Strict accuracy mismatch')
        rows.append(row)
    return pairs, {k: np.array([row[k] for row in rows]) for k in rows[0]}


def summarize(rows):
    out = {k: float(x.mean()) for k, x in rows.items()}
    for name in ('all', 'close'):
        damage = sum(out[name + '_' + s + '_damage'] for s in ('right', 'tie', 'wrong'))
        rescue = sum(out[name + '_' + s + '_rescue'] for s in ('right', 'tie', 'wrong'))
        if abs(damage - rescue - out[name + '_net']) > 1.e-12:
            raise ValueError('Mass mismatch')
        out[name + '_damage'] = damage
        out[name + '_rescue'] = rescue
        out[name + '_right_share'] = out[name + '_right_damage'] / damage if damage else None
    if (abs(out['all_net'] - out['loss']) > 1.e-12 or
            abs(out['before'] - out['after'] - out['signal'] + out['penalty']) > 1.e-10):
        raise ValueError('Decomposition failed')
    out['error_change'] = delta(rows['after'], rows['before'])
    out['damage_difference'] = delta(rows['all_right_damage'], rows['all_wrong_damage'])
    return out
