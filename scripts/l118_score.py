"""B-only dual sign evaluation and exact matched controls."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import aggregate, read
from l116_moves import geometry
from l117_null import expected, strata
from l117_steps import validate
from l118_run import BLOCKS, SEEDS, config
from l118_sign import STATES


def verified():
    sel = receipt('selection')
    check(config() == receipt('lock') and sel['lock'] == digest(OUT / 'lock.json'), 'Lock drift')
    for name, sha in sel['files'].items():
        check(digest(OUT / name) == sha, 'Action drift')
    f = read(OUT / 'fixed.npz')
    f['cap'] = geometry(f['q'])[0]
    f['grid'] = np.exp2(np.floor(np.log2(1.25 * f['q'].max(1))) - 10)
    return f


def responses(f, d):
    ix = d['ix']
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    q = f['q']
    x = f['x'][where] / q[row]
    lex = f['alpha'] * f['lex'][ix].ravel()
    base = np.einsum('ij,ij->i', x, q[row]) + lex
    ref = (f['sem'][ix] + f['alpha'] * f['lex'][ix]).ravel()
    check(np.array_equal(base > 0., ref > 0.) and np.allclose(base, ref, atol=2.e-6), 'Drift')
    check((row[::2] != row[1::2]).all(), 'Self reversal')

    def table(prefix):
        up, down = d[prefix + 'up'], d[prefix + 'down']
        mass = d['mass']
        validate(q, f['cap'], f['grid'], (up, down, mass))
        hits = [base > 0.]
        for direction in (1., -1.):
            w = q.copy()
            i = np.arange(len(q))
            w[i, up] += direction * mass
            w[i, down] -= direction * mass
            check(np.array_equal(w, w.astype('f2')), 'FP16 drift')
            hits.append(np.einsum('ij,ij->i', w[row], x) + lex > 0.)
        return np.column_stack(hits)

    return row, table(''), table('alt_')


def dual(side):
    return side.reshape(-1, 2).prod(1).astype(float)


def policies(d):
    eligible = d['state'] >= 2
    direction, value = d['pred'].transpose(2, 1, 0)
    signs = (1 + (direction < 0.)) * eligible
    fit, blind, alt, shuffle = signs
    u, v = d['evidence'][:, 2:].T
    vote = eligible * (1 + (u < v))
    active = eligible & (value[0] + abs(direction[0]) > 0.)
    return dict(frozen=0 * fit, original=1 * eligible, opposite=2 * eligible, fit=fit,
                flip=(3 - fit) * eligible, blind=blind, alt=alt, shuffle=shuffle,
                vote=vote, rule=vote * (d['state'] == 7), gate=fit * active,
                gate_original=1 * active, gate_flip=(3 - fit) * active)


def replay(f, d):
    row, hits, alt = responses(f, d)
    state, mass = d['state'], d['mass']
    ix = d['ix']
    policy = policies(d)
    eligible = state >= 2
    active = policy['gate'] > 0
    check(np.array_equal(eligible, (mass > 0.) & (d['evidence'][:, 0] > 0)), 'Eligibility')
    result = dict(group=f['g'][ix], ix=ix)
    counts = dict(states=np.bincount(state[row], minlength=len(STATES)),
                  eligible=eligible[row].sum(), alternatives=(eligible & d['available'])[row].sum(),
                  active=active[row].sum(), size=mass[row][eligible[row]].sum(),
                  reversed=(policy['fit'][row] == 2).sum(),
                  train0=d['train'][0], train_all=(eligible & (d['target'][:, 1] > 0)).sum())
    for name, step in policy.items():
        table = alt if name == 'alt' else hits
        chosen = table[np.arange(len(row)), step[row]]
        result[name] = dual(chosen)
        if name in ('fit', 'original', 'alt', 'blind', 'shuffle', 'vote'):
            sensitive = eligible[row] & (table[:, 1] != table[:, 2])
            counts[name + '_events'] = sensitive.sum()
            counts[name + '_correct'] = chosen[sensitive].sum()
    for name, table in [('selected', hits), ('random', alt)]:
        option = np.where(eligible[row, None], table[:, 1:].mean(1, keepdims=True),
                          table[:, :1]).ravel()
        result[name + '_fair'] = dual(option)
        result[name + '_bound'] = dual(np.where(eligible[row], table.any(1), table[:, 0]))
    for label, arm, keep in [('matched', 'fit', eligible),
                             ('gate_null', 'gate', eligible), ('gate_sign', 'gate', active),
                             ('rule_null', 'rule', eligible), ('rule_sign', 'rule', state == 7)]:
        code = strata(row, mass, keep)
        result[label], counts[label + '_mixed'] = expected(hits, row, code, policy[arm])
    for j, name in enumerate(STATES[1:], 1):
        for sign in (1, 2):
            result[name + str(sign)] = dual(np.where(state[row] == j, hits[:, sign], hits[:, 0]))
    return result, counts


def summarize(panel, links):
    tests = [('fit', k) for k in ('frozen', 'original', 'opposite', 'blind', 'alt', 'shuffle',
                                  'vote', 'matched', 'selected_fair', 'flip')]
    tests += [('gate', k) for k in ('frozen', 'gate_null', 'gate_sign', 'gate_original',
                                    'gate_flip', 'fit')]
    tests += [('rule', k) for k in ('frozen', 'rule_null', 'rule_sign')]
    tests += [('selected_bound', 'random_bound'), ('selected_fair', 'random_fair')]
    tests += [(k, 'frozen') for k in ('original', 'opposite', 'vote', 'alt', 'selected_bound')]
    tests += [(name + sign, 'frozen') for name in STATES[1:] for sign in ('1', '2')]
    stats = aggregate(panel, tests, links)
    stats['pooled'] = {k: float(panel[k].sum()) for k in stats['means']}
    stats['flips'] = {k: [float(np.maximum(panel[k] - panel['frozen'], 0.).sum()),
                          float(np.maximum(panel['frozen'] - panel[k], 0.).sum())]
                      for k in stats['means']}
    return stats


def decision(stats):
    comp, pooled = stats['comparisons'], stats['pooled']

    def passed(arm, key):
        w = comp[arm + ':' + key]
        return min(w['ci'][0], w['linked'], w['excluding_largest'], pooled[arm] - pooled[key]) > 0.

    sign = all(passed('fit', k) for k in ('original', 'matched', 'shuffle', 'alt'))
    repeat = sum(r['fit'] > r['original'] for r in stats['repeats']) >= 6
    gate = all(passed('gate', k) for k in ('frozen', 'gate_null', 'gate_sign'))
    size = comp['gate:frozen']['mean'] >= .0025
    stay = True
    for key in ('stay1', 'stay2'):
        w = comp[key + ':frozen']
        stay &= max(w['ci'][1], w['linked'], w['excluding_largest'], pooled[key] - pooled['frozen']) < 0.
    return dict(sign=sign, repeat=repeat, gate=gate, size=size, stay=stay,
                advance=sign and repeat and gate and size)


def main():
    check(not (OUT / 'report.json').exists(), 'Existing report')
    f = verified()
    rows, info = [], []
    for rep in range(len(SEEDS)):
        for k in range(len(BLOCKS)):
            i = rep * len(BLOCKS) + k
            one, count = replay(f, read(OUT / f'sign-{i}.npz'))
            one['split'] = np.full(len(one['ix']), rep * 3)
            rows.append(one)
            info.append(count)
        ix = np.concatenate([v['ix'] for v in rows[-len(BLOCKS):]])
        check(np.array_equal(np.sort(ix), np.arange(14987)), 'Coverage')
    panel = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    exposure = {k: np.sum([v[k] for v in info], axis=0).tolist() for k in info[0]}
    stats = summarize(panel, f['links'])
    checks = decision(stats)
    path = OUT / 'panel.npz'
    check(not path.exists(), 'Existing panel')
    np.savez_compressed(path, **panel)
    bind(OUT / 'report.json', dict(selection=digest(OUT / 'selection.json'), files={path.name: digest(path)},
                                   code=digest(Path(__file__)), stats=stats, checks=checks, exposure=exposure))
    print(checks)


if __name__ == '__main__':
    main()
