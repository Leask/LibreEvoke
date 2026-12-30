"""Audit fixed source priority rules against paired hybrid baselines."""

import numpy as np

from l1_encode import check
from l1216_companions import basis, companions, transfer
from l1217_oddpair import ARMS


def student(bank, ids, w, trained):
    phi = basis(w, companions(ids, bank, False))
    priorities = {k: phi.get('strength' if k == 'curve' else k, phi['full']) @ np.array(trained[k]['beta'])
                  for k in ARMS}
    priorities['strong'] = w
    priorities['rare'] = phi['full'][:, :, 0] - phi['full'][:, :, 1]
    result = {}
    for k, priority in priorities.items():
        result[k] = np.stack([transfer(*r)[0] for r in zip(ids, w, priority, strict=True)])
    result['reverse'] = -result['full']
    budget = abs(result['full']).sum(1)
    for z in result.values():
        check(np.array_equal(abs(z).sum(1), budget) and not z.sum(1).any(), 'Movement')
        check((abs(z) <= .25 * w).all() and np.array_equal(w + z, (w + z).astype('e')), 'FP16')
    return result


def judge(table, loc):
    arms = table['dual']['arms']
    name = loc + '_full'
    main = np.array(arms[name])
    others = {k: v for k, v in arms.items() if not k.startswith(('es_', 'jp_')) or k.startswith(loc + '_')}
    gate = {k: bool((main > np.array(v) + 1.e-12).all()) for k, v in others.items() if k != name}
    for task in ('ordinary', 'agree'):
        score = table[task]['arms']
        gate[task] = all(bool((np.array(score[name][0]) + 1.e-12 >= score[k][0]).all())
                         for k in ('live', 'soft', 'lexical'))
    return gate


def transitions(rows, links, initial, result):
    def win(score):
        return (score[rows[:, ::2]] > score[rows[:, 1::2]]).all(1)

    before, after = win(initial), win(result)
    delta = after.astype(int) - before
    group = links[rows[:, 0]]
    affected = np.unique(group[delta != 0])
    return dict(repaired=int((delta > 0).sum()), lost=int((delta < 0).sum()), links=len(affected))
