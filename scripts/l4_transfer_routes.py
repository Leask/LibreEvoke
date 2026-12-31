"""L4.21: audit the necessary positive-query contact behind template transfer."""

from pathlib import Path
import sys

import numpy as np

from l4_prior_bank import walk
from l4_ladder import load
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, SEEDS, inputs, matches, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import choose, subset
from l4_transfer import frames, net, useful
from l4_transfer_matched import controls


def positive_contacts(rows, q, t, seed, moves):
    owner = {}
    for i, row in enumerate(rows):
        for doc in row['positive']:
            check(doc not in owner, 'Ambiguous positive direction')
            owner[doc] = i
    d, k, a = moves
    old = t[f'S{seed}'][d, k]
    query, keys, amp = matches(q, t, seed)
    ids = np.array([owner[j] for j in d], dtype=int)

    def impacts(slot):
        # The positive query is unique for every judged document per frame.
        return query[:, keys[d, slot]].toarray()[ids, np.arange(len(d))] * amp[d, slot]

    return impacts(a), impacts(old)


def classify(source, target, own, safe):
    inc, dec = source
    new, old = target
    check((inc > dec).all(), 'Missing source improvement')
    check(not (safe & (own <= EPS)).any() and not (
        (own > EPS) & (new <= old)).any(), 'Unsupported transfer')
    return dict(moved=len(new), missing=int((new == 0).sum()),
                offset=int(((new > 0) & (new <= old)).sum()),
                no_gain=int(((new > old) & (own <= EPS)).sum()),
                unprotected=int(((own > EPS) & ~safe).sum()),
                safe=int(safe.sum()), identical=int((safe & (new == inc)).sum()))


def audit(batch, t, seed, i, m, moves):
    contacts = [positive_contacts(rows, q, t, seed, moves) for rows, q in batch]
    return classify(contacts[i], contacts[1-i], m['own'][moves], useful(m)[moves])


def main(out, name, pin):
    _, matched = verified(name, pin)
    locked, _ = walk(name, pin, 'j74')
    _, cross = walk(name, pin, 'j72')
    src, meta = walk(name, pin, 'j71')
    t, unit, bank, latest = inputs(*meta['source'])
    rng = np.random.default_rng(4211)
    stats = {}
    for label in FOLDS:
        batch = frames(*panel(bank, latest, label))
        for seed in SEEDS:
            tag = f'{label}{seed}'
            actions = load(locked, tag)
            proposals = tuple(actions['net'])
            m = [load(src, f'{tag}_{i}') for i in range(2)]
            for i in (0, 1):
                key = f'{tag}_{i}'
                groups = controls(t, seed, unit, batch[i][1], m[i], proposals,
                                  actions['value'][proposals[0]], rng)
                paid = subset(proposals, groups['observed'] & ~groups['local'])
                best = choose(net(m[i]), useful(m[i]), m[i]['visits'])
                records = {k: audit(batch, t, seed, i, m[1-i], moves)
                           for k, moves in [('paid', paid), ('best', best)]}
                check(records['paid']['safe'] == matched['stats'][key]['observed']['hit']
                      and records['best']['safe'] == cross['stats'][key]['best']['safe'],
                      'Wrong transferred population')
                stats[key] = records
    save(out / 'summary.json', dict(source=[name, pin], stats=stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
