"""L4.21 retrospective: where were valuable high-work postings lost?"""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_bank import walk
from l4_repair import verified
from l4_run import check, save
from l4_swap import SEEDS, inputs, legal, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import subset
from l4_transfer import net, useful
from l4_transfer_eval import difference


def breakdown(m, moves, prices, owners):
    actual = m['visits'][moves]
    fit = prices[moves[0]]
    good = useful(m)[moves]
    result = dict(
        size=len(fit), fit_docs=int(owners[0][moves[0]].sum()),
        held_docs=int(owners[1][moves[0]].sum()),
        spent=int((actual > 0).sum()), higher=int((fit > 0).sum()),
        overlap=int(((fit > 0) & (actual > 0)).sum()),
        gain=int(good.sum()), costly=int((good & (actual > 0)).sum()),
        expected=int((good & (fit > 0)).sum()),
        predicted=int((good & (fit > 0) & (actual > 0)).sum()),
        credit=float(net(m)[moves][good].sum()))
    return result


def stage(m, t, seed, owners, saved, actions):
    mask = legal(t[str(seed)], t[f'S{seed}'])
    good = useful(m) & mask
    slate = np.zeros_like(mask)
    slate[mask] = saved['slate']
    out = {}
    for k, pool in [('all', mask), ('slate', slate)]:
        selected = good & pool
        out[k] = dict(
            size=int(pool.sum()), gain=int(selected.any((1, 2)).sum()),
            costly=int((selected & (m['visits'] > 0)).any((1, 2)).sum()),
            credit=float(np.where(selected, net(m), 0.).max((1, 2)).sum()))
    groups = {k: tuple(actions[k]) for k in
              ('forced', 'net', 'packed', 'global', 'policy')}
    price = actions['price']
    groups['paid'] = difference(tuple(actions['local']), groups['global'], price)
    groups['active'] = difference(tuple(actions['locked_local']), groups['policy'], price)
    groups['offered'] = subset(groups['packed'], price[groups['packed'][0]] > 0)
    for k, moves in groups.items():
        out[k] = breakdown(m, moves, price, owners)
    return out


def main(out, name, pin):
    _, prior = verified(name, pin)
    locked, log = verified(*prior['source'])
    fit, _ = verified(*log['source'])
    src, meta = walk(name, pin, 'j62')
    t, _, bank, latest = inputs(*meta['source'])
    owned = {}
    for label in 'fabc':
        rows, _ = panel(bank, latest, label)
        ids = [i for row in rows for i in row['positive']]
        owned[label] = np.isin(np.arange(len(t['keys'])), ids)
    stats = {}
    for held, (labels, _) in FOLDS.items():
        seen = owned[labels[0]] | owned[labels[1]]
        check(not (seen & owned[held]).any(), 'Shared judgment')
        for seed in SEEDS:
            tag = f'{held}{seed}'
            stats[tag] = stage(load(src, tag), t, seed, (seen, owned[held]),
                               load(fit, tag), load(locked, tag))
            check(stats[tag]['active']['size'] ==
                  prior['stats'][tag]['policy']['paid']['count'], 'Count mismatch')
    save(out / 'summary.json', dict(source=[name, pin], stats=stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
