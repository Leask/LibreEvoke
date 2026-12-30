"""L4.18 post hoc: replay fixed selector priorities, independent of any gate."""

from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import calibration, support
from l4_axis_fit import SEEDS
from l4_choice import choose, dictionary, features, restore, scores
from l4_decide import ROUTE
from l4_ladder import load
from l4_repair import inputs, verified
from l4_response_fit import enable
from l4_run import check, save
from l4_switch_fresh import documents

LOCK = ('j40', '52a432ac6c3a1f46ce080074356273a9b9e0f24f3466385ac245f2d72343b756')


def order(c, priority):
    return np.argsort(-np.where(c != 0, priority, -np.inf),
                      kind='stable').astype(np.uint8)


@torch.inference_mode()
def main(out, name, pin):
    enable()
    _, info = verified(name, pin)
    routes, routes_info = verified(*info['source'])
    selector, _ = verified(*LOCK)
    docs, d, fit = documents()
    table = load(routes, 'docs')
    idf, unit = calibration('j18', ROUTE)
    y = support(d, idf, 96)
    keys = y['keys']
    check(unit == routes_info['unit'] and
          np.array_equal(keys, table['keys'][:, :96]), 'Prefix mismatch')
    lookup = np.stack([np.searchsorted(a, b)
                       for a, b in zip(d['wide'], keys, strict=True)])
    mag = np.take_along_axis(d['impact'], lookup, axis=1)
    merit = np.sqrt(mag.astype(float)) * idf[keys]
    atoms = dictionary()
    for seed in SEEDS:
        c = table[str(seed)][:, :96]
        values = inputs(d, y, idf, c, 'E')
        full = features(values, atoms, keys, seed, 'J')
        orders = {'S': order(c, merit)}
        for arm in 'GMP':
            key = f'{arm}{seed}'
            net = restore(selector, key, full.shape[-1], seed)
            logits = scores(net, full, c)
            orders[arm] = order(c, logits)
            code = choose(c, logits, np.ones(len(docs), bool))
            if arm == 'G':
                check(np.array_equal(code, table[f'g{seed}']), 'G changed')
            ref = load(selector, f'read{key}')['code']
            mask = ref.any(1)
            check(np.array_equal(code[fit][mask], ref[mask]), 'Stored selection')
        np.savez(out / f'{seed}.npz', **orders)
    save(out / 'summary.json', dict(source=[name, pin], selectors=LOCK))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
