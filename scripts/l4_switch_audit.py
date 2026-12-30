"""Post hoc size check. Replay old fit questions only on the locked full index."""

from pathlib import Path
import sys

import numpy as np

from l4_axis_fit import SEEDS
from l4_joint import view
from l4_kp_eval import frozen
from l4_repair import verified
from l4_run import check, save
from l4_switch import inspect, setup, walk
from l4_switch_fresh import diagnose, documents


def remap(rows, seen):
    ix = np.flatnonzero(seen)
    check(not any(row['dev'] for row in rows), 'Expected fit')
    return [dict(row, **{key: ix[row[key]].tolist() for key in ('positive', 'negative')})
            for row in rows]


def exposure(z, seen, scale):
    summary = {}
    for key, group in [('seen', seen), ('unseen', ~seen)]:
        active = z['active'] & group
        summary[key] = dict(total=int(group.sum()), active=int(active.sum()),
                            benefit=int((group & (z['prob'][:, 0] >= .5)).sum()),
                            risk=int((group & (z['prob'][:, 1] >= .5)).sum()),
                            cost=int(round(float(scale * z['charge'][active].sum()))),
                            free=int((active & (z['charge'] == 0)).sum()))
    return summary


def main(out, name, pin):
    locked, info = verified(name, pin)
    _, train = verified(*info['source'])
    src, setup_info = verified(*train['source'])
    original, fit, idf, unit, *_ = setup(*setup_info['source'])
    docs, d, seen = documents()
    check([x for x in docs if x['fit']] == fit, 'Unexpected document order')
    views = [view(docs, d, remap(r, seen), t[0], idf) for r, _, t in original]
    basic = np.stack([sum(frozen(docs, r, data[0], d)[1:]) for r, _, data in views])
    results = {}
    for seed in SEEDS:
        with np.load(locked / f'bank{seed}.npz', allow_pickle=False) as bank:
            z = dict(bank)
        with np.load(src / f'{seed}.npz', allow_pickle=False) as ref:
            z['u'] = ref['u']
            check(np.array_equal(z['code'][seen], ref['code']), 'Changed bank')
        walks = [walk(*v[2][2:4], u, z['code'], unit)
                 for v, u in zip(views, z['u'], strict=True)]
        z['bonus'], z['counts'] = [np.stack(group) for group in zip(*walks, strict=True)]
        z['basic'] = basic
        # No held labels or questions. Keep fit-only activations as a diagnostic.
        masks = dict(F=np.zeros_like(seen), O=z['old'], E=z['active'], fit=z['active'] & seen)
        stats = {k: inspect(views, unit, z, mask)[0] for k, mask in masks.items()}
        meta = train['results'][str(seed)]
        parts = exposure(z, seen, meta['scale'])
        check(sum(v['cost'] for v in parts.values()) == stats['E']['work']['total']
              and stats['fit']['work'] == meta['stats']['E']['work'], 'Price drift')
        diag = diagnose(views, z, unit, seen, np.zeros_like(seen))
        results[str(seed)] = dict(stats=stats, exposure=parts, asked=diag['asked'],
                                  possible=diag['possible'], opened=diag['opened'])
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
