"""L4.20: lock every document action before held-family readout."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, SEEDS, inputs, legal, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import joint, subset


ARMS = ('forced', 'random', 'positive', 'sparse', 'eligible', 'control', 'policy')


def admissible(r):
    return (r['gain'] > EPS and not r['loss'] and not r['exits'] and
            r['extra'] <= 0 and r['work']['p95'] <= r['prior_work']['p95'])


def decisions(model, mask, rng):
    scores = model['score']
    moves = np.arange(len(scores)), model['drop'], model['add']
    check(mask[moves].all() and np.isfinite(scores).all(), 'Invalid proposal')
    positive = scores > 0
    check(not ((model['control'] & ~model['eligible']) |
               (model['eligible'] & ~positive)).any(), 'Invalid subset')
    # Argmax of iid continuous noise is uniform among legal actions.
    x = np.where(mask, rng.random(mask.shape), -1).reshape(len(scores), -1)
    k, a = np.divmod(x.argmax(1), mask.shape[-1])
    sparse = np.argsort(-scores, kind='stable')[:len(scores)//100]
    return dict(forced=moves, random=subset((moves[0], k, a), positive),
                positive=subset(moves, positive), sparse=subset(moves, sparse),
                eligible=subset(moves, model['eligible']),
                control=subset(moves, model['control']))


def lock(out, fit, src, t, unit, bank, latest, held, seed):
    key = f'{held}{seed}'
    _, cal = FOLDS[held]
    rows, q = panel(bank, latest, cal)
    model = load(fit, key)
    choices = decisions(model, legal(t[str(seed)], t[f'S{seed}']),
                        np.random.default_rng(seed + ord(held)))
    m = load(src, f'{cal}{seed}')
    history, best, selected = {}, 0., None
    control = choices['control']
    choices['policy'] = subset(control, slice(0, 0))
    for threshold in (8, 4, 2, 1):
        take = model['score'][control[0]] > np.log(threshold)
        moves = subset(control, take)
        record, _ = joint(rows, q, t, seed, unit, m, moves)
        history[str(threshold)] = record
        if admissible(record) and record['gain'] > best + EPS:
            choices['policy'] = moves
            best, selected = record['gain'], threshold
    np.savez(out / f'{key}.npz', **{k: np.stack(v) for k, v in choices.items()})
    return dict(calibration=cal, chosen=selected, moved=len(choices['policy'][0]),
                trials=history)


def main(out, name, pin):
    fit, info = verified(name, pin)
    _, oracle = verified(*info['source'])
    src, meta = verified(*oracle['source'])
    t, unit, bank, latest = inputs(*meta['source'])
    results = {f'{h}{s}': lock(out, fit, src, t, unit, bank, latest, h, s)
               for h in FOLDS for s in SEEDS}
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
