"""L4.21 post hoc: change traffic evidence, then spender ranking, not the head."""

from pathlib import Path
import sys

import numpy as np

from l4_kp_eval import measure
from l4_ladder import load
from l4_prior_audit import interval
from l4_prior_bank import walk
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, SEEDS, inputs, panel, replay
from l4_swap_fit import FOLDS
from l4_swap_joint import protection, replace, subset
from l4_transfer import frames, net, useful
from l4_transfer_lock import allocate, contact


def alternatives(work, step, prediction, observed):
    pool = np.ones(len(step), bool)
    local, full, _, _ = allocate(work, step, prediction, pool,
                                  np.random.default_rng(421))
    # Keep the exact same funding moves. Only the source-positive spenders
    # can now enter the additional tranche. Never use target observations.
    free = step.sum(1) <= 0
    utility = np.where(free, prediction, observed)
    allowed = free | (observed > EPS)
    ref, ranked, _, _ = allocate(work, step, utility, allowed,
                                 np.random.default_rng(421))
    check(np.array_equal(local, ref), 'Different funding batch')
    return dict(local=local, traffic=full, observed=ranked)


def evaluate(t, seed, unit, batch, i, source, target, moves, prediction):
    work, steps, _ = contact(t, seed, unit, [batch[i][1]], moves)
    check(np.array_equal(steps.sum(1), source['visits'][moves]), 'Wrong frame')
    witness = np.where(useful(source)[moves], net(source)[moves], 0.)
    choices = alternatives(work, steps, prediction, witness)
    rows, q = batch[1-i]
    slots = t[f'S{seed}']
    scores, baseline = replay(q, t, seed, unit, slots)
    stats, family = {}, {}
    for arm, select in choices.items():
        chosen = subset(moves, select)
        dst, cost = replay(q, t, seed, unit, replace(slots, chosen))
        if arm == 'local':
            start, visits = dst, cost
        added = subset(moves, select & ~choices['local'])
        delta = measure(dst, rows) - measure(start, rows)
        family[arm] = delta[:, 0].reshape(-1, 2).mean(1)
        check((cost-visits).sum() == target['visits'][added].sum(), 'Increment')
        stats[arm] = dict(added=len(added[0]), useful=int(useful(target)[added].sum()),
                          price=int((cost-visits).sum()), more=int(
                              (target['visits'][added] > 0).sum()),
                          relative_S=int((cost-baseline).sum()),
                          lost_from_S=protection(rows, scores, dst)['loss'],
                          **protection(rows, start, dst))
    return stats, family


def main(out, name, pin):
    _, log = verified(name, pin)
    locked, _ = walk(*log['source'], 'j74')
    src, meta = walk(*log['source'], 'j71')
    t, unit, bank, latest = inputs(*meta['source'])
    records, data = {}, {}
    for label in FOLDS:
        batch = frames(*panel(bank, latest, label))
        for seed in SEEDS:
            tag = f'{label}{seed}'
            m = [load(src, f'{tag}_{i}') for i in range(2)]
            actions = load(locked, tag)
            for i in (0, 1):
                for arm in ('net', 'packed'):
                    moves = tuple(actions[arm])
                    prediction = actions['value'][moves[0]]
                    record, paired = evaluate(t, seed, unit, batch, i, m[i], m[1-i],
                                              moves, prediction)
                    records[f'{tag}_{i}_{arm}'] = record
                    for k in ('traffic', 'observed'):
                        data.setdefault(f'{arm}_{k}', []).append(paired[k])
            print(tag, flush=True)
    draws = np.random.default_rng(421).integers(96, size=(10000, 96))
    result = {}
    for k, series in data.items():
        blocks = np.array(series).reshape(3, 3, 2, 32)
        result[k] = dict(directions=blocks.mean((0, 1, 3)).tolist(),
                         paired=interval(blocks.mean((1, 2)).ravel(), draws))
    save(out / 'summary.json', dict(source=[name, pin], stats=records, result=result))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
