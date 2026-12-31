"""L4.21: spend only previously saved visits; lock decisions before readout."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_bank import walk
from l4_repair import verified
from l4_run import check, save
from l4_swap import SEEDS, inputs, legal, matches, panel, replay
from l4_swap_fit import FOLDS, reserve
from l4_swap_joint import conflicts, joint, subset
from l4_swap_lock import admissible
from l4_switch import cost
from l4_transfer import harmful
from l4_transfer_fit import aggregate


ARMS = ('credit', 'forced', 'net', 'packed', 'local', 'global', 'shuffle',
        'locked_local', 'policy')


def first(mask, scores, slate):
    grid = np.full(mask.shape, -np.inf)
    grid[mask] = np.where(slate, scores, -np.inf)
    best = grid.reshape(len(grid), -1).argmax(1)
    k, a = np.divmod(best, mask.shape[-1])
    moves = np.arange(len(grid)), k, a
    check(np.isfinite(grid[moves]).all(), 'Empty shortlist')
    return moves, grid[moves]


def contact(t, seed, unit, batches, moves):
    slots = t[f'S{seed}']
    d, k, a = moves
    old = slots[d, k]
    work, steps, touch = [], [], []
    for q in batches:
        _, visits = replay(q, t, seed, unit, slots)
        work.append(visits)
        query, keys, _ = matches(q, t, seed)
        diff = query[:, keys[d, a]].sign() - query[:, keys[d, old]].sign()
        steps.append(diff.toarray().T.astype(np.int32))
        touch.append(conflicts(q, t, seed, moves))
    return np.concatenate(work), np.hstack(steps), np.hstack(touch)


def allocate(work, step, utility, pool, rng):
    """Preserve the local batch exactly. No speculative borrowing."""
    baseline = cost(work)
    prices = step.sum(1)

    def admit(ids, start, limit):
        selected = np.zeros(len(pool), bool)
        state = start.copy()
        count = 0
        for i in ids:
            if count == limit:
                break
            alt = state + step[i]
            if alt.sum() > baseline['total'] or cost(alt)['p95'] > baseline['p95']:
                continue
            check(alt.min() >= 0 and utility[i] > 0, 'Invalid allocation')
            state = alt
            selected[i] = True
            count += 1
        return selected, state

    free = np.flatnonzero(pool & (prices <= 0))
    local, current = admit(free[np.argsort(-utility[free], kind='stable')],
                           work, len(free))
    dear = np.flatnonzero(pool & (prices > 0))
    order = np.argsort(-utility[dear] / prices[dear], kind='stable')
    add, final = admit(dear[order], current, len(dear))
    count = int(add.sum())
    shuffled = add
    feasible = False
    if count and count < len(dear):
        for _ in range(32):
            draw, _ = admit(rng.permutation(dear), current, count)
            if draw.sum() == count:
                shuffled, feasible = draw, True
                break
    info = dict(free=len(free), local=int(local.sum()), offered=len(dear),
                paid=count, saved=int(work.sum()-current.sum()),
                spent=int(final.sum()-current.sum()), random_feasible=feasible,
                different=int((shuffled & ~add).sum()),
                initial=baseline, final=cost(final))
    return local, local | add, local | shuffled, info


def lock(out, t, unit, bank, latest, fit, src, previous, held, seed):
    tag = f'{held}{seed}'
    labels, cal = FOLDS[held]
    saved = load(fit, tag)
    mask = legal(t[str(seed)], t[f'S{seed}'])
    gain, risk = saved['credit'], saved['risk']
    credit, _ = first(mask, gain, saved['slate'])
    chosen, value = first(mask, gain-risk, saved['slate'])
    ratio = np.zeros(mask.shape)
    ratio[mask] = gain/risk
    odds = ratio[chosen]
    parts = aggregate(src, labels, seed)
    qs = [panel(bank, latest, label)[1] for label in labels]
    work, step, hot = contact(t, seed, unit, qs, chosen)
    check(np.array_equal(step.sum(1), sum(m['visits'][chosen] for m in parts)),
          'Fit visit accounting')
    safe = ~(harmful(parts[0])[chosen] | harmful(parts[1])[chosen])
    signed = t['keys'] + 32768 * (t[str(seed)] < 0)
    records = dict(credit=credit, forced=chosen, net=subset(chosen, value > 0))
    rows, q = panel(bank, latest, cal)
    labels_cal = load(previous, f'{cal}{seed}')
    table, picked, best = {}, None, 0.
    empty = subset(chosen, slice(0, 0))
    records['policy'] = records['locked_local'] = empty
    for threshold in (8, 4, 2, 1):
        ix = np.flatnonzero(safe & (odds > threshold) & (value > 0))
        pool = np.zeros(len(mask), bool)
        pool[ix] = reserve(signed, t[f'S{seed}'], subset(chosen, ix),
                           hot[ix], value[ix])
        rng = np.random.default_rng(421 + seed + ord(held) + threshold)
        local, full, random, detail = allocate(work, step, value, pool, rng)
        candidates = subset(chosen, full)
        audit, _ = joint(rows, q, t, seed, unit, labels_cal, candidates)
        table[str(threshold)] = dict(fit=detail, calibration=audit)
        if threshold == 1:
            records.update(packed=subset(chosen, pool), local=subset(chosen, local),
                           shuffle=subset(chosen, random))
            records['global'] = candidates
        if admissible(audit) and audit['gain'] > best + 1e-12:
            best, picked = audit['gain'], threshold
            records['policy'] = candidates
            records['locked_local'] = subset(chosen, local)
    np.savez(out / f'{tag}.npz', price=step.sum(1), value=value,
             **{a: np.stack(records[a]) for a in ARMS})
    print(tag, picked, table['1']['fit'], flush=True)
    return dict(chosen=picked, trials=table)


def main(out, name, pin):
    fit, log = verified(name, pin)
    _, cross = verified(*log['source'])
    src, meta = verified(*cross['source'])
    previous, _ = walk(*meta['source'], 'j62')
    t, unit, bank, latest = inputs(*meta['source'])
    results = {f'{h}{s}': lock(out, t, unit, bank, latest, fit, src, previous, h, s)
               for h in FOLDS for s in SEEDS}
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
