"""L4.21 post hoc: exact source-price and count controls for paid edits."""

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
from l4_switch import cost
from l4_transfer import frames, net, useful
from l4_transfer_lock import contact
from l4_transfer_prices import alternatives


def proxy(base, changed, docs):
    """Isolated change of own top-ten discount without a relevance label."""
    result = np.zeros(len(docs))
    for s, y in zip(base, changed, strict=True):
        # Top 11 contains at least the top ten remaining after removing d.
        best = np.argsort(-s, kind='stable')[:11]

        def discount(z):
            before = (s[best] > z[:, None]) | (
                (s[best] == z[:, None]) & (best < docs[:, None]))
            rank = 1 + (before & (best != docs[:, None])).sum(1)
            return np.where(rank <= 10, 1./np.log2(1 + rank), 0.)

        result += discount(y[docs]) - discount(s[docs])
    return result


def match(work, steps, local, witness, order):
    """Constrained greedy exchange; preserve a feasible payer set throughout."""
    current = witness & ~local
    open_slots = current.copy()
    prices = steps.sum(1)
    state = work + steps[witness].sum(0)
    limit = cost(work)['p95']
    rank = np.argsort(order)
    for i in order:
        if not open_slots.any():
            break
        if current[i]:
            open_slots[i] = False
            continue
        if prices[i] <= 0:
            continue
        same = np.flatnonzero(open_slots & (prices == prices[i]))
        for j in same[np.argsort(-rank[same])]:
            alt = state + steps[i] - steps[j]
            if cost(alt)['p95'] <= limit:
                current[j] = open_slots[j] = False
                current[i] = True
                state = alt
                break
    check(np.array_equal(np.sort(prices[current]), np.sort(prices[witness & ~local]))
          and cost(state)['p95'] <= limit and state.sum() <= work.sum(),
          'Inconsistent spend')
    return local | current


def controls(t, seed, unit, q, source, moves, value, rng):
    work, step, _ = contact(t, seed, unit, [q], moves)
    witness = np.where(useful(source)[moves], net(source)[moves], 0.)
    plans = alternatives(work, step, value, witness)
    local, observed = plans['local'], plans['observed']
    slots = t[f'S{seed}']
    src, _ = replay(q, t, seed, unit, slots)
    changed, _ = replay(q, t, seed, unit, replace(slots, moves))
    rank = proxy(src, changed, moves[0])
    orders = dict(model=np.argsort(-value, kind='stable'),
                  random=rng.permutation(len(value)),
                  proxy=np.lexsort((-value, -rank)))
    variants = {k: match(work, step, local, observed, order)
                for k, order in orders.items()}
    return dict(local=local, observed=observed, **variants)


def score(rows, q, t, seed, unit, target, moves, groups):
    values, stats = {}, {}
    for k, mask in groups.items():
        alt = replace(t[f'S{seed}'], subset(moves, mask))
        dst, visits = replay(q, t, seed, unit, alt)
        if k == 'local':
            start, cost0 = dst, visits
            ref = measure(start, rows)[:, 0]
            continue
        change = measure(dst, rows)[:, 0] - ref
        values[k] = change.reshape(-1, 2).mean(1)
        pay = mask & ~groups['local']
        add = subset(moves, pay)
        stats[k] = dict(count=int(pay.sum()), shared=int((pay & groups['observed']).sum()),
                        hit=int(useful(target)[add].sum()), extra=int((visits-cost0).sum()),
                        **protection(rows, start, dst))
    return values, stats


def main(out, name, pin):
    _, ref = verified(name, pin)
    locked, _ = walk(name, pin, 'j74')
    src, meta = walk(name, pin, 'j71')
    t, unit, bank, latest = inputs(*meta['source'])
    rng = np.random.default_rng(4211)
    stats, data = {}, {}
    for label in FOLDS:
        batch = frames(*panel(bank, latest, label))
        for seed in SEEDS:
            tag = f'{label}{seed}'
            plans = load(locked, tag)
            moves = tuple(plans['net'])
            value = plans['value'][moves[0]]
            m = [load(src, f'{tag}_{i}') for i in range(2)]
            for i in (0, 1):
                groups = controls(t, seed, unit, batch[i][1], m[i], moves, value, rng)
                values, stats[f'{tag}_{i}'] = score(
                    *batch[1-i], t, seed, unit, m[1-i], moves, groups)
                for k, v in values.items():
                    data.setdefault(k, []).append(v)
            print(tag, flush=True)
    draws = np.random.default_rng(421).integers(96, size=(10000, 96))
    paired = {k: np.array(v).reshape(3, 3, 2, 32).mean((1, 2)).ravel()
              for k, v in data.items()}
    result = {k: dict(delta=interval(v, draws),
                      gap=interval(paired['observed']-v, draws))
              for k, v in paired.items()}
    check(abs(result['observed']['delta'][0] -
              ref['result']['net_observed']['paired'][0]) <= EPS, 'Witness drift')
    np.savez(out / 'paired.npz', **paired)
    save(out / 'summary.json', dict(source=[name, pin], stats=stats, result=result))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
