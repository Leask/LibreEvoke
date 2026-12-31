"""L4.20 post hoc: separate choosing the document from choosing its swap."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_audit import interval
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, ROLES, SEEDS, inputs, legal, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import guard, joint, subset
from l4_swap_verify import displacement


ARMS = ('forced', 'positive', 'eligible', 'control', 'policy')


def by_prior(t, seed):
    mask = legal(t[str(seed)], t[f'S{seed}'])
    scores = np.full(mask.shape, -np.inf)
    scores[mask] = displacement(t, seed, mask)
    k, a = np.divmod(scores.reshape(len(mask), -1).argmax(1), mask.shape[-1])
    moves = np.arange(len(mask)), k, a
    check(mask[moves].all(), 'Prior has no valid alternative')
    return moves


def decompose(m, picked, prior, all_proposals):
    net = sum(m[k] for k in ROLES)
    useful = guard(m) & (net > EPS)
    bad = ((net < -EPS) | (m['own'] < -EPS) | (m['loss'] > 0)
           | (m['exits'] > 0))
    docs, k, a = picked
    alt = subset(prior, docs)
    fraction = len(docs) / len(net)
    return dict(
        identical=int(((k == alt[1]) & (a == alt[2])).sum()),
        shared=int((useful[picked] & useful[alt]).sum()),
        prior_hit=int(useful[alt].sum()), prior_harm=int(bad[alt].sum()),
        null_hit=float(useful[all_proposals].sum() * fraction),
        null_harm=float(bad[all_proposals].sum() * fraction),
        null_net=float(net[all_proposals].sum() * fraction))


def main(out, name, pin):
    _, verify = verified(name, pin)
    _, last = verified(*verify['source'])
    raw, audit = verified(*last['source'])
    locked, log = verified(*audit['source'])
    _, info = verified(*log['source'])
    _, oracle = verified(*info['source'])
    src, meta = verified(*oracle['source'])
    t, unit, bank, latest = inputs(*meta['source'])
    learned = load(raw, 'paired')
    stats, data = {}, {k: [] for k in ARMS}
    for label in FOLDS:
        rows, q = panel(bank, latest, label)
        for seed in SEEDS:
            tag = f'{label}{seed}'
            m = load(src, tag)
            actions = load(locked, tag)
            prior = by_prior(t, seed)
            stats[tag] = {}
            for arm in ARMS:
                picked = tuple(actions[arm])
                alt = subset(prior, picked[0])
                parts = decompose(m, picked, prior, tuple(actions['forced']))
                result, family = joint(rows, q, t, seed, unit, m, alt)
                stats[tag][arm] = dict(parts=parts, result=result)
                data[arm].append(family[1])
            print(tag, flush=True)
    draws = np.random.default_rng(420).integers(96, size=(10000, 96))
    paired, prior_values = {}, {}
    for arm in ARMS:
        value = np.array(data[arm]).reshape(3, 3, 32, 2).mean(1).reshape(96, 2)
        prior_values[arm] = value
        paired[arm] = interval((learned[arm] - value)[:, 0], draws)
    np.savez(out / 'matched.npz', **prior_values)
    save(out / 'summary.json', dict(source=[name, pin], stats=stats, paired=paired))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
