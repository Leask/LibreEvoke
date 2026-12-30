"""L4.17: freeze G everywhere, attribute gate effects and bound safe repairs."""

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from l4_abstain import read, split
from l4_axis import calibration, panel
from l4_axis_fit import SEEDS
from l4_choice import DOCS, K, choose, dictionary, features, restore, scores
from l4_choice_eval import losses
from l4_decide import ROUTE
from l4_joint import evaluate, requirements, view
from l4_kp_eval import frozen
from l4_repair import inputs, verified
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest
from l4_witness import PAD


def tail(n):
    return n // 20


def cost(work):
    w = np.asarray(work)
    return dict(total=int(w.sum()), mean=float(w.mean()),
                p95=int(np.sort(w)[-1 - tail(len(w))]), peak=int(w.max()))


def freeze(seed, selector, gate, cutoff, values, keys, c, atoms):
    doc = restore(gate, f'gate{seed}', values.shape[-1], seed)
    priority = scores(doc, values, c, True)
    full = features(values, atoms, keys, seed, 'J')
    net = restore(selector, f'G{seed}', full.shape[-1], seed)
    logits = scores(net, full, c)
    codes = choose(c, logits, np.ones(len(c), bool))
    reverse = np.arange(len(c) - 1, -1, -3)
    check(np.array_equal(scores(net, full[reverse], c[reverse]), logits[reverse])
          and np.array_equal(scores(doc, values[reverse], c[reverse], True), priority[reverse]),
          'Frozen output depends on batch')
    return dict(code=codes, logits=logits, priority=priority, old=priority >= cutoff, c=c)


def walk(x, y, u, code, unit):
    bonus, work, size = read(x, y, u, code, unit)
    counts = (split(x, u).sign() @ split(y, code).sign().T).toarray().astype(np.int32)
    check(np.array_equal(counts.sum(1), work) and size == len(code) * K, 'Work attribution')
    return bonus, counts


def row_effect(scores_, base, pos, neg, unit):
    """Vectorized variants of one request; same canonical ID tie break as ranks."""
    a = scores_[..., pos]
    b = scores_[..., neg]
    high = (a[..., None] > b[..., None, :])
    lost = (base[pos, None] > base[neg]) & ~high
    repair = ((base[pos] <= base[neg].max())
              & (a - b.max(-1, keepdims=True) >= (PAD - 1e-5) * unit))
    smaller = np.arange(len(base)) < np.array(pos)[:, None]
    row = scores_[..., None, :]
    rank = 1 + ((row > a[..., None]) | ((row == a[..., None]) & smaller)).sum(-1)
    ideal = np.sum(1 / np.log2(2 + np.arange(min(10, len(pos)))))
    d10 = np.sum((rank <= 10) / np.log2(1 + rank), axis=-1) / ideal
    r100 = (rank <= 100).mean(-1)
    return repair, lost.sum((-2, -1)), d10, r100


def toggles(rows, bases, bonus, background, unit):
    """Compare ON with OFF for each document, keeping every rival fixed."""
    n = len(background)
    current = bases + bonus * background
    result = np.zeros((n, 9))
    for i, row in enumerate(rows):
        ids = np.flatnonzero(bonus[:, i].any(0))
        if i % 3 == 2 or not len(ids):
            continue
        pos, neg = row['positive'], row['negative']
        variants = []
        for j in range(2):
            both = np.broadcast_to(current[j, i], (2, len(ids), n)).copy()
            both[0, np.arange(len(ids)), ids] = bases[j, i, ids]
            both[1, np.arange(len(ids)), ids] = bases[j, i, ids] + bonus[j, i, ids]
            fixed, pairs, d10, r100 = row_effect(both, bases[j, i], pos, neg, unit)
            variants.append(fixed)
            result[ids, 2] += pairs[1] - pairs[0]
            result[ids, 3] += np.maximum(d10[1] - d10[0], 0)
            result[ids, 4] += np.maximum(d10[0] - d10[1], 0)
            result[ids, 5] += np.maximum(r100[0] - r100[1], 0)
            result[ids, 6] += np.maximum(r100[1] - r100[0], 0)
            unknown = ~np.isin(ids, pos + neg)
            result[ids, 7] += unknown * np.maximum(d10[0] - d10[1], 0)
            result[ids, 8] += fixed[1].sum(1) - fixed[0].sum(1)
        before, after = variants[0] & variants[1]
        result[ids, 0] += (after & ~before).sum(1)
        result[ids, 1] += (before & ~after).sum(1)
    return result


def optimum(visits, eligible, maximum, reference):
    """Binary exceptions enforce nearest-rank p95 exactly, not just the mean."""
    ids = np.flatnonzero(eligible)
    check(len(ids) > 0, 'Empty safe set')
    w = visits[:, ids].astype(float)
    count, m = w.shape
    bound = cost(reference)
    peak = np.maximum(0, w.sum(1) - bound['p95'])
    system = np.block([[w, -np.diag(peak)],
                       [np.ones((1, m)), np.zeros((1, count))],
                       [w.sum(0)[None, :], np.zeros((1, count))],
                       [np.zeros((1, m)), np.ones((1, count))]])
    upper = np.r_[np.full(count, bound['p95']), maximum, bound['total'], tail(count)]
    objective = np.r_[w.sum(0) - bound['total'] - 1, np.zeros(count)]
    opt = milp(objective, integrality=np.ones(m + count), bounds=Bounds(0, 1),
               constraints=LinearConstraint(system, -np.inf, upper),
               options={'mip_rel_gap': 0., 'time_limit': 15.})
    check(opt.success, f'Incomplete safe bound: {opt.message}')
    mask = np.zeros_like(eligible)
    mask[ids] = opt.x[:m] > .5
    realized = cost(visits[:, mask].sum(1))
    check(mask.sum() <= maximum and realized['total'] <= bound['total']
          and realized['p95'] <= bound['p95'], 'Cost bound')
    return mask


def inspect(views, unit, z, mask):
    """Always rebuild the masked CSC walk, never just scale previous work."""
    details, hit, family = [], [], []
    for j, (rows, base, data) in enumerate(views):
        code = z['code'] * mask[:, None]
        x, y = data[2:4]
        change, w, size = read(x, y, z['u'][j], code, unit)
        check(np.array_equal(w, z['counts'][j][:, mask].sum(1))
              and np.array_equal(change, z['bonus'][j] * mask)
              and size == mask.sum() * K, 'Walk mismatch')
        rec, m, fixed, _ = evaluate(rows, base, unit, x, y, z['u'][j], code)
        rec['pairs'] = losses(rows, base, base + change)
        details.append(rec)
        family.append(m)
        hit.append(fixed)
    direct = np.arange(len(views[0][0])) % 3 != 2
    extra = z['counts'][:, direct, :][:, :, mask].sum(2).ravel()
    original = z['basic'][:, direct].ravel()
    metrics = np.mean(family, axis=0)
    result = dict(docs=int(mask.sum()), dual=int((hit[0] & hit[1]).sum()),
                  pairs=sum(v['pairs'] for v in details),
                  lost=np.sum([v['lost'] for v in details], axis=0).tolist(),
                  work=cost(extra), total=cost(original + extra),
                  metrics=metrics.mean(0).tolist(), views=details)
    return result, metrics


def analyze(views, unit, z, seed, expected):
    rows = views[0][0]
    bases = np.stack([v[1] for v in views])
    changes = [walk(*data[2:4], z['u'][j], z['code'], unit)
               for j, (_, _, data) in enumerate(views)]
    z['bonus'], z['counts'] = [np.stack(t) for t in zip(*changes, strict=True)]
    old = z['old']
    off = np.zeros_like(old)
    prior, _ = inspect(views, unit, z, old)
    check(old.sum() == DOCS and all(prior[k] == expected[k] for k in ('dual', 'pairs'))
          and prior['lost'][0] == expected['lost'], 'Prior drift')
    z['alone'] = toggles(rows, bases, z['bonus'], off, unit)
    z['context'] = toggles(rows, bases, z['bonus'], old, unit)
    safe = z['alone'][:, 0] > 0
    for j, base in enumerate(bases):
        limit, _ = requirements(rows, base / unit)
        safe &= (z['bonus'][j] / unit <= limit + 1e-6).all(0)
    visits = z['counts'][:, np.arange(len(rows)) % 3 != 2].reshape(-1, len(old))
    oracle = optimum(visits, safe, DOCS, visits[:, old].sum(1))
    best, _ = inspect(views, unit, z, oracle)
    check(best['dual'] == best['docs'] and not any(best['lost']) and not best['pairs'],
          'Safety failed')
    z.update(safe=safe, oracle=oracle)
    counts = {}
    for key in ('alone', 'context'):
        a = z[key]
        harm = (a[:, 1] > 0) | (a[:, 2] > 0) | (a[:, 4] > 1e-12) | (a[:, 5] > 0)
        counts[key] = dict(benefit=int((a[:, 0] > 0).sum()), hurt=int(harm.sum()),
                           unjudged=int((a[:, 7] > 1e-12).sum()),
                           mixed=int(((a[:, 0] > 0) & harm).sum()))
    print(seed, 'eligible', safe.sum(), 'attained', best['dual'])
    return dict(prior=prior, best=best, counts=counts, safe=int(safe.sum()),
                admitted=best['dual'] >= prior['dual'] + 5)


def setup(name, pin):
    _, spill = verified(name, pin)
    selector, info = verified(*spill['source'])
    _, diag = verified(*info['diagnosis'])
    gate, fit = verified(*diag['source'])
    bank, origin = verified(*fit['source'])
    idf, unit = calibration('j18', ROUTE)
    docs, rows, q, d = panel(False)
    views = [view(docs, d, rows, q, idf),
             view(docs, d, rows, q, idf, origin['view'], 'B')]
    return views, docs, idf, unit, selector, gate, bank, info, fit, spill


def main(out, name, pin):
    enable()
    views, docs, idf, unit, selector, gate, bank, info, fit, spill = setup(name, pin)
    _, d, _, y, _, _ = views[0][2]
    basic = np.stack([sum(frozen(docs, rows, data[0], d)[1:])
                      for rows, _, data in views])
    atoms = dictionary()
    results = {}
    for seed in SEEDS:
        with np.load(bank / f'{seed}.npz', allow_pickle=False) as data:
            c = data['c']
            u = np.stack([data['ua'], data['ub']])
        values = inputs(d, y, idf, c, 'E')
        meta = fit['results'][str(seed)]
        z = freeze(seed, selector, gate, meta['cut'], values, y['keys'], c, atoms)
        check(array_digest(z['code'] * z['old'][:, None])
              == info['results'][str(seed)]['stats']['G']['signature'], 'G drift')
        z.update(u=u, basic=basic)
        results[str(seed)] = analyze(views, unit, z, seed, spill['results'][str(seed)]['G']['original'])
        np.savez(out / f'{seed}.npz', **z)
    save(out / 'summary.json', dict(source=[name, pin], results=results,
                                    admitted=all(t['admitted'] for t in results.values())))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
