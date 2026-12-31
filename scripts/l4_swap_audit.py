"""L4.20: held-family joint replay, opportunity localization and decision."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_audit import interval
from l4_prior_bank import walk
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, ROLES, SEEDS, inputs, legal, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import guard, joint
from l4_swap_lock import ARMS


def opportunities(m, mask, flat):
    net = sum(m[k] for k in ROLES)
    good = guard(m) & (net > EPS) & mask
    useful = np.where(good, net, 0.).reshape(len(net), -1)
    scores = np.full(mask.shape, -np.inf)
    scores[mask] = flat
    scores = scores.reshape(len(net), -1)
    order = np.argsort(-scores, kind='stable')
    ranked = np.take_along_axis(useful, order, 1)
    result = dict(possible=int((useful.max(1) > EPS).sum()),
                  ceiling=float(useful.max(1).sum()))
    for cutoff in (1, 3, 10, 30):
        best = ranked[:, :cutoff].max(1)
        # Exact without-replacement null for hitting any good action.
        n = mask.sum((1, 2))
        wins = good.sum((1, 2))
        miss = np.ones(len(n))
        for j in range(cutoff):
            miss *= 1. - np.minimum(1., wins/np.maximum(1, n-j))
        result[str(cutoff)] = dict(found=int((best > EPS).sum()),
                                   expected=float((1.-miss).sum()),
                                   credit=float(best.sum()))
    return result


def audit(rows, q, t, seed, unit, m, locked):
    ok = legal(t[str(seed)], t[f'S{seed}'])
    net = sum(m[k] for k in ROLES)
    good = guard(m) & (net > EPS)
    harm = ((net < -EPS) | (m['own'] < -EPS) | (m['loss'] > 0)
            | (m['exits'] > 0))
    metrics, records = {}, {}
    for arm in (*ARMS, 'masked'):
        masked = arm == 'masked'
        moves = tuple(locked['policy' if masked else arm])
        check(ok[moves].all(), 'Invalid locked edit')
        r, family = joint(rows, q, t, seed, unit, m, moves, masked)
        if masked:
            moves = tuple(x[t[f'E{seed}'][moves[0]]] for x in moves)
        r.update(hit=int(good[moves].sum()), harm=int(harm[moves].sum()),
                 reachable=int(good.any((1, 2))[moves[0]].sum()),
                 profitable=int((net[moves] > EPS).sum()),
                 costly=int((net[moves] < -EPS).sum()))
        records[arm] = r
        metrics['E' if masked else 'S'] = family[0]
        metrics[arm] = family[1]
    return metrics, records


def summarize(data, stats):
    draws = np.random.default_rng(420).integers(96, size=(10000, 96))
    summaries = {}
    for key in (*ARMS, 'masked'):
        ref = 'E' if key == 'masked' else 'S'
        diff = data[key] - data[ref]
        rel = data[key] - data['R']
        blocks = diff.reshape(3, 32, 2).mean(1)
        other = rel.reshape(3, 32, 2).mean(1)
        guarded = all(
            r[key]['loss'] == 0 and r[key]['extra'] <= 0 and
            r[key]['work']['p95'] <= r[key]['prior_work']['p95']
            for r in stats.values())
        summaries[key] = dict(mean=data[key].mean(0).tolist(),
                              gain=interval(diff[:, 0], draws),
                              recall=interval(diff[:, 1], draws),
                              vs_R=interval(rel[:, 0], draws) if ref == 'S' else None,
                              panels=blocks[:, 0].tolist(), guarded=guarded,
                              vs_R_panels=other[:, 0].tolist() if ref == 'S' else None,
                              signs=[int(x.sum()) for x in
                                     (diff[:, 0] > EPS, diff[:, 0] < -EPS)])
    st = summaries['policy']
    passed = (st['guarded'] and st['gain'][1] > 0 and st['vs_R'][1] > 0 and
              min(st['panels'] + st['vs_R_panels']) > 0 and st['recall'][1] >= -.002)
    return summaries, passed


def main(out, name, pin):
    locked, lock = verified(name, pin)
    fit, info = verified(*lock['source'])
    _, oracle = verified(*info['source'])
    src, meta = verified(*oracle['source'])
    t, unit, bank, latest = inputs(*meta['source'])
    new, _ = walk(*meta['source'], 'j59')
    old, _ = walk(*meta['source'], 'j56')
    stats, opportunities_by_key, folds = {}, {}, []
    seen = set()
    for label in 'fabc':
        rows, q = panel(bank, latest, label)
        owners = {i for r in rows for i in r['positive']}
        check(not owners & seen, 'Shared supervised documents')
        seen.update(owners)
        if label not in FOLDS:
            continue
        values = []
        for seed in SEEDS:
            tag = f'{label}{seed}'
            m = load(src, tag)
            student = load(fit, tag)
            mask = legal(t[str(seed)], t[f'S{seed}'])
            opportunities_by_key[tag] = opportunities(m, mask, student['odds'])
            result, stats[tag] = audit(rows, q, t, seed, unit, m, load(locked, tag))
            values.append(result)
            print(tag, stats[tag]['policy']['gain'], flush=True)
        data = {k: np.mean([v[k] for v in values], axis=0) for k in values[0]}
        ref = load(new, 'family_next') if label == 'c' else load(old, f'family_{label}')
        for arm, previous in [('S', 'fullS'), ('E', 'gateS')]:
            check(data[arm].shape == (32, 2) and np.allclose(
                data[arm], ref[previous], rtol=0, atol=EPS), 'Prior replay')
        data['R'] = ref['fullR']
        folds.append(data)
    data = {k: np.vstack([f[k] for f in folds]) for k in folds[0]}
    np.savez(out / 'paired.npz', **data)
    report, passed = summarize(data, stats)
    save(out / 'summary.json', dict(source=[name, pin], report=report, passed=passed,
                                    stats=stats, opportunity=opportunities_by_key))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
