"""L4.21: locked cross-claim replay and incremental work readout."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_audit import interval
from l4_prior_bank import walk
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, SEEDS, inputs, legal, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import joint, subset
from l4_transfer import harmful, net, useful
from l4_transfer_lock import ARMS, first


def difference(local, full, prices):
    """Check containment of the actual edits, not just their document IDs."""
    d, k, a = local
    e, j, b = full
    sub = np.isin(e, d)
    check(np.array_equal(e[sub], d) and np.array_equal(j[sub], k)
          and np.array_equal(b[sub], a), 'Local arm changed')
    check((prices[d] <= 0).all() and (prices[e[~sub]] > 0).all(), 'Wrong pool')
    return subset(full, ~sub)


def action_stats(m, moves, price):
    dollars = m['visits'][moves]
    return dict(count=len(moves[0]), useful=int(useful(m)[moves].sum()),
                risk=int(harmful(m)[moves].sum()), spent=int(dollars.sum()),
                more=int((dollars > 0).sum()), saved=int((dollars < 0).sum()),
                fit_price=int(price[moves[0]].sum()),
                own=float(m['own'][moves].sum()), net=float(net(m)[moves].sum()))


def audit(rows, q, t, seed, unit, m, model, locked):
    records, pairs = {}, {}
    ok = legal(t[str(seed)], t[f'S{seed}'])
    slate = np.zeros_like(ok)
    slate[ok] = model['slate']
    free, _ = first(ok, model['credit'] - model['risk'], np.ones(ok.sum(), bool))
    can = useful(m) & ok
    price = locked['price']
    records['coverage'] = dict(
        possible=int(can.any((1, 2)).sum()), slate=int((slate & can).any((1, 2)).sum()),
        unrestricted=int(can[free].sum()))
    for key in (*ARMS, 'masked'):
        masked = key == 'masked'
        moves = tuple(locked['policy' if masked else key])
        check(slate[moves].all(), 'Proposal outside candidate union')
        rec, values = joint(rows, q, t, seed, unit, m, moves, masked)
        if not masked:
            rec['actions'] = action_stats(m, moves, price)
        pairs['E' if masked else 'S'] = values[0]
        pairs[key] = values[1]
        records[key] = rec
    for a, b in [('local', 'global'), ('local', 'shuffle'), ('locked_local', 'policy')]:
        paid = difference(tuple(locked[a]), tuple(locked[b]), price)
        detail = action_stats(m, paid, price)
        check(records[b]['extra'] - records[a]['extra'] == detail['spent'],
              'Paid work drift')
        records[b]['paid'] = detail
    check(records['shuffle']['moved'] == records['global']['moved'], 'Random count')
    return records, pairs


def paired(data, left, right, draws):
    delta = data[left] - data[right]
    return dict(gain=interval(delta[:, 0], draws), recall=interval(delta[:, 1], draws),
                panels=delta.reshape(3, 32, 2).mean(1)[:, 0].tolist(),
                wins=int((delta[:, 0] > EPS).sum()), losses=int((delta[:, 0] < -EPS).sum()))


def decision(diff, stats):
    protected = all(s['policy']['loss'] == s['policy']['exits'] == 0 and
                    s['policy']['extra'] <= 0 and
                    s['policy']['work']['p95'] <= s['policy']['prior_work']['p95']
                    for s in stats.values())
    improved = all(min(diff[k]['panels']) > EPS and diff[k]['gain'][1] > EPS
                   for k in ('policy_S', 'policy_R'))
    recall = diff['policy_S']['recall'][1] >= -.002
    paid = diff['policy_locked_local']['gain'][1] > EPS
    return dict(protected=protected, improved=improved, recall=recall, paid=paid,
                passed=protected and improved and recall and paid)


def main(out, name, pin):
    locked, lock = verified(name, pin)
    fit, log = verified(*lock['source'])
    _, cross = verified(*log['source'])
    _, record = verified(*cross['source'])
    previous, _ = walk(*record['source'], 'j66')
    ref = load(previous, 'paired')
    src, info = walk(*record['source'], 'j62')
    t, unit, bank, latest = inputs(*info['source'])
    stats, blocks = {}, []
    owners = set()
    for label in 'fabc':
        rows, q = panel(bank, latest, label)
        ids = {d for r in rows for d in r['positive']}
        check(not ids & owners, 'Overlapping judgments')
        owners |= ids
        if label not in FOLDS:
            continue
        heads = []
        for seed in SEEDS:
            tag = f'{label}{seed}'
            stats[tag], pairs = audit(rows, q, t, seed, unit, load(src, tag),
                                      load(fit, tag), load(locked, tag))
            heads.append(pairs)
            print(tag, stats[tag]['policy']['gain'], flush=True)
        blocks.append({k: np.mean([v[k] for v in heads], axis=0) for k in pairs})
    data = {k: np.vstack([f[k] for f in blocks]) for k in blocks[0]}
    for prior in 'SE':
        check(data[prior].shape == (96, 2) and np.allclose(
            data[prior], ref[prior], rtol=0, atol=EPS), 'Baseline drift')
    data.update(R=ref['R'], previous=ref['policy'])
    draws = np.random.default_rng(421).integers(96, size=(10000, 96))
    contrasts = [(k, 'S') for k in ARMS] + [
        ('masked', 'E'), ('global', 'local'), ('global', 'shuffle'),
        ('policy', 'locked_local'), ('policy', 'R'), ('policy', 'previous')]
    diff = {a+'_'+b: paired(data, a, b, draws) for a, b in contrasts}
    np.savez(out / 'paired.npz', **data)
    save(out / 'summary.json', dict(source=[name, pin], stats=stats,
                                    paired=diff, decision=decision(diff, stats)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
