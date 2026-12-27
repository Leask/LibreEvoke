"""Held-product replay: fixed eligibility, strict wins and paired nulls."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l114_score import read
from l117_null import expected
from l117_steps import BLOCKS, partition
from l118_gap import ordinary
from l118_score import dual, responses
from l118_sign import observe
from l119_run import ARMS, SEEDS, checked, config

BASE = 'original'
MAIN = 'residual'
NULLS = ('matched', 'restricted')
CONTROL = (BASE, *NULLS, 'challenge', 'shuffle')
MARGIN = .005


def verify():
    sel = receipt('selection')
    check(config() == receipt('lock') and sel['lock'] == digest(OUT / 'lock.json'), 'Lock drift')
    check(len(sel['files']) == len(BLOCKS) * len(sum(SEEDS, [])), 'Incomplete selection')
    for name, sha in sel['files'].items():
        check(digest(OUT / name) == sha, 'Action drift: ' + name)
    trace = Path('cache/clearml/offline') / Path(sel['trace']['zip']).name
    check(digest(trace) == sel['trace']['sha'], 'Trace drift')
    return sel


def policies(d):
    active, challenge = d['active'], d['challenge']
    check(not (challenge & ~active).any(), 'Invalid challenge')
    check(not (challenge & (d['observed'] == 0)).any(), 'No directional evidence')
    moves = {k: v > 0. for k, v in zip(ARMS, d['pred'])}
    moves.update(local=d['local'], challenge=challenge, original=np.zeros_like(active))
    check(all(not (v & ~challenge).any() for v in moves.values()), 'Unsupported override')
    return {k: active.astype(int) + v for k, v in moves.items()}


def codes(degree, d):
    # No B relevance, margins or sensitive counts enter the matching keys.
    _, code = np.unique(np.column_stack([degree, d['mass'], d['active']]),
                        axis=0, return_inverse=True)
    code = code.ravel()
    return dict(matched=code, restricted=2 * code + d['challenge'])


def rates(code, reverse):
    return np.bincount(code, weights=reverse)[code] / np.bincount(code)[code]


def general(data, ix, d, arms):
    obs = observe(data, ix, (d['up'], d['down'], d['mass']))
    n = obs['n'] * d['active']
    plus = .5 * (n + (obs['u'] - obs['v']) * d['active'])
    check(((plus >= 0.) & (plus <= n) & (plus % 1 == 0.)).all(), 'Sign counts')
    gains = n - 2. * plus
    pred = {k: (v == 2).astype(float) for k, v in arms.items()}
    for key, code in codes(obs['count'], d).items():
        pred[key] = rates(code, pred[MAIN])
    return n, plus, gains, pred


def opportunities(hits, row, d, gain):
    """Only rank misses which a change of sign can rescue, no new activations."""
    active, challenge = d['active'][row], d['challenge'][row]
    original = np.where(active, hits[:, 1], hits[:, 0])
    need = (~original).reshape(-1, 2).sum(1)

    def reachable(mask):
        return ((original | (mask & hits[:, 2])).reshape(-1, 2).all(1) & (need > 0))

    free, gated = reachable(active), reachable(challenge)
    preserve = reachable(challenge & (gain[row] >= 0.))
    return dict(any_sign=free.sum(), challenge_one=(gated & (need == 1)).sum(),
                challenge_joint=(gated & (need == 2)).sum(), safe=preserve.sum(),
                adverse=(gated & ~preserve).sum())


def replay(f, data, ix, d):
    arms = policies(d)
    n, plus, gain, pred = general(data, ix, d, arms)
    # L1.18 also validates an alternative pair. Feed the same pair twice.
    row, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
    info = opportunities(hits, row, d, gain)
    info['sizes'] = d['sizes']
    info['sensitive'] = n.sum()
    scores = {'frozen': dual(hits[:, 0])}
    groups = f['group']
    ordinary_counts = {}
    for key, action in arms.items():
        scores[key] = dual(hits[np.arange(len(row)), action[row]])
    for key, code in codes(np.bincount(row, minlength=len(n)), d).items():
        scores[key], info[key + '_mixed'] = expected(hits, row, code, arms[MAIN])
        prob = rates(code, arms[MAIN] == 2)
        info[key + '_mobile'] = ((arms[MAIN][row] == 2) & (prob[row] < 1.)).sum()
    for key, r in pred.items():
        info[key + '_ordinary'] = np.array([r.sum(), r @ (n - plus), r @ plus,
                                             r @ (gain > 0.), r @ (gain < 0.), r @ (n > 0.)])
        ordinary_counts[key] = np.bincount(groups, weights=plus + gain * r)
    ordinary_counts['total'] = np.bincount(groups, weights=n)
    info['active'] = d['active'].sum()
    info['quiet'] = (d['active'] & (d['observed'] == 0)).sum()
    info['sides'] = np.array([(a[row] == 2).sum() for a in arms.values()])
    scores.update(group=f['g'][d['ix']], ix=d['ix'])
    return scores, ordinary_counts, info


def summary(counts, labels, links):
    """Pool repetitions before paired component and linked-group resampling."""
    total = counts['total']
    keep = total > 0.
    g = labels[keep]
    ids, inv = np.unique(links[g], return_inverse=True)
    sizes = np.bincount(inv)
    largest = sizes.argmax()
    values = {k: v[keep] / total[keep] for k, v in counts.items() if k != 'total'}
    means = {k: float(v.mean()) for k, v in values.items()}
    pooled = {k: float(v.sum() / total.sum()) for k, v in counts.items() if k != 'total'}

    def paired(a, b):
        delta = values[a] - values[b]
        linked = np.bincount(inv, weights=delta) / sizes
        return dict(component=interval(delta), linked=interval(linked),
                    outside=float(delta[inv != largest].mean()), pooled=pooled[a] - pooled[b])

    tests = [(MAIN, k) for k in CONTROL]
    tests.extend((k, BASE) for k in values if k not in (BASE, MAIN))
    return dict(groups=len(g), linked=len(ids), largest=int(sizes.max()), means=means,
                pooled=pooled, comparisons={a + ':' + b: paired(a, b) for a, b in tests})


def combined(rows):
    return {k: np.sum([v[k] for v in rows], axis=0) for k in rows[0]}


def by_group(panel, size):
    g = panel['group']
    total = np.bincount(g, minlength=size)
    return dict(total=total, **{k: np.bincount(g, weights=v, minlength=size)
                               for k, v in panel.items() if k not in ('group', 'ix')})


def decision(gen, duals, wins):
    base = MAIN + ':' + BASE
    ordinary = gen['comparisons'][base]
    retain = (min(ordinary[k]['ci'][0] for k in ('component', 'linked')) > -MARGIN
              and ordinary['pooled'] >= -MARGIN)
    passed = {}
    for name in CONTROL:
        item = duals['comparisons'][MAIN + ':' + name]
        if name in (BASE, *NULLS):
            passed[name] = min(item['component']['ci'][0], item['linked']['ci'][0],
                               item['outside'], item['pooled']) > 0.
        else:
            passed[name] = min(item['component']['mean'], item['pooled']) > 0.
    return dict(retain=retain, wins=wins, beats=passed,
                advance=retain and wins >= 6 and all(passed.values()))


def batch(f, db, data, batch_id, mask):
    rows, general_rows, counts, spread = [], [], [], []
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    size = int(f['group'].max()) + 1
    for rep, seed in enumerate(SEEDS[batch_id]):
        bucket, owner = partition(db, seed)
        take = partition(pair_db, seed)[1]
        chunks = []
        for k, pair in enumerate(BLOCKS):
            i = (batch_id * len(SEEDS[0]) + rep) * len(BLOCKS) + k
            d = read(OUT / f'correction-{i}.npz')
            check(np.array_equal(d['ix'], np.flatnonzero(owner == k)), 'Family owner drift')
            ix = np.flatnonzero(mask & (take == k))
            check(np.isin(bucket[db['pairs'][ix, 1:]], pair).all(), 'B family violation')
            result, ordinary_counts, info = replay(f, data, ix, d)
            chunks.append(result)
            general_rows.append(ordinary_counts)
            counts.append(info)
        one = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
        check(np.array_equal(np.sort(one['ix']), np.arange(14987)), 'Coverage')
        rows.append(one)
        stats = by_group(one, size)
        use = stats['total'] > 0
        diff = stats[MAIN] - stats[BASE]
        spread.append(float(np.mean(diff[use] / stats['total'][use])))
        print('Scored', seed)

    panel = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    gen = combined(general_rows)
    duals = by_group(panel, size)
    common = np.arange(size), f['links']
    ordinary_report = summary(gen, *common)
    dual_report = summary(duals, *common)
    check(dual_report['groups'] == 511 and panel['frozen'].sum() == 24320, 'Denominator')
    dual_report['seeds'] = spread
    dual_report['counts'] = {k: [float(np.maximum(v - panel[BASE], 0.).sum()),
                                 float(np.maximum(panel[BASE] - v, 0.).sum())]
                             for k, v in panel.items() if k not in ('group', 'ix', *NULLS)}
    info = {k: v.tolist() for k, v in combined(counts).items()}
    info['train'] = np.mean([c['sizes'] for c in counts], axis=0).tolist()
    info['side_order'] = [*ARMS, 'local', 'challenge', 'original']
    check(info['sensitive'] == gen['total'].sum(), 'Ordinary denominator')
    check(dual_report['counts'][MAIN][0] <= info['challenge_one'] + info['challenge_joint'],
          'Unreachable rescue')
    path = OUT / f'panel-{batch_id}.npz'
    check(not path.exists(), 'Existing replay')
    np.savez_compressed(path, **panel, **{'gen_' + k: v for k, v in gen.items()})
    checks = decision(ordinary_report, dual_report, sum(x > 0. for x in spread))
    return dict(ordinary=ordinary_report, dual=dual_report, exposure=info, checks=checks), path


def main():
    check(not (OUT / 'report.json').exists(), 'Existing scores')
    verify()
    f, db, data = checked()
    f.update(cap=data['cap'], grid=data['grid'])
    mask = ordinary(db)
    check(mask.sum() == 516741, 'Ordinary population')
    results, files = [], {}
    for j in range(len(SEEDS)):
        stats, path = batch(f, db, data, j, mask)
        files[path.name] = digest(path)
        results.append(stats)
        print(stats['checks'])
    bind(OUT / 'report.json', dict(selection=digest(OUT / 'selection.json'),
                                   code=digest(Path(__file__)), batches=results,
                                   margin=MARGIN, files=files,
                                   advance=all(r['checks']['advance'] for r in results)))


if __name__ == '__main__':
    main()
