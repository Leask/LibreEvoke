"""Strict transfer from disjoint acquisition pools to unseen products."""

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
from l119_score import MARGIN, by_group, combined, rates
from l120_score import general
from l121_depth import policy
from l121_run import SEEDS, config, inputs

BASE = 'original'
GATES = {
    'all2': ('first2', 'fair2', 'matched2'),
    'all4': ('second4', 'first4', 'fair4', 'matched4'),
    'budget2': ('budget1',),
    'budget4': ('budget1',),
}
EXTRA = [('random2', 'random1'), ('all4', 'random2'), ('all4', 'random1'),
         ('first4', 'random1'), ('second4', 'random2'), ('second4', 'first4'),
         ('budget4', 'budget2'), ('flat4', 'flat1'), ('flat2', 'flat1')]


def verify():
    sel = receipt('selection')
    check(config() == receipt('lock') and sel['lock'] == digest(OUT / 'lock.json'), 'Lock drift')
    check(len(sel['files']) == len(BLOCKS) * len(sum(SEEDS, [])), 'Incomplete selection')
    for name, sha in sel['files'].items():
        check(digest(OUT / name) == sha, 'Selection drift: ' + name)
    trace = Path('cache/clearml/offline') / Path(sel['trace']['zip']).name
    check(digest(trace) == sel['trace']['sha'], 'Trace drift')


def strata(row, d, k):
    depth = d['depth']
    degree = np.bincount(row, minlength=len(depth))
    group = np.column_stack([degree, d['mass'], d['active'], depth >= k, d['y'][:, 0]])
    return np.unique(group, axis=0, return_inverse=True)[1].ravel()


def joint(row, hits, active, prob):
    # One query never occupies both sides of the same question.
    a = hits[np.arange(len(row)), active[row].astype(int)]
    r = prob[row]
    return dual(a * (1. - r) + hits[:, 2] * r)


def replay(f, data, ix, d):
    arms = policy(d)
    active = d['active']
    n, a = general(data, ix, d)
    row, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
    scores = {'frozen': dual(hits[:, 0])}
    for name, prob in arms.items():
        check(not prob[~d['quiet']].any(), 'Action outside silence')
        scores[name] = joint(row, hits, active, prob)
    info = dict(active=active.sum(), quiet=d['quiet'].sum(), slots=d['price'],
                empty=int(d['price'] == 0), displaced=d['displaced'].sum(),
                depth=np.bincount(d['depth'], minlength=5), sensitive=n.sum())
    for k in (2, 4):
        prob = arms[f'all{k}']
        key = f'matched{k}'
        code = strata(row, d, k)
        step = active.astype(int) + prob.astype(int)
        scores[key], info[key + '_mixed'] = expected(hits, row, code, step)
        arms[key] = rates(strata(data['row'][ix], d, k), prob)
    gen = {'total': np.bincount(f['group'], weights=n)}
    for key, prob in arms.items():
        gen[key] = np.bincount(f['group'], weights=a + prob * (n - 2. * a))
        info[key + '_ordinary'] = np.array([prob.sum(), prob @ (n - a), prob @ a])
    scores.update(group=f['g'][d['ix']], ix=d['ix'])
    return scores, gen, info


def summary(counts, links):
    total = counts['total']
    keep = total > 0.
    labels = np.flatnonzero(keep)
    ids, inv = np.unique(links[labels], return_inverse=True)
    sizes = np.bincount(inv)
    largest = sizes.argmax()
    values = {k: v[keep] / total[keep] for k, v in counts.items() if k != 'total'}
    means = {k: float(v.mean()) for k, v in values.items()}
    pooled = {k: float(v.sum() / total.sum()) for k, v in counts.items() if k != 'total'}

    def paired(a, b):
        change = values[a] - values[b]
        linked = np.bincount(inv, weights=change) / sizes
        return dict(component=interval(change), linked=interval(linked),
                    outside=float(change[inv != largest].mean()), pooled=pooled[a] - pooled[b])

    tests = [(k, BASE) for k in values if k != BASE]
    tests.extend((k, ref) for k, refs in GATES.items() for ref in refs)
    tests.extend(EXTRA)
    return dict(groups=len(labels), linked=len(ids), largest=int(sizes.max()), means=means,
                pooled=pooled, comparisons={a + ':' + b: paired(a, b) for a, b in tests})


def decision(gen, duals, arm):
    ordinary = gen['comparisons'][arm + ':' + BASE]
    retain = (min(ordinary[k]['ci'][0] for k in ('component', 'linked')) > -MARGIN
              and ordinary['pooled'] >= -MARGIN)
    passed = {}
    for name in (BASE, *GATES[arm]):
        item = duals['comparisons'][arm + ':' + name]
        passed[name] = min(item['component']['ci'][0], item['linked']['ci'][0],
                           item['outside'], item['pooled']) > 0.
    wins = sum(x[arm] > x[GATES[arm][0]] for x in duals['seeds'])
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
            d = read(OUT / f'depth-{i}.npz')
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
        spread.append({key: float(np.mean(v[use] / stats['total'][use]))
                       for key, v in stats.items() if key != 'total'})
        print('Scored', seed)

    panel = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    gen = combined(general_rows)
    duals = by_group(panel, size)
    ordinary_report = summary(gen, f['links'])
    dual_report = summary(duals, f['links'])
    check(dual_report['groups'] == 511 and panel['frozen'].sum() == 24320, 'Denominator')
    dual_report['seeds'] = spread
    dual_report['counts'] = {k: [float(np.maximum(v - panel[BASE], 0.).sum()),
                                 float(np.maximum(panel[BASE] - v, 0.).sum())]
                             for k, v in panel.items() if k not in ('group', 'ix', 'matched2', 'matched4')}
    info = {k: v.tolist() for k, v in combined(counts).items()}
    check(info['sensitive'] == gen['total'].sum(), 'Ordinary denominator')
    path = OUT / f'panel-{batch_id}.npz'
    check(not path.exists(), 'Existing replay')
    np.savez_compressed(path, **panel, **{'gen_' + k: v for k, v in gen.items()})
    checks = {key: decision(ordinary_report, dual_report, key) for key in GATES}
    return dict(ordinary=ordinary_report, dual=dual_report, exposure=info, checks=checks), path


def main():
    check(not (OUT / 'report.json').exists(), 'Existing scores')
    verify()
    f, db, data = inputs()
    f.update(cap=data['cap'], grid=data['grid'])
    mask = ordinary(db)
    check(mask.sum() == 516741, 'Ordinary population')
    results, files = [], {}
    for j in range(len(SEEDS)):
        stats, path = batch(f, db, data, j, mask)
        files[path.name] = digest(path)
        results.append(stats)
        print('Primary', stats['checks']['all2'])
    passed = {k: all(r['checks'][k]['advance'] for r in results) for k in GATES}
    bind(OUT / 'report.json', dict(selection=digest(OUT / 'selection.json'),
                                   code=digest(Path(__file__)), batches=results,
                                   margin=MARGIN, files=files, passed=passed))


if __name__ == '__main__':
    main()
