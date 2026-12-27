"""Replay sealed margin policies against hard, unseen product judgments."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l114_score import read
from l117_null import expected, strata
from l117_steps import BLOCKS, partition
from l118_gap import ordinary
from l118_score import dual, responses
from l118_sign import observe
from l119_score import MARGIN, by_group, combined, rates
from l120_margin import NAMES, SOURCES, choose
from l120_run import SEEDS, config, inputs

BASE = 'original'
MAIN = 'bridge'
NULLS = ('matched', 'restricted')
CONTROL = (BASE, 'hard', 'slope', 'scramble', *NULLS)


def verify():
    sel = receipt('selection')
    check(config() == receipt('lock') and sel['lock'] == digest(OUT / 'lock.json'), 'Lock drift')
    check(len(sel['files']) == len(BLOCKS) * len(sum(SEEDS, [])), 'Incomplete selection')
    for name, sha in sel['files'].items():
        check(digest(OUT / name) == sha, 'Selection drift: ' + name)
    trace = Path('cache/clearml/offline') / Path(sel['trace']['zip']).name
    check(digest(trace) == sel['trace']['sha'], 'Trace drift')


def policies(d, block):
    active, quiet = d['active'], d['quiet']
    check(np.array_equal(quiet, active & (d['observed'] == 0)), 'Eligibility')
    out = {BASE: active.astype(int)}
    right = d['right']
    local = right[:, 0] / (1. + right[:, 1])
    scores = [*d['scores'], local]
    for k, reverse, pred in zip((*NAMES, 'local'), d['actions'], scores, strict=True):
        check(np.array_equal(reverse, choose(pred, quiet, block)), 'Invalid override')
        out[k] = out[BASE] + reverse
    return out


def codes(row, d):
    code = strata(row, d['mass'], d['active'])
    return dict(matched=code, restricted=2 * code + d['quiet'])


def general(data, ix, d):
    obs = observe(data, ix, (d['up'], d['down'], d['mass']))
    n = obs['n'] * d['active']
    a = .5 * (n + (obs['u'] - obs['v']) * d['active'])
    check(((a >= 0.) & (a <= n) & (a % 1 == 0.)).all(), 'Bad B tally')
    return n, a


def replay(f, data, ix, d):
    arms = policies(d, f['block'])
    n, a = general(data, ix, d)
    row, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
    scores = {'frozen': dual(hits[:, 0])}
    for k, step in arms.items():
        scores[k] = dual(hits[np.arange(len(row)), step[row]])
    rev = {k: (step == 2).astype(float) for k, step in arms.items()}
    info = dict(active=d['active'].sum(), quiet=d['quiet'].sum(),
                boundary=(d['quiet'] & (d['right'][:, 1] > 0)).sum(),
                sensitive=n.sum(), stats=d['stats'])
    for k, code in codes(row, d).items():
        scores[k], _ = expected(hits, row, code, arms[MAIN])
        prob = rates(code, rev[MAIN])
        info[k + '_mobile'] = ((arms[MAIN][row] == 2) & (prob[row] < 1.)).sum()
    for k, code in codes(data['row'][ix], d).items():
        rev[k] = rates(code, rev[MAIN])
        check(np.isclose(rev[k].sum(), rev[MAIN].sum()), 'Budget mismatch')
    groups = f['group']
    gen = dict(total=np.bincount(groups, weights=n))
    for k, v in rev.items():
        gen[k] = np.bincount(groups, weights=a + v * (n - 2. * a))
        info[k + '_ordinary'] = np.array([v.sum(), v @ (n - a), v @ a])
    info['reversed_sides'] = rev[MAIN][row].sum()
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

    tests = [(MAIN, k) for k in CONTROL]
    tests.extend((k, BASE) for k in values if k not in (BASE, MAIN))
    tests.extend([('hard', 'legacy'), ('dual_bridge', 'dual_hard')])
    return dict(groups=len(labels), linked=len(ids), largest=int(sizes.max()), means=means,
                pooled=pooled, comparisons={a + ':' + b: paired(a, b) for a, b in tests})


def decision(gen, duals, wins):
    ordinary = gen['comparisons'][MAIN + ':' + BASE]
    retain = (min(ordinary[k]['ci'][0] for k in ('component', 'linked')) > -MARGIN
              and ordinary['pooled'] >= -MARGIN)
    passed = {}
    for name in CONTROL:
        item = duals['comparisons'][MAIN + ':' + name]
        passed[name] = min(item['component']['ci'][0], item['linked']['ci'][0],
                           item['outside'], item['pooled']) > 0.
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
            d = read(OUT / f'margin-{i}.npz')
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
    ordinary_report = summary(gen, f['links'])
    dual_report = summary(duals, f['links'])
    check(dual_report['groups'] == 511 and panel['frozen'].sum() == 24320, 'Denominator')
    dual_report['seeds'] = spread
    dual_report['counts'] = {k: [float(np.maximum(v - panel[BASE], 0.).sum()),
                                 float(np.maximum(panel[BASE] - v, 0.).sum())]
                             for k, v in panel.items() if k not in ('group', 'ix', *NULLS)}
    info = {k: v.tolist() for k, v in combined(counts).items()}
    linked = f['links'][f['group']]
    largest = np.bincount(f['links'][np.unique(f['group'])]).argmax()
    block = np.unique(f['block'][linked == largest])
    check(len(block) == 1, 'Block drift')
    stats = np.array(info.pop('stats')) / len(counts)
    info['train'] = {s: dict(largest=v[block[0]].tolist(),
                             other=np.delete(v, block, 0).mean(0).tolist())
                     for s, v in zip(SOURCES, stats)}
    check(info['sensitive'] == gen['total'].sum(), 'Ordinary denominator')
    path = OUT / f'panel-{batch_id}.npz'
    check(not path.exists(), 'Existing replay')
    np.savez_compressed(path, **panel, **{'gen_' + k: v for k, v in gen.items()})
    checks = decision(ordinary_report, dual_report, sum(x > 0. for x in spread))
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
        print(stats['checks'])
    bind(OUT / 'report.json', dict(selection=digest(OUT / 'selection.json'),
                                   code=digest(Path(__file__)), batches=results,
                                   margin=MARGIN, files=files,
                                   advance=all(r['checks']['advance'] for r in results)))


if __name__ == '__main__':
    main()
