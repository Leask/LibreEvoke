"""L2.3c read-only CPU replay of x01 with one label-blind cap."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_cap import ceiling, perturbation, prune
from l2_exposure import bm25, pool
from l2_local_run import FIT, inputs
from l2_metrics import describe
from l2_probe_run import BUDGET, read
import l2_screen as base


def run():
    ref, channels, grade, sizes = inputs()
    jp = read(BUDGET / 'receipt.json')['markets']['jp']
    cfg = read(BUDGET / 'lock.json')['config']
    for k, sha in cfg['source'].items():
        check(digest(base.raw(k)) == sha, 'Raw TRAIN file')
    queries, docs, n, y = base.panel('jp', FIT, cfg)
    check(np.array_equal(y, grade) and np.array_equal(sizes, n), 'Different corpus')
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:len(docs)], jp['cap'])
    frontier = ceiling(d.getnnz(axis=0), q.getnnz(axis=0))
    hard, implicit, bias, info = prune(d, frontier['cap'])
    check(np.array_equal(hard.indptr, implicit.indptr)
          and np.array_equal(hard.indices, implicit.indices), 'Not the same support')
    check(int(q.getnnz(axis=0).astype(np.int64) @ hard.getnnz(axis=0)) <= frontier['predicted'],
          'Budget exceeded')
    calibration = jp['calibration']
    scales = calibration['scale']
    offset = calibration['alpha'] * channels['lexical'] / scales['lexical']
    lex = bm25(queries, docs)
    values, reach = {}, {}
    for name, items in [('base', d), ('H', hard), ('B', implicit)]:
        semantic, _ = describe(q, items, sizes)
        values[name] = semantic / scales['matched'] + offset
        cols = dict(lexical=lex, sparse=(q, items))
        refs = dict(lexical=channels['lexical'], sparse=semantic)
        result = pool(sizes, grade, cols, refs, dict(hybrid=calibration))
        reach[name] = dict(known_e_100=result['rates']['hybrid']['known_e_100'],
                           unknown_10=result['rates']['hybrid']['unknown_10'],
                           visits=result['visits']['hybrid'], touched=result['reached']['hybrid'])
    check(np.array_equal(values['base'], ref)
          and np.isclose(reach['base']['known_e_100'], .8368315406135719, atol=1.e-12, rtol=0.)
          and reach['base']['visits']['p95'] == 337908., 'x01 drift')
    check(reach['B']['visits'] == reach['H']['visits'], 'Different work')
    contrasts = perturbation(values, grade, sizes)
    gates = {}
    for name in ('H', 'B'):
        delta = contrasts[name + '-base']
        ratios = [reach[name]['visits'][k] / reach['base']['visits'][k] for k in ('mean', 'p95')]
        gates[name] = dict(order=delta['ndcg']['ci'][0] >= -.002,
                           accuracy=delta['accuracy']['ci'][0] >= -.002,
                           exposure=reach[name]['known_e_100'] - reach['base']['known_e_100'] >= -.002,
                           work=max(ratios) <= .6, nonempty=info['empty'] == 0)
    gates['B']['contrast'] = contrasts['B-H']['ndcg']['ci'][0] > 0.
    code = {p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()}
    return dict(budget=digest(BUDGET / 'receipt.json'), code=code, frontier=frontier,
                stats=info, mean_constant=float((q @ bias).mean()), reach=reach,
                contrasts=contrasts, gates=gates)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
