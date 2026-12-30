"""Reconstruct same-transform documents for paired FIT-only interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import DATA, OUT, receipt
from l127_router import match
from l149_role import predict
from l153_run import identity
from l156_response import stats
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import encode
from l1147_run import INPUTS as PARENTS
from l1151_run import INPUTS as PRIOR
from l1152_pairedzero import compare, restore

BASE = Path('../prehead-v1151')
SCORES = Path('../bilinear-v1150')
INPUTS = {
    **PARENTS, 'bilinear-v1150': PRIOR['bilinear-v1150'],
    'prehead-v1151': '9e376aa77b9ef658e8e24427aeae5f0ae185f39757b88780dc2a24e27c761e73',
}


def config():
    files = ['l1-152-pairedzero.md', 'l1152_pairedzero.py', 'l1152_run.py', 'test_l1152.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs=INPUTS)


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    settings = json.loads((BASE / 'results/fit.json').read_text())['scores']
    keys = keys.copy()
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    path = BASE / 'data/tokens.npz'
    check(digest(path) == settings['tokens_sha'], 'Token archive')
    with np.load(path, allow_pickle=False) as data:
        live = restore(data, q, ids)
    check(identity(q) == settings['original'] and identity(live) == settings['new'], 'Query identity')
    df = np.bincount(d.indices, minlength=d.shape[1])
    check(np.array_equal(df[q.indices], df[live.indices]), 'Traffic')
    parent = json.loads((SCORES / 'results/fit.json').read_text())['scores']
    check(digest(SCORES / 'data/fit.npz') == parent['data'], 'Score archive')
    with np.load(SCORES / 'data/fit.npz', allow_pickle=False) as z:
        previous = z['soft']
    prior = json.loads(Path('../softcells-v1124/results/fit.json').read_text())['scores']['history']
    scores = {name: np.full(len(keys), np.nan) for name in ('soft', 'live')}
    records, archive = {}, {}
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        weight = torch.tensor(old['history'][label]['learned']['coef'], dtype=torch.float32, device='cuda')
        act = torch.tanh(f[0] @ weight).cpu().numpy().astype(float)
        ref = stats(d, keys[~take, 1])
        c = np.asarray(prior[label]['models']['both']['coef'])
        _, soft, _ = encode(d, ref, c, pos, act, 'both')
        check(np.array_equal(soft.data, soft.data.astype('e')) and
              np.array_equal(soft.indptr, d.indptr) and np.array_equal(soft.indices, d.indices), 'Support')
        archive['lex_' + label] = lex
        archive['doc_' + label] = soft.data.astype('e')
        a = lex + match(q, soft, keys)
        b = lex + match(live, soft, keys)
        check(np.array_equal(previous[take], a[take]), 'Past score replay')
        scores['soft'][take], scores['live'][take] = a[take], b[take]
        table = evaluate(db, paired, scores, take)
        dif = abs(b[take] - a[take])
        records[label] = dict(table=table, flips=compare(db, paired, scores, take, table),
                              doc=identity(soft), changed=int((dif != 0.).sum()), maxerr=float(dif.max()))
        print(label, records[label]['changed'], flush=True)
    active = np.isfinite(scores['live'])
    check(small or active.all(), 'Coverage')
    pooled = {}
    for scope, mask in [('all', active), ('outside', active & (db['block'] != 0))]:
        table = evaluate(db, paired, scores, mask)
        pooled[scope] = dict(table=table, flips=compare(db, paired, scores, mask, table))
    passed = not any(v['changed'] for v in pooled['all']['flips'].values())
    out = dict(history=records, pooled=pooled, passed=passed, docs=identity(d))
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot')
        path = DATA / 'paired.npz'
        with path.open('xb') as stream:
            np.savez(stream, **archive, **scores)
        out['cache'] = digest(path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    if mode == 'fit':
        check(scores['history']['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, scores['passed'])


if __name__ == '__main__':
    main()
