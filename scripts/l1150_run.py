"""Fit the mixed response on FIT and check single-pass scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l127_router import match
from l149_role import predict
from l156_response import hits, stats
from l168_gate import contributions, features
from l168_run import states
from l169_run import CONTROL as PEAK
from l169_side import query_terms
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import encode
from l1147_cone import tasks
from l1149_run import INPUTS as PARENTS
from l1150_bilinear import ARMS, BASELINES, DIAG, REAL, benefit, center, choose, corners
from l1150_bilinear import masses, response, screen, signed, solve

BASE = Path('../sourcesafe-v1149')
INPUTS = {
    **PARENTS, 'basis-v167': PEAK,
    'sourcesafe-v1149': '6053bcbe531f6f4dc5a601f9676c3fb9119dd301baa04a01088fc484bb54dbba',
}


def config():
    files = ['l1-150-bilinear.md', 'l1150_bilinear.py', 'l1150_run.py', 'test_l1150.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, arms=list(ARMS))


def heads(a, left, right, fq, fd, qp, dp, q, d, keys, lex, take, perm):
    u, v, spectrum = solve(a, left, right, perm)
    x = response(fq, u)
    y = response(fd, v, perm)
    _, oq, wq = left
    _, od, wd = right
    actual = float(center(x, oq, wq) @ (a @ center(y, od, wd)))
    check(abs(actual - spectrum[0]) <= 1.e-4 * spectrum[0], 'Mixed projection')
    qs, qm = signed(q, qp, oq, wq, x)
    ds, dm = signed(d, dp, od, wd, y)
    same, other, cross, mainq, maind = corners(qs, ds, keys, lex)
    rms = [float(np.sqrt(np.mean(z[take] ** 2))) for z in (mainq, maind, cross)]
    report = dict(left=u.tolist(), right=v.tolist(), spectrum=spectrum,
                  projected=actual, rms=rms, query=qm, document=dm)
    pairs = {}
    if perm is None:
        pairs['matched'] = same
        pairs['opposite'] = other
        pairs['query'] = [lex + match(s, d, keys) for s in qs]
        pairs['document'] = [lex + match(q, s, keys) for s in ds]
    else:
        pairs['shuffled'] = same
    return pairs, cross, report


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, old, q, d, _, keys, dp, row, doc, term, role, fd = source()
    prior = json.loads(Path('../softcells-v1124/results/fit.json').read_text())['scores']['history']
    parent = json.loads((BASE / 'results/fit.json').read_text())['scores']
    path = BASE / 'data/fit.npz'
    check(digest(path) == parent['data'], 'Archived score hash')
    with np.load(path, allow_pickle=False) as archive:
        ref = {name: archive[name] for name in BASELINES}
    keys = keys.copy()
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    qp, oq, h = states(q, ids, 'query')
    fq = features(q, qp, oq, h, 'cuda')
    left = fq[0].cpu().numpy(), oq, masses(q, qp, oq)
    hd, od = fd[0].cpu().numpy(), fd[2].cpu().numpy()
    shuffle = fd[4].cpu().numpy()
    scores = {name: np.full(len(keys), np.nan) for name in (*REAL, *DIAG)}
    records = {}
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        act = torch.tanh(fd[0] @ weight).cpu().numpy().astype(float)
        stat = stats(d, keys[~take, 1])
        c = np.asarray(prior[label]['models']['both']['coef'])
        _, soft, _ = encode(d, stat, c, dp, act, 'both')
        base = lex + match(q, soft, keys)
        check(np.array_equal(base[take], ref['soft'][take]), 'Frozen scores')
        right = hd, od, masses(soft, dp, od)
        training = tasks(db, paired, ~take)
        li, ri, _ = training[0]
        scale = float(np.sqrt(np.mean((base[li] - base[ri]) ** 2)))
        check(scale == parent['history'][label]['scale'], 'Scale')
        grad = benefit(base, training, scale, take)
        hit = hits(q, soft, keys)
        r, qu, mass = query_terms(q, qp, keys, hit)
        rr, du, same = contributions(soft, dp, keys, hit)
        check(np.array_equal(r, rr) and np.array_equal(mass, same), 'Hit identity')
        valid = (qu >= 0) & (du >= 0) & ~take[r]
        a = sparse.csr_matrix(((mass * grad[r])[valid], (qu[valid], du[valid])),
                              shape=(len(oq), len(od)))
        a.eliminate_zeros()
        print(i, 'nonzero token pairs', a.nnz, flush=True)
        choices, models = {}, {}
        for name, perm in [('main', None), ('shuffle', shuffle)]:
            pairs, cross, models[name] = heads(a, left, right, fq, fd, qp, dp, q, soft,
                                               keys, lex, take, perm)
            for arm, pair in pairs.items():
                selected, choices[arm] = choose(pair, training, scale)
                scores[arm][take] = selected[take]
            if perm is None:
                scores['cross'][take] = (base + cross)[take]
                scores['negative'][take] = (base - cross)[take]
            else:
                scores['placebo'][take] = (base + cross)[take]
        panel = evaluate(db, paired, {**ref, **scores}, take)
        for task, item in panel.items():
            for arm in BASELINES:
                prev = parent['history'][label]['tables'][task]['arms'][arm]
                check(item['arms'][arm] == prev, 'Historical rank')
        records[label] = dict(scale=scale, models=models, choices=choices, nnz=int(a.nnz),
                              tables=panel, peak=int(torch.cuda.max_memory_allocated()))
        print(i, panel['dual']['arms']['matched'], flush=True)
    mask = np.isfinite(scores['matched'])
    check(small or mask.all(), 'Coverage')
    scores.update(ref)
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    gates = {'all': screen(tables), 'outside': screen(outside)}
    passed = {name: all(all(g[name].values()) for g in gates.values())
              for name in ('student', 'diagnostic')}
    out = dict(history=records, tables=tables, outside=outside, gate=gates, passed=passed)
    if not small:
        smoke = receipt('smoke')['scores']['history']['1']
        for name in ('models', 'tables', 'scale', 'nnz', 'choices'):
            check(records['1'][name] == smoke[name], name)
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores)
        out['data'] = digest(path)
    return out


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.150 Bilinear interaction',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary', 'agree'):
            for key, stats in report['tables'][name]['arms'].items():
                value = stats[0][1]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
