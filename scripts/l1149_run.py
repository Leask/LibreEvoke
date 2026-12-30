"""Train and replay source-wise common descent on historical FIT."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l127_router import match
from l149_role import predict
from l156_response import hits, stats
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import encode
from l1147_cone import ARMS as PRIOR
from l1147_cone import LENGTH, STEPS, encode_response, linear_map, risk, tasks
from l1147_run import INPUTS as PARENTS
from l1147_run import verify_rounding
from l1149_sourcesafe import NEW, TRAIN, blocks, screen, train

ARMS = (*PRIOR, *NEW)
BASE = Path('../cone-v1147')
INPUTS = {
    **PARENTS,
    'cone-v1147': '44eb7fb617d29c3fbfa973017e94a36487aed7d2b8f4a0e9de3cd9105ff8595c',
    'chord-v1148': 'd607aae6320d6d5768f48c322e736a0781a2945b911943b60d665b272f21e270',
}


def config():
    files = ['l1-149-sourcesafe.md', 'l1149_sourcesafe.py', 'l1149_run.py', 'test_l1149.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, steps=STEPS, length=LENGTH, arms=list(ARMS))


def fit_arms(features, response, m, keep, base, groups, weights, scale, parent):
    hs, _, owner, _, perm, _ = features
    matrix = m.multiply(keep[:, None]).tocsr()
    matrix.eliminate_zeros()
    ids = np.unique(matrix.indices)
    a = matrix[:, ids]
    check(len(ids) > 0 and a.nnz == matrix.nnz, 'Jacobian')
    rec, heads = {}, {}
    for name in TRAIN:
        idx = perm[ids] if name == 'permuted' else ids
        check(torch.equal(owner[ids], owner[idx]), 'Permutation leakage')
        vector = np.array(parent['coef']) if name == 'shared' else None
        v, rec[name] = train(hs[idx], response[ids], a, base, groups, weights, scale,
                             name == 'equal', vector)
        heads[name] = v
        print(name, round(rec[name]['norm'], 6), flush=True)
    s = rec['shared']
    for loss, ref in [(s['loss'][0], parent['loss'][0]), (s['pooled_end'], parent['loss'][-1])]:
        pooled = (np.array(loss).reshape(weights.shape) * weights).sum(0)
        check(np.max(abs(pooled - ref)) < 1.e-9, 'Source decomposition')
    heads['opposite'] = -heads['shared']
    return heads, rec


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    prior = json.loads(Path('../softcells-v1124/results/fit.json').read_text())['scores']['history']
    parent = json.loads((BASE / 'results/fit.json').read_text())['scores']
    path = BASE / 'data/fit.npz'
    check(digest(path) == parent['data'], 'Archived score hash')
    with np.load(path, allow_pickle=False) as archived:
        old_scores = dict(archived)
    hit = hits(q, d, keys)
    bound = np.bincount(hit[0], hit[2], minlength=len(keys)) * (2. ** -25)
    owner = f[2].cpu().numpy()
    scores = {name: np.full(len(keys), np.nan) for name in NEW}
    index = d.copy()
    index.data = np.arange(d.nnz)
    records = {}
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        p = pos[index[ids].data]
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy().astype(float)
        ref = stats(d, keys[~take, 1])
        before = prior[label]
        c = np.asarray(before['models']['both']['coef'])
        _, soft, _ = encode(d, ref, c, pos, response, 'both')
        m, grid = linear_map(d, pos, owner, ref, c, hit, keys)
        check(not np.isin(owner[m[~take].indices], ids).any(), 'Held token in training')
        actual = match(q, soft, keys)
        error = verify_rounding(soft, d, bound, grid + m @ response, actual)
        base = lex + actual
        check(np.array_equal(old_scores['soft'][take], base[take]), 'Soft baseline')
        groups, weights = blocks(db, paired, take)
        train_terms = tasks(db, paired, ~take)
        held_terms = tasks(db, paired, take)
        left, right, _ = train_terms[0]
        scale = float(np.sqrt(np.mean((base[left] - base[right]) ** 2)))
        check(scale > 0., 'Scale')
        init = risk(base, held_terms, scale, False)[0]
        print(label, 'map', m.nnz, 'error', error, flush=True)
        frozen = parent['history'][label]
        check(scale == frozen['scale'], 'Frozen scale')
        heads, rec = fit_arms(f, response, m, ~take, base, groups, weights, scale,
                              frozen['models']['cone'])
        motions = {}
        origin = soft[ids].data.astype(float)
        for name, v in heads.items():
            order = f[4].cpu().numpy() if name == 'permuted' else None
            t = encode_response(f[0], response, v, order)
            _, mat, drift = encode(x, ref, c, p, t, 'both')
            pred = grid[take] + m[take] @ t
            val = match(q, mat, sub)
            err = verify_rounding(mat, x, bound[take], pred, val)
            scores[name][take] = lex[take] + val
            movement = np.abs(mat.data.astype(float) - origin)
            final = risk(scores[name], held_terms, scale, False)[0]
            motions[name] = dict(held=(final - init).tolist(), error=err, balance=drift,
                                 changed=int((movement > 0.).sum()), l1=float(movement.sum()))
        panel = evaluate(db, paired, {**old_scores, **scores}, take)
        for task, info in panel.items():
            for name in PRIOR:
                check(info['arms'][name] == frozen['tables'][task]['arms'][name], 'Ranks')
        records[label] = dict(scale=scale, peak=int(torch.cuda.max_memory_allocated()),
                              nnz=int(m.nnz), slots=int(x.nnz), error=error,
                              models=rec, motions=motions, tables=panel)
        print(label, panel['dual']['arms']['shared'], flush=True)
        del m, soft

    mask = np.isfinite(scores['shared'])
    scores.update(old_scores)
    check(small or mask.all(), 'Missing scores')
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    gates = {'all': screen(tables), 'outside': screen(outside)}
    passed = all(all(v.values()) for v in gates.values())
    out = dict(history=records, tables=tables, outside=outside, gate=gates, passed=passed)
    if not small:
        smoke = receipt('smoke')['scores']['history']['1']
        for name in ('models', 'motions', 'tables', 'scale', 'nnz', 'slots'):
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.149 Source-wise descent',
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
