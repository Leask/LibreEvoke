"""Train a centered upstream direction and replay its predecessor."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1147_cone import tasks
from l1150_bilinear import benefit
from l1152_pairedzero import changes
from l1153_adapt import SEED, STEP, cost, gradient, permute, pullback, reencode
from l1153_run import INPUTS as PRIOR, load, source, transform
from l1154_centered import ARMS, NEW, actual, calibration, centered, decompose, screen

PARENT = 'adapt-v1153'
INPUTS = {**PRIOR, PARENT: '7f8ec50787888be14624ff6e41be8bf52ac413e94ed5d8acbaf0f0c7ce4b1725'}


def config():
    files = ['l1-154-centered.md', 'l1154_centered.py', 'l1154_run.py', 'test_l1154.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, step=STEP)


def report(db, paired, scores, mask, table):
    result = {}
    raw = dict(ordinary=db['ordinary'], dual=db['dual'], agree=paired['agree'][0])
    for task, ix in raw.items():
        sub = ix[mask[ix[:, 0]]]
        output = result[task] = {}
        t = table[task]['arms']
        for a, b in [('live', 'fixed'), ('fixed', 'token'), ('token', 'update'), ('live', 'update'),
                     ('live', 'prior'), ('live', 'constant'), ('live', 'complement'), ('constant', 'prior')]:
            r = changes(scores[a], scores[b], sub)
            check(t[b][0][0] - t[a][0][0] == r['gain'] - r['drop'], 'Flip accounting')
            output[a + '_' + b] = r
    return result


def run(small):
    idle()
    db, paired, keys, q, d, tokens, frozen, refs, z = source()
    previous, archive = load(Path('..') / PARENT, 'data', 'fit')
    df = np.bincount(d.indices, minlength=d.shape[1])
    idle()
    model, _ = load_model()
    model.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    perm = permute(tokens['owner'])
    scores = {**refs, **{k: np.full(len(keys), np.nan) for k in NEW}}
    records = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, lex = transform(d, z, frozen, label)
        base = lex + match(q, mat, keys)
        check(np.array_equal(base[take], refs['live'][take]), 'Score replay')
        terms = tasks(db, paired, ~take)
        left, right, _ = terms[0]
        scale = float(np.sqrt(np.mean((base[left] - base[right]) ** 2)))
        signal = benefit(base, terms, scale, take)
        target = np.unique(keys[take, 0])
        train = ~np.isin(tokens['owner'], target)
        force = pullback(q, mat, keys, signal)
        check(not force[target].any(), 'Held query')
        grad = gradient(model, tokens, q, force, 'cuda')
        check(not grad[~train].any(), 'Held token')
        delta, main = centered(tokens['h'], grad, train)
        shuffled, control = centered(tokens['h'], grad, train, perm)
        print(label, 'fit', main['rms'], main['predicted'], flush=True)
        encoded = reencode(model, tokens, q, delta, shuffled, 'cuda')
        shifts, fraction = decompose(tokens['h'], train, previous['history'][label]['main'])
        encoded.update(actual(model, tokens, q, shifts, 'cuda'))
        held = tasks(db, paired, take)
        traffic = {'live': cost(q, q, target, df)}
        losses = {}
        for key, x in encoded.items():
            current = lex + match(x, mat, keys)
            scores[key][take] = current[take]
            traffic[key] = cost(q, x, target, df)
            losses[key] = calibration(base, current, terms, held, scale)
        check(np.array_equal(scores['prior'][take], archive['update'][take]), 'Parent drift')
        table = evaluate(db, paired, scores, take)
        for task, t in table.items():
            for k in ('live', 'soft'):
                check(t['arms'][k] == z['history'][label]['table'][task]['arms'][k], 'Ranks')
        records[label] = dict(scale=scale, fraction=fraction, main=main, control=control, loss=losses,
                              tables=table, traffic=traffic, flips=report(db, paired, scores, take, table))
        print(label, table['dual']['arms']['update'], traffic['update'], flush=True)

    active = np.isfinite(scores['update'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={}, traffic={}, flips={}, peak=int(torch.cuda.max_memory_allocated()))
    for scope, mask in [('all', active), ('outside', active & (db['block'] != 0))]:
        rows = [h['traffic'] for k, h in records.items() if scope == 'all' or k != '0']
        traffic = {key: {j: sum(t[key][j] for t in rows) for j in rows[0][key]} for key in rows[0]}
        table = evaluate(db, paired, scores, mask)
        out['tables' if scope == 'all' else 'outside'] = table
        out['gate'][scope] = screen(table, traffic)
        out['traffic'][scope] = traffic
        out['flips'][scope] = report(db, paired, scores, mask, table)
    out['passed'] = all(all(g.values()) for g in out['gate'].values())
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.154 Centered pre-head',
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
