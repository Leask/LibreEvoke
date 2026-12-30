"""Audit training realizability with a full linear pre-head projection."""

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
from l1153_adapt import STEP, cost, reencode
from l1153_run import load, report, source, transform
from l1154_centered import actual as encode_extra
from l1155_run import INPUTS as PRIOR
from l1155_finiteband import (
    SEED, best, capture, compare, gradient, hypothetical, labels, shuffle,
)
from l1156_projection import ARMS, NEW, limit, project, screen

PARENT = 'finiteband-v1155'
INPUTS = {**PRIOR, PARENT: 'ff798d1bcba8f749cdc14bbb372cb1aad1cbd99597cae0b497667298099962f5'}


def config():
    files = ['l1-156-projection.md', 'l1156_projection.py', 'l1156_run.py', 'test_l1156.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, step=STEP)


def run(small):
    idle()
    db, paired, keys, q, d, tokens, frozen, refs, z = source()
    previous, archive = load(Path('..') / PARENT, 'data', 'fit')
    df = np.bincount(d.indices, minlength=d.shape[1])
    idle()
    model, _ = load_model()
    model.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    cols, a = capture(model, tokens, q, 'cuda')
    refs.update(prior=archive['prior'], context=archive['context'], one=archive['update'])
    weights = {}
    scores = {**refs, **{k: np.full(len(keys), np.nan) for k in NEW}}
    records = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, lex = transform(d, z, frozen, label)
        semantic = match(q, mat, keys)
        base = lex + semantic
        check(np.array_equal(base[take], refs['live'][take]), 'Score replay')
        terms = tasks(db, paired, ~take)
        target = np.unique(keys[take, 0])
        train = ~np.isin(tokens['owner'], target)
        changed = np.full((len(base), 64), np.nan, order='F')
        changed[~take] = hypothetical(keys, mat, cols, a, semantic, lex, ~take)
        utility = labels(keys[:, 0], base, changed, terms, q.shape[0])
        check(not utility[target].any() and not utility[a[:, 0] == 0.].any(), 'Target')
        oracle, rows, action = best(q, cols, a, utility)
        actual = lex + match(oracle, mat, keys)
        choice = np.full(len(a), -1)
        choice[rows] = action
        ix = choice[keys[:, 0]]
        expected = base.copy()
        used = ix >= 0
        expected[used] = changed[used, ix[used]]
        check(np.allclose(actual, expected, rtol=0., atol=1.e-12), 'Joint scores')
        force, before = compare(a, utility)
        fake, _ = compare(a, shuffle(utility))
        check(not force[target].any() and not fake[target].any(), 'Held force')
        grad = gradient(model, tokens, q, cols, force, 'cuda')
        placebo = gradient(model, tokens, q, cols, fake, 'cuda')
        delta, main, matrix, raw = project(tokens['h'], grad, train, True)
        shuffled, control, fake_matrix, _ = project(tokens['h'], placebo, train)
        weights[label + '_main'] = matrix
        weights[label + '_control'] = fake_matrix
        raw_step, raw_info = raw
        free, free_info = limit(grad.astype(float), grad, train)
        check(not free[~train].any(), 'Direct on held')
        encoded = reencode(model, tokens, q, delta, shuffled, 'cuda')
        other = encode_extra(model, tokens, q, {'raw': raw_step, 'free': free}, 'cuda')
        encoded['raw'] = other['raw']
        check((other['free'][target] != q[target]).nnz == 0, 'Direct changed target')
        training = dict(live=base, oracle=actual, free=lex + match(other['free'], mat, keys))
        traffic = {'live': cost(q, q, target, df)}
        stats = dict(before=before, active=int((a[:, 0] > 0.).sum()),
                     useful=len(rows), harmed=int((utility.min((1, 2)) < 0.).sum()),
                     signal=int(utility.any((1, 2)).sum()), positive=int((utility > 0.).sum()),
                     negative=int((utility < 0.).sum()), train=q.shape[0] - len(target))
        for key, x in encoded.items():
            current = lex + match(x, mat, keys)
            scores[key][take] = current[take]
            traffic[key] = cost(q, x, target, df)
            training[key] = current
        variants = dict(update=delta, shuffled=shuffled, free=free, raw=raw_step)
        for key, step in variants.items():
            dest = other['free'] if key == 'free' else encoded[key]
            _, values = capture(model, tokens, dest, 'cuda', cols, step)
            stats[key] = compare(a, utility, values)[1] - before
            stats[key + '_cross'] = int(((values[:, None, 8:] > values[:, :8, None])
                                         & (utility != 0.)).sum())
        stats['tables'] = evaluate(db, paired, training, ~take)
        old = previous['history'][label]['stats']
        for field in ('active', 'train', 'signal', 'useful', 'harmed', 'positive', 'negative', 'before'):
            check(old[field] == stats[field], 'Boundary drift')
        for name, t in stats['tables'].items():
            for k in ('oracle', 'live'):
                check(t['arms'][k] == old['tables'][name]['arms'][k], 'Training replay')
        print(label, 'fit', stats['free'], stats['raw'], stats['update'], flush=True)
        table = evaluate(db, paired, scores, take)
        for task, t in table.items():
            for k in ('live', 'soft'):
                check(t['arms'][k] == z['history'][label]['table'][task]['arms'][k], 'Ranks')
        records[label] = dict(stats=stats, main=main, control=control, free=free_info, raw=raw_info,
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
        path = DATA / 'weights.npz'
        with path.open('xb') as stream:
            np.savez(stream, **weights)
        out['weights'] = digest(path)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.156 Full pre-head projection',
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
