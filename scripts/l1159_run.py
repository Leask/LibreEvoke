"""Trace finite action targets through frozen fitted maps."""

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
from l1120_crossfit import check_split
from l1116_masssplit import evaluate
from l1147_cone import tasks
from l1153_adapt import STEP
from l1153_run import load, source, transform
from l1154_centered import actual
from l1155_finiteband import capture, compare, gradient, hypothetical, labels
from l1157_slotonly import SEED, apply, propose
from l1158_run import INPUTS as PRIOR
from l1159_influence import ARMS, decompose, group_ids

PARENT = 'attribution-v1158'
INPUTS = {**PRIOR, PARENT: 'b6383b06384fc5bffd954d76b2ea0cc92d9ada58e93a8cbc3bdc839ac7256c40'}


def config():
    files = ['l1-159-influence.md', 'l1159_influence.py', 'l1159_run.py', 'test_l1159.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, step=STEP)


def run(small):
    idle()
    db, paired, keys, q, d, tokens, frozen, refs, z = source()
    _, archive = load(Path('..') / PARENT, 'data', 'fit')
    idle()
    model, _ = load_model()
    model.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    cols, a = capture(model, tokens, q, 'cuda')
    fitted, weights = load(Path('../projection-v1156'), 'weights', 'weights')
    records = {}
    check(np.array_equal(a, archive['values']) and np.array_equal(cols, archive['cols']), 'Band')
    previous, scores = load(Path('../slotonly-v1157'), 'data', 'fit')
    owner = tokens['owner']
    links = group_ids(keys, db['links'][db['group']], len(a))[owner]
    saved = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, lex = transform(d, z, frozen, label)
        prior = previous['history'][label]
        info = fitted['history'][label]['main']
        semantic = match(q, mat, keys)
        base = lex + semantic
        check(np.array_equal(base[take], refs['live'][take]), 'Score replay')
        terms = tasks(db, paired, ~take)
        target = np.unique(keys[take, 0])
        train = ~np.isin(owner, target)
        changed = np.full((len(base), 64), np.nan, order='F')
        changed[~take] = hypothetical(keys, mat, cols, a, semantic, lex, ~take)
        utility = labels(keys[:, 0], base, changed, terms, q.shape[0])
        check(not utility[target].any() and not utility[a[:, 0] == 0.].any(), 'Target')
        force, _ = compare(a, utility)
        grad = gradient(model, tokens, q, cols, force, 'cuda')
        shifts, shares, error = decompose(tokens['h'], grad, train, owner, links,
                                           weights[label + '_main'], info)
        encoded = actual(model, tokens, q, shifts, 'cuda')
        count, motion, predictions = {}, {}, {'live': base}
        for k, step in shifts.items():
            _, values = capture(model, tokens, encoded[k], 'cuda', cols, step)
            action = propose(a, values)
            rows, old, new = action
            choice = np.full(len(a), -1)
            choice[rows] = old * 8 + new - 8
            chosen = apply(q, cols, a, action)
            scored = lex + match(chosen, mat, keys)
            if k == 'full':
                check(np.array_equal(choice[target], archive['decisions'][target]), 'Actions')
                check(np.array_equal(scored[take], scores['update'][take]), 'Score replay')
            else:
                check(not (choice[target] >= 0).any(), 'Held intervention')
            saved[label + '_' + k] = choice.astype('i1')
            count[k] = int(len(rows) - (choice[target] >= 0).sum())
            motion[k] = float(np.sqrt(np.mean(np.sum(step[train] ** 2, axis=1))))
            predictions[k] = scored
        check(count['full'] == prior['counts']['update'], 'Training action count')
        table = evaluate(db, paired, predictions, ~take)
        for task, t in table.items():
            check(t['arms']['full'] == prior['train'][task]['arms']['update'], 'Train replay')
        dual = table['dual']['arms']
        gate = dict(dot=shares['external']['dot'] > 0.)
        for k in ('external', 'restored'):
            gate[k] = bool(np.all(np.asarray(dual[k]) > np.asarray(dual['live']) + 1.e-12))
        records[label] = dict(tables=table, shares=shares, residual=error, gate=gate,
                              motion=motion, count=count, queries=len(a) - len(target))
        print(label, shares, {k: dual[k][0][0] for k in ARMS}, flush=True)
    out = dict(history=records,
               passed=all(all(r['gate'].values()) for r in records.values()))
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **saved)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.159 Training label influence',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name in ('dual', 'ordinary', 'agree'):
                for key, stats in record['tables'][name]['arms'].items():
                    value = stats[0][1]
                    signal = name + '-' + key
                    expected.setdefault(signal, []).append(value)
                    task.get_logger().report_scalar(name, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
