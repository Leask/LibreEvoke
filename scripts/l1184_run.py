"""Fit the correct slot set at fixed activation and sign."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1153_adapt import cost
from l1153_run import load, source, transform
from l168_run import states
from l1169_slotbounds import training
from l1171_slotchoice import REG, corpus
from l1181_tokenreach import crown
from l1182_run import INPUTS as PRIOR
from l1184_setchoice import (ARMS, NEW, SEED, changes, design, labels, predict, rescore, screen,
                            train, training_sets)

PREVIOUS = 'eligible-v1182'
INPUTS = {**PRIOR, 'substitute-v1183': 'dcbe7885cd3466c4d194eeea92b78e0676ce6ff11dc3e0fc73695c95b257522b'}


def config():
    files = ['l1-184-setchoice.md', 'l1184_setchoice.py', 'l1184_run.py', 'test_l1184.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, fraction=.25, reg=REG)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    _, old = load(Path('..') / PREVIOUS, 'actions', 'actions')
    reference = json.loads(Path('../substitute-v1183/results/fit.json').read_text())['scores']
    check(reference['gate'] and not set(scores).intersection(NEW), 'Supervision')
    scores.update({k: np.full(len(keys), np.nan) for k in NEW})
    check(set(scores) == set(ARMS), 'Methods')
    df = np.bincount(d.indices, minlength=d.shape[1])
    token, _, h = states(d, np.unique(db['ids']), 'document')
    records, actions = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        sem = match(q, doc, keys)
        base = sem + lex
        check(np.array_equal(scores['live'][take], base[take]), 'Zero point')
        target = np.unique(keys[take, 0])
        peak = crown(token, doc.data, token >= 0)
        tasks = training(db, paired, keys, take)
        ids, sign, original, safe = training_sets(q, doc, keys, take, base, tasks, peak,
                                                    reference['history'][label])
        freq = corpus(doc, q, keys[~take])
        block, atom, norm = design(doc, peak, token, h, ids, freq)
        masks = labels(block, ids, atom, original, safe, SEED + i)
        held = np.unique(keys[take, 1])
        check(not np.intersect1d(held, ids).size, 'Held label')
        fixed = old[label + '_eligible']
        active = fixed != 0
        chosen = held[active]
        direction = np.sign(fixed[active])
        before = rescore(doc, q, keys, lex, take, chosen, np.abs(fixed[active]) - 1, direction)
        check(np.array_equal(before, scores['eligible'][take]), 'Prior actions')
        rows = db['dual']
        rows = rows[take[rows[:, 0]]]
        report = {}
        for name in NEW:
            beta, steps = train(block, sign, masks[name], name == 'uniform_set')
            seen = predict(block, sign, beta)
            oracle = base.copy()
            oracle[~take] = rescore(doc, q, keys, lex, ~take, ids, atom[seen], sign)
            train_diff = changes(tasks['dual'], base, oracle)
            report[name] = dict(steps=steps, train=train_diff,
                                hits=int(masks['set_value'][seen].sum()),
                                single=int(masks['single'][seen].sum()))
            actions[label + '_theta_' + name] = beta
        actions[label + '_norm'] = norm
        changed = {k: fixed.copy() for k in NEW}
        for j in range(0, len(chosen), 512):
            sl = slice(j, j + 512)
            part, cols, _ = design(doc, peak, token, h, chosen[sl], freq, norm)
            for name in NEW:
                beta = actions[label + '_theta_' + name]
                decision = predict(part, direction[sl], beta)
                changed[name][np.flatnonzero(active)[sl]] = direction[sl] * (1 + cols[decision])
        for name in NEW:
            raw = changed[name]
            check(np.array_equal(np.sign(raw), np.sign(fixed)), 'Changed activation')
            actions[label + '_' + name] = raw
            out = rescore(doc, q, keys, lex, take, chosen, np.abs(raw[active]) - 1, direction)
            scores[name][take] = out
            visible = np.unique(keys[take, 1][out != base[take]])
            report[name].update(visible=len(visible), swapped=int((raw != fixed).sum()),
                                held=changes(rows, base, scores[name]))
        traffic = cost(q, q, target, df)
        check(traffic == prior['history'][label]['traffic'], 'Traffic')
        table = evaluate(db, paired, scores, take)
        records[label] = dict(moves=len(chosen), items=len(ids), report=report, tables=table, traffic=traffic)
        print(label, len(ids), len(chosen), report['set_value'], flush=True)
    active = np.isfinite(scores['set_value'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={})
    for scope, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table = evaluate(db, paired, scores, mask)
        out[scope] = table
        out['gate'][scope] = screen(table)
    out['passed'] = all(all(g.values()) for g in out['gate'].values())
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores)
        out['data'] = digest(path)
        path = DATA / 'actions.npz'
        with path.open('xb') as stream:
            np.savez(stream, **actions)
        out['actions'] = digest(path)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.184 Set likelihood at fixed activation',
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
