"""Precommitted FIT replay of a signed slot student."""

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
from l1169_slotbounds import training
from l1170_run import INPUTS as PRIOR
from l1171_slotchoice import (ARMS, NEW, REG, SEED, corpus, encode, features, fit, imitation,
                            labels, permute, predict, screen)

PREVIOUS = 'radial-v1164'
PACK = 'slotpack-v1170'
INPUTS = {**PRIOR, PACK: '9fbbb04bdc08011d4f0a94f3aea83476a6ee4976e0ba83e9b1e9c6d7fe805fd3'}


def config():
    files = ['l1-171-slotchoice.md', 'l1171_slotchoice.py', 'l1171_run.py', 'test_l1171.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, reg=REG)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    for name, x in refs.items():
        check(np.array_equal(x, scores[name]), 'Prior scores')
    scores.update({k: np.full(len(keys), np.nan) for k in NEW})
    check(set(scores) == set(ARMS), 'Methods')
    df = np.bincount(d.indices, minlength=d.shape[1])
    pack = json.loads((Path('..') / PACK / 'results/fit.json').read_text())['scores']
    check(pack['gate'], 'No compatible repairs')
    records = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        rng = np.random.default_rng(SEED + i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        sem = match(q, doc, keys)
        base = sem + lex
        check(np.array_equal(scores['live'][take], base[take]), 'Zero point')
        qa, da = keys.T
        target = np.unique(qa[take])
        ref = pack['history'][label]['results']['fixed']
        tasks = training(db, paired, keys, take)
        ids, rank, sign = labels(doc, keys, q, take, tasks, base, ref)
        freq = corpus(doc, q, keys[~take])
        block, _, _, norm = features(doc, ids, freq)
        beta, stats = fit(block, rank, sign)
        ctrl, placebo = fit(block, *permute(block[3], rank, sign, rng))
        teacher = imitation(rank, sign, predict(block, beta))
        random = imitation(rank, sign, predict(block, ctrl))
        matrices, count = encode(doc, np.unique(da), freq, norm, beta, ctrl)
        actual = {'live': base}
        for name, mat in matrices.items():
            actual[name] = lex + match(q, mat, keys)
            scores[name][take] = actual[name][take]
        traffic = cost(q, q, target, df)
        check(traffic == prior['history'][label]['traffic'], 'Traffic')
        train = evaluate(db, paired, actual, ~take)
        table = evaluate(db, paired, scores, take)
        check(table['dual']['arms']['live'] == prior['history'][label]['tables']['dual']['arms']['live'], 'Ranks')
        records[label] = dict(beta=beta.tolist(), ctrl=ctrl.tolist(), norm=norm.tolist(),
                              stats=stats, null=placebo, train=train, tables=table, moves=count,
                              imitation=teacher, random=random, traffic=traffic)
        print(label, teacher, count['choice'], table['dual']['arms']['choice'], flush=True)
    active = np.isfinite(scores['choice'])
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.171 Slot choice',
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
