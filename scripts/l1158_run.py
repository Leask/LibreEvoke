"""Exact policy expectations on the previously observed FIT queries."""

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
from l1153_adapt import STEP, cost
from l1153_run import load, source, transform
from l1154_centered import actual
from l1155_finiteband import capture, hypothetical
from l1157_run import INPUTS as PRIOR
from l1157_slotonly import SEED, apply, propose, restore
from l1158_attribution import ARMS, FIELDS, decompose, expected, pooled, traffic

PARENT = 'slotonly-v1157'
INPUTS = {**PRIOR, PARENT: '2177a65dffad4e210055f172cd84176291397ccf1e6905f52d4a93030f36ed38'}


def config():
    files = ['l1-158-attribution.md', 'l1158_attribution.py', 'l1158_run.py', 'test_l1158.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, step=STEP)


def verify(table, ref):
    for name in ('live', 'update'):
        check(np.allclose(table['arms'][name], ref['arms'][name], rtol=0., atol=1.e-12), 'Endpoints')
    check(all(table[key] == ref[key] for key in FIELDS), 'Populations')


def run(small):
    idle()
    db, paired, keys, q, d, tokens, frozen, _, z = source()
    previous, archive = load(Path('..') / PARENT, 'data', 'fit')
    df = np.bincount(d.indices, minlength=d.shape[1])
    idle()
    model, _ = load_model()
    model.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    cols, a = capture(model, tokens, q, 'cuda')
    fitted, weights = load(Path('../projection-v1156'), 'weights', 'weights')
    records = {}
    tasks = dict(dual=db['dual'], ordinary=db['ordinary'], agree=paired['agree'][0])
    decisions = np.full(len(a), -2)
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, lex = transform(d, z, frozen, label)
        target = np.unique(keys[take, 0])
        prior = previous['history'][label]
        info = fitted['history'][label]['main']
        delta = restore(tokens['h'], weights[label + '_main'], info)
        full = actual(model, tokens, q, {'new': delta}, 'cuda')['new']
        _, values = capture(model, tokens, full, 'cuda', cols, delta)
        action = propose(a, values)
        rows, old, new = action
        choice = np.full(len(a), -1)
        choice[rows] = old * 8 + new - 8
        decisions[target] = choice[target]
        student = apply(q, cols, a, action)
        semantic = match(q, mat, keys)
        base = lex + semantic
        score = lex + match(student, mat, keys)
        check(np.array_equal(score[take], archive['update'][take]), 'Frozen decision')
        check(cost(q, student, target, df) == prior['traffic']['update'], 'Posting replay')
        check(int((choice >= 0).sum()) == prior['counts']['update'] + prior['traffic']['update']['replaced'],
              'Action counts')
        swapped = hypothetical(keys, mat, cols, a, semantic, lex, np.ones(len(keys), dtype=bool))
        request = choice[keys[:, 0]]
        index = np.flatnonzero(request >= 0)
        check(np.allclose(score[index], swapped[index, request[index]], rtol=0., atol=1.e-12),
              'Single swap formula')
        result = records[label] = dict(traffic=traffic(q, cols, choice, target, df))
        for role, mask in [('train', ~take), ('tables', take)]:
            result[role] = {}
            for name, ix in tasks.items():
                sub = ix[mask[ix[:, 0]]]
                check(mask[sub].all(), 'Crossing')
                t = expected(keys[:, 0], base, swapped, sub, choice, db['group'], db['links'])
                verify(t, prior[role][name])
                result[role][name] = t
        print(label, result['tables']['dual']['arms']['uniform'][0], flush=True)

    out = dict(history=records, attribution={}, traffic={})
    for scope in ('all', 'outside'):
        selected = [h for k, h in records.items() if scope == 'all' or k != '0']
        table = {k: pooled([h['tables'][k] for h in selected]) for k in tasks}
        out['tables' if scope == 'all' else scope] = table
        out['attribution'][scope] = {k: decompose(t) for k, t in table.items()}
        out['traffic'][scope] = {k: sum(h['traffic'][k] for h in selected) for k in ARMS}
        if not small:
            for k, t in table.items():
                verify(t, previous['tables' if scope == 'all' else scope][k])
    out['direction'] = {k: all(np.all(np.array(t['dual'][k]) > 1.e-12)
                              for t in out['attribution'].values()) for k in ('incoming', 'outgoing')}
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        check((decisions >= -1).all() and (decisions < 64).all(), 'Coverage')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, decisions=decisions, cols=cols, values=a)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.158 Conditional action attribution',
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
