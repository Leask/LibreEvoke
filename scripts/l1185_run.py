"""Exact slot expectations for the original eligible head."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source, transform
from l168_run import states
from l1181_tokenreach import crown
from l1184_run import INPUTS as PRIOR
from l1184_setchoice import NEW
from l1185_slotnull import ARMS, FIELDS, SCOPES, audit, bank

PREVIOUS = 'setchoice-v1184'
INPUTS = {**PRIOR, PREVIOUS: '78d8dd9ada767efab9dd3ba982b18df6af45ea56cf0044b5f07f7f55fb8e7f34'}


def config():
    files = ['l1-185-slotnull.md', 'l1185_slotnull.py', 'l1185_run.py', 'test_l1185.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS))


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    _, actions = load(Path('..') / PREVIOUS, 'actions', 'actions')
    _, eligible = load(Path('../eligible-v1182'), 'actions', 'actions')
    token, _, h = states(d, np.unique(db['ids']), 'document')
    del h
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        peak = crown(token, doc.data, token >= 0)
        chosen = {k: actions[label + '_' + k] for k in NEW}
        chosen['eligible'] = eligible[label + '_eligible']
        y, width, p, stats = bank(q, doc, peak, keys, take, lex, scores, chosen)
        result = audit(db, paired, keys, take, scores, y, width, p)
        del y, p
        saved[label] = result
        records[label] = dict(stats=stats, series=result.tolist())
        print(label, stats, result[:, 0, 1], flush=True)
    total = sum(saved.values())
    out = dict(history=records, summary=total.tolist())
    if not small:
        out['other'] = (total - saved['4']).tolist()
        gap = total[0] - total[1:]
        out['advantage'] = (gap[:, :, 1:3] > 1.e-10).all(axis=(1, 2)).tolist()
        for j, scope in enumerate(('tables', 'outside')):
            for index, name in enumerate(FIELDS):
                task = 'dual' if name == 'net' else name
                ref = prior[scope][task]['arms']
                diff = np.subtract(ref['eligible'], ref['live'])[int(name == 'net'), [0, 2]]
                check(np.allclose(diff, total[0, 2*j:2*j + 2, index],
                                  rtol=0., atol=1.e-12), 'Replay')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.185 Exact slot expectations',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name, matrix in zip(ARMS, report['summary']):
            for scope, row in zip(SCOPES, matrix):
                for key, value in zip(FIELDS, row):
                    tag = scope + '-' + key
                    expected[name + '-' + tag] = [value]
                    task.get_logger().report_scalar(name, tag, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
