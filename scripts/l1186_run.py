"""Paired selection effects at fixed per-item marginals."""

import argparse
import json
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
from l1185_run import INPUTS as PRIOR
from l1184_setchoice import NEW
from l1185_slotnull import SCOPES, bank
from l1186_coupling import ACTUAL, ARMS, FIELDS, study

PREVIOUS = 'slotnull-v1185'
INPUTS = {**PRIOR, PREVIOUS: '2beec11cac12b2bb8b9c46eb0dc7b77707145a1040466cae72f8d349ae0ef720'}


def config():
    files = ['l1-186-coupling.md', 'l1186_coupling.py', 'l1186_run.py', 'test_l1186.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS))


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    prior, scores = load(Path('../setchoice-v1184'), 'data', 'fit')
    _, actions = load(Path('../setchoice-v1184'), 'actions', 'actions')
    _, eligible = load(Path('../eligible-v1182'), 'actions', 'actions')
    token, _, h = states(d, np.unique(db['ids']), 'document')
    del h
    old = json.loads(Path('../slotnull-v1185/results/fit.json').read_text())['scores']['history']
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        peak = crown(token, doc.data, token >= 0)
        chosen = {k: actions[label + '_' + k] for k in NEW}
        chosen['eligible'] = eligible[label + '_eligible']
        y, width, p, stats = bank(q, doc, peak, keys, take, lex, scores, chosen)
        result, gross = study(db, keys, doc, peak, take, scores, chosen, y, width)
        del y, p
        ref = np.array(old[label]['series'])[1, :, 1:3]
        check(np.allclose(result[-2, :, :2], ref, rtol=0., atol=1.e-10), 'Independent draws')
        check(stats == old[label]['stats'], 'Original options')
        for j, name in enumerate(ACTUAL):
            t = prior['history'][label]['tables']['dual']['arms']
            expected = np.subtract(t[name], t['live'])[:, 0]
            check(np.array_equal(result[j, 0, :2], expected), 'Replayed changes')
        saved[label] = result
        records[label] = dict(gross=gross, series=result.tolist())
        print(label, gross, result[:, 0, 0], flush=True)
    out = dict(history=records, summary=sum(saved.values()).tolist())
    if not small:
        r = saved['4'][:, 0]
        deficit = r[-2, 0] - r[1:-2, 0].max()
        check(deficit > 0., 'Prior fold 4 deficit')
        out['coupled'] = bool(2 * (r[-2, 0] - r[-1, 0]) >= deficit)
        out['interaction'] = (2 * r[1:-2, 4] <= r[1:-2, 0]).tolist()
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.186 Shared atom priority',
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
