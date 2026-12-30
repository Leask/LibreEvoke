"""Check reachable TRAIN reversals without fitting a new model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1211_separate import evidence
from l1212_reachgrid import bound
from l1216_run import data
from l1292_run import checked
from l1294_mixreach import CELLS, FIELDS, PILOT, evaluate

LAST = Path('../pairhybrid-v1293')
INPUTS = {
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    LAST.name: 'ca18451bd2375334bb43a650f1402b2eb545dc279976098cc8f849bb074b6e64',
}


def config():
    files = ['l1-294-mixreach.md', 'l1294_run.py', 'l1294_mixreach.py', 'test_l1294.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(CELLS), fields=list(FIELDS), pilot=PILOT)


def verify_pure(rows, loc, summary):
    # L1.212 used a matched four-ray budget, not the L1.220 grid limit.
    w, _, _, h = evidence(rows)
    y = rows['target']
    h *= np.column_stack([y, -y]).reshape(-1, 1)
    with np.load(Path('../separate-v1211/data') / (loc + '.npz')) as src:
        old = src['step'].astype(float)
    shift = np.stack([bound(*args) for args in zip(w, h, old, strict=True)])
    before = (w * h).sum(1).reshape(-1, 2)
    after = ((w + shift) * h).sum(1).reshape(-1, 2)
    summary['legacy'] = int(((before <= 0.).any(1) & (after > 0.).all(1)).sum())
    check(summary['legacy'] == dict(es=55, jp=66)[loc], 'L1.212')
    check(summary['sensitive'] == dict(es=101, jp=165)[loc], 'L1.278')


def run(small):
    prior = json.loads((LAST / 'results/fit.json').read_text())['scores']
    rows = data(PILOT if small else None)[0]
    prefix, history, hashes = {}, {}, {}
    for loc, d in rows.items():
        n = len(d['qi'])
        with checked(LAST, loc) as f:
            learned, summary, saved = evaluate(d, f['semantic'][:n], f['signs'][:n],
                                               f['lexical'][:, :n], f['scale'])
        prefix[loc] = {k: sha256(v[:PILOT if k == 'baseline' else 2 * PILOT].tobytes()).hexdigest()
                       for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Prefix')
            verify_pure(d, loc, summary)
            records = [v for v in prior['history'].values() if v['site'] == loc]
            for v in records:
                name = ('word' if v['channel'] == 'word' else 'gram') + ('_a', '_b')[v['side']]
                now, old = learned[name], v['learned']
                check((now['base'], now['net']) == (old['base']['wins'], old['base']['net']), 'Replay')
                check((now['new'], now['lost']) == (old['dd']['repairs'], old['dd']['loss']), 'DD')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[str(len(history))] = dict(site=loc, learned=learned, summary=summary)
        print(loc, summary, flush=True)
    passed = not small and all(r['summary']['safe'] >= 10 for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.294 Mixed reach', 'mixreach', CELLS, FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for arm in arms:
                for field in fields:
                    key = arm + '_' + field
                    value = record['learned'][arm][field]
                    expected.setdefault(series + '-' + key, []).append(value)
                    task.get_logger().report_scalar(series, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
