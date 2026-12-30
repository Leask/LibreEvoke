"""Estimate the increment from an ordinally tied reference query."""

import argparse
from contextlib import chdir
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l115_run import inputs
from l164_run import panel
from l175_ordinal import ordinal
from l1120_crossfit import check_split
from l1153_run import source, transform
from l168_run import states
from l1191_run import INPUTS as PRIOR, order_hash
from l1191_weakpairs import supply
from l1169_slotbounds import BUDGET, training
from l1189_funnel import rebuild
from l1192_weaksource import DRAWS, FIELDS, SEED, study

PREVIOUS = 'weakpairs-v1191'
INPUTS = {**PRIOR, PREVIOUS: '552f583b7e86014a91ebf3c3dd08ef062992cc479743fab2bfe625477d808d37'}


def config():
    files = ['l1-192-weaksource.md', 'l1192_weaksource.py', 'l1192_run.py', 'test_l1192.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), budget=BUDGET,
                draws=DRAWS, seed=SEED)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    path = Path('../eligible-v1182/results/fit.json')
    state = states(d, np.unique(db['ids']), 'document')
    prior = json.loads(path.read_text())['scores']['history']
    reference = json.loads(Path('../funnel-v1189/results/fit.json').read_text())['scores']['history']
    inventory = json.loads(Path('../weakpairs-v1191/results/fit.json').read_text())['scores']
    original, _, _ = panel(db)
    check(inventory['gate'], 'Insufficient evidence')
    for raw_id, compact in zip(original.T, keys.T):
        check(np.array_equal(np.unique(raw_id, return_inverse=True)[1], compact), 'Key map')
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    grade = ordinal(original, raw['rows'])
    records, saved = {}, {}
    for i in ([0] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        groups = training(db, paired, keys, take)
        doc, lex = transform(d, z, frozen, label)
        data = rebuild(db, paired, keys, q, doc, lex, take, state, i, prior[label])
        summary, packed = supply(original, raw['family'], db, np.where(take, -1, grade), take)
        check(dict(summary, order=order_hash(packed)) == inventory['history'][label], 'Source drift')
        r, null = study(keys, db['links'][db['group']], q, doc, take, groups, state, data,
                        reference[label], packed, i)
        saved[label + '_null'] = null
        records[label] = r
        saved[label] = np.array([r[k] for k in FIELDS])
        print(label, r, flush=True)
    gate = all(r['passed'] for r in records.values())
    out = dict(history=records, gate=gate)
    if not small:
        check(receipt('smoke')['scores']['history']['0'] == records['0'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.192 Ordinal contrast transfer',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for key in FIELDS:
                value = record[key]
                expected.setdefault('weaksource-' + key, []).append(value)
                task.get_logger().report_scalar('weaksource', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
