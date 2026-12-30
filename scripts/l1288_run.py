"""Train an independent query-only motion and sign policy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1239_run import MODEL, SPEC, head
from l1268_run import INPUTS as PRIOR, PILOT, TEACHER, inputs
from l1287_pickmotion import ARMS as TEACHER_ARMS, FIELDS as TEACHER_FIELDS
from l1288_motionpower import (
    ARMS, FIELDS, RIDGE, SEED, actions, capture, design, evaluate, learn, responses, select,
    validate_teacher,
)

PREVIOUS = Path('../pickmotion-v1287')
INPUTS = {
    **PRIOR,
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    PREVIOUS.name: 'faee4017a61e97eb1a7e6bee0df4886bb5f6b2617e338e5701e62890ec92d6eb',
}


def config():
    files = ['l1-288-motionpower.md', 'l1288_run.py', 'l1288_motionpower.py', 'test_l1288.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Head')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                seed=SEED, ridge=RIDGE, head=SPEC['sha256'], arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    names = ('es', 'jp')
    sites = {k: inputs(k, small) for k in names}
    history, hashes, prefix, teachers, storage = {}, {}, {}, {}, {}
    for idx, loc in enumerate(names):
        rows = sites[loc][0]
        delta = actions(rows)
        n = len(delta)
        with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            axes = f['axes'][:n][:, :, [0, 7]]
            info, values = validate_teacher(rows, delta, axes, f['values'][:n])
        prefix[loc] = sha256(values[:PILOT].tobytes() + delta[:PILOT].tobytes()).hexdigest()
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Menu drift')
        teachers[str(idx)] = dict(site=loc, **info)
        storage[loc] = dict(delta=delta, axes=axes, values=values)
        print(loc, info['factors'], info['gate'], flush=True)
    proceed = small or all(t['gate'] for t in teachers.values())
    files = {}
    if proceed:
        bank = head()[0]
        probes = data(PILOT if small else None)[0]
        for idx, src in enumerate(names):
            x = storage[src]
            rows = sites[src][0]
            z = design(rows['qi'], rows['qw'], bank, x['delta'])
            response, active = responses(x['delta'], x['axes'])
            params = learn(z, response, active, idx)
            x.update(z=z, response=response, active=active, params=params)
        for idx, src in enumerate(names):
            dst = names[1 - idx]
            a, b = storage[src], storage[dst]
            params = a['params']
            rows, _, mix = sites[dst]
            learned, gate, tests, saved = evaluate(rows, probes[dst], mix, bank, b['delta'], b['z'], params)
            local = capture(select(a['z'], params), a['response'], a['active'])
            held = capture(saved['signals'], b['response'], b['active'])
            history[str(idx)] = dict(source=src, destination=dst, train=local, held=held,
                                     learned=learned, gate=gate, tests=tests)
            files[dst] = dict(**saved, **params, z=b['z'])
            print(src, dst, learned['power'], gate, flush=True)
    if not small:
        for loc in names:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, teacher=storage[loc]['values'], **files.get(loc, {}))
            hashes[loc] = digest(path)
    passed = not small and proceed and all(all(r['gate'].values()) for r in history.values())
    return dict(history=history, teachers=teachers, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name = 'L1.288 Motion power'
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    check(run(True) == receipt('smoke')['scores'], 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for series, arms, fields in (('teachers', TEACHER_ARMS, TEACHER_FIELDS),
                                     ('history', (*ARMS, 'fair'), FIELDS)):
            for label, record in report[series].items():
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
