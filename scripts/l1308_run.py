"""Test signed supervision on the other products of the same query."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1239_run import MODEL, SPEC, head
from l1292_run import checked
from l1299_run import source
from l1307_run import INPUTS as PRIOR, LAST
from l1308_repeatspace import ARMS, FIELDS, PILOT, SEED, evaluate, replay

INPUTS = {**PRIOR, 'neighborvote-v1307': '7cf0c88049701f2f79b7f91aea5b452aa450dbd5b9d2aab5726d69be0b020bca'}


def config():
    files = ['l1-308-repeatspace.md', 'l1308_run.py', 'l1308_repeatspace.py', 'test_l1308.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(digest(MODEL) == SPEC['sha256'], 'Head')
    return dict(head=SPEC['sha256'],
                inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, seed=SEED)


def run(small):
    history, prefix, hashes = {}, {}, {}
    bank = head()[0]
    for site, src in (('es', 'jp'), ('jp', 'es')):
        rows, offsets = source(site, small)
        n = len(rows['qi'])
        # The old files use destination keys but contain the source targets.
        with checked(LAST, src) as old:
            saved = replay(rows, offsets, bank, old['axes'][:n, :, 0], old['teacher'][:n])
        record = evaluate(saved)
        prefix[site] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[site] == receipt('smoke')['scores']['prefix'][site], 'Pilot drift')
            path = DATA / (site + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[site] = digest(path)
        history[str(len(history))] = dict(site=site, **record)
        print(site, record['active'], record['agreement'], record['passed'], flush=True)
    passed = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.308 Signed repeatability', 'repeatspace', ARMS, FIELDS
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
