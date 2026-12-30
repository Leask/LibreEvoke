"""Account for identity exposure in the frozen contrast architecture."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1233_selfgap import ARMS, FIELDS, ROLES, SIZE, evaluate

PREV = Path('../labeldelta-v1232')
REVIEW = '9937d7efae674d9f7fbe8996af1ea7ce87352f2c166cbea995f437be2825b61f'


def config():
    files = ['l1-233-selfgap.md', 'l1233_selfgap.py', 'l1233_run.py', 'test_l1233.py']
    inputs = {SOURCE.name: SHA, PREV.name: REVIEW}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, size=SIZE, arms=list(ARMS), fields=list(FIELDS))


def run(small):
    check(not json.loads((PREV / 'results/fit.json').read_text())['scores']['passed'], 'Prior')
    sources, _ = data(None)
    targets = data(CHUNK)[0] if small else sources
    check(SIZE + 1 == min(len(s['target']) for s in sources.values()), 'Count')
    history, prefix, hashes = {}, {}, {}
    for i, name in enumerate(('es', 'jp')):
        other = 'jp' if name == 'es' else 'es'
        result, saved = evaluate(sources[name], sources[other], targets[name])
        history[str(i)] = dict(destination=name, **result)
        prefix[name] = {k: sha256(v[:CHUNK].tobytes()).hexdigest() for k, v in saved.items()}
        print(name, result['gate'], flush=True)
        if not small:
            check(prefix[name] == receipt('smoke')['scores']['prefix'][name], 'Prefix drift')
            path = DATA / (name + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[name] = digest(path)
    direction = {k: all(h['gate'][k]['direction'] for h in history.values()) for k in ROLES}
    return dict(history=history, hashes=hashes, prefix=prefix, direction=direction)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.233 Self exposure', 'selfgap', ARMS, FIELDS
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
