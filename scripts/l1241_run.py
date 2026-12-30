"""Cross-market training on physical one-entry effects."""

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
from l1241_edgefit import ARMS, FIELDS, GRID, evaluate, fit

PREV = Path('../physical-v1240')
SHA240 = 'e8bdce45c80f455dbf0a8a1cee16d8239dcd05688814ffe0fe88d061f212264a'


def config():
    files = ['l1-241-edgefit.md', 'l1241_run.py', 'l1241_edgefit.py', 'test_l1241.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA240}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                chunk=CHUNK, arms=list(ARMS), fields=list(FIELDS), grid=GRID)


def run(small):
    sources, _ = data(None)
    targets = data(CHUNK)[0] if small else sources
    prior = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(prior['decision'] == dict(largest=False, protected=True), 'Gate')
    history, prefix, hashes = {}, {}, {}
    for i, loc in enumerate(('es', 'jp')):
        src = 'jp' if loc == 'es' else 'es'
        params, info = fit(sources[src])
        result, saved = evaluate(targets[loc], params)
        history[str(i)] = dict(source=src, destination=loc, fit=info, beta=params.tolist(), **result)
        prefix[loc] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, info['active'], result['learned']['smooth'], flush=True)
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot mismatch')
            for k in ('raw', 'base', 'heaviest'):
                ref = prior['history'][loc]['actual'][k]
                scores = result['learned'][k]
                check((scores['wins'], scores['net'], scores['private']) ==
                      (ref['w'], ref['net'], ref['private']), 'Replay')
            train, _ = evaluate(sources[src], params)
            history[str(i)]['training'] = train['learned']
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    passed = all(r['ranking'] and r['retained'] for r in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.241 Two endpoints', 'edgefit', ARMS, FIELDS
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
