"""Keep semantic movements fixed and restore the lexical channel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l14_data import raw
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1245_run import SOURCE, SHA, inputs
from l1246_run import LISTS, INPUTS as PRIOR, subset
from l1264_lexreplay import ARMS, CHANNELS, FIELDS, PILOT, bm25, calibrate, evaluate

TEACHER = Path('../farvote-v1251')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name],
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    SOURCE.name: SHA,
}


def config():
    files = ['l1-264-lexreplay.md', 'l1264_run.py', 'l1264_lexreplay.py', 'test_l1264.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                channels=list(CHANNELS), arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    prior = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    slates = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    teacher = json.loads((TEACHER / 'results/fit.json').read_text())['scores']
    paths = raw('examples'), raw('products')
    history, hashes, prefix = {}, {}, {}
    for index, loc in enumerate(('es', 'jp')):
        path = LISTS / 'data' / (loc + '.npz')
        check(digest(path) == prior['hashes'][loc], 'Codes')
        with np.load(path, allow_pickle=False) as f:
            check(len(f['length']) == 2048, 'Lists')
            full = subset(f, 2048)
            data = subset(f, PILOT) if small else full
        n = len(data['length'])
        parts = list(inputs(loc, slates, 2048, paths))
        qs = [q for part in parts for q in part[0]]
        titles = [doc for part in parts for doc in part[1]]
        for j, k in enumerate(('length', 'grade')):
            check(np.array_equal(full[k], np.concatenate([p[2 + j] for p in parts])), 'Order')
        lex = np.column_stack([bm25(qs, titles, full['length'], c) for c in CHANNELS])
        scale = calibrate(full, lex)
        path = TEACHER / 'data' / (loc + '.npz')
        check(digest(path) == teacher['hashes'][loc], 'Teacher')
        with np.load(path, allow_pickle=False) as f:
            record, saved = evaluate(data, lex, scale, f['steps'][:n], f['values'][:n], n)
        history[str(index)] = dict(site=loc, **record)
        print(loc, record['shares'], record['passed'], flush=True)
        prefix[loc] = {}
        for key, v in saved.items():
            end = int(data['length'][:PILOT].sum()) if key == 'lex' else PILOT
            prefix[loc][key] = sha256(v[:end].tobytes()).hexdigest()
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    passed = not small and all(h['passed'] for h in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed,
                beyond=not small and all(h['beyond'] for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.264 Lexical retention', 'lexreplay', ARMS, FIELDS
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
