"""Evaluate exact finite influence without changing any stored split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l1216_run import data
from l1281_solidangle import CHUNK as PREFIX, COUNT
from l1284_caseimpact import ARMS, CHUNK, FIELDS, native, run_site

PILOT = 32
BANKS = Path('../solidangle-v1281')
PREVIOUS = Path('../pairedaxes-v1283')
INPUTS = {
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    BANKS.name: '591f259d9fdefbc2913a9934e11ad3a62abfc0ee52ec44bfd85401d785d4a72b',
    PREVIOUS.name: 'ef78699e2e5e1b705130b8a60778bef889f2f8b11a7a60def88593b48b97169c',
}


def config():
    files = ['l1-284-caseimpact.md', 'l1284_run.py', 'l1284_caseimpact.py', 'test_l1284.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, count=COUNT, chunk=CHUNK, prefix=PREFIX)


def packed(path, scores, src, field, count, n):
    file = path / 'data' / (src + '.npz')
    check(digest(file) == scores['hashes'][src], 'Input data')
    with np.load(file, allow_pickle=False) as f:
        return f[field][:, :count, :, :n]


def run(small):
    rows = data(PILOT if small else None)[0]
    count = PREFIX if small else COUNT
    banks = json.loads((BANKS / 'results/fit.json').read_text())['scores']
    cross = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    kind = 'smoke' if small else 'fit'
    previous = json.loads((PREVIOUS / 'results' / (kind + '.json')).read_text())['scores']
    history, prefix = {}, {}
    for idx, record in previous['history'].items():
        src, dst = record['source'], record['destination']
        source = packed(BANKS, banks, src, 'sphere', count, len(rows[src]['qi']))
        dest = packed(PREVIOUS, cross, src, 'cross', count, len(rows[dst]['qi']))
        base = native(rows[src])
        info = run_site(source, dest, base)
        for arm in ARMS:
            n = record['learned'][arm]['chosen']
            check(info['learned'][arm]['chosen'] == n, 'Membership')
            if n:
                original = np.array(info['tables'][arm]['original'])
                gap = 2 * np.array(record['tables'][arm]['odd'][:2])
                check(np.max(abs(original / n - gap)) < 1.e-10, 'Intact gap')
        history[idx] = dict(source=src, destination=dst, **info)
        raw = base[:PILOT].tobytes()
        for z in (source, dest):
            raw += z[:, :PREFIX, :, :2 * PILOT].tobytes()
        prefix[src] = sha256(raw).hexdigest()
        print(src, info['learned'], flush=True)
    if not small:
        check(prefix == receipt('smoke')['scores']['prefix'], 'Prefix')
    both = all(x['stable'] for x in history.values())
    return dict(history=history, prefix=prefix, stable=not small and both)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.284 Episode influence', 'caseimpact', ARMS, FIELDS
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
