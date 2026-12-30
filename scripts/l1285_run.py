"""Check local continuous direction evidence on fixed query movements."""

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
from l1281_solidangle import CHUNK, COUNT
from l1285_localchoice import ARMS, EPS, FIELDS, REPS, SEED, run_site

PILOT = 32
BANKS = Path('../solidangle-v1281')
PREVIOUS = Path('../caseimpact-v1284')
INPUTS = {
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    BANKS.name: '591f259d9fdefbc2913a9934e11ad3a62abfc0ee52ec44bfd85401d785d4a72b',
    PREVIOUS.name: 'a9011383f601d06f6bf95c426c5d954a419c0a882a94b3799d9f3ffffca52ea9',
}


def config():
    files = ['l1-285-localchoice.md', 'l1285_run.py', 'l1285_localchoice.py', 'test_l1285.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['stable'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, count=COUNT, chunk=CHUNK,
                eps=EPS, seed=SEED, reps=REPS)


def run(small):
    rows = data(PILOT if small else None)[0]
    count = CHUNK if small else COUNT
    banks = json.loads((BANKS / 'results/fit.json').read_text())['scores']
    history, hashes, prefix = {}, {}, {}
    bank = head()[0]
    for idx, record in banks['history'].items():
        src = record['source']
        archive = BANKS / 'data' / (src + '.npz')
        check(digest(archive) == banks['hashes'][src], 'Sphere')
        with np.load(archive, allow_pickle=False) as f:
            axes = f['axes'][:, 0, :count]
            states = f['sphere'][:, :count, :, :len(rows[src]['qi'])]
        info, arrays = run_site(rows[src], bank, axes, states, int(idx), 32 if small else REPS)
        history[idx] = dict(source=src, **info)
        prefix[src] = sha256(arrays['signs'][:, :CHUNK, :2 * PILOT].tobytes()).hexdigest()
        if not small:
            path = DATA / (src + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **arrays)
            hashes[src] = digest(path)
        print(src, info['lower'], info['passed'], flush=True)
    if not small:
        check(prefix == receipt('smoke')['scores']['prefix'], 'Prefix')
    both = all(x['passed'] for x in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=not small and both)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.285 Local signs', 'localchoice', ARMS, FIELDS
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
