"""Replay the reference move and all source refits on paired probes."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1292_run import checked
from l1302_run import LAST, PAIRS
from l1303_harmledger import ARMS, FIELDS, PILOT, QUORUM, ledger, reconstruct, summary

BOOT = Path('../sourceboot-v1302')
INPUTS = {
    BOOT.name: 'ad2e8eb1e8d7558a4f9d58a44ab597cd43233db13ef4733a24da2c003aedc97f',
    LAST.name: 'd5a67b318ec746245fb41bede31552e34cffa71e26dc2d265f6fb45e6886d706',
    PAIRS.name: 'ca18451bd2375334bb43a650f1402b2eb545dc279976098cc8f849bb074b6e64',
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
}


def config():
    files = ['l1-303-harmledger.md', 'l1303_run.py', 'l1303_harmledger.py', 'test_l1303.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, quorum=QUORUM)


def run(small):
    prefix, history, hashes = {}, {}, {}
    probes = data(PILOT if small else None)[0]
    for loc, rows in probes.items():
        n = len(rows['target'])
        with checked(LAST, loc) as old, checked(BOOT, loc) as boot, checked(PAIRS, loc) as frozen:
            saved = ledger(*reconstruct(rows, old['xp'], boot['coef'], old['moves'], frozen))
            check(np.array_equal(saved['effects'], boot['dual'][:n, :, 0]), 'Replay')
            check(np.array_equal(saved['base'], old['paired'][:n, ..., -1]), 'Base')
        record = summary(saved)
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[str(len(history))] = dict(site=loc, **record)
        print(loc, record['info'], flush=True)
    good = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=good)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.303 Loss recurrence', 'harmledger', ARMS, FIELDS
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
