"""Measure cross-site transfer of the directional residual."""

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
from l1246_run import INPUTS as PRIOR, LISTS, background, subset
from l1249_credit import FIELDS, MID, PILOT, describe
from l1252_turnfield import NAMES as ARMS, assess, diagnose, fit, replay, targets

TEACHER = Path('../farvote-v1251')
CREDIT = Path('../credit-v1249')
INPUTS = {
    **PRIOR,
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    CREDIT.name: '32a31509fac5fd236d9d523fda36009f0041f8b364ef474927898966cb054934',
}


def config():
    files = ['l1-252-turnfield.md', 'l1252_run.py', 'l1252_turnfield.py', 'test_l1252.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(digest(MODEL) == SPEC['sha256'], 'Projection')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                head=SPEC['sha256'], arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, mid=MID)


def inputs(loc, small, model, bank):
    lists = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    prior = json.loads((TEACHER / 'results/fit.json').read_text())['scores']
    check(not prior['passed'], 'Prior decision')
    n = PILOT if small else 2048
    for folder, meta in ((LISTS, lists), (TEACHER, prior)):
        check(digest(folder / 'data' / (loc + '.npz')) == meta['hashes'][loc], 'Data')
    with np.load(LISTS / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        rows = subset(f, n)
    with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        y = targets(f['axes'][:n])
    x = describe(rows['qi'], rows['qw'].astype(float), model, bank)
    return rows, x, y


def run(small):
    model, bank = head(), background()
    baseline = json.loads((CREDIT / 'results/fit.json').read_text())['scores']['history']
    probes = data(PILOT if small else None)[0]
    sites = {k: inputs(k, small, model, bank) for k in ('es', 'jp')}
    history, hashes, prefix = {}, {}, {}
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        source, x, y = sites[src]
        target, xt, yt = sites[dst]
        train = dict(train_x=x, **y)
        prefix[src] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in train.items()}
        mid = {}
        if not small:
            check(prefix[src] == receipt('smoke')['scores']['prefix'][src], 'Pilot')
            early, _ = fit(x[:MID], {k: v[:MID] for k, v in y.items()})
            mid = replay(subset(target, MID), xt[:MID], early)
        params, info = fit(x, y)
        pairs = probes[dst]
        xp = describe(pairs['qi'], pairs['qw'].astype(float), model, bank)
        ref = baseline[str(index)]
        check((ref['source'], ref['destination']) == (src, dst), 'Direction')
        prior = None if small else ref['learned']['signed']
        learned, gate, saved = assess(target, pairs, xt, xp, params, prior)
        diag = diagnose(xt, yt, params, saved)
        n = int((y['human'] - y['native_far']).any(1).sum())
        history[str(index)] = dict(source=src, destination=dst, nonzero=n, **info, **diag,
                                   beta={k: v.tolist() for k, v in params.items()}, middle=mid,
                                   training=replay(source, x, params), gate=gate, learned=learned)
        print(src, dst, info, learned['turn'], gate, flush=True)
        if not small:
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **train, **saved)
            hashes[dst] = digest(fp)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.252 Residual rotation', 'turnfield', (*ARMS, 'fair'), FIELDS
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
