"""Learn a query-only policy from opposite-half utility."""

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
from l1249_credit import (
    ARMS, FIELDS, FITS, MID, PILOT, describe, encode, evaluate, fit, means, rank, targets, unit,
)

TEACHER = Path('../halfcross-v1248')
INPUTS = {**PRIOR, TEACHER.name: '572925ff6d5e01e9d3b2281e0d5f03e2853dc0f03b6c1c96b7c3f81af47467fd'}


def config():
    files = ['l1-249-credit.md', 'l1249_run.py', 'l1249_credit.py', 'test_l1249.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(digest(MODEL) == SPEC['sha256'], 'Projection')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                head=SPEC['sha256'], arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, mid=MID)


def inputs(loc, small, model, bank):
    lists = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    prior = json.loads((TEACHER / 'results/fit.json').read_text())['scores']
    check(prior['passed'], 'Teacher')
    n = PILOT if small else 2048
    for folder, meta in ((LISTS, lists), (TEACHER, prior)):
        check(digest(folder / 'data' / (loc + '.npz')) == meta['hashes'][loc], 'Data')
    with np.load(LISTS / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        rows = subset(f, n)
    with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        y, credit = targets(f['beta'][:n], f['values'][:n])
    x = describe(rows['qi'], rows['qw'].astype(float), model, bank)
    return rows, x, y, credit


def run(small):
    model, bank = head(), background()
    probes = data(PILOT if small else None)[0]
    sites = {k: inputs(k, small, model, bank) for k in ('es', 'jp')}
    history, hashes, prefix = {}, {}, {}
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        source, x, y, credit = sites[src]
        target, xt, yt, _ = sites[dst]
        train = dict(train_x=x, credit=credit, **y)
        prefix[src] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in train.items()}
        mid = {}
        if not small:
            check(prefix[src] == receipt('smoke')['scores']['prefix'][src], 'Pilot')
            early = fit(x[:MID], {k: v[:MID] for k, v in y.items()})
            mid = means(rank(subset(target, MID), xt[:MID], early)[0])
        params = fit(x, y)
        pairs = probes[dst]
        xp = describe(pairs['qi'], pairs['qw'].astype(float), model, bank)
        learned, gate, saved = evaluate(target, pairs, xt, xp, params)
        w = target['qw'][:1].astype(float)
        single = describe(target['qi'][:1], w, model, bank)
        isolated = encode(target['qi'][:1], w, single, params)
        for i, k in enumerate(ARMS):
            check(np.array_equal(isolated[k][0], saved['steps'][0, i]), 'Query isolation')
        alignment = {}
        for k in FITS:
            h = unit(np.einsum('qif,f->qi', xt, params[k]))
            alignment[k] = float((h * unit(yt['signed'])).sum(1).mean())
        n = int(y['signed'].any(1).sum())
        record = dict(source=src, destination=dst, nonzero=n, alignment=alignment,
                      beta={k: v.tolist() for k, v in params.items()}, middle=mid,
                      training=means(rank(source, x, params)[0]), gate=gate, learned=learned)
        history[str(index)] = record
        print(src, dst, n, learned['signed'], gate, flush=True)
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
    name, series, arms, fields = 'L1.249 Credit distillation', 'credit', (*ARMS, 'fair'), FIELDS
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
