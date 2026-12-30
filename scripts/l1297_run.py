"""Compare finite crossing objectives at fixed document-head capacity."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1292_run import checked
from l1296_atomscale import ARMS, FIELDS, PILOT, evaluate, passed, score
from l1296_run import INPUTS as PRIOR, probe, source
from l1297_rankwindow import HALF, rounding, train

LAST = Path('../atomscale-v1296')
INPUTS = {**PRIOR, LAST.name: '5b57d9690397dc3bafb5a72748c89f33ea57975aed0189b54da255cf6b69251a'}


def config():
    files = ['l1-297-rankwindow.md', 'l1297_run.py', 'l1297_rankwindow.py', 'test_l1297.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, half=HALF)


def run(small):
    models = {k: source(k, small) for k in ('es', 'jp')}
    heads = {k: train(v) for k, v in models.items()}
    probes = data(PILOT // 2 if small else None)[0]
    prefix, history, hashes = {}, {}, {}
    for src, loc in (('es', 'jp'), ('jp', 'es')):
        _, _, bank, old, temp, pairs, original = models[src]
        rows, offsets = models[loc][:2]
        pars, gradient = heads[src]
        old_s = score(rows, bank, old[:, 0])[0]
        old_m = probe(loc, probes[loc], bank, old[:, 0])[0]
        prior, old_c, _ = evaluate(rows, old_s, offsets, old_m)
        if not small:
            with checked(LAST, loc) as f:
                for name, array in dict(slates=old_s, margins=old_m, cells=old_c,
                                        params=old, train=original, bank=bank).items():
                    check(np.array_equal(f[name], array), 'Logistic drift: ' + name)
        design = score(rows, bank)[0]
        audit = rounding(rows, offsets, design, old[0, 0], old_s[:, 0])
        delta = prior['relative']['accuracy'] - prior['base']['accuracy']
        check(abs(audit['continuous'] + audit['rounding'] - delta) < 1.e-10, 'Accuracy ledger')
        slates, err = score(rows, bank, pars[:, 0])
        margins, other = probe(loc, probes[loc], bank, pars[:, 0])
        learned, cells, values = evaluate(rows, slates, offsets, margins)
        saved = dict(params=pars, slates=slates, margins=margins,
                     cells=cells, values=values, design=design)
        prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        held = all(learned['relative'][k] >= prior['relative'][k] for k in FIELDS)
        record = dict(source=src, site=loc, pairs=pairs, temp=temp, params=pars.tolist(),
                      error=max(err, other), learned=learned, passed=passed(learned) and held,
                      gradient=gradient, audit=audit)
        history[str(len(history))] = record
        print(src, loc, pairs, pars[:, 0].tolist(), learned['relative'], flush=True)
    good = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=good)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.297 Rank window', 'rankwindow', ARMS, FIELDS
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
        pilot = receipt('smoke')['scores']
        check(run(True) == pilot, 'Pilot replay')
        report = run(False)
        report['pilot'] = pilot['prefix']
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
