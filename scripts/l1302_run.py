"""Refit whole-query samples and evaluate the original target cases."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1292_run import checked
from l1301_run import INPUTS as PRIOR, PAIRS, source
from l1302_sourceboot import (
    ARMS, DRAWS, FIELDS, PILOT, RIDGE, SEED, draw, ordinary, paired, project, refit, sense, summary,
)

LAST = Path('../scorecent-v1301')
INPUTS = {**PRIOR, LAST.name: 'd5a67b318ec746245fb41bede31552e34cffa71e26dc2d265f6fb45e6886d706'}


def config():
    files = ['l1-302-sourceboot.md', 'l1302_run.py', 'l1302_sourceboot.py', 'test_l1302.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, draws=DRAWS, ridge=RIDGE, seed=SEED)


def run(small):
    prefix, history, hashes = {}, {}, {}
    probes = data(16 if small else None)[0]
    for site, (src, loc) in enumerate((('es', 'jp'), ('jp', 'es'))):
        train, lex, _ = source(src, False)
        target, mix, _ = source(loc, small)
        weights = draw(len(train['qi']), PILOT if small else DRAWS, site)
        with checked(LAST, loc) as f, checked(LAST, src) as other:
            x, active = f['x'], (f['counts'] > 0).sum(1)
            features = other['x'][:len(target['qi'])]
            coef = refit(x, active, project(train, lex, x), weights)
            check(np.max(abs(coef[0] - f['coef'][:, :3].T)) < 1.e-10, 'Reference regression')
            scale, cosine = sense(features, coef)
            slates = ordinary(target, mix, features, coef, f['steps'], f['values'])
            with checked(PAIRS, loc) as frozen:
                dual = paired(probes[loc], f['xp'], coef, f['moves'], f['paired'], frozen)
        saved = dict(weights=weights, coef=coef, ordinary=slates, dual=dual, scale=scale, cosine=cosine)
        record = summary(saved)
        prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in dict(
            weights=weights[:5], coef=coef[:5], ordinary=slates[:32, :5], dual=dual[:16, :5]).items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[str(site)] = dict(source=src, site=loc, **record)
        print(src, loc, record['info'], flush=True)
    good = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=good)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.302 Source stability', 'sourceboot', ARMS, FIELDS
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
