"""Train source-only residual students, then exchange whole markets."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1239_run import MODEL, SPEC, head
from l1292_run import checked
from l1301_run import INPUTS as PRIOR, PAIRS, source
from l1301_scorecent import probe, teachers
from l1307_neighborvote import (
    ARMS, FIELDS, PILOT, RIDGE, SEED, evaluate, features, learn, policy, predict, promote, reduction,
)

LAST = Path('../scorecent-v1301')
INPUTS = {
    **PRIOR,
    LAST.name: 'd5a67b318ec746245fb41bede31552e34cffa71e26dc2d265f6fb45e6886d706',
    'crossrisk-v1306': 'fa805f18188e981ea14859a4def4ac84cc6d6cf1362f684f94d274ddc105339f',
}


def config():
    files = ['l1-307-neighborvote.md', 'l1307_run.py', 'l1307_neighborvote.py', 'test_l1307.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(digest(MODEL) == SPEC['sha256'], 'Head')
    return dict(head=SPEC['sha256'], ridge=RIDGE,
                inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, seed=SEED)


def run(small):
    prefix, history, hashes = {}, {}, {}
    bank = head()[0]
    probes = data(PILOT // 2 if small else None)[0]
    sites = {k: source(k, small) for k in ('es', 'jp')}
    states = {}
    for site, (rows, block, ref) in sites.items():
        t = teachers(rows, block, ref)
        feat = features(rows, bank)
        beta = learn(feat, t['axes'], t['counts'])
        states[site] = (feat, beta, t)
    for src, loc in (('es', 'jp'), ('jp', 'es')):
        rows, offsets, _ = sites[loc]
        beta = states[src][1]
        feat, _, dst = states[loc]
        parts = predict(feat, beta)
        steps = policy(rows, parts)
        single = {k: rows[k][:1] for k in ('qi', 'qw')}
        solo = policy(single, predict(features(single, bank), beta))
        check(np.array_equal(solo, steps[:1]), 'Singleton')
        xp = predict(features(probes[loc], bank), beta)
        moves = policy(probes[loc], xp)
        if not small:
            with checked(LAST, loc) as old:
                check(np.array_equal(steps[:, 1:3], old['steps'][:, :2]), 'Original steps')
                check(np.array_equal(moves[:, 1:3], old['moves'][:, :2]), 'Original probes')
        with checked(PAIRS, loc) as f:
            paired = probe(probes[loc], f, moves)
        learned, bounds, values = evaluate(rows, offsets, steps, paired)
        gain = reduction(parts, dst['axes'], dst['counts'])
        saved = dict(coef=beta, parts=parts, xp=xp, steps=steps, moves=moves, paired=paired, values=values)
        prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        changed = int((steps[:, 0] != steps[:, 1]).any(1).sum())
        history[str(len(history))] = dict(source=src, site=loc, learned=learned, bounds=bounds,
                                          changed=changed, gain=gain, passed=promote(learned, bounds))
        print(src, loc, 'changed', changed, gain, learned['graph'], flush=True)
    passed = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.307 Orthogonal neighbor vote', 'neighborvote', ARMS, FIELDS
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
