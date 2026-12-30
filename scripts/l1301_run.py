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
from l1246_run import LISTS, subset
from l1292_run import checked
from l1293_run import MIX
from l1296_atomscale import lex
from l1301_scorecent import (
    ARMS, FIELDS, PILOT, RIDGE, SEED, design, evaluate, fit, predict, probe, promote, teachers,
)

TEACHER = Path('../farvote-v1251')
PAIRS = Path('../pairhybrid-v1293')
INPUTS = {
    PAIRS.name: 'ca18451bd2375334bb43a650f1402b2eb545dc279976098cc8f849bb074b6e64',
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    'thindcg-v1300': 'fb38427c6e808b61a6c1cae95dabd7c0b57779c4a3e9a62c897732296ba4c0b6',
    LISTS.name: '48fb3762447434cb33981a74d7a7e74b89f03ed5d290e4742435eb45fff6eb43',
    MIX.name: '1243bafb9ce57c08c8d8170ab793f11e6cf121292d7ec41bc9fe4b636ab0afa5',
}


def config():
    files = ['l1-301-scorecent.md', 'l1301_run.py', 'l1301_scorecent.py', 'test_l1301.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(digest(MODEL) == SPEC['sha256'], 'Head')
    return dict(head=SPEC['sha256'], ridge=RIDGE,
                inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, seed=SEED)


def source(loc, small):
    n = PILOT if small else 2048
    with checked(LISTS, loc) as f:
        rows = subset(f, n)
    with checked(MIX, loc) as f:
        offsets = lex(f['lex'][:len(rows['grade'])], f['scale'])
    check(len(rows['qi']) == n, 'Size')
    with checked(TEACHER, loc) as f:
        reference = f['steps'][:n, :, 0]
    return rows, offsets, reference


def run(small):
    prefix, history, hashes = {}, {}, {}
    bank = head()[0]
    probes = data(PILOT // 2 if small else None)[0]
    sites = {loc: source(loc, small) for loc in ('es', 'jp')}
    models = {}
    for loc, (rows, offsets, reference) in sites.items():
        state = teachers(rows, offsets, reference)
        x = design(rows, bank)
        state.update(x=x, coef=fit(x, state['axes'], state['counts']))
        models[loc] = state
    for src, loc in (('es', 'jp'), ('jp', 'es')):
        rows, offsets, _ = sites[loc]
        saved = models[src]
        coef = saved['coef']
        _, steps = predict(rows, bank, coef)
        xp, moves = predict(probes[loc], bank, coef)
        with checked(PAIRS, loc) as f:
            pv = probe(probes[loc], f, moves)
        learned, bounds, values = evaluate(rows, offsets, steps, pv)
        saved.update(steps=steps, xp=xp, moves=moves, paired=pv, values=values)
        prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        t = saved['teacher']
        teach = (t - t[..., -1:, :]).mean((0, 1, 2))
        record = dict(source=src, site=loc, learned=learned, bounds=bounds,
                      active=int((saved['counts'] > 0).sum()), teacher=teach.tolist(),
                      passed=promote(learned, bounds))
        history[str(len(history))] = record
        print(src, loc, record['active'], learned['residual'], flush=True)
    passed = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.301 Score residual', 'scorecent', ARMS, FIELDS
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
