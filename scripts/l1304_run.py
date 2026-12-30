"""Use the locked L1.301 student with two independent slot-price tables."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1255_run import INPUTS as BANKS, clean
from l1292_run import checked
from l1301_run import INPUTS as PRIOR, PAIRS, source
from l1301_scorecent import probe
from l1304_slotprice import ARMS, FIELDS, PILOT, evaluate, policy, promote, stress, variance

LAST = Path('../scorecent-v1301')
INPUTS = {
    **BANKS, **PRIOR,
    LAST.name: 'd5a67b318ec746245fb41bede31552e34cffa71e26dc2d265f6fb45e6886d706',
    'harmledger-v1303': '7320eea1a5be51d3f7dac60da127f16af1d2ba364294797e333ab7368d842487',
}


def config():
    files = ['l1-304-slotprice.md', 'l1304_run.py', 'l1304_slotprice.py', 'test_l1304.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    prefix, history, hashes = {}, {}, {}
    probes = data(16 if small else None)[0]
    banks = [a.astype(float).tocsc() for a in clean()]
    moments = np.stack([variance(a) for a in banks])
    for src, loc in (('es', 'jp'), ('jp', 'es')):
        rows, lex, _ = source(loc, small)
        with checked(LAST, loc) as old, checked(LAST, src) as other:
            coef = old['coef'][:, 0]
            steps = policy(rows, other['x'], coef, moments, old['steps'][:, 0])
            moves = policy(probes[loc], old['xp'], coef, moments, old['moves'][:, 0])
            with checked(PAIRS, loc) as f:
                paired = probe(probes[loc], f, moves)
            check(np.array_equal(paired[..., -2], old['paired'][:len(paired), ..., 0]), 'Probes')
            learned, values = evaluate(rows, lex, steps, paired, old['values'])
        risks = stress(rows['qi'], steps, banks)
        saved = dict(steps=steps, moves=moves, paired=paired, values=values, risks=risks, moments=moments)
        part = dict(moves=moves[:32], steps=steps[:32], paired=paired[:16],
                    values=values[:32], risks=risks, moments=moments)
        prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in part.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        record = dict(source=src, site=loc, learned=learned, risk=risks.mean(0).tolist(),
                      passed=promote(learned))
        history[str(len(history))] = record
        print(loc, learned['a'], learned['b'], flush=True)
    good = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=good)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.304 Slot prices', 'slotprice', ARMS, FIELDS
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
