"""Fit ordinary TRAIN lists and transfer without a query-side change."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1246_run import LISTS, subset
from l1292_run import checked
from l1293_run import MIX
from l1296_atomscale import (
    ARMS, FIELDS, PILOT, RIDGE, SEED, contrasts, evaluate, fit, lex, passed, reference, score,
)

PAIRS = Path('../pairhybrid-v1293')
INPUTS = {
    LISTS.name: '48fb3762447434cb33981a74d7a7e74b89f03ed5d290e4742435eb45fff6eb43',
    MIX.name: '1243bafb9ce57c08c8d8170ab793f11e6cf121292d7ec41bc9fe4b636ab0afa5',
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    PAIRS.name: 'ca18451bd2375334bb43a650f1402b2eb545dc279976098cc8f849bb074b6e64',
    'reservemix-v1295': 'f5011bed68041a69c94d19e32b65fbff974f006d24032db81a5304a4ea7996b0',
}


def config():
    files = ['l1-296-atomscale.md', 'l1296_run.py', 'l1296_atomscale.py', 'test_l1296.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, ridge=RIDGE, seed=SEED)


def source(loc, small):
    n = PILOT if small else 2048
    with checked(LISTS, loc) as f:
        rows = subset(f, n)
    with checked(MIX, loc) as f:
        offsets = lex(f['lex'][:len(rows['grade'])], f['scale'])
    bank = reference(rows)
    raw = score(rows, bank)[0]
    x, base, w = contrasts(rows, raw, offsets)
    params, temp = fit(x, base, w)
    return rows, offsets, bank, params, temp, len(w), raw


def probe(loc, d, bank, coef):
    n = len(d['qi'])
    scores, err = score(d, bank, coef, True)
    with checked(PAIRS, loc) as f:
        signs = f['signs'][:n]
        lexical = f['lexical'][:, :n]
        scale = f['scale']
        original = f['semantic'][:n, :, 7]
    y = np.column_stack([d['target'], -d['target']]).ravel()
    check(np.array_equal(signs, np.column_stack([y, d['labels']])), 'Sign order')
    raw = (scores[::2] - scores[1::2]).reshape(n, 3, -1) * signs[:, :, None]
    check(np.array_equal(raw[:, :, -1], original), 'Probe baseline')
    gap = (lexical[:, :, :, 0, 0] - lexical[:, :, :, 1, 0]) * signs[None]
    offset = (gap[:, None] * scale.T[:, :, None, None]).reshape(4, n, 3)
    z = raw[:, None] + offset.transpose(1, 0, 2)[:, :, :, None]
    return z.reshape(-1, 2, 4, 3, len(ARMS)).transpose(0, 2, 1, 3, 4), err


def run(small):
    models = {k: source(k, small) for k in ('es', 'jp')}
    probes = data(PILOT // 2 if small else None)[0]
    prefix, history, hashes = {}, {}, {}
    for src, loc in (('es', 'jp'), ('jp', 'es')):
        _, _, bank, pars, temp, pairs, train = models[src]
        rows, offsets, *_, original = models[loc]
        coef = pars[:, 0]
        slates, err = score(rows, bank, coef)
        check(np.array_equal(slates[:, -1], original[:, -1]), 'List baseline')
        margins, other = probe(loc, probes[loc], bank, coef)
        learned, cells, values = evaluate(rows, slates, offsets, margins)
        saved = dict(bank=bank, params=pars, train=train, slates=slates,
                     margins=margins, cells=cells, values=values)
        prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        record = dict(source=src, site=loc, pairs=pairs, temp=temp, params=pars.tolist(),
                      error=max(err, other), learned=learned, passed=passed(learned))
        history[str(len(history))] = record
        print(src, loc, pairs, coef.tolist(), learned['relative'], flush=True)
    good = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=good)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.296 Conditional impact', 'atomscale', ARMS, FIELDS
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
