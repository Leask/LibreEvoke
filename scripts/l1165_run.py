"""Locked radial score replay and reference decomposition."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1152_pairedzero import changes
from l1153_run import load, source, transform
from l1159_influence import group_ids
from l1164_run import INPUTS as PRIOR
from l1164_radial import SEED, encode, feature
from l1165_meanoffset import ARMS, SPLITS, decompose, expected, fp16, mass, screen

PREVIOUS = 'radial-v1164'
INPUTS = {**PRIOR, PREVIOUS: '413d8c0fe1d95f608eaac2cd76f41dbe8a0618f9c98cd2cd10746abea233a463'}


def config():
    files = ['l1-165-meanoffset.md', 'l1165_meanoffset.py', 'l1165_run.py', 'test_l1165.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    prior, archive = load(Path('..') / PREVIOUS, 'data', 'fit')
    fp16(q)
    records = {}
    scores = {k: np.full(len(keys), np.nan) for k in ARMS}
    links = group_ids(keys, db['links'][db['group']], q.shape[0])
    qa, da = keys.T
    for i in ([1] if small else range(5)):
        label = str(i)
        rng = np.random.default_rng(SEED + i)
        take = check_split(db, keys, [i])
        old = prior['history'][label]
        bq, bd = old['beta']
        doc, lex = transform(d, z, frozen, label)
        fp16(doc)
        fq, _, mq = feature(q, qa[~take], rng)
        fd, _, md = feature(doc, da[~take], rng)
        check([mq, md] == old['mu'], 'Frozen means')
        x, _ = encode(q, fq, bq)
        y, _ = encode(doc, fd, bd)
        train = mass(qa[~take], links)
        check(not train[qa[take]].any(), 'Background leak')
        samples = np.unique(da[take])[:16]
        bias = expected(x, y, train, samples) - expected(q, doc, train, samples)
        a, b = keys[take].T
        s = match(q, doc, keys[take])
        base = s + lex[take]
        new = match(x, y, keys[take]) + lex[take]
        check(np.array_equal(base, refs['live'][take]), 'Zero replay')
        check(np.array_equal(new, archive['radial'][take]), 'Fitted replay')
        scores['live'][take] = base
        scores['continuous'][take] = lex[take] + s * np.exp(bq * fq[a] + bd * fd[b])
        scores['radial'][take] = new
        rows = db['dual'][take[db['dual'][:, 0]]]
        for j, (first, last) in enumerate(SPLITS.items()):
            scores[first][take] = base + bias[b, j]
            scores[last][take] = new - bias[b, j]
            offset = bias[da[rows], j]
            check(np.array_equal(offset[:, 0], offset[:, 3]) and
                  np.array_equal(offset[:, 1], offset[:, 2]), 'Not document-only')
        table = evaluate(db, paired, scores, take)
        for key, t in table.items():
            check(t['arms']['radial'] == old['tables'][key]['arms']['radial'], 'Prior ranks')
        records[label] = dict(tables=table, parts=decompose(table),
                              reference=np.sqrt((bias[np.unique(b)] ** 2).mean(0)).tolist())
        print(label, table['dual']['arms']['radial'], flush=True)

    active = np.isfinite(scores['radial'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={}, parts={}, flips={})
    raw = dict(dual=db['dual'], ordinary=db['ordinary'], agree=paired['agree'][0])
    for scope, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table = evaluate(db, paired, scores, mask)
        out[scope] = table
        parts = out['parts'][scope] = decompose(table)
        out['gate'][scope] = screen(parts)
        flips = out['flips'][scope] = {}
        for task, rows in raw.items():
            sample = rows[mask[rows[:, 0]]]
            flips[task] = {k: changes(scores['live'], scores[k], sample) for k in ARMS[1:]}
            flips[task]['quantization'] = changes(scores['continuous'], scores['radial'], sample)
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores)
        out['data'] = digest(path)
    return out


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.165 Reference shift',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary', 'agree'):
            for key, stats in report['tables'][name]['arms'].items():
                value = stats[0][1]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
