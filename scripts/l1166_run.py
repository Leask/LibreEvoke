"""Local ranking algebra on frozen radial scores."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1120_crossfit import check_split
from l1153_run import load, source, transform
from l1165_run import INPUTS as PRIOR
from l1164_radial import SEED, encode, feature
from l1165_meanoffset import fp16
from l1166_localshift import TRACK, analyze, screen, template

PREVIOUS = 'meanoffset-v1165'
INPUTS = {**PRIOR, PREVIOUS: '3870bd215d8e1d13a7b6b5f3c0008228ee9fcff777e8dacda54e29b9ff636f7f'}


def config():
    files = ['l1-166-localshift.md', 'l1166_localshift.py', 'l1166_run.py', 'test_l1166.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(TRACK), seed=SEED)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    prior, archive = load(Path('..') / PREVIOUS, 'data', 'fit')
    fp16(q)
    parent, _ = load(Path('../radial-v1164'), 'data', 'fit')
    records, saved = {}, {}
    scores = {k: np.full(len(keys), np.nan) for k in TRACK}
    qa, da = keys.T
    for i in ([1] if small else range(5)):
        label = str(i)
        rng = np.random.default_rng(SEED + i)
        take = check_split(db, keys, [i])
        old = parent['history'][label]
        bq, bd = old['beta']
        doc, lex = transform(d, z, frozen, label)
        fp16(doc)
        fq, _, mq = feature(q, qa[~take], rng)
        fd, _, md = feature(doc, da[~take], rng)
        check([mq, md] == old['mu'], 'Frozen means')
        x, _ = encode(q, fq, bq)
        y, _ = encode(doc, fd, bd)
        before, count = template(q, qa[~take])
        after, seen = template(x, qa[~take])
        check(np.array_equal(count, seen), 'Support drift')
        panel = keys[take]
        base = lex[take] + match(q, doc, panel)
        new = lex[take] + match(x, y, panel)
        check(np.array_equal(base, refs['live'][take]), 'Baseline')
        check(np.array_equal(new, archive['radial'][take]), 'New scores')
        h = match(after, y, panel) - match(before, doc, panel)
        scores['live'][take] = base
        scores['hit'][take] = base + h
        scores['extra'][take] = new - h
        scores['radial'][take] = new
        table, stats, _ = analyze(db, paired, scores, take)
        slots = q[np.unique(qa[take])].indices
        records[label] = dict(table=table, stats=stats, missing=int((count[slots] == 0).sum()), n=len(slots))
        print(label, len(slots), records[label]['missing'], flush=True)

    active = np.isfinite(scores['radial'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={}, parts={})
    for scope, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table, stats, arrays = analyze(db, paired, scores, mask)
        out[scope] = table
        out['parts'][scope] = stats
        out['gate'][scope] = screen(table, stats)
        for task, game in arrays.items():
            if not small:
                for key in ('live', 'radial'):
                    check(table[task]['arms'][key] == prior[scope][task]['arms'][key], 'Reproduction')
            saved[scope + '_' + task] = game
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores, **saved)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.166 Local shifts',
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
