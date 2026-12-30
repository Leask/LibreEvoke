"""One-bit TRAIN polarity learned from lexical co-activation."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l115_run import inputs
from l127_router import match
from l164_run import panel
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1153_adapt import cost
from l1153_run import load, source, transform
from l1195_run import INPUTS as PRIOR
from l1196_colex import ARMS, FIELDS, LIMIT, SEED, SOURCES, design, encode, screen, select

INPUTS = {**PRIOR, 'lexgap-v1195': '17e5f6b3288809b13bb86dd8df9ed20c525b873acef71ff01b184d38cb8cb0d7'}


def config():
    files = ['l1-196-colex.md', 'l1196_colex.py', 'l1196_run.py', 'test_l1196.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), limit=LIMIT, seed=SEED)


def lexical(db, keys):
    raw, _, _ = panel(db)
    qids, q = np.unique(raw[:, 0], return_inverse=True)
    dids, d = np.unique(raw[:, 1], return_inverse=True)
    check(np.array_equal(keys, np.c_[q, d]), 'Lexical identities')
    with chdir('../exchange-v115'):
        src, feature, _, _, lex = inputs()
    left, right = src[2][0][qids], lex[dids]
    reference = match(left, right, keys) * float(feature['alpha'])
    check(np.allclose(db['bm'], reference, rtol=0., atol=1.e-10), 'BM25 mismatch')
    return left, right


def run(small):
    db, paired, keys, q, d, _, frozen, scores, z = source()
    left, right = lexical(db, keys)
    prior, old = load(Path('../eligible-v1182'), 'data', 'fit')
    for name, x in scores.items():
        check(np.array_equal(old[name], x), 'Source drift')
    scores.update({k: old[k] for k in ('eligible', 'eligible_null')})
    scores.update({k: np.full(len(keys), np.nan) for k in ARMS})
    df = np.bincount(d.indices, minlength=d.shape[1])
    history, cache = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        ids = np.unique(keys[~use, 1])
        target = np.unique(keys[use, 0])
        doc, lex = transform(d, z, frozen, label)
        base = lex + match(q, doc, keys)
        check(np.array_equal(base[use], scores['live'][use]), 'Zero drift')
        features = design(q, d, left, right, ids, SEED + i)
        learned = {}
        for arm, x in features.items():
            minus, plus = encode(q, x, -1), encode(q, x, 1)
            choices = dict(minus=minus, plus=plus)
            pred = {k: lex + match(y, doc, keys) for k, y in choices.items()}
            chosen, r = select(db, paired, base, pred, ~use)
            candidate = choices[chosen]
            scores[arm][use] = pred[chosen][use]
            if arm == 'colex':
                other = 'minus' if chosen == 'plus' else 'plus'
                scores['opposite'][use] = pred[other][use]
            traffic = cost(q, candidate, target, df)
            check(traffic == prior['history'][label]['traffic'], 'Posting budget')
            before, after = q[target].data.astype(float), candidate[target].data.astype(float)
            r.update(traffic=traffic, motion=float(abs(after - before).sum() / before.sum()),
                     changed=int((after != before).sum()))
            cache[label + '_' + arm] = after.astype('e')
            learned[arm] = r
        table = evaluate(db, paired, scores, use)
        history[label] = dict(learned=learned, table=table)
        print(label, learned['colex'], table['dual']['arms']['colex'], flush=True)
    active = np.isfinite(scores['colex'])
    check(small or active.all(), 'Coverage')
    out = dict(history=history, gate={})
    for key, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        out[key] = evaluate(db, paired, scores, mask)
        out['gate'][key] = screen(out[key])
    out['train_ok'] = all(v['learned']['colex']['train_w'] > 0 for v in history.values())
    out['passed'] = out['train_ok'] and all(all(s.values()) for s in out['gate'].values())
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == history['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores, **cache)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.196 Lexical co-activation',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name in SOURCES:
                for field in FIELDS:
                    key = name + '_' + field
                    value = record['learned'][name][field]
                    expected.setdefault('colex-' + key, []).append(value)
                    task.get_logger().report_scalar('colex', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
