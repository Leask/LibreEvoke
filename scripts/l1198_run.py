"""Replay sampled training rows and matched held rows with locked adapters."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l126_witness import texts
from l127_router import match
from l1116_masssplit import report
from l1120_crossfit import check_split
from l1153_run import load, source, transform
from l1169_slotbounds import training
from l1197_backbone import ARMS, SEED, encode, initialization, sample
from l1198_replayfit import FIELDS, changes, collapse, gate, grouped, margins

ORIGIN = Path('../backbone-v1197')
SHA = 'fd3917ada53b0157aefa90a201213edb66e76b8a717da3c1c962ffabf580d96b'


def config():
    files = ['l1-198-replayfit.md', 'l1198_replayfit.py', 'l1198_run.py', 'test_l1198.py']
    check(digest(ORIGIN / 'results/fit.json') == SHA, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={ORIGIN.name: SHA}, fields=list(FIELDS), arms=list(ARMS))


def checkpoint(model, label, meta, schedule):
    path = ORIGIN / 'data' / ('adapters-' + label + '.npz')
    check(digest(path) == meta['archive'], 'Weights')
    heads = initialization(model, SEED + int(label))
    with np.load(path, allow_pickle=False) as z:
        for task, batch in schedule.items():
            check(np.array_equal(batch, z[task]), 'Draws')
        for k, head in heads.items():
            state = {name: torch.from_numpy(z[k + '_' + name]) for name in head.state_dict()}
            head.load_state_dict(state, strict=True)
            head.requires_grad_(False)
    return heads


def assess(rows, score, lex, scale):
    old = margins(score['live'], rows)
    b = margins(lex, rows)
    raw = [old, b, scale[:, None]] + [margins(score[k], rows) for k in ARMS]
    out = {k: changes(old, raw[i + 3], b, scale, k == 'robust') for i, k in enumerate(ARMS)}
    return dict(raw=np.column_stack(raw), **out)


def summarize(db, rows, x):
    ids = db['group'][rows[:, 0]]
    return {k: grouped(x[k], ids, db['links']) for k in ARMS}


def replay(db, train, held, origin):
    rows = db['dual']
    group = db['group'][rows[:, 0]]
    block = db['block'][rows[:, 0]]
    check(len(np.unique(rows, axis=0)) == len(rows), 'Duplicate reversal')
    index = {tuple(r): j for j, r in enumerate(rows)}
    draw = np.concatenate([v['rows'] for v in train])
    ids = np.array([index[tuple(row)] for row in draw])
    matched = np.unique(ids)
    raw = dict(rows=rows, group=group, links=db['links'], block=block, draw=ids)
    values = {}
    raw['held_margins'] = held['raw']
    raw['train_margins'] = np.concatenate([v['raw'] for v in train])
    raw['complement'] = np.repeat([1, 2, 3, 4, 0], [len(v['rows']) for v in train])
    for k in ARMS:
        raw['train_' + k] = np.concatenate([v[k] for v in train])
        raw['held_' + k] = held[k]
        unique, values[k] = collapse(ids, raw['train_' + k])
        check(np.array_equal(matched, unique), 'Missing match')
    tables = {}
    for name, mask in [('tables', block >= 0), ('outside', block != 0)]:
        sub = matched[mask[matched]]
        table = tables[name] = {}
        table['train'] = summarize(db, rows[sub], {k: values[k][mask[matched]] for k in ARMS})
        table['matched'] = summarize(db, rows[sub], {k: held[k][sub] for k in ARMS})
        table['held'] = summarize(db, rows[mask], {k: held[k][mask] for k in ARMS})
        prior = origin[name]['dual']['arms']
        for k in ARMS:
            delta = np.array(prior[k]) - np.array(prior['live'])
            stats = table['held'][k]
            for j, view in enumerate(('row', 'component', 'link')):
                actual = np.array(stats[view][:2]) * (stats['n'] if not j else 1)
                check(np.allclose(actual, delta[:, j], atol=1.e-12, rtol=0.), 'Held delta')
    path = DATA / 'replay.npz'
    with path.open('xb') as stream:
        np.savez(stream, **raw)
    return dict(tables=tables, gate={k: gate(tables, k) for k in ARMS}, data=digest(path))


@torch.no_grad()
def run(small):
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    db, paired, keys, q, d, _, frozen, _, z = source()
    origin, stored = load(ORIGIN, 'data', 'fit')
    original, _, titles = texts(db)
    ids, compact = np.unique(original[:, 1], return_inverse=True)
    check(np.array_equal(compact, keys[:, 1]), 'Title map')
    titles = [titles[i] for i in ids]
    rows = db['dual']
    check(np.array_equal(keys[rows[:, ::2], 1], keys[rows[:, [3, 1]], 1]), 'Not opposite')
    check((db['group'][rows] == db['group'][rows[:, :1]]).all(), 'Mixed group')
    links = db['links'][db['group']]
    idle()
    model, tokenizer = load_model()
    model.requires_grad_(False)
    check(not model.training and len(model.backbone.layers) == 22, 'Model')
    history, train = {}, []
    temperature = np.full(len(rows), np.nan)
    lexical = np.full(len(keys), np.nan)
    for i in ([1] if small else [1, 2, 3, 4, 0]):
        label = str(i)
        meta = origin['history'][label]
        use = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        tasks = training(db, paired, keys, use)
        schedule = sample(tasks, links, SEED + i)
        heads = checkpoint(model, label, meta, schedule)
        draw = np.unique(schedule['dual'].reshape(-1, 4), axis=0)
        check(not use[draw].any(), 'Leakage')
        edges = np.unique(draw)
        products = np.unique(keys[edges, 1])
        mats, missing = encode(model, tokenizer, titles, doc, products, heads)
        scores = {}
        for k, mat in dict(live=doc, **mats).items():
            check(np.array_equal(doc.indptr, mat.indptr) and np.array_equal(doc.indices, mat.indices),
                  'Support')
            w = mat[products].data
            check((w > 0.).all() and np.array_equal(w, w.astype('e')), 'Storage')
            scores[k] = np.full(len(keys), np.nan)
            scores[k][edges] = lex[edges] + match(q, mat, keys[edges])
        values = assess(draw, scores, lex, np.full(len(draw), meta['scale']))
        train.append(dict(rows=draw, **values))
        history[label] = dict(docs=len(products), missing=missing, results=summarize(db, draw, values))
        print('replay', label, len(draw), len(products), flush=True)
        if not small:
            take = use[rows[:, 0]]
            temperature[take] = meta['scale']
            lexical[use] = lex[use]
            refs = {k: stored[k] for k in ('live', *ARMS)}
            baseline = report(rows[take], db['group'][rows[take, 0]], db['links'], refs)
            for k, result in baseline['arms'].items():
                check(meta['table']['dual']['arms'][k] == result, 'Historical scores')
        del heads, mats, mat
    if small:
        return dict(history=history)
    check(history['1'] == receipt('smoke')['scores']['history']['1'], 'Pilot drift')
    held = assess(rows, stored, lexical, temperature)
    return dict(history=history, **replay(db, train, held, origin))


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing replay')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.198 Paired exposure replay',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        result = run(False)
        for label, record in sorted(result['history'].items()):
            for k, v in record['results'].items():
                for field, value in zip(FIELDS, v['link'], strict=True):
                    name = k + '_' + field
                    expected.setdefault('replay-' + name, []).append(value)
                    task.get_logger().report_scalar('replay', name, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=result, trace=trace))


if __name__ == '__main__':
    main()
