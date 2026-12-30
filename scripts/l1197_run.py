"""Matched robust and unmasked LoRA training on historical FIT only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l126_witness import texts
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1153_adapt import cost
from l1153_run import load, source, transform
from l1169_slotbounds import training
from l1196_run import INPUTS as PRIOR
from l1197_backbone import ARMS, LR, RANK, SEED, STEPS, encode, fit, sample

INPUTS = {**PRIOR, 'colex-v1196': 'd52b299b2e4a9d83f41b122426bda1b3caa5034bf06c2aa8d75a86a436c57b0e'}
FIELDS = ('w', 'p', 'agree', 'ordinary', 'changed', 'motion')


def config():
    files = ['l1-197-backbone.md', 'l1197_backbone.py', 'l1197_run.py', 'test_l1197.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), lr=LR, seed=SEED,
                rank=RANK, steps=STEPS, batch=[4, 2, 2], layers=[20, 21])


def screen(table):
    arms = table['dual']['arms']
    gate = {k: bool(np.all(np.array(arms['robust']) > np.array(v) + 1.e-12))
            for k, v in arms.items() if k != 'robust'}
    for task in ('ordinary', 'agree'):
        arms = table[task]['arms']
        gate[task] = all(bool((np.array(arms['robust'][0]) + 1.e-12 >= arms[k][0]).all())
                         for k in ('live', 'soft', 'lexical'))
    return gate


def record_fold(label, heads, schedule, trace):
    path = DATA / ('adapters-' + label + '.npz')
    arrays = dict(schedule)
    for name, head in heads.items():
        arrays[name] = np.array(trace[name])
        for k, value in head.state_dict().items():
            arrays[name + '_' + k] = value.cpu().numpy()
    with path.open('xb') as stream:
        np.savez(stream, **arrays)
    return digest(path)


def run(small, task=None, expected=None):
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    db, paired, keys, q, d, _, frozen, scores, z = source()
    original, _, titles = texts(db)
    ids, compact = np.unique(original[:, 1], return_inverse=True)
    check(np.array_equal(compact, keys[:, 1]), 'Title map')
    titles = [titles[i] for i in ids]
    prior, old = load(Path('../eligible-v1182'), 'data', 'fit')
    for name, x in scores.items():
        check(np.array_equal(old[name], x), 'Reference drift')
    scores.update({k: old[k] for k in ('eligible', 'eligible_null')})
    scores.update({k: np.full(len(keys), np.nan) for k in ARMS})
    links = db['links'][db['group']]
    df = np.bincount(d.indices, minlength=d.shape[1])
    idle()
    model, tokenizer = load_model()
    model.requires_grad_(False)
    check(not model.training and len(model.backbone.layers) == 22, 'Wrong backbone')
    history, start = {}, None
    for i in ([1] if small else [1, 2, 3, 4, 0]):
        label = str(i)
        use = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        tasks = training(db, paired, keys, use)
        rows = tasks['ordinary']
        a, b = rows.T
        train_score = np.full(len(keys), np.nan)
        train_score[~use] = lex[~use] + match(q, doc, keys[~use])
        scale = float(np.sqrt(np.mean((train_score[a] - train_score[b]) ** 2)))
        check(np.isfinite(scale) and scale > 0., 'Invalid scale')
        schedule = sample(tasks, links, SEED + i)
        check(not any(use[x].any() for x in schedule.values()), 'Held training case')
        if small:
            schedule = {k: x[:4] for k, x in schedule.items()}
        print('TRAIN block excluded', i, 'T', scale, flush=True)
        heads, trace = fit(model, tokenizer, titles, q, doc, keys, lex, schedule, scale, SEED + i)
        if i == 1:
            start = {k: trace[k][0] for k in ARMS}
            if small:
                print('pilot', start, 'last', {k: trace[k][-1] for k in ARMS}, flush=True)
                return dict(start=start, trace=trace)
            check(receipt('strict')['scores']['start'] == start, 'First-step replay')
        archive = record_fold(label, heads, schedule, trace)
        held = np.unique(keys[use, 1])
        mats, missing = encode(model, tokenizer, titles, doc, held, heads)
        check(np.array_equal(lex[use] + match(q, doc, keys[use]), scores['live'][use]), 'Zero')
        visits = cost(q, q, np.unique(keys[use, 0]), df)
        check(visits == prior['history'][label]['traffic'], 'Cost')
        control = doc[held].data.astype(float)
        arms = {}
        for k, mat in mats.items():
            check(np.array_equal(mat.indices, doc.indices) and
                  np.array_equal(mat.indptr, doc.indptr), 'Support')
            w = mat[held].data.astype(float)
            check(np.array_equal(w, w.astype('e')) and (w > 0.).all(), 'Storage')
            scores[k][use] = lex[use] + match(q, mat, keys[use])
            arms[k] = dict(changed=int((w != control).sum()), motion=float(abs(w - control).sum() / control.sum()))
        table = evaluate(db, paired, scores, use)
        for k in ARMS:
            v = table['dual']['arms'][k]
            arms[k].update(w=v[0][0], p=v[1][0], agree=table['agree']['arms'][k][0][0],
                           ordinary=table['ordinary']['arms'][k][0][0])
            for j, metric in enumerate(('loss', 'retention', 'grad')):
                name = k + '-' + label
                values = [row[j] for row in trace[k]]
                expected[name + '-' + metric] = values
                for step, value in enumerate(values):
                    task.get_logger().report_scalar(name, metric, value, iteration=step)
        r = dict(archive=archive, held=len(held), slots=len(control), missing=missing, scale=scale,
                 traffic=visits, table=table, arms=arms)
        history[label] = r
        bind(OUT / ('block-' + label + '.json'), r)
        print('held', label, arms, 'missing', missing, flush=True)
        del heads, mats
    check(all(np.isfinite(scores[k]).all() for k in ARMS), 'Coverage')
    out = dict(start=start, history=history, gate={}, peak=torch.cuda.max_memory_allocated())
    for key, use in [('tables', np.ones(len(keys), bool)), ('outside', db['block'] != 0)]:
        out[key] = evaluate(db, paired, scores, use)
        out['gate'][key] = screen(out[key])
    out['passed'] = all(all(s.values()) for s in out['gate'].values())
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
    dest = OUT / ('strict.json' if mode == 'smoke' else 'fit.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('strict')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.197 Document LoRA under lexical intervention',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False, task, expected)
        for label, record in sorted(report['history'].items()):
            for name in ARMS:
                for field in FIELDS:
                    key = name + '_' + field
                    value = record['arms'][name][field]
                    expected.setdefault('backbone-' + key, []).append(value)
                    task.get_logger().report_scalar('backbone', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'strict.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
