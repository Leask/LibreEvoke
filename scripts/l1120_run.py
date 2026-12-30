"""Fit heads on three blocks, teach the selector on four, evaluate the fifth."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l127_router import match
from l149_role import design as lexical_design, predict
from l150_calibrated import train as lexical_fit
from l156_response import hits
from l160_common import design, roles
from l166_neighbors import train as grid_fit
from l168_gate import contributions, encode, fit, gate
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_masssplit import evaluate
from l1116_run import source
from l1118_switches import WORDS, compile_cells, materialize
from l1120_crossfit import ARMS, check_split, decide, schedule, screen

PARENT = '3556ea2311337ba2b45e623dae0a80366147f00be2d19c9f585980dfee543964'
ORIGINAL = 'aea6682f5f046e182dcd6df1752f22d50cd411e9d92960d3a66e5ddeebe89eb2'
PRIOR = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-120-crossfit.md', 'l1120_crossfit.py', 'l1120_run.py', 'test_l1120.py']
    check(digest(Path('../fragility-v1119/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../switches-v1118/results/fit.json')) == ORIGINAL, 'Selector')
    check(digest(Path('../slack-v170/results/fit.json')) == PRIOR, 'Prior')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                original=ORIGINAL, policies=len(WORDS), steps=64, arms=list(ARMS))


def inner(bundle, excluded, x, hit, slots, terms):
    db, _, _, _, _, q, d, loc, keys, pos, row, doc, term, role, f = bundle
    held = check_split(db, keys, excluded)
    w, calibration = lexical_fit(db['sem'], x, db, ~held, 'learned')
    lex = predict(len(keys), row, doc, term, role, w)
    code = roles(d, loc, keys[~held, 1])
    z, _ = design(hit, d, keys, code)
    z = z.reshape(len(keys), 9, 4).sum(2)
    check(np.allclose(z.sum(1), db['sem'], atol=1.e-12, rtol=0.), 'Cells')
    c, loss = grid_fit(np.column_stack([lex, z]), db, {}, held, False)
    weight, log = fit(f, terms, db['sem'] + lex, db, held, 'learned', steps=64)
    document = encode(d, pos, gate(f, weight, 'learned'), True)
    response = torch.tanh(f[0] @ weight).cpu().numpy()
    band = code // 4
    slack, _ = adjust(d, band, c, pos, response, True)
    base, delta = compile_cells(hit, slots, band, document.data, slack.data,
                                len(keys), np.zeros_like(held))
    for expected, head in [(base, document), (base + delta.sum(1), slack)]:
        check(np.max(abs(match(q, head, keys) - expected)) < 1.e-11, 'Endpoint')
    count = int((~held[db['ordinary'][:, 0]]).sum())
    return np.column_stack([lex, base, delta]), dict(
        excluded=list(excluded), rows=count, lexical=w.tolist(), grid=c.tolist(),
        context=log, calibration=calibration, grid_loss=loss)


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    bundle = source()
    db, paired, by, control, old, q, d, loc, keys, pos, row, doc, term, role, f = bundle
    with chdir('../switches-v1118'):
        original = receipt('fit')['scores']['history']
    with chdir('../slack-v170'):
        prior = receipt('fit')['scores']
    scores = {k: np.full(len(keys), np.nan) for k in ARMS}
    history = {}
    hit = hits(q, d, keys)
    _, slots = design(hit, d, keys, np.zeros_like(d.indices))
    terms = contributions(d, pos, keys, hit)
    x = lexical_design(len(keys), row, doc * term, role)
    check(np.allclose(x.sum(1), db['bm'], rtol=0., atol=1.e-12), 'Lexical')
    targets = [1] if small else list(range(5))
    models, inner_log = {}, {}
    for pair in schedule(db['block'], targets):
        models[pair], hp = inner(bundle, pair, x, hit, slots, terms)
        inner_log['-'.join(map(str, pair))] = hp
        print('inner', pair, hp['rows'], hp['context']['loss'], flush=True)
    for fold in targets:
        held = check_split(db, keys, [fold])
        label = str(fold)
        train = keys[~held, 1]
        check(not np.intersect1d(train, keys[held, 1]).size, 'Product leakage')
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        scores['lexical'][held] = (db['sem'] + lex)[held]
        band = roles(d, loc, train) // 4
        c = np.asarray(control[label]['collapsed']['coef'])
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        document = encode(d, pos, gate(f, weight, 'learned'), True)
        slack, _ = adjust(d, band, c, pos, response, True)
        choices = decide(db, paired, fold, models)
        choices['previous'] = original[label]['decisions']['guard']
        hp = dict(decisions=choices)
        for arm, info in choices.items():
            if info['word'] < 0:
                scores[arm][held] = scores['lexical'][held]
                continue
            head = materialize(document, slack, band, info['word'])
            scores[arm][held] = lex[held] + match(q, head, keys[held])
            del head
        for name, head in [('document', document), ('slack', slack)]:
            scores[name][held] = lex[held] + match(q, head, keys[held])
        document.data[:] = (d.data * c[band]).astype('e')
        scores['grid'][held] = lex[held] + match(q, document, keys[held])
        del document, slack, head
        hp['tables'] = evaluate(db, paired, scores, held)
        for key, v in hp['tables'].items():
            check(v['arms']['previous'] == original[label]['tables'][key]['arms']['guard'], 'Replay')
        history[label] = hp
        print(fold, [v['word'] for v in hp['decisions'].values()],
              hp['tables']['dual']['arms']['guard'][0], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    other = evaluate(db, paired, scores, mask & (db['block'] != 0))
    if not small:
        for name, panel_data in tables.items():
            for k, key in [('slack', 'learned'), ('grid', 'collapsed'), ('lexical', 'lexical'),
                           ('document', 'document')]:
                ref = prior[name]['arms'][key]
                win, comp, _ = panel_data['arms'][k][0]
                check(win == ref['wins'] and abs(comp - ref['mean']) < 1.e-10, 'Historical rank')
    return dict(history=history, inner=inner_log, tables=tables, outside=other, screen=screen(tables, other))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.120 Nested switch supervision',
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
