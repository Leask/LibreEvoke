"""Learn a single document encoding policy from training rankings."""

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
from l149_role import predict
from l156_response import hits
from l160_common import design, roles
from l168_gate import encode, gate
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_masssplit import evaluate
from l1116_run import source
from l1118_switches import (
    ARMS, LEARNED, SEED, WORDS, choose, compile_cells, materialize,
    panels, permute, score, screen, search,
)

PARENT = 'cabc93f85692b649e9ba88d7b1025123c3c8fa18864b99c6bfdf0e1531342656'
PRIOR = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-118-switches.md', 'l1118_switches.py', 'l1118_run.py', 'test_l1118.py']
    check(digest(Path('../leverage-v1117/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slack-v170/results/fit.json')) == PRIOR, 'Prior')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                seed=SEED, policies=len(WORDS), arms=list(LEARNED))


def run(small):
    idle()
    db, paired, by, control, old, q, d, loc, keys, pos, row, doc, term, role, f = source()
    with chdir('../slack-v170'):
        prior = receipt('fit')['scores']
    scores = {k: np.full(len(keys), np.nan) for k in ARMS}
    history = {}
    hit = hits(q, d, keys)
    _, slots = design(hit, d, keys, np.zeros_like(d.indices))
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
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
        inputs = panels(db, paired, held)
        reference = score((db['sem'] + lex)[:, None], inputs)[0]
        hp = dict(decisions={}, anchor=reference.tolist())
        for null in (False, True):
            code = permute(band, d.indptr, SEED + int(fold)) if null else band
            base, delta = compile_cells(hit, slots, code, document.data,
                                        slack.data, len(keys), held)
            metrics = search(base, delta, lex, inputs)
            for arm in (['permuted'] if null else LEARNED[:-1]):
                info = choose(metrics, reference, arm)
                hp['decisions'][arm] = info
                word = info['word']
                if word == -1:
                    scores[arm][held] = scores['lexical'][held]
                    continue
                new = materialize(document, slack, code, word)
                exact = match(q, new, keys)
                pred = base + delta @ WORDS[word]
                err = np.max(np.abs(exact[~held] - pred[~held]))
                check(err < 1.e-11, 'Training score')
                actual = score((exact + lex)[:, None], inputs)[0]
                check(np.max(abs(actual - metrics[word])) < 1.e-10, 'Training rank')
                info['error'] = float(err)
                scores[arm][held] = exact[held] + lex[held]
                del new
            if not null:
                endpoints = metrics[[0, -1]]
            else:
                check(np.allclose(metrics[[0, -1]], endpoints, atol=1.e-11, rtol=0.), 'Endpoints')
        for name, head in [('document', document), ('slack', slack)]:
            scores[name][held] = lex[held] + match(q, head, keys[held])
        document.data[:] = (d.data * c[band]).astype('e')
        scores['grid'][held] = lex[held] + match(q, document, keys[held])
        del document, slack, head
        hp['tables'] = evaluate(db, paired, scores, held)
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
    return dict(history=history, tables=tables, outside=other, screen=screen(tables, other))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.118 Exact document cell switches',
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
