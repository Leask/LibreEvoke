"""Fractional cell calibration."""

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
from l154_run import LEX
from l156_response import hits, stats
from l166_neighbors import train as grid_fit
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import ARMS, MODES, design, encode, screen

PARENT = 'ebd1060ecf37ac7c8aff808db09bcb35fa4acee588b00aaadfef0cfe14391e7d'
PRIOR = '2f7db3a7332f418fc628081e61662822c29c5fb6eab783eb228c0a7b4b12d1d6'


def config():
    files = ['l1-124-softcells.md', 'l1124_softcells.py', 'l1124_run.py', 'test_l1124.py']
    check(digest(Path('../sources-v1123/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../crossfit-v1120/results/fit.json')) == PRIOR, 'Reference')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Grid')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                lexical=LEX, arms=list(ARMS))


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, control, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../crossfit-v1120'):
        prior = receipt('fit')['scores']
    scores = {name: np.full(len(keys), np.nan) for name in ARMS}
    history = {}
    hit = hits(q, d, keys)
    index = d.copy()
    index.data = np.arange(d.nnz)
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        p = pos[index[ids].data]
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        scores['lexical'][take] = (db['sem'] + lex)[take]
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        ref = stats(d, keys[~take, 1])
        hp = {}
        for mode in MODES:
            z = design(hit, len(keys), ref, mode)
            check(np.max(abs(z.sum(1) - db['sem'])) < 1.e-11, 'Cell drift')
            if mode == 'hard':
                original = control[label]['collapsed']
                c, loss = np.array(original['coef']), original['loss']
            else:
                c, loss = grid_fit(np.column_stack([lex, z]), db, {}, take, False)
            plain, y, error = encode(x, ref, c, p, response, mode)
            if mode == 'hard':
                from l156_response import bucket
                freq, mean = ref
                bins = np.searchsorted([.02, .2], freq[x.indices], side='right')
                band = 3 * bins + bucket(x.data, mean[x.indices])
                prev, _ = adjust(x, band, c, p, response)
                check(np.array_equal(y.data, prev.data), 'Context replay')
                check(np.array_equal(plain.data, (x.data * c[band]).astype('e')), 'Plain replay')
            for key, mat in [(mode, y), (mode + '_grid', plain)]:
                scores[key][take] = lex[take] + match(q, mat, sub)
            hp[mode] = dict(coef=c.tolist(), loss=loss, residual=error,
                            changed=int((y.data != x.data).sum()), slots=int(x.nnz))
        tables = evaluate(db, paired, scores, take)
        for task, panel in tables.items():
            for k, original in [('lexical', 'lexical'), ('hard_grid', 'grid'), ('hard', 'slack')]:
                target = prior['history'][label]['tables'][task]['arms'][original]
                check(panel['arms'][k] == target, 'Historical ranks')
        history[label] = dict(models=hp, tables=tables)
        print(label, tables['dual']['arms']['both'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    controls = ('lexical', 'hard_grid', 'hard')
    gates = {key: screen(tables, outside, key, controls) for key in ('df', 'strength', 'both')}
    return dict(history=history, tables=tables, outside=outside, screen=gates)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.124 Fractional cell calibration',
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
