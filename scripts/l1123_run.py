"""Cross two reference and supervision sources without test-side choices."""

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
from l156_response import hits
from l166_neighbors import train as grid_fit
from l168_gate import contributions, fit
from l170_slack import adjust
from l1116_run import source
from l1120_crossfit import check_split
from l1123_sources import (
    CELLS, N_PAIRS, N_REF, REPS, SEED, catalog, compare, coverage,
    design, dominance, evaluate, sample,
)

PARENT = 'b3957a6835c6fe27bfb032c453bbf9395b241258075325fa217bb8a66be71a07'
PRIOR = '2f7db3a7332f418fc628081e61662822c29c5fb6eab783eb228c0a7b4b12d1d6'


def config():
    files = ['l1-123-sources.md', 'l1123_sources.py', 'l1123_run.py', 'test_l1123.py']
    check(digest(Path('../rarefy-v1122/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../crossfit-v1120/results/fit.json')) == PRIOR, 'Scores')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, lexical=LEX, seed=SEED, repeats=REPS,
                documents=N_REF, pairs=N_PAIRS, steps=64)


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, _, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../crossfit-v1120'):
        prior = receipt('fit')['scores']
    n = len(keys)
    hit = hits(q, d, keys)
    terms = contributions(d, pos, keys, hit)
    index = d.copy()
    index.data = np.arange(d.nnz)
    history = {}
    m = 2 * REPS
    base = np.full(n, np.nan)
    scores = {name: np.full((m, m, n), np.nan) for name in ('grid', 'slack')}
    for i in ([1] if small else range(1, 5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        back = index[ids].data
        check(np.array_equal(x.data, d.data[back]), 'Subset')
        w = np.asarray(by[str(i)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base[take] = (db['sem'] + lex)[take]
        lin, training, records = [], [], []
        for side in [0, 1]:
            products, choices = catalog(db, keys, i, side)
            check(not np.intersect1d(products, ids).size, 'Target reference')
            for rep in range(REPS):
                ref, doc_hash = sample(products, N_REF, i, side, rep, 0)
                pick, row_hash = sample(choices, N_PAIRS, i, side, rep, 1)
                z, code = design(d, ref, hit, n, x)
                check(np.max(abs(z.sum(1) - db['sem'])) < 1.e-11, 'Cell drift')
                lin.append((np.column_stack([lex, z]), code, ref))
                rows = db['ordinary'][pick]
                seen = np.zeros(n, bool)
                seen[rows] = True
                check(not (seen & take).any(), 'Target supervision')
                selected = dict(ordinary=rows, group=db['group'])
                weight, log = fit(f, terms, db['sem'] + lex, selected, ~seen, 'learned')
                response = torch.tanh(f[0] @ weight).cpu().numpy()
                training.append((selected, ~seen, response, np.unique(keys[seen, 1])))
                records.append(dict(coverage(db, keys, rows), side=side, rep=rep,
                                    reference=doc_hash, labels=row_hash, model=log))
        coef = np.empty((m, m, 9))
        losses = np.empty((m, m, 2))
        overlap = np.empty((m, m), int)
        for a, (matrix, band, ref) in enumerate(lin):
            for b, (selected, skip, response, used) in enumerate(training):
                c, loss = grid_fit(matrix, selected, {}, skip, False)
                coef[a, b], losses[a, b] = c, loss
                overlap[a, b] = np.intersect1d(ref, used).size
                y, _ = adjust(x, band, c, pos[back], response)
                scores['slack'][a, b, take] = lex[take] + match(q, y, sub)
                y.data[:] = (x.data * c[band]).astype('e')
                check(np.isfinite(y.data).all() and y.data.min() > 0., 'Support')
                scores['grid'][a, b, take] = lex[take] + match(q, y, sub)
        block = {k: evaluate(db, paired, take, v, base) for k, v in scores.items()}
        for name, panel in block['slack'].items():
            old = prior['history'][str(i)]['tables'][name]
            check(panel['lexical'] == old['arms']['lexical'], 'Lexical mismatch')
        history[str(i)] = dict(draws=records, coefficients=coef.tolist(),
                               effect=compare(coef), loss=losses.tolist(),
                               overlap=overlap.tolist(), **block)
        print(i, block['slack']['dual']['win'], flush=True)
    mask = np.isfinite(base)
    pooled = {k: evaluate(db, paired, mask, v, base) for k, v in scores.items()}
    return dict(history=history, pooled=pooled, screen=dominance(pooled['slack'], history))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.123 Matched sources',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for arm, panels in report['pooled'].items():
            for name, table in panels.items():
                for key in CELLS:
                    value = table['means'][key][0][1]
                    title = arm + '_' + name
                    expected[title + '-' + key] = [value]
                    task.get_logger().report_scalar(title, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
