"""FIT-only document context experiment. No teacher at query time."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l115_run import inputs
from l123_run import prepare
from l127_router import match
from l131_dense import embeddings, stages
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l155_run import DENSE
from l156_response import hits
from l160_common import design, roles
from l164_run import evaluate_all, panel
from l166_neighbors import ARMS, bucket, covered, dot_features, neighbors, panel_ids, train, votes

PARENT = '48e02777f3a4712ab1388286aef999309e9a6f457a5a5b839bc4c134f35de9a8'
SEED = 16601


def config():
    files = ['l1-66-neighbors.md', 'l166_neighbors.py', 'l166_run.py', 'test_l166.py']
    check(digest(Path('../reach-v165/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, dense=DENSE, seed=SEED)


def titles(db, keys):
    ids = np.unique(db['ids'])
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
        family = np.unique(raw['family'][ids], return_inverse=True)[1]
    with chdir('../dense-v131'):
        check(digest(OUT / 'ordinary.json') == DENSE, 'Dense lock')
        files = receipt('ordinary')['files']
        check(all((DATA / (n + '.npz')).is_file() for n in files), 'No re-encoding')
        shape = [range(n + 1) for n in keys.max(0)]
        (_, doc), got = embeddings(None, stages(db, keys, 2), shape)
        check(files == got, 'Dense evidence')
    return doc[ids], family


def run(small):
    idle()
    db = prepare()
    original, paired, by = panel(db)
    q, d, loc, keys = data(db)
    dense, family = titles(db, original)
    check(np.array_equal(original[:, 1], np.unique(db['ids'])[keys[:, 1]]), 'Document order')
    row, doc, term, role, _ = evidence(db)
    hit = hits(q, d, keys)
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    keep, lookup = covered(dense, keys, np.union1d(db['ordinary'], db['dual']))
    check(len(keep) == 44454 and len(dense) == 44477, 'Judged inventory')
    rows_used = np.repeat(lookup >= 0, np.diff(d.indptr))
    family = family[keep]
    raw, teacher, r, c = dot_features(d[keep], dense[keep], 'cuda')
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        seed = SEED + int(fold)
        train_ids = lookup[keys[~held, 1]]
        test_ids = lookup[keys[held, 1]]
        pool = panel_ids(family, train_ids[train_ids >= 0], seed)
        check(not np.intersect1d(family[pool], family[test_ids[test_ids >= 0]]).size, 'Held family')
        hp = history[str(fold)] = dict(pool=len(pool))
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        scores['lexical'][held] = (db['sem'] + lex)[held]
        origin = roles(d, loc, keys[~held, 1])
        band = origin // 4
        for name in ('learned', 'sparse', 'random', 'location', 'collapsed'):
            if name in ('location', 'collapsed'):
                code = origin
            else:
                x = raw if name == 'sparse' else teacher
                nn = neighbors(x, family, pool, name == 'random', seed)
                count = np.zeros(d.nnz, dtype=np.uint8)
                count[rows_used] = votes(raw, nn, r, c)
                code = (4 * band + bucket(count)).astype(np.uint8)
            design_x, _ = design(hit, d, keys, code)
            if name == 'collapsed':
                code = band
                design_x = design_x.reshape(n, 9, 4).sum(2)
            check(np.allclose(design_x.sum(1), db['sem'], atol=1.e-12, rtol=0.), 'Role drift')
            z = np.column_stack([lex, design_x])
            for arm in ([name, 'paired'] if name == 'learned' else [name]):
                coef, loss = train(z, db, paired, held, arm == 'paired')
                new = d.copy()
                new.data[:] = (d.data * coef[code]).astype('e')
                check(np.isfinite(new.data).all() and new.data.min() > 0., 'FP16 support')
                scores[arm][held] = match(q, new, keys[held]) + lex[held]
                hp[arm] = dict(loss=loss, coef=coef.tolist(), bins=np.bincount(code).tolist())
        print(fold, len(pool), hp['learned']['loss'])
    return dict(evaluate_all(db, scores, small, paired), history=history,
                peak=torch.cuda.max_memory_allocated(), judged=len(keep))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.66 Document neighborhood impacts',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
            for key, stats in report[name]['arms'].items():
                value = stats['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
