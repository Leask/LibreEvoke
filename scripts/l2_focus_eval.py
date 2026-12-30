"""Read-only fixed-index scoring and direction audit."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_angle_parent import controls
from l2_bank_eval import account, lexical, score
from l2_focus import ARMS, decide, layout, substitutions
from l2_jp_replay import paired, replay
from l2_metrics import describe
from l2_probe_run import BUDGET, read
from l2_role_run import prior, PREVIOUS
import l2_screen as base


def run(out):
    prior()
    path = out.parent / 'q1301'
    sig = digest(path / 'receipt.json')
    rc = read(path / 'receipt.json')
    check(read(path / 'done.json')['receipt'] == sig and not (path / 'failure.json').exists()
          and digest(path / 'lock.json') == rc['lock'] and set(rc['files']) == set(ARMS), 'Training')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, k)
    schema = path / 'control/lock.json'
    check(read(path / 'lock.json')['reference'] == digest(schema), 'Control')
    lock = read(schema)
    arrays, _ = controls(lock)
    result, rows = replay(lock, arrays, {'C': PREVIOUS / 'C'})
    qs, docs, sizes, grade = base.panel('jp', 2048, lock['config'])
    arms, counts = layout(lock['training_rows'], grade)
    check(rc['counts'] == counts, 'Schedule')
    first, n = int(sizes[:256].sum()), int(sizes[:1536].sum())
    q0 = sparse.load_npz(BUDGET / 'jp-multi-q.npz')
    all_docs = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz'), 348)
    d, train = all_docs[n:], all_docs[:first]
    lex = lexical(docs[:n], qs[1536:], docs[n:])
    lx = (lex[0] @ lex[1].tocsc().T).toarray()
    c = lock['scale']
    x = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)
    offset = c['alpha'] * x / c['scale']['lexical']
    scale = c['scale']['matched']
    train_zero = describe(q0[:256], train, sizes[:256])[0].astype(float) / scale + offset[:first]
    es, sub, fit, values = {}, {}, {}, {}
    old = arrays['zero']['mixed']
    for k, a in arrays.items():
        es[k], sub[k] = substitutions(a['mixed'], old, grade[n:], sizes[1536:])
    for arm in ARMS:
        p = path / arm
        for k, h in rc['files'][arm].items():
            check(digest(p / k) == h, k)
        trace = read(p / 'trace.json')['losses']
        expected = [[row[0], len(pair[0])] for row, pair in
                    zip(lock['training_rows'], arms[arm], strict=True)]
        check([item[:2] for item in trace] == expected and np.isfinite(trace).all(), 'Trace')
        q = sparse.load_npz(p / 'queries.npz')
        check(q.shape == (768, d.shape[1]) and (np.diff(q.indptr) <= 64).all(), 'Q64')
        train_z = describe(q[:256], train, sizes[:256])[0].astype(float) / scale + offset[:first]
        _, fit[arm] = substitutions(train_z, train_zero, grade[:first], sizes[:256])
        q = q[256:]
        z = describe(q, d, sizes[1536:])[0].astype(float) / scale + offset[n:]
        matrix = (q @ d.tocsc().T).toarray().astype(float) / scale + c['alpha'] * lx / c['scale']['lexical']
        result['stats'][arm], rows[arm] = score(matrix, z, grade[n:], sizes[1536:])
        result['work'][arm] = account(q, d, lex)
        result['work'][arm + '_pure'] = account(q, d)
        es[arm], sub[arm] = substitutions(z, old, grade[n:], sizes[1536:])
        values[arm] = z
    gaps = {k: paired(rows, 'Near', k) for k in ('zero', 'C', 'Random', 'All', 'dense')}
    np.savez(out / 'scores.npz', **values, grade=grade[n:], sizes=sizes[1536:], zero=old)
    return dict(**result, **decide(gaps, result['work'], es), gaps=gaps, fit=fit,
                parent=sig, sub=sub, scores=digest(out / 'scores.npz'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = run(out)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            print(json.dumps(dict(checks=report['checks'], receipt=sig)), flush=True)
            base.save(out / 'done.json', dict(receipt=sig))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
