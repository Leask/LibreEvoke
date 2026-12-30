"""Independent, locked, CPU transfer readout on the exposed FIT remainder."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import DENSE
from l2_bank_eval import account, lexical, score
from l2_jp_replay import paired
from l2_metrics import describe, evaluate, delta
from l2_order import project
from l2_probe_run import BUDGET, parent, read
from l2_project_run import teacher, TEACHER
from l2_rotation import evaluate_one
from l2_transfer_run import CELLS, source, START, STOP, weights, RANK, ROTATION
import l2_screen as base


def targets(t, y, sizes):
    cuts = sizes.cumsum()[:-1]
    return [project(z, g) if np.unique(g).size > 1 else z for z, g in
            zip(np.split(t, cuts), np.split(y, cuts), strict=True)]


def decide(gaps, identity, work):
    refs = ('zero', 'FreeGrade')
    checks = dict(
        human=min(gaps[k]['ndcg']['mean'] for k in (*refs, 'Shuffle')) >= .001,
        lower=gaps['zero']['ndcg']['ci'][0] > 0,
        retention=min(gaps[k][m]['mean'] for k in refs for m in ('coverage', 'strict')) >= -.002,
        cost=max(work['True'][m] / work['zero'][m] for m in ('count', 'mean', 'p95')) <= 1.02,
        teacher=min(identity[k]['ci'][0] for k in ('zero', 'Shuffle')) > 0.
        and identity['Reverse']['mean'] > 0.)
    return dict(checks=checks, advance=all(checks.values()))


def run(out):
    path = out.parent / 'u1101'
    sig = digest(path / 'receipt.json')
    rc = read(path / 'receipt.json')
    check(not (path / 'failure.json').exists() and read(path / 'done.json')['receipt'] == sig
          and rc['teachers'] == [RANK, ROTATION] and digest(path / 'lock.json') == rc['lock'],
          'Encoding run')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, k)
    weights()
    sha, _, qs, docs, sizes, grade, first, q0, d0 = source()
    check(rc['budget'] == sha and len(qs) - START == rc['queries'] == 1280
          and len(docs) - first == rc['documents'] == 21462, 'Market')
    c = parent()[1]['calibration']
    y, lengths = grade[first:], sizes[START:STOP]
    _, _, t = teacher(sizes)
    raw_teacher = t[first:]
    scale = read(DENSE / 'receipt.json')['calibration']['dense']
    order = targets(raw_teacher / scale, y, lengths)
    lex = lexical(docs, qs[START:STOP], docs[first:])
    lx = (lex[0] @ lex[1].tocsc().T).toarray()
    ref = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[first:len(docs)]
    cuts = lengths.cumsum()[:-1]
    labels = np.split(y, cuts)
    stats, work, rows, identity = {}, {}, {}, {}
    files = dict(teacher=raw_teacher, labels=y, sizes=lengths)
    stats['lexical'], _ = score(lx, ref, y, lengths)
    work['lexical'] = account(*lex)
    stats['dense'] = dict(zip(('ndcg', 'strict'), np.nanmean(
        evaluate(raw_teacher, y, lengths), axis=0).tolist(), strict=True))

    def load(key, kind):
        name = key + '-' + kind + '.npz'
        check(digest(path / name) == rc['files'][name], 'Changed codes')
        return sparse.load_npz(path / name)

    for name in ('zero', *CELLS):
        q, d = (q0, d0) if name == 'zero' else (load(name, 'q'), load(name, 'd'))
        check(q.shape == q0.shape and d.shape == d0.shape and
              all((np.diff(x.indptr) <= cap).all() for x, cap in [(q, 64), (d, 348)]), 'Shape')
        sem, _ = describe(q, d, lengths)
        z = sem.astype(float) / c['scale']['matched'] + c['alpha'] * ref / c['scale']['lexical']
        matrix = (q @ d.tocsc().T).toarray().astype(float)
        matrix /= c['scale']['matched']
        matrix += c['alpha'] * lx / c['scale']['lexical']
        stats[name], rows[name] = score(matrix, z, y, lengths)
        del matrix
        files[name] = z
        files[name + '_e'] = rows[name][0]
        work[name] = account(q, d, lex)
        work[name + '_pure'] = account(q, d)
        values = np.array([evaluate_one(a, a, t, g) for a, t, g in
                           zip(np.split(z, cuts), order, labels, strict=True)])
        identity[name] = values[:, 0]
        stats[name].update(agreement=float(values[:, 0].mean()), pairs=int(values[:, 4].sum()),
                           empty=int((values[:, 4] == 0).sum()))
        print(name, 'checked')
    with (out / 'scores.npz').open('xb') as f:
        np.savez(f, **files)
    gaps = {k: paired(rows, 'True', k) for k in rows if k != 'True'}
    effects = {k: delta(identity['True'], v) for k, v in identity.items() if k != 'True'}
    valid = [int(np.isfinite(x).sum()) for x in rows['zero']]
    return dict(**decide(gaps, effects, work), stats=stats, work=work, gaps=gaps,
                identity=effects, valid=valid, parent=sig, teacher=TEACHER,
                scores=digest(out / 'scores.npz'),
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
