"""Read-only pooled FIT diagnostics. Runs on CPU after immutable inputs."""

import argparse
import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
import l2_screen as base
from l2_angle_parent import C_SHA, DENSE, DLOCK, chunk
from l2_exposure import bm25, pool
from l2_local_run import FIT, inputs
from l2_probe_run import BUDGET, read


def dense_input(sizes):
    rc = read(DENSE / 'receipt.json')
    check(read(DENSE / 'done.json')['receipt'] == digest(DENSE / 'receipt.json')
          and not (DENSE / 'failure.json').exists()
          and rc['lock'] == digest(DENSE / 'lock.json') == DLOCK
          and read(DENSE / 'lock.json')['parent'] == C_SHA
          and digest(DENSE / 'scores.npz') == rc['scores'], 'Incomplete dense reference')
    queries, docs, scores = [], [], []
    offset = 0
    for i in range(0, FIT, 32):
        p = DENSE / f'vectors-{i:04d}.npz'
        cos = chunk(p, sizes[i:i + 32], offset, rc['files'][p.name])
        with np.load(p, allow_pickle=False) as f:
            queries.append(f['q'])
            docs.append(f['d'])
        scores.append(cos)
        offset += len(cos)
    ref = np.concatenate(scores)
    with np.load(DENSE / 'scores.npz', allow_pickle=False) as data:
        check(np.array_equal(data['dense'][:offset], ref), 'Unaligned dense scores')
    return (np.vstack(queries), np.vstack(docs)), ref, rc['calibration']


def run(with_dense):
    _, controls, grade, sizes = inputs()
    lock = read(BUDGET / 'lock.json')
    cfg = lock['config']
    for key, sha in cfg['source'].items():
        check(digest(base.raw(key)) == sha, 'Raw TRAIN file')
    qs, docs, n, y = base.panel('jp', FIT, cfg)
    check(np.array_equal(grade, y) and np.array_equal(sizes, n), 'Different roster')
    jp = read(BUDGET / 'receipt.json')['markets']['jp']
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:len(docs)], jp['cap'])
    refs = dict(lexical=controls['lexical'], sparse=controls['matched'])
    scales = dict(hybrid=jp['calibration'])
    matrices = dict(lexical=bm25(qs, docs), sparse=(q, d))
    dense = None
    if with_dense:
        dense, refs['dense'], scales['dense'] = dense_input(sizes)
    result = pool(sizes, grade, matrices, refs, scales, dense=dense)
    code = {p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()}
    return dict(**result, code=code, budget=digest(BUDGET / 'receipt.json'),
                dense=digest(DENSE / 'receipt.json') if with_dense else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dense', action='store_true')
    print(json.dumps(run(parser.parse_args().dense), sort_keys=True, allow_nan=False))
