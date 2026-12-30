"""Encode the untrained FIT remainder for a fixed arithmetic diagnostic."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
from l2_factor_run import pair
from l2_merge import factors, NAMES, remainder
from l2_probe_run import BUDGET, read
from l2_rank import attach
from l2_wins import ARMS
from l2_wins_run import data
import l2_screen as base

PARENT = '04a85066826b08188730c250e5ab04e0c16645188161eaa0434ca6427a445878'
JUDGED = 'a2f43a9c84ff33adf68c66aa11a0a593cc45d1402f98f7c2569ad5cfd88bdc25'


def source():
    db, groups, sha = data()
    sizes = base.panel('jp', 1536, read(BUDGET / 'lock.json')['config'])[2]
    keep = remainder(len(sizes), groups)
    doc = np.repeat(keep, sizes)
    check(keep.sum() == 1138 and doc.sum() == 18810, 'Remaining rows')
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:len(keep)]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:len(doc)], db['cap'])
    return db, sha, sizes, keep, doc, q, d


def weights():
    path = base.ROOT / 'results/w1501'
    audit = path.parent / 'vw1501'
    for folder, sha in ((path, PARENT), (audit, JUDGED)):
        check(not (folder / 'failure.json').exists()
              and digest(folder / 'receipt.json') == read(folder / 'done.json')['receipt'] == sha, 'Receipt')
    rc = read(path / 'receipt.json')
    check(read(audit / 'receipt.json')['parent'] == PARENT and digest(path / 'lock.json') == rc['lock'],
          'Training identity')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, 'Code drift: ' + k)

    def load(key, layer):
        p = path / key / 'state.npz'
        check(digest(p) == rc['files'][key][p.name], 'Matrix change')
        with np.load(p, allow_pickle=False) as f:
            return f[layer]

    info = {}
    cells = {k: [] for k in NAMES}
    for arm in ARMS:
        info[arm] = {}
        for layer in ('wo', 'lift'):
            v, info[arm][layer] = factors(load('A' + arm, layer), load('B' + arm, layer))
            if arm == 'Wins':
                for key in NAMES:
                    cells[key].append(v[key])
    return cells, info


@torch.no_grad()
def run(out):
    db, sha, sizes, keep, doc, q0, d0 = source()
    cells, info = weights()
    cfg = base.setup()
    base.save(out / 'lock.json', dict(parent=PARENT, budget=sha, arms=NAMES,
                                     config=cfg, rows=np.flatnonzero(keep).tolist()))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    blocks = attach(model)
    chunks = {k: ([], []) for k in NAMES}
    a = 0
    for i in range(0, len(sizes), 32):
        b = a + int(sizes[i:i + 32].sum())
        cache = {}
        for key in ('zero', *NAMES):
            for j, param in enumerate(blocks.parameters()):
                if key == 'zero':
                    param.zero_()
                else:
                    param.copy_(torch.from_numpy(cells[key][j]))
            q, d, _ = pair(model, tok, db, db['qs'][i:i + 32], db['docs'][a:b], cache, key == 'zero', False)
            q, d = (sparse.csr_matrix(v.cpu().numpy()) for v in (q, d))
            if key == 'zero':
                check((q != q0[i:i + 32]).nnz == 0 and (d != d0[a:b]).nnz == 0, 'Frozen drift')
            else:
                chunks[key][0].append(q[keep[i:i + 32]])
                chunks[key][1].append(d[doc[a:b]])
        a = b
        if i == 0 or (i + 32) % 256 == 0:
            print('Verified through', i + 32, a)
    files = {}
    for key, parts in chunks.items():
        for role, values, n in zip(('q', 'd'), parts, (1138, 18810), strict=True):
            matrix = sparse.vstack(values, format='csr')
            check(matrix.shape[0] == n, 'Missing rows')
            path = out / (key + '-' + role + '.npz')
            sparse.save_npz(path, matrix, compressed=False)
            files[path.name] = digest(path)
    return dict(files=files, parent=PARENT, budget=sha, geometry=info,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU or name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
