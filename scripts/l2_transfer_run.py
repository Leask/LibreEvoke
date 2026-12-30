"""Encode L2.11c once, saving only exposed FIT codes on the compute host."""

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
from l2_probe_run import BUDGET, parent, read
from l2_rank import attach
from l2_rotation_run import ARMS, RANK
import l2_screen as base

ROTATION = 'b3be8e3c69acc79a885fba68493f55b595ace1f9121633026e057acc8ac05a1a'
CELLS = ('FreeGrade', *ARMS)
START, STOP = 256, 1536


def weights():
    result = {}
    for name, sha, arms in [('r1101', RANK, ['FreeGrade']), ('t1101', ROTATION, ARMS)]:
        path = base.ROOT / 'results' / name
        rc = read(path / 'receipt.json')
        check(read(path / 'done.json')['receipt'] == digest(path / 'receipt.json') == sha
              and not (path / 'failure.json').exists()
              and digest(path / 'lock.json') == rc['lock'], 'Changed parent')
        if name == 't1101':
            check(rc['advance'] and rc['parent'] == RANK, 'Direction unavailable')
        for k, h in rc['code'].items():
            check(digest(base.CODE / k) == h, 'Code drift: ' + k)
        for arm in arms:
            file = path / (arm + '.npz')
            check(digest(file) == rc['files'][file.name], 'Bad weights')
            with np.load(file, allow_pickle=False) as data:
                result[arm] = [data[k] for k in ('wo', 'lift')]
    return result


def source():
    sha, info, cfg = parent()
    qs, docs, sizes, grade = base.panel('jp', STOP, cfg)
    n = int(sizes[:START].sum())
    check(info['cap'] == 348 and len(docs) == 25865, 'Market')
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[START:STOP]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[n:len(docs)], 348)
    return sha, cfg, qs, docs, sizes, grade, n, q, d


def same(a, b):
    if a.shape != b.shape or (a != b).nnz or a.nnz != b.nnz:
        raise ValueError('Frozen posting drift')


@torch.no_grad()
def run(out):
    cells = weights()
    sha, cfg, qs, docs, sizes, _, first, q0, d0 = source()
    config = base.setup()
    for key in ('roster', 'rows', 'source', 'torch', 'numpy'):
        check(config[key] == cfg[key], key)
    base.save(out / 'lock.json', dict(config=config, budget=sha, arms=CELLS,
                                     start=START, stop=STOP, rotation=ROTATION, rank=RANK))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    blocks = attach(model)
    files = {}
    a = first
    chunks = {k: ([], []) for k in CELLS}
    for i in range(START, STOP, 32):
        b = a + int(sizes[i:i + 32].sum())
        cache = {}
        for key in ('zero', *CELLS):
            for j, param in enumerate(blocks.parameters()):
                if key == 'zero':
                    param.zero_()
                else:
                    param.copy_(torch.from_numpy(cells[key][j]))
            q, d, _ = pair(model, tok, dict(cap=348), qs[i:i + 32], docs[a:b], cache, key == 'zero', False)
            q, d = (sparse.csr_matrix(x.cpu().numpy()) for x in (q, d))
            if key == 'zero':
                same(q, q0[i - START:i - START + 32])
                same(d, d0[a - first:b - first])
            else:
                chunks[key][0].append(q)
                chunks[key][1].append(d)
        a = b
        if i == START or (i + 32 - START) % 256 == 0:
            print('encoded', i + 32 - START, a - first)
    check(a == len(docs), 'Lost titles')
    for name, pair_codes in chunks.items():
        for typ, parts in zip(('q', 'd'), pair_codes, strict=True):
            p = out / (name + '-' + typ + '.npz')
            sparse.save_npz(p, sparse.vstack(parts, format='csr'), compressed=False)
            files[p.name] = digest(p)
    return dict(files=files, budget=sha, teachers=[RANK, ROTATION],
                queries=q0.shape[0], documents=d0.shape[0],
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
