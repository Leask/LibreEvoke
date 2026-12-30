"""Train only a query encoder against the pre-existing b01 title matrix."""

import argparse
from copy import deepcopy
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
from l2_angle_parent import controls, C_SHA
from l2_focus import ARMS, layout
import l2_factor_run as f
from l2_probe import attach, forward
from l2_probe_run import BUDGET, read, SEED
import l2_screen as base


def train(query, blocks, db, selected, docs, lex):
    opt = torch.optim.AdamW(blocks.parameters(), lr=f.LR, weight_decay=0., foreach=False)
    history = []
    for start in range(0, len(selected), 4):
        opt.zero_grad(set_to_none=True)
        rows = db['rows'][start:start + 4]
        for j, (i, a, b) in enumerate(rows, start):
            q = query(i // 16)[i % 16]
            z = docs[a:b] @ q / db['scale'] + lex[a:b]
            hi, lo = selected[j]
            loss = torch.nn.functional.softplus(z[lo] - z[hi]).mean()
            check(torch.isfinite(loss).item(), 'Invalid objective')
            (loss / len(rows)).backward()
            history.append([i, int(hi.numel()), loss.item()])
        torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return history


def run(out):
    old = out / 'control'
    old.mkdir()
    db = f.prepare(old)
    controls(read(old / 'lock.json'))
    schedule, counts = layout(db['rows'], db['grade'])
    base.save(out / 'lock.json', dict(config=base.setup(), control=C_SHA, rows=db['rows'],
                                     reference=digest(old / 'lock.json'), arms=ARMS, counts=counts,
                                     seed=SEED, negative_seed=21301, lr=f.LR))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    ref = sparse.load_npz(BUDGET / 'jp-multi-q.npz')
    first = int(db['lengths'][:256].sum())
    frozen = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:first], 348)
    docs = torch.tensor(frozen.toarray(), device='cuda', dtype=torch.float32)
    lex = torch.tensor(db['offset'][:first], device='cuda', dtype=torch.float32)
    batches = {i // 16: base.tokens(model, tok, db['qs'][i:i + 16], 'query')
               for i in [*range(0, 256, 16), *range(1536, 2048, 16)]}

    def query(key):
        return forward(model, batches[key], 'query', 64)[0]

    @torch.no_grad()
    def codes():
        return sparse.vstack([sparse.csr_matrix(query(k).cpu().numpy()) for k in batches], format='csr')

    zero = codes()
    check((zero != sparse.vstack([ref[:256], ref[1536:2048]], format='csr')).nnz == 0, 'Q drift')
    print('Zero verified', counts)
    files = {}
    for arm in ARMS:
        blocks.load_state_dict(initial)
        selected = [tuple(torch.tensor(x, device='cuda') for x in pair) for pair in schedule[arm]]
        history = train(query, blocks, db, selected, docs, lex)
        folder = out / arm
        folder.mkdir()
        base.save(folder / 'trace.json', dict(losses=history))
        sparse.save_npz(folder / 'queries.npz', codes(), compressed=False)
        with (folder / 'weights.npz').open('xb') as stream:
            np.savez(stream, **{k: v.cpu().numpy() for k, v in blocks.state_dict().items()})
        files[arm] = {p.name: digest(p) for p in folder.iterdir()}
        print('Completed', arm)
    return dict(files=files, counts=counts, code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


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
