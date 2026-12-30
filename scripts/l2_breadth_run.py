"""Two-block, human-only JP exposure experiment after a failed transfer gate."""

import argparse
from copy import deepcopy
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import controls, CONTROL, C_SHA
from l2_angle_run import score
from l2_bank_train import encode
from l2_breadth import ARMS, cohorts
import l2_factor_run as f
from l2_probe import attach
from l2_probe_run import read, SEED, SOURCE
import l2_screen as base

TRANSFER = '3d0b5503384cc233cd9f3fd6b6498c5de91c306c94d7a39a86efdf5c92526f1a'


def trigger():
    path = base.ROOT / 'results/vu1101'
    rc = read(path / 'receipt.json')
    check(not (path / 'failure.json').exists() and not rc['advance'] and not all(rc['checks'].values())
          and read(path / 'done.json')['receipt'] == digest(path / 'receipt.json') == TRANSFER,
          'Human breadth gate closed')


def checkpoint(out, key, blocks, train):
    path = out / key
    path.mkdir()
    with (path / 'weights.npz').open('xb') as stream:
        np.savez(stream, **{k: v.detach().cpu().numpy() for k, v in blocks.state_dict().items()})
    losses, first = train
    base.save(path / 'train.json', dict(loss=losses, first=first))
    return path


def run(out):
    trigger()
    protocol = out / 'control'
    protocol.mkdir()
    db = f.prepare(protocol)
    lock = protocol / 'lock.json'
    arrays, check_step = controls(read(lock))
    sizes = db['lengths'][:1536]
    stop = int(sizes.sum())
    groups = cohorts(db['grade'][:stop], sizes, db['rows'])
    # C logs within-grade KL but never adds it to the human objective.
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as data:
        db['teacher'] = data['teacher'][:stop]
    check(f.ARMS['C'] == ('dynamic', 'human'), 'Human only')
    base.save(out / 'lock.json', dict(transfer=TRANSFER, control=C_SHA, protocol=digest(lock),
                                     rows=groups, arms=ARMS, seed=SEED, lr=f.LR))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    start = deepcopy(blocks.state_dict())
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    cache, dev_cache, ref = {}, {}, f.original_codes(db)
    with torch.no_grad():
        for group in groups.values():
            for row in group:
                score(model, tok, db, cache, row, True)

    def learn(group):
        return f.train(model, tok, blocks, dict(db, rows=group), cache, 'C')

    check(learn(groups['A'][:4])[1] == check_step, 'C first step')
    blocks.load_state_dict(start)
    first = {}
    for name in ('zero', 'C'):
        if name == 'C':
            with np.load(CONTROL / 'C-weights.npz', allow_pickle=False) as w:
                blocks.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
            first['A'] = deepcopy(blocks.state_dict())
        path = out / name
        path.mkdir()
        rec = encode(model, tok, db, dev_cache, ref, path, name, arrays[name])
        base.save(out / (name + '.json'), rec)
        print('reproduced', name)
    blocks.load_state_dict(start)
    print('First independent block B')
    b_log = learn(groups['B'])
    initial = checkpoint(out, 'B', blocks, b_log)
    first['B'] = deepcopy(blocks.state_dict())
    files = {k + '.json': digest(out / (k + '.json')) for k in ('zero', 'C')}
    files.update({'B/' + p.name: digest(p) for p in initial.iterdir()})
    for name in ARMS:
        print('Begin', name)
        blocks.load_state_dict(first[name[0]])
        trace = learn(groups[name[1]])
        path = checkpoint(out, name, blocks, trace)
        rec = encode(model, tok, db, dev_cache, ref, path, name)
        base.save(out / (name + '.json'), rec)
        files[name + '.json'] = digest(out / (name + '.json'))
        print('Completed', name, rec['ratios'])
    return dict(files=files, control=C_SHA, transfer=TRANSFER, first=check_step,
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
