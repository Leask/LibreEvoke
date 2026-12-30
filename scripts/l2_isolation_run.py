"""Ten-step first-party JP TRAIN block isolation. No new DEV scoring."""

import argparse
from copy import deepcopy
import fcntl
import gc
import json
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_run import score
import l2_factor_run as f
from l2_isolation import analyze
from l2_probe import attach
from l2_probe_run import BUDGET, SEED, read
import l2_screen as base

OLD = base.ROOT / 'results/t01'
T_SHA = '2f015a0168959c2497e8989a6018665df1d6bea4a9564557bed702dfe6ed984e'
B_SHA = '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6'


def inputs():
    check(digest(OLD / 'receipt.json') == T_SHA == read(OLD / 'done.json')['receipt']
          and not (OLD / 'failure.json').exists(), 't01')
    ref = read(OLD / 'receipt.json')
    check(digest(OLD / 'lock.json') == ref['lock'] and digest(OLD / 'fit.npz') == ref['scores']
          and digest(OLD / 'Four.json') == ref['logs']['Four'], 'Prior files')
    lock = read(OLD / 'lock.json')
    check(lock['seed'] == SEED and lock['lr'] == f.LR and lock['cap'] == 348, 'Optimizer')
    check(digest(BUDGET / 'receipt.json') == B_SHA
          and digest(BUDGET / 'codes.json') == read(BUDGET / 'receipt.json')['codes']
          and digest(BUDGET / 'jp-lexical.npy')
          == read(BUDGET / 'receipt.json')['markets']['jp']['lexical'],
          'Budget inputs')
    rows = lock['training_rows'][:20]
    trace = read(OLD / 'Four.json')['losses']
    check([r[0] for r in trace] == [i for i, _, _ in rows[:4]] * 50, 'Block sequence')
    sizes = np.array([b - a for _, a, b in rows])
    with np.load(OLD / 'fit.npz', allow_pickle=False) as scores:
        data = {k: scores[k][:sizes.sum()] for k in ('zero', 'Twenty', 'Shuffle')}
    return lock, rows, sizes, trace, data


def execution(out):
    lock, rows, sizes, trace, data = inputs()
    cfg = base.setup()
    for key, expected in lock['config'].items():
        if key == 'code':
            for name, sha in expected.items():
                if name.endswith('.py') and not name.startswith('test_'):
                    check(cfg[key][name] == sha, name)
        else:
            check(cfg[key] == expected, key)
    qs, docs, lengths, y = base.panel('jp', 256, cfg)
    ends = np.cumsum(lengths)
    check(all(int(ends[i]) == b and int(lengths[i]) == b - a for i, a, b in rows), 'Order')
    grade = np.concatenate([y[a:b] for i, a, b in rows])
    spec = lock['scale']
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:len(y)]
    offset = spec['alpha'] * lex / spec['scale']['lexical']
    base.save(out / 'lock.json', dict(config=cfg, parent=T_SHA, rows=rows, seed=SEED,
                                      lr=f.LR, steps=10, sources=[1, 2, 3, 4]))
    # C has no distillation term. A zero placeholder avoids all teacher input.
    db = dict(qs=qs, docs=docs, grade=y, cap=348, scale=spec['scale']['matched'], offset=offset,
              lex=torch.as_tensor(offset, device='cuda', dtype=torch.float32), teacher=np.zeros_like(lex))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    cache = {}

    @torch.no_grad()
    def predict(build=False):
        return np.concatenate([sum(score(model, tok, db, cache, row, build)).cpu().numpy()
                               for row in rows])

    check(np.array_equal(predict(True), data['zero']), 'Training layout mismatch')
    logs = {}
    for i in range(1, 5):
        blocks.load_state_dict(initial)
        plan = rows[4 * i:4 * i + 4] * 10
        history, first = f.train(model, tok, blocks, dict(db, rows=plan), cache, 'C')
        check([r[0] for r in history] == [j for j, _, _ in plan], 'Block dose')
        data[str(i)] = predict()
        path = out / f'block-{i}.json'
        base.save(path, dict(losses=history, first=first))
        logs[str(i)] = digest(path)
        print('Isolated', i)
    with (out / 'fit.npz').open('xb') as file:
        np.savez(file, **data)
    return dict(**analyze(grade, sizes, data, trace), logs=logs, scores=digest(out / 'fit.npz'))


def audit(out):
    lock, rows, sizes, trace, old = inputs()
    grade = base.panel('jp', 256, lock['config'])[3]
    y = np.concatenate([grade[a:b] for _, a, b in rows])
    meta = read(out / 'lock.json')
    rc = read(out / 'receipt.json')
    sha = digest(out / 'receipt.json')
    check(read(out / 'done.json')['receipt'] == sha and not (out / 'failure.json').exists()
          and digest(out / 'lock.json') == rc['lock'] and meta['parent'] == T_SHA
          and meta['rows'] == rows and digest(out / 'fit.npz') == rc['scores'], 'Integrity')
    code = {k: v for k, v in meta['config']['code'].items() if k.startswith(('l2', 'test_l2'))}
    check(all(digest(base.CODE / k) == v for k, v in code.items()), 'Code mismatch')
    for i in range(1, 5):
        path = out / f'block-{i}.json'
        check(digest(path) == rc['logs'][str(i)] and [v[0] for v in read(path)['losses']]
              == [j for j, _, _ in rows[4 * i:4 * i + 4]] * 10, 'Block history')
    with np.load(out / 'fit.npz', allow_pickle=False) as data:
        check(all(np.array_equal(data[k], v) for k, v in old.items()), 'Existing scores')
        result = analyze(y, sizes, dict(data), trace)
    check(all(rc[k] == v for k, v in result.items()), 'Block summary')
    print(json.dumps(dict(receipt=sha, parent=T_SHA, code=code, **rc), allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    check(args.run.isalnum(), 'Run')
    out = base.ROOT / 'results' / args.run
    if args.audit:
        return audit(out)
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            result = execution(out)
            base.save(out / 'receipt.json', dict(
                **result, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
