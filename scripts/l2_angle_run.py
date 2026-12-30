"""L2.3a: one JP training contrast. No online normalization or dense input."""

import argparse
from copy import deepcopy
import fcntl
import gc
from hashlib import sha256
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle import ARMS, angular, emphasis, probe, summarize
from l2_angle_parent import C_SHA, controls, read_dense, wait_parent
import l2_factor_run as f
from l2_metrics import delta, evaluate
from l2_probe import attach
from l2_probe_run import read, SEED
import l2_screen as base

SHUFFLE = 23001


def score(model, tok, db, cache, row, build=False):
    i, a, b = row
    q, d, _ = f.pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b],
                     cache.setdefault(i, {}), build, False)
    dot = (q @ d.T).flatten() / db['scale']
    return dot, db['lex'][a:b]


def training_panel(db, scores):
    sizes = np.asarray([b - a for _, a, b in db['rows']])
    grade = np.concatenate([db['grade'][a:b] for _, a, b in db['rows']])
    metrics = evaluate(np.concatenate(scores), grade, sizes)
    return dict(ndcg=float(metrics[:, 0].mean()), strict=float(metrics[:, 1].mean()),
                rms=float(np.mean([np.std(x) for x in scores])))


def initial_plan(model, tok, db, cache, dense):
    rng = np.random.default_rng(SHUFFLE)
    stats, plan, scores = [], {}, []
    for row in db['rows']:
        i, a, b = row
        with torch.no_grad():
            sem, lex = score(model, tok, db, cache, row, True)
        w, u, report = emphasis(sem.cpu().numpy(), lex.cpu().numpy(),
                                dense[a:b], db['grade'][a:b], rng)
        z = sem + lex
        report.update(probe(z.cpu(), db['labels'][a:b].cpu()))
        scores.append(z.cpu().numpy())
        stats.append(report)
        plan[i] = {key: torch.tensor(x, device='cuda', dtype=torch.float32)
                   for key, x in [('R', w), ('N', u)]}
    sums = {k: sum(x[k] for x in stats) for k in stats[0]}
    changed = sum(x['changed'] > 0 for x in stats)
    check(len(stats) == 199 and sums['f2'] > 0 and sums['total'] > 0, 'Training coverage')
    summary = dict(changed=changed, sums=sums, radial=sums['radial2'] / sums['f2'],
                   energy=sums['energy'] / sums['total'], initial=training_panel(db, scores))
    return plan, stats, summary


def train(model, tok, blocks, db, cache, plan, arm):
    opt = torch.optim.AdamW(blocks.parameters(), lr=f.LR, weight_decay=0., foreach=False)
    history, first = [], None
    for start in range(0, len(db['rows']), 4):
        opt.zero_grad(set_to_none=True)
        group = db['rows'][start:start + 4]
        for row in group:
            i, a, b = row
            sem, lex = score(model, tok, db, cache, row)
            loss, rms = angular(sem + lex, db['labels'][a:b], arm, plan[i].get(arm))
            check(torch.isfinite(loss).item(), 'Nonfinite loss')
            (loss / len(group)).backward()
            history.append([i, loss.item(), rms.item()])
        norm = torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if not start:
            first = sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                    for p in blocks.parameters())).hexdigest()
        if start % 64 == 0:
            print(arm, start, norm.item(), history[-1])
    check(len(history) == 199 and len(opt.state) == len(list(blocks.parameters())),
          'Incomplete update')
    return first, history


@torch.no_grad()
def fit(model, tok, db, cache):
    return training_panel(db, [sum(score(model, tok, db, cache, row)).cpu().numpy()
                               for row in db['rows']])


def references(arrays, dense, mixed, sizes, y):
    start = sizes[:f.DEV].sum()
    lengths = sizes[f.DEV:]
    values = {k: v['mixed'] for k, v in arrays.items()}
    values.update(dense=dense[start:], dense_mix=mixed[start:])
    rank, rms = {}, {}
    for k, v in values.items():
        rank[k] = evaluate(v, y[start:], lengths)[:, 0]
        rms[k] = float(np.mean([np.std(v[b - n:b]) for b, n in zip(lengths.cumsum(), lengths)]))
    contrasts = {a + '-' + b: delta(rank[a], rank[b])
                 for a in arrays for b in ('dense', 'dense_mix')}
    return dict(rms=rms, dense_gaps=contrasts)


def run(out):
    protocol = out / 'control'
    protocol.mkdir()
    db = f.prepare(protocol)
    lock = protocol / 'lock.json'
    arrays, human = controls(read(lock))
    dense, mixed, parent = read_dense(db)
    base.save(out / 'lock.json', dict(dense=parent, control=C_SHA, protocol=digest(lock),
                                      shuffle=SHUFFLE, arms=ARMS))
    print('Verified c01 and w01')
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    original, cache = f.original_codes(db), {}
    zero, zero_stats = f.evaluate(model, tok, db, cache, 'zero', original, out)
    check(all(np.array_equal(zero[k], arrays['zero'][k]) for k in zero), 'DEV zero drift')
    db['labels'] = torch.as_tensor(db['grade'], device='cuda')
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    plan, probes, summary = initial_plan(model, tok, db, cache, dense)
    base.save(out / 'rows.json', probes)
    base.save(out / 'plan.json', dict(**summary, rows=digest(out / 'rows.json')))
    print('Geometry', summary)
    # Verify the raw C optimizer path at identical initialization, then discard its step.
    _, replay = f.train(model, tok, blocks, dict(db, rows=db['rows'][:4]), cache, 'C')
    check(replay == human, 'c01 first step drift')
    stats, files = {}, {}
    for arm in ARMS:
        start = time.monotonic()
        path = out / arm
        path.mkdir()
        blocks.load_state_dict(initial)
        first, history = train(model, tok, blocks, db, cache, plan, arm)
        with (path / 'weights.npz').open('xb') as file:
            np.savez(file, **{k: v.detach().cpu().numpy() for k, v in blocks.state_dict().items()})
        # C is the common dynamic evaluation path. Each arm has its own output directory.
        arrays[arm], item = f.evaluate(model, tok, db, cache, 'C', original, path)
        item.update(first=first, weights=digest(path / 'weights.npz'), fit=fit(model, tok, db, cache),
                    elapsed=time.monotonic() - start)
        stats[arm] = item
        base.save(path / 'arm.json', dict(stats=item, history=history))
        files[arm] = digest(path / 'arm.json')
        print(arm, 'complete', item['elapsed'], item['ratios'])
    check(stats['P']['first'] != stats['F']['first'], 'Projection inactive')
    start = int(db['lengths'][:f.DEV].sum())
    result = summarize(arrays, stats, db['grade'][start:], db['lengths'][f.DEV:], summary['changed'])
    result.update(references(arrays, dense, mixed, db['lengths'], db['grade']))
    return dict(**result, stats=stats, files=files, plan=digest(out / 'plan.json'),
                raw_first=replay, zero=zero_stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--w01-pid', type=int)
    args = parser.parse_args()
    check(args.run.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Run or device')
    wait_parent(args.w01_pid)
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / args.run
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            values = run(out)
            base.save(out / 'receipt.json', dict(
                **values, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
