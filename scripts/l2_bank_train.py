"""Controlled JP TRAIN updates. The pooled evaluation is a separate CPU job."""

import argparse
from copy import deepcopy
import fcntl
import gc
from hashlib import sha256
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import CONTROL, C_SHA, controls, DENSE
from l2_bank import shuffle_indices, validate
from l2_bank_loss import ARMS, penalty, targets
from l2_bank_run import W_SHA
from l2_budget import cost
import l2_factor_run as f
from l2_metrics import describe
from l2_probe import attach, objectives
from l2_probe_run import BUDGET, read, SEED
import l2_screen as base

BANK = base.ROOT / 'results/m01'
M_SHA = '032854373069b0523888222a868299b710b19921df68acea77bd5c2b87374b79'


def verify(rows, size):
    check(read(BANK / 'done.json')['receipt'] == digest(BANK / 'receipt.json') == M_SHA
          and not (BANK / 'failure.json').exists(), 'Bank failure')
    rc = read(BANK / 'receipt.json')
    lock = read(BANK / 'lock.json')
    check(rc['eligible'] and digest(BANK / 'lock.json') == rc['lock']
          and digest(BANK / 'bank.npz') == rc['bank'] and lock['rows'] == [list(x) for x in rows]
          and lock['control'] == C_SHA and lock['budget'] == digest(BUDGET / 'receipt.json')
          and lock['dense'] == digest(DENSE / 'receipt.json') == W_SHA, 'Bad inputs')
    for k, h in lock['code'].items():
        check(digest(base.CODE / k) == h, 'Bank code drift: ' + k)
    with np.load(BANK / 'bank.npz', allow_pickle=False) as data:
        bank = dict(data)
    validate(bank['ids'], rows, size)
    check(np.array_equal(shuffle_indices(len(rows)), bank['permutation']), 'Permutation')
    return bank


def scores(model, tok, db, cache, bank, j, build=False):
    i, a, b = db['rows'][j]
    slot = cache.setdefault(i, {})
    q, d, _ = f.pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b],
                     slot, build, False)
    off, _ = f.batches(model, tok, [db['docs'][k] for k in bank['ids'][j]],
                       'document', db['cap'], slot.setdefault('extra', []), build, False)
    own = (q @ d.T).flatten() / db['scale'] + db['lex'][a:b]
    other = (q @ off.T).flatten() / db['scale'] + bank['lex'][j]
    return own, other


def train(model, tok, blocks, db, cache, bank, target):
    opt = torch.optim.AdamW(blocks.parameters(), lr=f.LR, weight_decay=0., foreach=False)
    history, first = [], None
    for start in range(0, len(db['rows']), 4):
        group = db['rows'][start:start + 4]
        opt.zero_grad(set_to_none=True)
        for j, (i, a, b) in enumerate(group, start):
            own, extra = scores(model, tok, db, cache, bank, j)
            human = objectives(own, db['label'][a:b], db['logit'][a:b])['human']
            aux = penalty(extra, bank['zero'][j], target[j])
            loss = human + aux
            check(torch.isfinite(loss).item(), 'Nonfinite joint loss')
            (loss / len(group)).backward()
            history.append([i, human.item(), aux.item()])
        torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if not start:
            first = sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                    for p in blocks.parameters())).hexdigest()
        if start % 64 == 0:
            print('update', start // 4, history[-1])
    check(len(history) == 199 and len(opt.state) == len(list(blocks.parameters())), 'Steps')
    return history, first


@torch.no_grad()
def encode(model, tok, db, cache, ref, folder, name, expected=None):
    begin = int(db['lengths'][:f.DEV].sum())
    a = begin
    queries, docs = [], []
    for i in range(f.DEV, len(db['qs']), 32):
        b = a + int(db['lengths'][i:i + 32].sum())
        q, d, _ = f.pair(model, tok, db, db['qs'][i:i + 32], db['docs'][a:b],
                         cache.setdefault(i, {}), name == 'zero', False)
        queries.append(sparse.csr_matrix(q.cpu().numpy()))
        docs.append(sparse.csr_matrix(d.cpu().numpy()))
        a = b
    q, d = (sparse.vstack(items, format='csr') for items in (queries, docs))
    check(q.shape[0] == 512 and d.shape[0] == 8308 and a == len(db['docs']), 'Roster')
    if name == 'zero':
        check((q != ref[0]).nnz == (d != ref[1]).nnz == 0, 'Zero codes')
    raw, _ = describe(q, d, db['lengths'][f.DEV:])
    mix = raw / db['scale'] + db['offset'][begin:]
    if expected is not None:
        check(np.array_equal(raw, expected['semantic']) and np.array_equal(mix, expected['mixed']),
              'Reference scores ' + name)
    else:
        np.savez(folder / 'scores.npz', semantic=raw, mixed=mix)
    if name != 'zero':
        sparse.save_npz(folder / 'q.npz', q, compressed=False)
        sparse.save_npz(folder / 'd.npz', d, compressed=False)
    return dict(ratios=(cost(q, d) / cost(*ref)).tolist(),
                files={p.name: digest(p) for p in folder.iterdir() if p.is_file()})


def execute(out):
    db = f.prepare(out)
    arrays, human = controls(read(out / 'lock.json'))
    bank = verify(db['rows'], int(db['lengths'][:f.DEV].sum()))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    cache, ref = {}, f.original_codes(db)

    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    db['lex'] = gpu(db['offset'])
    db['label'] = torch.as_tensor(db['grade'], device='cuda')
    db['logit'] = torch.as_tensor(db['teacher'], device='cuda')
    bank['lex'] = gpu(bank['offset'])
    for name in ['zero', 'C']:
        if name == 'C':
            with np.load(CONTROL / 'C-weights.npz', allow_pickle=False) as w:
                blocks.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
        where = out / name
        where.mkdir()
        replay = encode(model, tok, db, cache, ref, where, name, arrays[name])
        base.save(out / (name + '.json'), replay)
        print('Reproduced', name)
    blocks.load_state_dict(initial)
    with torch.no_grad():
        bank['zero'] = torch.stack([scores(model, tok, db, cache, bank, j, True)[1]
                                    for j in range(len(db['rows']))])
    actual = bank['zero'].cpu().numpy()
    target, report = targets(bank['target'], actual, bank['permutation'])
    np.save(out / 'layout.npy', actual, allow_pickle=False)
    base.save(out / 'targets.json', dict(bank=M_SHA, layout=digest(out / 'layout.npy'),
                                        arms=ARMS, report=report,
                                        drift=float(np.abs(bank['reference'] - actual).max())))
    print('Extra titles', report)
    for name in ARMS:
        path = out / name
        path.mkdir()
        blocks.load_state_dict(initial)
        trace, first = train(model, tok, blocks, db, cache, bank, gpu(target[name]))
        check((first == human) == (name == 'Anchor'), 'First update ' + name)
        np.savez(path / 'weights.npz', **{k: v.detach().cpu().numpy() for k, v in blocks.state_dict().items()})
        base.save(path / 'history.json', dict(first=first, trace=trace))
        stats = encode(model, tok, db, cache, ref, path, name)
        base.save(out / (name + '.json'), stats)
        print(name, stats['ratios'])
    return {p.name: digest(p) for p in out.glob('*.json')}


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
            files = execute(out)
            base.save(out / 'receipt.json', dict(
                files=files, bank=M_SHA, lock=digest(out / 'lock.json'),
                elapsed=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
