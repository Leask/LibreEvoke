"""Read-only scoring of all L2.4a arms on one exposed TRAIN pool."""

import argparse
import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import DENSE, controls, chunk, read_dense
from l2_bank_eval import account, compare, lexical, score
from l2_bank_loss import ARMS, targets
from l2_bank_train import M_SHA, verify
import l2_factor_run as f
from l2_probe_run import BUDGET, read, parent
import l2_screen as base


def verified(out):
    sha = digest(out / 'receipt.json')
    rc = read(out / 'receipt.json')
    check(read(out / 'done.json')['receipt'] == sha and not (out / 'failure.json').exists()
          and rc['bank'] == M_SHA and rc['lock'] == digest(out / 'lock.json'), 'Incomplete')
    files = {'lock.json', 'zero.json', 'C.json', 'targets.json', *(k + '.json' for k in ARMS)}
    check(files == set(rc['files']), 'Missing arm')
    for filename, expected in rc['files'].items():
        check(digest(out / filename) == expected, filename)
    lock = read(out / 'lock.json')
    for k, h in lock['config']['code'].items():
        if k.startswith(('l2', 'test_l2')):
            check(digest(base.CODE / k) == h, 'Training code: ' + k)
    arrays, first = controls(lock)
    bank = verify(lock['training_rows'], 25865)
    layout = read(out / 'targets.json')
    path = out / 'layout.npy'
    check(layout['layout'] == digest(path) and layout['bank'] == M_SHA, 'Layout')
    z = np.load(path, allow_pickle=False)
    _, screen = targets(bank['target'], z, bank['permutation'])
    check(screen == layout['report'] and screen['changed'] >= 128, 'Actual controls')
    logs = {}
    for arm in ('C', *ARMS):
        p = out / arm
        details = read(out / (arm + '.json'))
        for name, h in details['files'].items():
            check(digest(p / name) == h, 'File mismatch: ' + name)
        required = {'q.npz', 'd.npz'}
        if arm != 'C':
            required.update(['history.json', 'weights.npz', 'scores.npz'])
            trace = read(p / 'history.json')
            values = np.array(trace['trace'])
            check((trace['first'] == first) == (arm == 'Anchor')
                  and values.shape == (199, 3) and np.isfinite(values).all()
                  and values[:, 0].tolist() == [r[0] for r in lock['training_rows']], 'Steps')
            logs[arm] = values[:, 1:].mean(axis=0).tolist()
            with np.load(p / 'scores.npz', allow_pickle=False) as x:
                arrays[arm] = dict(x)
        check(set(details['files']) == required, 'Missing files')
    return lock, sha, arrays, logs, layout


def dense_shards(sizes, start):
    offset = int(sizes[:start].sum())
    for i in range(start, len(sizes), 32):
        part = sizes[i:i + 32]
        yield i, part, offset
        offset += int(part.sum())


def evaluate(out):
    lock, source, arrays, logs, layout = verified(out)
    parent()
    qs, docs, sizes, grade = base.panel('jp', 2048, lock['config'])
    n = int(sizes[:f.DEV].sum())
    check(n == 25865 and len(docs) - n == 8308, 'Market coverage')
    y, lengths = grade[n:], sizes[f.DEV:]
    dense, blend, w = read_dense(dict(lengths=sizes, grade=grade))
    profile = read(DENSE / 'receipt.json')
    data = []
    for i, lengths_in_shard, offset in dense_shards(sizes, f.DEV):
        path = DENSE / f'vectors-{i:04d}.npz'
        chunk(path, lengths_in_shard, offset, profile['files'][path.name])
        with np.load(path, allow_pickle=False) as part:
            data.append((part['q'], part['d']))
    dq, dd = (np.vstack(v) for v in zip(*data))
    lex = lexical(docs[:n], qs[f.DEV:], docs[n:])
    lx = (lex[0] @ lex[1].tocsc().T).toarray()
    ref = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[n:]
    stats, rows, work = {}, {}, {}

    def add(key, z, expected):
        stats[key], rows[key] = score(z, expected, y, lengths)

    add('lexical', lx, ref)
    work['lexical'] = account(*lex)
    d = (dq @ dd.T).astype(float)
    c = profile['calibration']
    add('dense', d, dense[n:])
    add('dense_mix', d / c['dense'] + c['alpha'] * lx / c['lexical'], blend[n:])
    c = lock['scale']
    for arm in ('zero', 'C', *ARMS):
        if arm == 'zero':
            q, v = f.original_codes(dict(lengths=sizes, cap=348))
        else:
            q, v = (sparse.load_npz(out / arm / name) for name in ('q.npz', 'd.npz'))
        s = (q @ v.tocsc().T).toarray()
        add(arm + '_pure', s, arrays[arm]['semantic'])
        combo = s.astype(float) / c['scale']['matched'] + c['alpha'] * lx / c['scale']['lexical']
        add(arm, combo, arrays[arm]['mixed'])
        work[arm] = account(q, v, lex)
        work[arm + '_pure'] = account(q, v)
    return dict(stats=stats, work=work, logs=logs, layout=layout, dense=w, parent=source,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()},
                eligible_queries=int(np.isfinite(rows['zero'][0]).sum()),
                **compare(stats, work, rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum(), 'Run')
    print(json.dumps(evaluate(base.ROOT / 'results' / name), sort_keys=True, allow_nan=False))
