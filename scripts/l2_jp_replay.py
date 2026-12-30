"""Common JP pool replay, including the u01 controls and prior reference scores."""

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import DENSE, read_dense
from l2_bank_eval import account, lexical, score
from l2_bank_judge import dense_shards
from l2_fit import panel
import l2_factor_run as f
from l2_metrics import delta
from l2_probe_run import BUDGET, parent, read
import l2_screen as base

PAST = base.ROOT / 'results/vu03'
PAST_SHA = '4b28894de3b141e0058c19274f87c2edfa2de69dd6d09e9088d7ab75664eda01'


def paired(rows, a, b):
    out = {}
    for i, key in enumerate(['coverage', 'ndcg', 'strict']):
        x, y = rows[a][i], rows[b][i]
        valid = np.isfinite(x)
        check(valid.any() and np.array_equal(valid, np.isfinite(y)), 'Unpaired rows')
        out[key] = delta(x[valid], y[valid])
    return out


def replay(lock, arrays, folders):
    check(not (PAST / 'failure.json').exists() and
          read(PAST / 'done.json')['receipt'] == digest(PAST / 'receipt.json') == PAST_SHA,
          'Unverified reference')
    old = read(PAST / 'receipt.json')
    parent()
    qs, docs, sizes, grade = base.panel('jp', 2048, lock['config'])
    n = int(sizes[:f.DEV].sum())
    check(n == 25865 and len(docs) - n == 8308, 'Market coverage')
    y, lengths = grade[n:], sizes[f.DEV:]
    dense, blend, w = read_dense(dict(lengths=sizes, grade=grade))
    check(old['dense'] == w, 'Changed dense reference')
    profile = read(DENSE / 'receipt.json')
    data = []
    for i, _, _ in dense_shards(sizes, f.DEV):
        path = DENSE / f'vectors-{i:04d}.npz'
        check(digest(path) == profile['files'][path.name], 'Changed embedding')
        with np.load(path, allow_pickle=False) as part:
            data.append((part['q'], part['d']))
    dq, dd = (np.vstack(v) for v in zip(*data))
    lex = lexical(docs[:n], qs[f.DEV:], docs[n:])
    lx = (lex[0] @ lex[1].tocsc().T).toarray()
    ref = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[n:]
    stats, rows, work, movement = {}, {}, {}, {}

    def add(key, z, expected):
        stats[key], rows[key] = score(z, expected, y, lengths)

    add('lexical', lx, ref)
    work['lexical'] = account(*lex)
    d = (dq @ dd.T).astype(float)
    c = profile['calibration']
    add('dense', d, dense[n:])
    add('dense_mix', d / c['dense'] + c['alpha'] * lx / c['lexical'], blend[n:])
    c = lock['scale']
    check(set(arrays) == {'zero', *folders} and 'C' in folders, 'Missing codes')
    for arm, saved in arrays.items():
        if arm == 'zero':
            q, v = f.original_codes(dict(lengths=sizes, cap=lock['cap']))
        else:
            q, v = (sparse.load_npz(folders[arm] / name) for name in ('q.npz', 'd.npz'))
        check((q.shape[0], v.shape[0]) == (512, 8308) and
              all(np.all((np.diff(x.indptr) > 0) & (np.diff(x.indptr) <= k))
                  for x, k in [(q, 64), (v, 348)]), 'Posting budgets')
        s = (q @ v.tocsc().T).toarray()
        add(arm + '_pure', s, saved['semantic'])
        combo = s.astype(float) / c['scale']['matched'] + c['alpha'] * lx / c['scale']['lexical']
        add(arm, combo, saved['mixed'])
        work[arm] = account(q, v, lex)
        work[arm + '_pure'] = account(q, v)
        movement[arm] = panel(arrays['zero']['mixed'], saved['mixed'], y, lengths)
    for k in ('lexical', 'dense', 'dense_mix', 'zero', 'C', 'zero_pure', 'C_pure'):
        check(stats[k] == old['stats'][k] and work.get(k) == old['work'].get(k),
              'Reference drift: ' + k)
    return dict(stats=stats, work=work, movement=movement, past=PAST_SHA), rows
