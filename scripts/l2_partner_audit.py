"""Replay trained heads on both domains and compare CUDA mining to sparse CPU."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check
from l11_metrics import cut
from l2_partner import ARMS, K, ViewHead, batch_data, predict
from l2_partner_mine import Miner, lexical_cache, scores, stage
from l2_view_anchor import front


def sample(held, paired, domains, swaps):
    take = []
    for key in ('fever', 'nq'):
        pool = np.flatnonzero((held < paired) & (domains[held] == key))
        check(len(pool) > 0, 'No domain examples')
        for i in (pool[0], pool[swaps[pool].argmax()]):
            t = int(held[i]) // 2 * 2
            take.extend([t, t + 1])
    return np.unique(take)


def encode(q, weights):
    result = q.copy()
    lengths = np.diff(q.indptr)
    result.data = weights[np.arange(weights.shape[1]) < lengths[:, None]].astype(float)
    result.eliminate_zeros()
    return result


def compare_values(a, b):
    check(np.isfinite(a).all() and np.isfinite(b).all(), 'Nonfinite score')
    error = float(np.max(np.abs(a - b)))
    check(error < 1.e-10, 'Score drift')
    return error


def verify(miner, rows, weights, keep, q, dt, lq, lt, alpha):
    values = miner.mine(rows, weights, keep, alpha, full=True)
    keys, lex, partner, _, bg, complete = values
    pool = bg.cpu().numpy()
    ids = np.column_stack([pool, miner.own[rows].cpu().numpy()])
    learned = encode(q[rows], weights.cpu().numpy())
    score = (learned @ dt).toarray() + alpha * (lq[rows] @ lt).toarray()
    sibling = (cut(q[rows ^ 1], 64).astype(float) @ dt).toarray() + alpha * (lq[rows ^ 1] @ lt).toarray()
    err = [compare_values(score, complete.cpu().numpy()),
           compare_values(np.take_along_axis(score, ids, axis=1), scores(weights, keys, lex).cpu().numpy()),
           compare_values(np.take_along_axis(sibling, pool, axis=1), partner.cpu().numpy())]
    for v, omit, top in zip(score, miner.exclude[rows].cpu().numpy(), pool, strict=True):
        v[omit] = -np.inf
        np.testing.assert_array_equal(np.sort(front(v, K)), top)
    return err


@torch.no_grad()
def restore(root, folder, roles, q, d, lq, ld, alpha):
    from l12_witness import idle

    n = roles['paired']
    folds = np.asarray(roles['folds'])
    domains = np.array(roles['sources'])
    dt, lt = d.T.tocsr(), ld.T.tocsr()
    owners = sparse.load_npz(root / 'win.npz')
    idle()
    with np.load(root / 'tokens.npz', allow_pickle=False) as z:
        data = batch_data(q, owners, z['states'], z['offsets'], np.diff(dt.indptr), 'cuda')
    bank, local = stage(data, d, n)
    miner = Miner(data, bank, local, lexical_cache(lq[:n], ld), roles['gold'][:n])
    output, stats = {}, {}
    error = np.zeros(3)
    count = 0
    anchor = cut(q, 64)
    for arm in ARMS:
        pred = np.zeros_like(data['base'].cpu().numpy())
        refused = np.zeros(len(folds), dtype=bool)
        for f in range(5):
            model = ViewHead().to('cuda')
            with np.load(folder / f'{arm}-{f}.npz', allow_pickle=False) as z:
                model.load_state_dict({k: torch.from_numpy(z[k]) for k in model.state_dict()}, strict=True)
                held = np.flatnonzero(folds == f)
                np.testing.assert_array_equal(z['held'], held)
                parts = [predict(model, data, rows) for rows in torch.as_tensor(held, device='cuda').split(32)]
                weight, keep, fallback = [torch.cat(v) for v in zip(*parts, strict=True)]
                pred[held] = weight.cpu().numpy()
                refused[held] = fallback.cpu().numpy()
                np.testing.assert_array_equal(z['pred'], pred[held])
                np.testing.assert_array_equal(z['fallback'], refused[held])
            base_mask = torch.zeros_like(weight).scatter_(1, data['keep'][held], 1.)
            swaps = ((base_mask == 0.) & (weight > 0.)).sum(1).cpu().numpy()
            rows = sample(held, n, domains, swaps)
            loc = np.searchsorted(held, rows)
            np.testing.assert_array_equal(held[loc], rows)
            current = verify(miner, rows, weight[loc], keep[loc], q, dt, lq, lt, float(alpha[f]))
            count += len(rows)
            error = np.maximum(error, current)
        result = encode(q, pred)
        check(np.isfinite(result.data).all() and result.data.min() > 0., 'Predictions')
        np.testing.assert_array_equal(np.diff(result.indptr), np.diff(anchor.indptr))
        np.testing.assert_allclose(result.sum(1).A1, anchor.astype(float).sum(1).A1, rtol=2.e-6, atol=0.)
        output[arm] = result
        changes = (result.sign() - result.sign().multiply(anchor.sign())).sum(1).A1
        stats[arm] = dict(new_keys=float(changes.mean()), changed=int((changes > 0.).sum()),
                          rejected=int(refused.sum()), paired_new=float(changes[:n].mean()),
                          ordinary_new=float(changes[n:].mean()))
        print('Restored', arm, count, error.tolist(), flush=True)
    return output, dict(checked=count, error=error.tolist(), support=stats)
