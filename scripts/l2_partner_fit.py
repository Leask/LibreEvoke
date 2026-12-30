"""Paired and control fits. No decoding of held gold until the evaluation runner."""

import time

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_fiqa_run import parent, run, save
from l2_partner import ARMS, K, ViewHead, batch_data, emphasize, objective, predict
from l2_partner_mine import Miner, certify, lexical_cache, scores, stage
from l2_view_anchor import VIEW, substrate
from l2_views import SEED

ANCHOR = '420b3a97c3fa3ef0d9c02d95cb05ee154ee0d9f2546fafd796b03df31a785fa4'


def reference(roles):
    root, r = parent('a5201', ANCHOR)
    check(r['parent'] == VIEW, 'Scoring lineage')
    with np.load(root / 'anchors.npz', allow_pickle=False) as z:
        for k, name in [('ids', 'ids'), ('folds', 'folds'), ('components', 'groups')]:
            np.testing.assert_array_equal(z[k], roles[name])
        return z['alpha'], z['temp']


def fold_fit(arm, fold, folds, data, miner, alpha, temperature, steps=4):
    device = data['base'].device
    train = np.flatnonzero((folds != fold) & (np.arange(len(folds)) < len(miner.initial)))
    held = np.flatnonzero(folds == fold)
    check(np.isin(train ^ 1, train).all() and not np.isin(train, held).any(), 'Training pairs')
    rng = np.random.default_rng(SEED + fold)
    shuffle = np.random.default_rng(SEED + fold + 100)
    torch.manual_seed(SEED)
    model = ViewHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for epoch in range(steps):
        order = rng.permutation(train)
        total = torch.zeros(5, device=device, dtype=torch.float64)
        for start in range(0, len(order), 32):
            ids = order[start:start + 32]
            rows = torch.as_tensor(ids, device=device)
            opt.zero_grad(set_to_none=True)
            weights, keep, fallback = predict(model, data, rows)
            if epoch == 0 and start == 0:
                torch.testing.assert_close(weights, miner.initial[rows], atol=0., rtol=0.)
            keys, lex, donor, valid, _, _ = miner.mine(ids, weights.detach(), keep, alpha)
            perm = torch.as_tensor(shuffle.random((len(ids), K)).argsort(1), device=device)
            factors = emphasize(donor, arm, perm)
            logits = scores(weights, keys, lex)
            loss = objective(logits, temperature[rows], factors, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                fresh = ((miner.initial[rows] == 0.) & (weights > 0.)).sum()
                total += torch.stack([loss.detach() * len(ids), fallback.sum(), fresh,
                                      (factors - 1.).abs().sum(), (factors.sum(1) - K).abs().sum()])
        cost, fallback, swaps, intensity, err = (total / len(train)).tolist()
        check(np.isfinite(cost) and err < 1.e-10, 'Training loss or donor mass')
        trace.append(dict(loss=cost, fallback=fallback, new_keys=swaps, intensity=intensity / K))
    with torch.no_grad():
        values = [predict(model, data, part) for part in torch.as_tensor(held, device=device).split(32)]
        pred = torch.cat([v[0] for v in values]).cpu().numpy()
        refused = torch.cat([v[2] for v in values]).cpu().numpy()
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    state.update(pred=pred, fallback=refused, held=held)
    return state, trace


def experiment(out):
    from l12_witness import idle

    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    roles, q, d, lq, ld = substrate()
    alpha, temp = reference(roles)
    n = roles['paired']
    root, _ = parent('u5201', VIEW)
    owners = sparse.load_npz(root / 'win.npz')
    freq = np.asarray(d.getnnz(axis=0)).ravel()
    folds = np.array(roles['folds'])
    idle()
    with np.load(root / 'tokens.npz', allow_pickle=False) as z:
        data = batch_data(q, owners, z['states'], z['offsets'], freq, 'cuda')
    bank, keys = stage(data, d, n)
    print('Corpus columns', bank.shape, flush=True)
    miner = Miner(data, bank, keys, lexical_cache(lq[:n], ld), roles['gold'][:n])
    errors = certify(miner, q, d, lq, ld, data, float(alpha[0]))
    temperature = torch.as_tensor(temp, device='cuda')
    files, traces = {}, {}
    for fold in range(5):
        for arm in ARMS:
            values, history = fold_fit(arm, fold, folds, data, miner, float(alpha[fold]), temperature[fold])
            path = out / f'{arm}-{fold}.npz'
            with path.open('xb') as f:
                np.savez(f, **values)
            files[path.name] = digest(path)
            traces[path.name] = history
            print(fold, arm, history[-1], round(time.monotonic() - start, 1), flush=True)
    files['freeze.json'] = save(out / 'freeze.json', dict(parent=ANCHOR, files=files))
    summary = dict(pairs=n // 2, rows=len(folds), models=len(traces), columns=bank.shape[0],
                   peak=torch.cuda.max_memory_allocated(), parity=errors)
    return dict(parent=ANCHOR, training_seed=SEED, files=files, traces=traces, summary=summary)


if __name__ == '__main__':
    run('L2.52c-partner-head', experiment, gpu=True)
