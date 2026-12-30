"""One offline ablation: initial versus current top competitors at fixed mass."""

import numpy as np
import torch

from l1_encode import check, digest
from l2_account_background import TRAINING
from l2_background import Dot, Head, SEED, csr, fold_z, pack_weights
from l2_background_data import assemble, grade, matrix
from l2_background_run import BASES, certify, contract, on_device, predict
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run, save
from l2_keepprice import FIELD


def positive_mask(scores, gold, valid):
    temp = torch.zeros_like(scores, dtype=torch.int32)
    temp.scatter_add_(1, gold, valid.int())
    return temp.bool()


@torch.no_grad()
def competitors(scores, positive, count, limit):
    eligible = scores.masked_fill(positive, -torch.inf)
    top = eligible.topk(limit, dim=1).values
    cut = top.gather(1, (count - 1).clamp_min(0)[:, None])
    above, tied = eligible > cut, eligible == cut
    remainder = count[:, None] - above.sum(dim=1, keepdim=True)
    part = remainder.to(scores.dtype) / tied.sum(dim=1, keepdim=True)
    return above.to(scores.dtype) + tied * part


def conditional(scores, temp, positive, weights):
    logits = scores / temp[:, None]
    choice = weights + positive
    logz = (logits + choice.log()).logsumexp(dim=1)
    return (logz - (logits * positive).sum(dim=1) / positive.sum(dim=1)).mean()


def choose_cpu(docs, raw, rows, weights):
    """Select by deterministic CPU FP64 sums; no CUDA tie jitter."""
    q = matrix(raw['cols'][rows], weights, docs.shape[1])
    scores = torch.from_numpy((q @ docs.T).toarray())
    positive = positive_mask(scores, torch.from_numpy(raw['gold'][rows]),
                             torch.from_numpy(raw['valid'][rows]))
    front = torch.from_numpy(raw['frontier'][rows])
    count = (torch.from_numpy(raw['mask'][rows]) & ~positive.gather(1, front)).sum(1)
    chosen = competitors(scores, positive, count, front.shape[1])
    return chosen.float()


def fixed_pool(docs, raw, device):
    base = raw['base'].astype(np.float32)
    initial = np.where(raw['semantic'], base, .5 * base)
    fixed = torch.empty((len(base), docs.shape[0]), device=device)
    for i in range(0, len(base), 64):
        rows = slice(i, i + 64)
        fixed[rows] = choose_cpu(docs, raw, rows, initial[rows])
    return fixed


def fold_fit(refresh, fold, folds, data, dual, temp, docs, raw, reference):
    device = temp.device
    rng = np.random.default_rng(SEED + fold)
    train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    norm, center, scale = fold_z(data['stats'], data['active'], torch.as_tensor(train, device=device))
    torch.manual_seed(SEED)
    head = Head().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    history = []
    initial = torch.where(data['semantic'], data['base'], .5 * data['base'])

    def score(weights, rows):
        x = pack_weights(data['cols'][rows], weights, dual[0].shape[1])
        return Dot.apply(x, *dual)

    for epoch in range(5):
        order = rng.permutation(train)
        total = torch.zeros(3, device=device)
        worst = torch.zeros((), device=device)
        for i in range(0, len(order), 64):
            rows = torch.as_tensor(order[i:i + 64], device=device)
            opt.zero_grad(set_to_none=True)
            w = predict(head, data, norm, data['order'], rows)
            current = score(w, rows)
            positive = positive_mask(current, data['gold'][rows], data['valid'][rows])
            pool = data['frontier'][rows]
            count = (data['mask'][rows] & ~positive.gather(1, pool)).sum(1)
            fixed = reference[rows]
            use = fixed
            if refresh or (epoch == 0 and i == 0):
                use = choose_cpu(docs, raw, order[i:i + 64], w.detach().cpu().numpy()).to(device)
            if epoch == 0 and i == 0:
                torch.testing.assert_close(w, initial[rows], rtol=0., atol=0.)
                torch.testing.assert_close(use, fixed, rtol=0., atol=0.)
            worst = torch.maximum(worst, (use.sum(1) - count).abs().max())
            loss = conditional(current, temp[rows], positive, use)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += torch.stack([loss.detach() * len(rows), count.sum(), .5 * (use - fixed).abs().sum()])
        check(float(worst) < 1.e-4, 'Competitor mass')
        loss_sum, count_sum, moved = total.tolist()
        history.append(dict(loss=loss_sum / len(order), count=count_sum, moved=moved))
    with torch.no_grad():
        predictions = [predict(head, data, norm, data['order'], rows)
                       for rows in torch.as_tensor(held, device=device).split(64)]
    weights = torch.cat(predictions).cpu().numpy()
    state = {k: v.detach().cpu().numpy() for k, v in head.state_dict().items()}
    state.update(center=center.cpu().numpy(), scale=scale.cpu().numpy(), held=held, prediction=weights)
    return state, history


def experiment(out):
    from l12_witness import idle

    pins = contract()
    folder, receipt = parent('t4401', TRAINING)
    check(pins == receipt['pins'] and not pins['passed'], 'Frozen comparison')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    raw, docs, gold, scores, ids, comp, folds, work = assemble(pins['alignment'], None)
    with np.load(folder / 'oof.npz', allow_pickle=False) as z:
        for name, arr in dict(ids=ids, components=comp, folds=folds, work=work, **scores).items():
            np.testing.assert_array_equal(arr, z[name])
        scores.update(Local=z['Local'], Global=z['Global'])
    idle()
    dual = [csr(x, 'cuda') for x in (docs, docs.T)]
    data = on_device(raw, 'cuda')
    temp, parity = certify(data, docs, dual)
    reference = fixed_pool(docs, raw, temp.device)
    print('Frozen CPU competitors', tuple(reference.shape), flush=True)
    files, histories = {}, {}
    for arm in ('Static', 'Refresh'):
        histories[arm] = []
        for fold in range(5):
            values, trace = fold_fit(arm == 'Refresh', fold, folds, data, dual, temp, docs, raw, reference)
            path = out / f'{arm}-{fold}.npz'
            with path.open('xb') as f:
                np.savez(f, **values)
            files[path.name] = digest(path)
            histories[arm].append(trace)
            print(arm, fold, trace[-1], flush=True)
    files['freeze.json'] = save(out / 'freeze.json', dict(parent=TRAINING, files=files))
    for arm in histories:
        weights = np.zeros_like(raw['base'], dtype=np.float32)
        for fold in range(5):
            path = out / f'{arm}-{fold}.npz'
            check(digest(path) == files[path.name], 'Freeze')
            with np.load(path, allow_pickle=False) as z:
                check(np.array_equal(z['held'], np.flatnonzero(folds == fold)), 'Assigned fold')
                weights[z['held']] = z['prediction']
        check(np.isfinite(weights).all() and np.array_equal(weights > 0., raw['active']), 'Keys')
        sem = raw['semantic']
        np.testing.assert_allclose((weights * sem).sum(1), (raw['base'] * sem).sum(1), rtol=2.e-6)
        scores[arm] = grade(matrix(raw['cols'], weights, docs.shape[1]), docs, gold)
    path = out / 'oof.npz'
    with path.open('xb') as f:
        np.savez(f, **scores, ids=ids, components=comp, folds=folds, work=work)
    files[path.name] = digest(path)
    table = {k: dict(zip(FIELD, a.mean(0).tolist(), strict=True)) for k, a in scores.items()}
    delta = bootstrap({k: scores['Refresh'] - v for k, v in scores.items() if k != 'Refresh'}, comp)
    sums = [sum(h[-1][key] for h in histories['Refresh']) for key in ('moved', 'count')]
    fraction = sums[0] / sums[1]

    def win(k):
        return delta[k]['ndcg']['ci'][0] > 0. and delta[k]['recall']['ci'][0] >= -.002

    effect = fraction >= .05 and win('Static') and win('Local')
    keep = all(win(k) and delta[k]['ndcg']['mean'] >= .005 for k in BASES)
    return dict(parent=TRAINING, summary=dict(replaced=fraction, effect=effect, eligible=effect and keep,
                questions=len(ids), peak=torch.cuda.max_memory_allocated()), delta=delta, table=table,
                files=files, histories=histories, parity=parity)


if __name__ == '__main__':
    run('L2.46-refresh', experiment, gpu=True)
