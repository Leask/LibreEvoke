"""Train all impact heads before any outcome inspection."""

import time

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_disjoint import ORDER
from l2_fiqa_run import parent, run, save
from l2_impact import ARMS, correction, error, features, gather, grade, impacts, sham
from l2_impact_slates import SOURCE, cohort
from l2_partner import ViewHead, batch_data
from l2_partner_mine import scores

SLATES = '8b1eece5378ac75b539f672266413956e2dfb1f740e6eda18cde958c83b49890'


def inputs(roles, q, d):
    from l12_witness import idle

    source, _ = parent('u5401', SOURCE)
    root, meta = parent('a5401', SLATES)
    check(meta['parent'] == SOURCE, 'Source mismatch')
    with np.load(root / 'slates.npz', allow_pickle=False) as f:
        slates = dict(f)
    for k in ('ids', 'groups', 'folds'):
        np.testing.assert_array_equal(slates[k], roles[k])
    owners = sparse.load_npz(source / 'win.npz')
    idle()
    with np.load(source / 'tokens.npz', allow_pickle=False) as t:
        data = batch_data(q, owners, t['states'], t['offsets'], d.getnnz(axis=0), 'cuda')
    return features(data), slates


def fitting(data, slates, d, fold):
    idx = np.flatnonzero(slates['folds'] != fold)
    device = data['x'].device
    rows = torch.as_tensor(idx, device=device)
    subset = {k: data[k][rows] for k in ('x', 'base')}
    selected = slates['doc'][fold, idx]
    docs = gather(d, selected, data['keys'][rows].cpu().numpy())
    t = slates['tau'][fold, idx, None]
    valid = slates['valid'][idx]
    fixed = slates['frozen'][fold, idx]
    goal = correction(fixed / t, valid)
    values = dict(valid=valid, docs=docs, tau=t, lex=slates['lex'][fold, idx], frozen=fixed / t,
                  Repair=goal, Sham=sham(goal, slates['ids'][idx], ORDER))
    subset.update({k: torch.as_tensor(v, device=device) for k, v in values.items()})
    with torch.no_grad():
        original = scores(subset['base'], subset['docs'], subset['lex'])
        expected = torch.as_tensor(fixed, device=device)
        torch.testing.assert_close(original[subset['valid']], expected[subset['valid']], atol=1.e-10, rtol=0.)
    return subset


def forward(model, train, ids):
    impact = impacts(model, train['x'][ids], train['base'][ids])
    live = scores(impact, train['docs'][ids], train['lex'][ids])
    return live / train['tau'][ids], impact


def fit(arm, fold, train, steps=4):
    device = train['x'].device
    torch.manual_seed(ORDER)
    rng = np.random.default_rng(ORDER + fold)
    model = ViewHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    target = train['Sham' if arm == 'Sham' else 'Repair']
    n = len(target)
    history = []
    with torch.no_grad():
        zero = error(torch.zeros_like(target), train['Repair'], train['valid']).item()
    for ep in range(steps):
        accum = torch.tensor(0., dtype=torch.double, device=device)
        perm = torch.as_tensor(rng.permutation(n), device=device)
        for b, ids in enumerate(perm.split(32)):
            optimizer.zero_grad(set_to_none=True)
            logits, weights = forward(model, train, ids)
            if not ep and not b:
                torch.testing.assert_close(weights, train['base'][ids], atol=0., rtol=0.)
            loss = grade(arm, target[ids], train['valid'][ids], logits, train['frozen'][ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            accum += loss.detach() * len(ids)
        with torch.no_grad():
            grid = torch.arange(n, device=device)
            live = torch.cat([forward(model, train, ids)[0] for ids in grid.split(32)])
            change = live - train['frozen']
            result = dict(loss=accum.item() / n, initial_mse=zero,
                          repair_mse=error(change, train['Repair'], train['valid']).item(),
                          target_mse=error(change, target, train['valid']).item())
            check(np.isfinite(list(result.values())).all(), 'Nonfinite training trace')
            history.append(result)
    return model, history


@torch.no_grad()
def predict(model, data, rows):
    device = data['x'].device
    pieces = torch.as_tensor(rows, device=device).split(32)
    return torch.cat([impacts(model, data['x'][ids], data['base'][ids]) for ids in pieces]).cpu().numpy()


def experiment(out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    roles, q, d, _, _ = cohort()
    data, slates = inputs(roles, q, d)
    files, traces = {}, {}
    for fold in range(5):
        train = fitting(data, slates, d, fold)
        held = np.flatnonzero(slates['folds'] == fold)
        for arm in ARMS:
            model, history = fit(arm, fold, train)
            pred = predict(model, data, held)
            check(np.isfinite(pred).all(), 'Model prediction')
            state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            path = out / f'{arm}-{fold}.npz'
            with path.open('xb') as f:
                np.savez(f, held=held, pred=pred, **state)
            files[path.name] = digest(path)
            traces[path.name] = history
            print(fold, arm, history[-1], round(time.monotonic() - start, 1), flush=True)
    files['freeze.json'] = save(out / 'freeze.json', dict(parent=SLATES, files=files))
    return dict(parent=SLATES, training_seed=ORDER, files=files, traces=traces,
                summary=dict(n=len(q.indptr) - 1, models=len(traces), peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    run('L2.54c-fit', experiment, gpu=True)
