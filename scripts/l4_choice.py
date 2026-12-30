"""L4.16c: learn probability mass on useful alternatives, not a single solution."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import WIDTH, calibration, panel
from l4_axis_fit import SEEDS
from l4_decide import ROUTE
from l4_encode import MODEL, PINS
from l4_joint import evaluate, matrix, requirements, view
from l4_repair import balanced, inputs, permute, verified
from l4_response import blocks
from l4_response_fit import enable
from l4_run import BASE, check, save, sha
from l4_score import array_digest

ARMS = 'JIAPXR'
DOCS = 84
K = 3


def dictionary():
    from safetensors import safe_open

    path = BASE / 'L2/models/mSlideOn' / MODEL / 'model.safetensors'
    check(sha(path) == PINS[path.name], 'Unexpected atom source')
    with safe_open(path, framework='pt') as f:
        w = f.get_tensor('head.W_enc').float().T
    check(w.shape == (WIDTH, 768) and torch.isfinite(w).all(), 'Atom geometry')
    return (nn.functional.normalize(w) * 768 ** .5).numpy()


def features(values, atoms, keys, seed, arm):
    if arm == 'R':
        atoms = atoms[np.random.default_rng(seed).permutation(len(atoms))]
    extra = atoms[keys]
    if arm == 'X':
        extra.fill(0)
    return np.concatenate((values, extra), axis=2)


def plan(a, cap, limits, gaps):
    # a: document x query x slot. The upper bounds also cover unrelated claims.
    effect = a * cap[:, None, :]
    safety = (effect <= limits[..., None] + 1e-9).all(1)
    useful = (effect / gaps.clamp_min(1e-6)[..., None]).clamp_max(1)
    useful = useful * safety[:, None, :]
    take = gaps > 0
    supported = take & (useful.amax(-1) > 0)
    return effect, limits, gaps, useful, take, supported


def utility(logits, data):
    effect, limits, gaps, useful, take, supported = data
    p = logits.softmax(-1)
    coverage = (p[:, None, :] * useful).sum(-1)
    mass = -coverage[supported].clamp_min(1e-20).log().mean()
    used = 1 - (1 - p).pow(K)
    inc = (used[:, None, :] * effect).sum(-1)
    deficit = ((gaps - inc).relu() / (1 + gaps))[take].square().mean()
    violation = (inc - limits).relu().amax(1).square().mean()
    return torch.stack((mass, deficit, violation))


def network(dim, seed, device):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)


def predict(net, batch, valid, doc):
    logits = blocks(net, batch).squeeze(-1)
    if doc:
        return (logits * valid).sum(1) / valid.sum(1).clamp_min(1)
    return logits.masked_fill(~valid, -1e9)


def fit(values, c, labels, seed, data=None, steps=80):
    x = torch.as_tensor(values, device='cuda')
    valid = torch.as_tensor(c != 0, device='cuda')
    doc = labels.ndim == 1
    target = torch.as_tensor(labels, device='cuda')
    model = network(x.shape[-1], seed, 'cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = predict(model, x, valid, doc)
        if doc:
            loss = balanced(logits, target, valid.any(1)).view(1)
        elif data is None:
            truth = target / target.sum(1, keepdim=True)
            loss = -(logits.log_softmax(1) * truth).sum(1).mean().view(1)
        else:
            loss = utility(logits, data)
        if step in (0, steps):
            trace.append(loss.detach().tolist())
        if step < steps:
            loss.sum().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return model.eval(), trace


@torch.no_grad()
def scores(model, values, c, doc=False):
    x = torch.as_tensor(values, device='cuda')
    valid = torch.as_tensor(c != 0, device='cuda')
    out = predict(model, x, valid, doc)
    check(torch.isfinite(out).all(), 'Nonfinite scores')
    return out.cpu().numpy()


def choose(c, key, mask):
    check((np.count_nonzero(c[mask], axis=1) >= K).all(), 'Insufficient slots')
    idx = np.argsort(-np.where(c != 0, key, -np.inf), kind='stable')[:, :K]
    selected = np.zeros_like(c)
    np.put_along_axis(selected, idx, np.take_along_axis(c, idx, 1), 1)
    selected[~mask] = 0
    check(np.count_nonzero(selected) == K * mask.sum(), 'Budget')
    return selected


def survey(views, unit, queries, code, targets):
    reports, wins, metrics = [], [], []
    for (rows, base, data), u, (limit, _) in zip(views, queries, targets, strict=True):
        info, m, fixed, change = evaluate(rows, base, unit, *data[2:4], u, code)
        info.update(breaches=int((change > limit + 1e-6).sum()))
        reports.append(info)
        metrics.append(m)
        wins.append(fixed)
    return dict(views=reports, dual=int(np.logical_and.reduce(wins).sum())), np.stack(metrics)


def tensors(matrices, problems, c, active, single):
    n = 1 if single else 2
    limits, gaps = zip(*problems[:n], strict=True)
    args = (np.concatenate([m[active] for m in matrices[:n]], 1), np.abs(c[active]),
            np.concatenate(limits).T[active], np.concatenate(gaps).T[active])
    return plan(*(torch.as_tensor(t, dtype=torch.float32, device='cuda') for t in args))


def archive(out, key, net):
    np.savez(out / f'{key}.npz', **{k: v.detach().cpu().numpy()
                                     for k, v in net.state_dict().items()})


def restore(path, key, dim, seed):
    model = network(dim, seed, 'cuda')
    with np.load(path / f'{key}.npz', allow_pickle=False) as saved:
        model.load_state_dict({k: torch.from_numpy(saved[k]) for k in saved.files})
    return model.eval()


def train(out, src, views, idf, unit, atoms, seed):
    _, d, _, y, _, _ = views[0][2]
    with np.load(src / f'{seed}.npz', allow_pickle=False) as z:
        c, joint, single, queries = z['c'], z['J'], z['A'], (z['ua'], z['ub'])
    targets = [requirements(r, b / unit) for r, b, _ in views]
    matrices = [matrix(data[2], y, u, c)
                for (_, _, data), u in zip(views, queries, strict=True)]
    values = inputs(d, y, idf, c, 'E')
    wanted = joint.any(1)
    gate, trace = fit(values, c, wanted, seed)
    archive(out, f'gate{seed}', gate)
    doc = scores(gate, values, c, True)
    cutoff = float(np.sort(doc)[-DOCS])
    opened = doc >= cutoff
    check(opened.sum() == DOCS, 'Tied document cut')
    detail = dict(cut=cutoff, hits=int((opened & wanted).sum()), loss=trace, heads={})
    for arm in ARMS:
        features_ = features(values, atoms, y['keys'], seed, arm)
        oracle = single if arm == 'A' else joint
        active = oracle.any(1)
        training = features_[active]
        if arm == 'P':
            training = permute(training, c[active] != 0, seed)
        plan_ = tensors(matrices, targets, c, active, arm == 'A')
        check(plan_[-1].any(), 'No trainable cells')
        net, loss = fit(training, c[active], oracle[active] != 0, seed,
                        None if arm == 'I' else plan_)
        key = f'{arm}{seed}'
        archive(out, key, net)
        logits = scores(net, features_, c)
        code = choose(c, logits, opened)
        forced = choose(c, logits, wanted)
        subset = np.arange(len(c) - 1, 0, -3)
        rebuilt = restore(out, key, features_.shape[-1], seed)
        replay = scores(rebuilt, features_[subset], c[subset])
        check(np.array_equal(choose(c[subset], replay, opened[subset]), code[subset]),
              'Batch dependency')
        actual, metrics = survey(views, unit, queries, code, targets)
        given, _ = survey(views, unit, queries, forced, targets)
        np.savez(out / f'read{key}.npz', code=code, metrics=metrics, forced=forced)
        detail['heads'][arm] = dict(loss=loss, actual=actual, given=given,
                                    unsupported=int((plan_[-2] & ~plan_[-1]).sum()),
                                    signature=array_digest(code))
        print(seed, arm, actual['dual'], given['dual'])
    return detail


def main(out, name, pin):
    enable()
    src, meta = verified(name, pin)
    check(meta['admitted'], 'No common index')
    idf, unit = calibration('j18', ROUTE)
    check(unit == meta['unit'], 'Unit drift')
    docs, rows, q, d = panel(False)
    views = [view(docs, d, rows, q, idf),
             view(docs, d, rows, q, idf, meta['view'], 'B')]
    atoms = dictionary()
    results = {str(s): train(out, src, views, idf, unit, atoms, s) for s in SEEDS}
    save(out / 'summary.json', dict(results=results, source=[name, pin],
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
