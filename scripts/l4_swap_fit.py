"""L4.20: learn expected single-edit credit versus damage, not a key ID."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import calibration, support
from l4_choice import archive, dictionary
from l4_decide import ROUTE
from l4_ladder import load
from l4_prior_fit import design, geometry
from l4_repair import verified
from l4_response_fit import enable
from l4_run import check, save
from l4_swap import EPS, ROLES, SEEDS, inputs, legal, panel
from l4_swap_joint import choose, conflicts, guard
from l4_switch_fresh import documents


FOLDS = {'a': ('fb', 'c'), 'b': ('fc', 'a'), 'c': ('fa', 'b')}


def supervision(m):
    net = sum(m[k] for k in ROLES)
    reward = np.where(guard(m) & (net > EPS), np.minimum(m['own'], net), 0.)
    event = (m['loss'] > 0) | (m['exits'] > 0)
    risk = np.maximum(np.maximum(-m['own'], -net), .1 * event)
    risk[risk <= EPS] = 0.
    check(not (reward * risk).any(), 'Ambiguous target')
    return np.stack((reward, risk, .1 * ((reward + risk) == 0)), -1)


def features(batch, slots, actions):
    _, _, unary, pair = batch
    d, k, a = [torch.as_tensor(x, device=unary.device) for x in actions]
    selected = torch.as_tensor(slots, device=d.device, dtype=torch.long)
    b = selected[d, k]
    i, j = (selected[d, (k + step) % 3] for step in (1, 2))

    def encode(key):
        return torch.cat([unary[d, key],
                          (pair[d, i, key] + pair[d, j, key]) / 2], -1)

    return torch.cat([encode(b), encode(a), pair[d, b, a],
                      (unary[d, a, 6] - unary[d, b, 6])[:, None]], -1)


def fit(x, train, weights, seed):
    device = x.device
    train = torch.as_tensor(train, device=device)
    w = torch.as_tensor(weights, device=device, dtype=torch.float32)
    mass = w.sum(0)
    check(bool((mass > 0).all()) and len(w) == len(train), 'Empty class')
    z = x[train]
    mu, scale = z.mean(0), z.std(0).clamp_min(1e-4)
    z = (z - mu) / scale
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 3))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    target = w / mass
    trace = []
    for i in range(121):
        loss = -(target * model(z).log_softmax(-1)).sum() / 3
        if i in (0, 60, 120):
            trace.append(float(loss.detach()))
        if i < 120:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        # Undo balanced sampling. The neutral class carries zero utility.
        log_mass = model((x - mu) / scale) + mass.log()
        odds = (log_mass[:, 0] - log_mass[:, 1]).cpu().numpy()
    check(np.isfinite(odds).all(), 'Invalid logits')
    params = dict(mu=mu.cpu().numpy(), scale=scale.cpu().numpy(),
                  mass=mass.cpu().numpy())
    return model, odds, params, trace


def reserve(signed, slots, moves, touched, score):
    """A simultaneous batch uses a signed atom at most once in either role."""
    d, k, a = moves
    old = signed[d, slots[d, k]]
    new = signed[d, a]
    busy, used = np.zeros(touched.shape[1], bool), set()
    take = np.zeros(len(d), bool)
    for i in np.argsort(-score, kind='stable'):
        if old[i] in used or new[i] in used or (touched[i] & busy).any():
            continue
        take[i] = True
        busy |= touched[i]
        used.update((old[i], new[i]))
    return take


def proposals(table, seed, mask, odds, m, queries):
    # Positive offset preserves argmax even when every prediction is negative.
    grid = np.full(mask.shape, -np.inf)
    grid[mask] = odds
    moves = choose(grid - odds.min() + 1., mask, np.zeros_like(grid))
    d, k, a = moves
    check(np.array_equal(d, np.arange(len(mask))), 'Incomplete proposal set')
    scores = grid[moves]
    eligible = ((scores > 0) & (m['visits'][moves] <= 0) &
                (m['loss'][moves] == 0) & (m['exits'][moves] == 0) &
                (sum(m[key][moves] for key in ROLES) >= -EPS) &
                (m['own'][moves] >= -EPS))
    which = np.flatnonzero(eligible)
    subset = tuple(x[which] for x in moves)
    hot = np.hstack([conflicts(q, table, seed, subset) for q in queries])
    signed = table['keys'] + 32768 * (table[str(seed)] < 0)
    active = reserve(signed, table[f'S{seed}'], subset, hot, scores[which])
    control = np.zeros(len(mask), bool)
    control[which[active]] = True
    return dict(drop=k, add=a, score=scores, control=control, eligible=eligible)


def train(out, src, table, bank, latest, batch, seed, held):
    labels, _ = FOLDS[held]
    ids = set()
    pooled, qs = {}, []
    for label in labels:
        rows, q = panel(bank, latest, label)
        qs.append(q)
        ids.update(i for row in rows for i in row['positive'])
        for k, value in load(src, f'{label}{seed}').items():
            pooled[k] = pooled.get(k, 0) + value
    mask = legal(table[str(seed)], table[f'S{seed}'])
    actions = np.nonzero(mask)
    train = np.flatnonzero(np.isin(actions[0], sorted(ids)))
    weights = supervision(pooled)[mask][train]
    x = features(batch, table[f'S{seed}'], actions)
    model, odds, params, trace = fit(x, train, weights, seed)
    result = proposals(table, seed, mask, odds, pooled, qs)
    name = f'{held}{seed}'
    archive(out, name + '_net', model)
    np.savez(out / f'{name}.npz', **params, **result, odds=odds)
    record = dict(fit=labels, documents=len(ids), actions=len(train),
                  classes=(weights > 0).sum(0).tolist(), trace=trace,
                  positive=int((result['score'] > 0).sum()),
                  eligible=int(result['eligible'].sum()),
                  control=int(result['control'].sum()))
    print(name, record, flush=True)
    return record


def main(out, name, pin):
    enable()
    _, meta = verified(name, pin)
    check(meta['ready'], 'No reachable guarded gain')
    src, info = verified(*meta['source'])
    table, unit, bank, latest = inputs(*info['source'])
    idf, ref = calibration('j18', ROUTE)
    _, d, _ = documents()
    y = support(d, idf, 96)
    check(unit == ref and np.array_equal(y['keys'], table['keys']), 'Basis')
    common = geometry(d, y, idf, dictionary(), 'cuda')
    results = {}
    for seed in SEEDS:
        batch = design(common, table, seed, 'cuda')
        for held in FOLDS:
            results[f'{held}{seed}'] = train(
                out, src, table, bank, latest, batch, seed, held)
    save(out / 'summary.json', dict(source=[name, pin], results=results,
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
