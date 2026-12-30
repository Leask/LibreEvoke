"""One-pass query key selection, fit-only signed-utility targets."""

import numpy as np
from torch import nn
import torch

from l1_encode import check
from l2_fiqa import SEED

CONTROLS = ('Impact', 'Price', 'Short', 'Shuffle', 'SemanticCap')
NAMES = ('Learn', *CONTROLS)
FIELD = ('ndcg', 'recall')


def stats(x):
    df = np.diff(x.indptr)
    v = x.astype(float)
    avg = v.sum(axis=0).A1 / np.maximum(1, df)
    rms = np.sqrt(v.power(2).sum(axis=0).A1 / np.maximum(1, df))
    peak = v.max(axis=0).toarray().ravel()
    return df, avg, rms, peak


def one_channel(q, table, win, i, scale):
    p = slice(q.indptr[i], q.indptr[i + 1])
    ids = q.indices[p]
    df, avg, rms, peak = (v[ids] for v in table)
    w = q.data[p].astype(float) * scale
    impact = w * rms
    if win is not None:
        owners = win.data[p].astype(int)
        count = np.bincount(owners)[owners]
        mass = np.bincount(owners, weights=w)[owners]
    else:
        count = np.ones(len(w))
        mass = w
    floor = 1.e-10
    x = np.column_stack([
        np.full(len(w), float(win is None)), np.log(w + floor), np.log1p(df),
        np.log(avg + floor), np.log(rms + floor), np.log(peak + floor),
        np.log(impact + floor), np.log(w * peak + floor), w / max(floor, w.sum()),
        impact / max(floor, impact.sum()), np.log1p(count - 1),
        (mass - w) / max(floor, w.sum()), np.full(len(w), np.log1p(len(w))),
        df / max(1, df.sum())])
    return x, df, impact


def feature_set(q, d, lq, ld, win, alpha, ids):
    sem, lex = stats(d), stats(ld)
    check(np.array_equal(q.indptr, win.indptr) and np.array_equal(q.indices, win.indices), 'Owners')
    items = []
    for i in ids:
        left = one_channel(q, sem, win, i, 1.)
        right = one_channel(lq, lex, None, i, alpha)
        x, df, impact = [np.concatenate(v) for v in zip(left, right, strict=True)]
        x = np.column_stack([x, np.full(len(x), np.log1p(df.sum()))])
        items.append((x, df, impact, len(left[0])))
    return items


def permute(y, sizes, first):
    rng = np.random.default_rng(SEED + 1)
    target = y.copy()
    for n, b, m in zip(sizes, sizes.cumsum(), first, strict=True):
        a = b - n
        target[a:a + m] = rng.permutation(y[a:a + m])
        target[a + m:b] = rng.permutation(y[a + m:b])
    return target


def standard(items, center=None):
    x = np.vstack([t[0] for t in items])
    check(np.isfinite(x).all(), 'Nonfinite inputs')
    if center is None:
        center = x.mean(0), np.maximum(x.std(0), 1.e-5)
    return torch.from_numpy(((x - center[0]) / center[1]).astype('f')), center


def fit(x, target, counts):
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(),
                          nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    ends = np.cumsum(counts)
    offsets = [np.arange(e - n, e) for n, e in zip(counts, ends, strict=True)]
    y = torch.from_numpy((100. * target).astype('f'))
    weights = torch.from_numpy(np.repeat(1. / counts, counts).astype('f'))
    rng = np.random.default_rng(SEED)
    trace = []
    for _ in range(12):
        order = rng.permutation(len(counts))
        epoch = 0.
        for i in range(0, len(order), 64):
            batch = order[i:i + 64]
            j = torch.from_numpy(np.concatenate([offsets[k] for k in batch]))
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(x[j]).flatten() - y[j]).square() * weights[j]).sum()
            (loss / len(batch)).backward()
            optimizer.step()
            epoch += loss.item()
        trace.append(epoch / len(counts))
    check(np.isfinite(trace).all(), 'Nonfinite training')
    return model.eval(), trace


@torch.no_grad()
def predict(model, x):
    y = model(x).flatten().numpy().astype(float) / 100.
    check(np.isfinite(y).all(), 'Prediction')
    return y


def keep(benefit, df, limit, valid=None):
    check(len(benefit) == len(df) and np.isfinite(benefit).all(), 'Priority')
    eligible = df > 0
    if valid is not None:
        eligible &= valid
    keep = np.zeros(len(df), dtype=bool)
    for i in np.argsort(-benefit, kind='stable'):
        if eligible[i] and df[i] <= limit:
            limit -= df[i]
            keep[i] = True
    check(not np.any(eligible & ~keep & (df <= limit)), 'Unfilled feasible key')
    return keep


def select(item, mode, values=None):
    _, df, impact, width = item
    limit = 4 * int(df.sum()) // 5
    den = np.maximum(df, 1)
    if mode in ('Impact', 'SemanticCap'):
        priority = impact
    elif mode == 'Price':
        priority = impact / den
    elif mode == 'Short':
        priority = -df.astype(float)
    elif mode in ('Learn', 'Shuffle', 'Given'):
        priority = values / den
    else:
        raise ValueError('Unknown mode')
    valid = np.arange(len(df)) < width if mode == 'SemanticCap' else None
    return keep(priority, df, limit, valid)


def paired(res, components):
    _, idx = np.unique(components, return_inverse=True)
    weight = np.bincount(idx)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(weight), size=(4096, len(weight)))
    den = weight[draws].sum(axis=1)
    report = {}
    for key in res:
        if key == 'Learn':
            continue
        report[key] = {}
        for i, name in enumerate(FIELD):
            diff = res['Learn'][:, i] - res[key][:, i]
            sample = np.bincount(idx, weights=diff)[draws].sum(axis=1) / den
            report[key][name] = dict(mean=float(diff.mean()), ci=np.quantile(sample, [.025, .975]).tolist())
    return report


def decision(delta, work, payload):
    checks = dict(controls=all(delta[k]['ndcg']['mean'] >= .002 and delta[k]['ndcg']['ci'][0] > 0
                               for k in CONTROLS),
                  retention=all(delta['Full'][k]['ci'][0] >= -.002 for k in FIELD),
                  work=all(work['Learn'][k] <= .85 * work['Full'][k] for k in ('mean', 'p95')),
                  bytes=payload['Thin'] < payload['Full'])
    return dict(checks=checks, passed=all(checks.values()))
