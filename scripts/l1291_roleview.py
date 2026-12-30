"""Measure the prefix and skip-token effects on the frozen query support."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l1202_crosscodes import slots
from l1261_tokendrop import MID, PILOT

CELLS = ('qq', 'qd', 'dq', 'dd')
FIELDS = ('queries', 'changed', 'skipped', 'raised', 'zeros', 'usable',
          'simple', 'residual', 'mask', 'prompt', 'interaction')


def batch(text, model, tokenizer, keys, original):
    import torch

    views, skipped = [], []
    for role in ('query', 'document'):
        prefix = model.settings['prompts'][role]
        data = tokenizer([prefix + s for s in text], padding=True,
                         truncation=False, return_tensors='pt').to('cuda')
        check(data.input_ids.shape[1] <= 8192, 'Tokens')
        skip = np.isin(data.input_ids.cpu().numpy(), model.config.skip_token_ids)
        skipped.append((skip & data.attention_mask.cpu().numpy().astype(bool)).sum(1))
        for task in ('query', 'document'):
            full = model(input_ids=data.input_ids, attention_mask=data.attention_mask,
                         task=task)['sentence_embedding'].float().cpu().numpy()
            if role == task == 'query':
                ids, w = slots(sparse.csr_matrix(full), 64)
                check(np.array_equal(ids, keys) and np.array_equal(w, original), 'Query replay')
            views.append(np.take_along_axis(full, keys, axis=1))
    return np.stack(views, axis=1), np.stack(skipped, axis=1).astype(np.int32)


def chunk(qs, model, tokenizer, qi, qw):
    order = np.argsort(list(map(len, qs)), kind='stable')
    xs, ks = [], []
    for i in range(0, len(qs), 16):
        r = order[i:i + 16]
        x, k = batch([qs[j] for j in r], model, tokenizer, qi[r], qw[r])
        xs.append(x)
        ks.append(k)
    undo = np.argsort(order)
    return np.concatenate(xs)[undo], np.concatenate(ks)[undo]


def residual(y, x):
    center = y - y.mean(1, keepdims=True)
    z = x - x.mean(1, keepdims=True)
    rms = np.sqrt(np.square(z).mean(1, keepdims=True))
    z = z / np.where(rms > 1.e-12, rms, 1.)
    r = center - z @ (np.linalg.pinv(z, rcond=1.e-10) @ center)
    return r, fraction(r, center)


def fraction(r, center):
    den = np.square(center).sum(1)
    return np.divide(np.square(r).sum(1), den, out=np.zeros_like(den), where=den > 0.)


def features(view, x):
    check(view.shape[1:] == (4, 64) and np.isfinite(view).all() and (view >= 0.).all(), 'Views')
    qq, qd, dq, dd = view.astype(float).transpose(1, 0, 2)
    base = np.stack([x[:, :, -1], qq], axis=2)
    full = np.concatenate([x[:, :, :-1], base], axis=2)
    y = np.stack([dd, qd, dq, (dd - dq) - (qd - qq)], axis=2)
    _, simple = residual(y[:, :, :1], base)
    r, rate = residual(y, full)
    check((rate <= 1. + 1.e-9).all() and (rate[:, 0] <= simple[:, 0] + 1.e-9).all(), 'Span')
    return r[:, :, :3], np.column_stack([simple, rate])


def summary(view, count, energy):
    qq, qd, dq, dd = view.transpose(1, 0, 2)
    return dict(queries=len(view), changed=int((dd != qq).any(1).sum()),
                skipped=int(count.sum()), raised=int((dd > dq).sum() + (qd > qq).sum()),
                zeros=int((dd == 0.).sum()), usable=int((energy[:, 1] > .01).sum()),
                **dict(zip(FIELDS[6:], energy.mean(0).tolist(), strict=True)))
