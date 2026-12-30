"""Measure token deletion on original supports, before truncating again."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l1202_crosscodes import slots

PILOT = 32
MID = 256
FIELDS = ('queries', 'eligible', 'changed', 'deleted', 'zero', 'below', 'kept', 'controls')


def eligible(offsets, special, valid, boundary):
    a, b = offsets.T
    token = (a >= boundary) & (b > a) & (special == 0) & (valid != 0)
    positions = np.flatnonzero(token)
    return positions if len(positions) >= 2 else positions[:0]


def remove(ids, mask, where, padding, left):
    x, m = ids.copy(), mask.copy()
    for i, at in enumerate(where):
        if at < 0:
            continue
        check(mask[i, at] == 1, 'Inactive token')
        if left:
            x[i, 1:at + 1] = ids[i, :at]
            x[i, 0] = padding
            m[i, np.flatnonzero(mask[i])[0]] = 0
        else:
            x[i, at:-1] = ids[i, at + 1:]
            x[i, -1] = padding
            m[i, np.flatnonzero(mask[i])[-1]] = 0
    check(np.array_equal(mask.sum(1) - m.sum(1), where >= 0), 'Length')
    return x, m


def gather(full, keys):
    indices, _ = slots(sparse.csr_matrix(full), 64)
    value = np.take_along_axis(full, keys, axis=1)
    check((value >= 0.).all() and np.isfinite(value).all(), 'Activation')
    kept = (keys[:, :, None] == indices[:, None, :]).any(2)
    check((value[kept] > 0.).all(), 'Invalid kept slot')
    return value, kept


def summary(count, value, kept, controls):
    start = np.cumsum(count) - count
    changed = [bool(np.any(value[a:a + n] != value[a])) if n else False
               for a, n in zip(start, count, strict=True)]
    return dict(queries=len(count), eligible=int((count > 0).sum()), changed=sum(changed),
                deleted=len(value), zero=int((value == 0.).sum()), below=int(((value > 0.) & ~kept).sum()),
                kept=int(kept.sum()), controls=int(controls.sum()))


def batch(text, model, tokenizer, keys, original):
    import torch

    prefix = model.settings['prompts']['query']
    data = tokenizer([prefix + v for v in text], padding=True, truncation=False,
                     return_offsets_mapping=True, return_special_tokens_mask=True, return_tensors='np')
    ids, mask = data.input_ids, data.attention_mask
    check(ids.shape[1] <= 8192 and tokenizer.padding_side in ('left', 'right'), 'Tokens')
    offsets = data['offset_mapping']
    special = data['special_tokens_mask'] | np.isin(ids, tokenizer.all_special_ids)
    positions = [eligible(o, s, m, len(prefix)) for o, s, m in zip(offsets, special, mask, strict=True)]

    def encode(x, m):
        return model(input_ids=torch.as_tensor(x, device='cuda'),
                     attention_mask=torch.as_tensor(m, device='cuda'),
                     task='query')['sentence_embedding'].float().cpu().numpy()

    full = encode(ids, mask)
    oi, ow = slots(sparse.csr_matrix(full), 64)
    check(np.array_equal(oi, keys) and np.array_equal(ow, original), 'Frozen query replay')
    reference = np.take_along_axis(full, keys, axis=1)
    depth = max(map(len, positions))
    value = np.empty((len(ids), depth, 64), dtype='f')
    kept = np.empty(value.shape, dtype=bool)
    for j in range(depth):
        where = np.array([p[j] if len(p) > j else -1 for p in positions])
        args = remove(ids, mask, where, tokenizer.pad_token_id, tokenizer.padding_side == 'left')
        v, k = gather(encode(*args), keys)
        check(np.array_equal(v[where < 0], reference[where < 0]) and k[where < 0].all(), 'No-op')
        value[:, j] = v
        kept[:, j] = k
    out = []
    for i, p in enumerate(positions):
        pos = p - np.flatnonzero(mask[i])[0]
        out.append(dict(count=np.array([len(p)], dtype='i4'), pos=pos.astype('i4'),
                        length=mask[i:i + 1].sum(1).astype('i4'), original=reference[i:i + 1],
                        controls=np.array([depth - len(p)], dtype='i4'),
                        value=value[i, :len(p)], kept=kept[i, :len(p)]))
    return out


def chunk(qs, model, tokenizer, qi, qw):
    order = np.argsort(list(map(len, qs)), kind='stable')
    out = []
    for i in range(0, len(qs), 16):
        r = order[i:i + 16]
        out.extend(batch([qs[k] for k in r], model, tokenizer, qi[r], qw[r]))
    return [out[j] for j in np.argsort(order)]


def combine(rows):
    return {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
