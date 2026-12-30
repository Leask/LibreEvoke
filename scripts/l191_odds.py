"""Separable log odds for an event defined by both sides."""

import numpy as np
from scipy.special import expit, logit

from l1_encode import check
from l189_exclusive import regress
from l190_dependence import predict

ARMS = ('learned', 'base', 'shuffle', 'shared', 'column', 'query',
        'document', 'product', 'calibrate', 'separate')


def split(x, meta, start):
    n = x.shape[1]
    end = start + n
    scale = np.asarray(meta['scale'][start:end])
    center = np.asarray(meta['location'][start:end])
    check(len(center) == n and end <= len(meta['scale']), 'Feature layout')
    w = np.asarray(meta['coef'])
    return (x - center) / scale @ w[start:end] + .5 * w[-1]


def inputs(x, z, method, prior):
    if method == 'base':
        return np.column_stack([x[:, :4], z[:, :4]])
    if method == 'query':
        return x
    if method == 'document':
        return z
    if method in ('calibrate', 'separate'):
        p = np.column_stack([predict(a, r) for a, r in zip((x, z), prior, strict=True)])
        raw = p if method == 'separate' else p.prod(1, keepdims=True)
        return logit(raw.clip(1.e-10, 1. - 1.e-10))
    return np.column_stack([x, z])


def train(sides, prior, y, w, mask):
    heads, outputs = {}, {}
    for arm in ARMS:
        use = arm if arm in ('shuffle', 'column', 'shared') else 'learned'
        x, z = sides[0][use], sides[1][use]
        if arm == 'product':
            outputs[arm] = predict(x, prior[0]) * predict(z, prior[1])
            continue
        design = inputs(x, z, arm, prior)
        p, info = regress(design, y, w, mask)
        if arm in ('learned', 'column', 'shuffle', 'shared', 'base'):
            a, b = np.hsplit(design, 2)
            joined = expit(split(a, info, 0) + split(b, info, a.shape[1]))
            check(np.allclose(joined, p, rtol=0., atol=1.e-10), 'Log odds split')
        heads[arm] = info
        outputs[arm] = p
    return outputs, heads
