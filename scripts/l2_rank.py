"""Norm-matched cumulative linearized loss minimization, not a serving path."""

import numpy as np
import torch
from torch import nn

from l2_metrics import delta, evaluate
from l2_order import ARMS
from l2_order_parts import split

RADII = (.1769312, .15762156)
MODES = ('R4', 'Free')
CELLS = tuple(m + a for m in MODES for a in ARMS)


def project(g, radius, mode):
    if (mode not in MODES or g.ndim != 2 or not np.isfinite(g).all()
            or not 0 < radius < np.inf):
        raise ValueError('Invalid projection')
    x = g.astype(float)
    initial = np.linalg.norm(x)
    if initial == 0:
        return np.zeros_like(g), 0.
    if mode == 'R4':
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        x = (u[:, :4] * s[:4]) @ vt[:4]
    norm = np.linalg.norm(x)
    return (-radius / norm * x).astype(g.dtype), float((norm / initial) ** 2)


class Direct(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.matrix = nn.Parameter(torch.zeros_like(layer.weight, dtype=torch.float32))

    def forward(self, module, args, output):
        with torch.autocast(output.device.type, enabled=False):
            update = nn.functional.linear(args[0].float(), self.matrix)
        return output + update.to(output.dtype)


def attach(model):
    model.requires_grad_(False)
    layers = [model.backbone.layers[-1].mlp.Wo, model.head.lift]
    modules = nn.ModuleList([Direct(layer) for layer in layers])
    for layer, block in zip(layers, modules, strict=True):
        layer.register_forward_hook(block)
    return modules


def spectrum(matrix, radius, mode):
    s = np.linalg.svd(matrix.astype(float), compute_uv=False)
    energy = float(s @ s)
    tail = float(s[4:] @ s[4:] / energy) if energy else 0.
    if (not np.isclose(np.sqrt(energy), radius, atol=1.e-7, rtol=0.)
            or (mode == 'R4' and tail > 1.e-12)):
        raise ValueError('Radius or rank drift')
    return dict(norm=float(np.sqrt(energy)), tail=tail, stable=float(energy / s[0] ** 2))


def identity(items):
    def gap(mode, ctrl):
        return items[mode + ctrl][:, 1] - items[mode + 'Order'][:, 1]

    comparisons = {}
    for mode in MODES:
        comparisons[mode] = {}
        for ctrl in ('Permute', 'Grade'):
            ref = items[mode + ctrl][:, 1]
            v = gap(mode, ctrl)
            comparisons[mode][ctrl] = dict(
                **delta(ref, ref - v), relative=float(v.mean() / ref.mean()) if ref.mean() else None)
    interaction = delta(gap('Free', 'Permute'), gap('R4', 'Permute'))
    return comparisons, interaction


def assess(predictions, target, grade, sizes):
    cuts = sizes.cumsum()[:-1]
    labels = np.split(grade, cuts)
    items, fit = {}, {}
    for name, z in predictions.items():
        scores = evaluate(z, grade, sizes)
        parts = np.array([split(x, t, y) for x, t, y in
                          zip(np.split(z, cuts), target, labels, strict=True)])
        items[name] = parts
        between, within = parts.mean(axis=0).tolist()
        fit[name] = dict(between=between, within=within, total=between + within,
                         ndcg=float(scores[:, 0].mean()), strict=float(scores[:, 1].mean()))
    gaps, interaction = identity(items)
    free = fit['FreeOrder']
    checks = dict(
        identity=all(v['relative'] is not None and v['relative'] >= .01
                     for v in gaps['Free'].values()),
        lower=gaps['Free']['Permute']['ci'][0] > 0.,
        total=all(free['total'] < fit[k]['total'] for k in ('zero', 'FreeGrade', 'FreePermute')),
        human=all(free[k] >= fit['zero'][k] - .002 for k in ('strict', 'ndcg')))
    primary = checks['identity'] and checks['lower'] and checks['total']
    return dict(fit=fit, gaps=gaps, interaction=interaction, checks=checks,
                bottleneck=primary and interaction['ci'][0] > 0., advance=all(checks.values()))
