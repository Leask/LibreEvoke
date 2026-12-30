"""Differentiable mSlideOn control; no optimizer or serving changes."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from l2_pool import pool


class Residual(nn.Module):
    def __init__(self, source, rank=4):
        super().__init__()
        self.down = nn.Linear(source.in_features, rank, bias=False)
        self.up = nn.Linear(rank, source.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, module, args, output):
        update = self.up(self.down(args[0].float()))
        return output + update.to(output.dtype)


def attach(model):
    model.requires_grad_(False)
    layers = [model.backbone.layers[-1].mlp.Wo, model.head.lift]
    blocks = nn.ModuleList([Residual(layer) for layer in layers])
    blocks.to(layers[0].weight.device)
    for layer, block in zip(layers, blocks, strict=True):
        layer.register_forward_hook(block)
    return blocks


def forward(model, batch, role, cap, anchor=None):
    hidden = model.backbone(**{k: batch[k] for k in (
        'input_ids', 'attention_mask', 'token_type_ids') if k in batch}).last_hidden_state
    for layer in model.projections:
        hidden = layer(hidden)
    mask = batch.attention_mask.bool()
    if role == 'document' and model.config.skip_token_ids:
        skip = torch.tensor(model.config.skip_token_ids, device=mask.device)
        mask = mask & ~torch.isin(batch.input_ids, skip)
    owners = torch.arange(len(hidden), device=mask.device)[:, None].expand_as(mask)[mask]
    tokens = F.normalize(hidden[mask], dim=-1).half().float()
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
        logits = torch.cat([model.head(x) for x in tokens.split(
            model.settings['head_chunk_size'])])
    return pool(logits, owners, model.head.gate_relu_phi, rows=len(hidden),
                token_k=model.settings['token_k'], budget=cap, fixed=anchor)


def objectives(z, grades, teacher):
    if z.ndim != 1 or z.shape != grades.shape or z.shape != teacher.shape:
        raise ValueError('Expected a single aligned list')
    hi, lo = torch.where(grades[:, None] > grades)
    losses = {}
    if hi.numel():
        losses['human'] = F.softplus(z[lo] - z[hi]).mean()
    terms = []
    for label in grades.unique():
        ix = grades == label
        logits = teacher.detach()[ix]
        if len(logits) >= 2:
            terms.append(F.kl_div(z[ix].log_softmax(0), logits.softmax(0), reduction='sum'))
    if terms:
        losses['within'] = torch.stack(terms).mean()
    return losses


def derivatives(q, docs, loss, params):
    # Split the exact chain rule at the two independent encodings.
    dq, dd = torch.autograd.grad(loss, (q, docs), retain_graph=True)
    parts = {}
    for label, x, v in [('q', q, dq), ('d', docs, dd)]:
        grads = torch.autograd.grad(x, params, grad_outputs=v, retain_graph=True)
        for name, grad in zip(('backbone', 'lift'), grads, strict=True):
            if not torch.isfinite(grad).all():
                raise ValueError('Nonfinite gradient')
            parts[label + '_' + name] = grad.detach().flatten().cpu().double()
    return parts


def gradient_summary(samples):
    summary = {}
    for arm in ('fixed', 'dynamic'):
        rows = [s[arm] for s in samples]
        summary[arm] = {}
        for key in ('q_backbone', 'q_lift', 'd_backbone', 'd_lift'):
            result = {}
            for tag in ('human', 'within'):
                vectors = [s[tag][key] for s in rows if tag in s]
                norm = math.sqrt(sum(x.square().sum().item() for x in vectors))
                result[tag] = dict(lists=len(vectors), norm=norm)
            shared = [s for s in rows if 'human' in s and 'within' in s]
            if shared:
                a, b = [torch.cat([s[tag][key] for s in shared])
                        for tag in ('human', 'within')]
                result['cosine'] = F.cosine_similarity(a, b, dim=0).item()
            summary[arm][key] = result
    return summary
