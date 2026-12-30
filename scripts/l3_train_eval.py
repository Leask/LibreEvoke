"""After all arms have finished, measure training behaviour, never transfer."""

import torch

from l3_anchor_loss import controls
from l3_supply import require
from l3_train_learn import score


def credit(logits, truth):
    require(truth.abs().eq(1).all(), 'Complete post-fit labels required')
    swap = (truth < 0).long()
    idx = torch.tensor([0, 2]) + swap
    left = logits.gather(1, idx)
    right = logits.gather(1, torch.tensor([1, 3]) - swap)
    diff = (left[:, :, None] - right[:, None, :]).flatten(1)
    coarse = logits[:, :4] - logits[:, 4:5]
    return tuple((x > 0).double() + .5 * (x == 0).double() for x in (diff, coarse))


def evaluate(data, params, scale, truth, reference=None):
    logits, risk, updated = score(data, params, scale)
    before = data.weights
    require(torch.equal(updated > 0, before > 0)
            and (updated >= before * (.5 - 1e-12)).all()
            and (updated <= before * (1.5 + 1e-12)).all(), 'Support')
    error = float((updated.sum(1) - before.sum(1)).abs().max())
    require(error < 1e-10 and logits.isfinite().all(), 'Mass drift')
    # Independent outer-product form; no learned intercept in either path.
    raw = torch.einsum('bni,ij,bnj->bn', data.basis, params, data.states)
    mass = (raw * before).sum(-1) / before.sum(-1)
    alt = before * (1. + raw - mass[:, None])
    scores = torch.bmm(data.hits, alt.unsqueeze(2)).squeeze(2) + scale.alpha * data.lexical
    torch.testing.assert_close(scores / scale.temperature, logits, rtol=1e-12, atol=1e-12)

    pairs = credit(logits, truth)
    base = pairs if reference is None else reference
    stats = dict(drift_rms=float(risk.mean().sqrt()), mass_error=error,
                 true_loss=float(controls(logits, truth).observed.mean()))
    for key, now, old in zip(('fine', 'coarse'), pairs, base, strict=True):
        change = now - old
        stats[key] = dict(rate=float(now.mean()), gain=float(change.clamp_min(0).sum()),
                          harm=float((-change).clamp_min(0).sum()))
    return stats, pairs
