"""L1.1d/e: sparse autoencoder and a frozen-documents impact adapter."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l1_encode import check

MODES = ('labels', 'pplx', 'wemm', 'separate')
QK, DK = 32, 96
WIDTH = 8192


def standardize(scores):
    center = scores.mean(1, keepdim=True)
    scale = scores.std(1, unbiased=False, keepdim=True).clamp_min(1.e-6)
    # A hard clamp ties the strongest competitors and erases their gradients.
    return 18. * torch.tanh((scores - center) / (12. * scale))


def objective(scores, teacher, positive, mode):
    # One unit of target mass per query, uniform over known positives.
    logp = scores.log_softmax(1)
    supervised = -((logp * positive).sum(1) / positive.sum(1)).mean()
    if mode == 'labels':
        return supervised
    if mode in ('wemm', 'pplx'):
        kd = F.kl_div(logp, teacher.softmax(1), reduction='batchmean')
        return supervised + kd

    check(mode == 'separate', 'loss')
    # Chain rule: KL of the two group masses, plus within-negative KL
    # without multiplying by teacher negative mass. No positive is a negative.
    def groups(logits):
        pos = logits.masked_fill(~positive, -torch.inf).logsumexp(1)
        rest = logits.masked_fill(positive, -torch.inf).logsumexp(1)
        return torch.stack((pos, rest), dim=1)

    mass = F.kl_div(groups(scores).log_softmax(1), groups(teacher).softmax(1),
                    reduction='batchmean')
    negatives = F.kl_div(scores.masked_fill(positive, -1.e4).log_softmax(1),
                         teacher.masked_fill(positive, -1.e4).softmax(1),
                         reduction='batchmean')
    return supervised + .5 * (mass + negatives)


class TopK(nn.Module):
    def __init__(self, center):
        super().__init__()
        self.register_buffer('center', center)
        self.atoms = nn.Parameter(F.normalize(torch.randn(
            WIDTH, center.numel(), device=center.device), dim=1))

    def forward(self, features, k):
        x = F.normalize(features - self.center)
        values, ids = F.linear(x, self.atoms).topk(k, dim=1)
        code = values.new_zeros((len(x), WIDTH)).scatter_(1, ids, values.relu())
        return F.normalize(code.float())

    def reconstruction(self, x, k):
        z = self(x, k)
        reconstructed = F.normalize((z @ self.atoms).float())
        target = F.normalize(x - self.center)
        return 1 - (reconstructed * target).sum(1).mean()


def impact_inputs(q, d_fit):
    """Per-query weights and inexpensive distribution statistics from FIT only."""
    df = np.bincount(d_fit.indices, minlength=d_fit.shape[1])
    rms = np.sqrt(np.asarray(d_fit.power(2).sum(0)).ravel() / d_fit.shape[0])
    active = rms[rms > 0.]
    rms = np.maximum(rms, .1 * np.median(active))
    ids = np.zeros((q.shape[0], 64), np.int64)
    raw = np.zeros_like(ids, dtype=np.float32)
    for row, (start, end) in enumerate(zip(q.indptr[:-1], q.indptr[1:])):
        ids[row, :end - start] = q.indices[start:end]
        raw[row, :end - start] = q.data[start:end]
    importance = raw * rms[ids]
    frequency = (1 + df[ids]) / (1 + d_fit.shape[0])
    # Relative impact, spread, rarity and query sparsity. No teacher at serving.
    features = np.stack([
        raw / np.maximum(1.e-6, raw.max(1, keepdims=True)),
        importance / np.maximum(1.e-6, importance.max(1, keepdims=True)),
        -np.log(frequency) / np.log(1 + d_fit.shape[0]),
        np.broadcast_to((raw > 0).mean(1, keepdims=True), raw.shape),
    ], axis=2).astype('f')
    return ids, raw, features


class Impact(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).squeeze(-1).tanh().exp()


def prepare_impact(q, d, device):
    ids, raw, features = impact_inputs(q, d)
    # Cache correlations for at most 64 active query atoms, not all vocab items.
    source = d.tocsc()
    block = torch.empty((len(ids), 64, d.shape[0]), device=device, dtype=torch.float16)
    for offset in range(0, len(ids), 32):
        index = ids[offset:offset + 32]
        chunk = source[:, index.ravel()].T.toarray().reshape(len(index), 64, -1)
        block[offset:offset + len(index)] = torch.from_numpy(chunk).to(device)
    return torch.tensor(features, device=device), torch.tensor(raw, device=device), block
