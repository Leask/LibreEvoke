"""Role contrast for rank-four updates; no extra trainable weights."""

import numpy as np
import torch

ARMS = ('Role', 'Control')
ROUTING_SEED = 24003


def signs(sizes, rows, dev):
    """Permute active examples only. Scatter back to original IDs before batching."""
    ends = sizes.cumsum()
    if (not 0 < dev < len(sizes) or not rows or (sizes <= 0).any()
            or len({i for i, _, _ in rows}) != len(rows)
            or any(i < 0 or i >= dev or a != ends[i] - sizes[i] or b != ends[i]
                   for i, a, b in rows)):
        raise ValueError('Wrong exposure or list offsets')
    rng = np.random.default_rng(ROUTING_SEED)
    q = np.zeros(len(sizes), dtype=np.int8)
    d = np.zeros(int(ends[-1]), dtype=np.int8)
    for query_ids, doc_ids in (
        ([i for i, _, _ in rows], np.concatenate([np.arange(a, b) for _, a, b in rows])),
        (np.arange(dev, len(q)), np.arange(ends[dev - 1], len(d))),
    ):
        for vector, ids in ((q, query_ids), (d, doc_ids)):
            vector[ids] = rng.permutation(1 - 2 * (np.arange(len(ids)) % 2))
    return q, d


def flip(z, signal):
    if z.shape[-1] != 4 or z.shape[0] != len(signal) or z.ndim not in (2, 3):
        raise ValueError('Wrong rank or owner count')
    scale = signal.to(z.dtype).reshape(len(signal), *([1] * (z.ndim - 1)))
    return torch.cat((z[..., :2], z[..., 2:] * scale), dim=-1)


class Router:
    """Match cached batches to token owners, including skipped and chunked inputs."""

    def __init__(self, model, blocks):
        self.skip = model.config.skip_token_ids
        self.batches = {}
        self.active = None
        self.arm = 'Shared'
        self.calls = 0
        self.handles = [
            model.backbone.register_forward_pre_hook(self.begin, with_kwargs=True),
            blocks[0].down.register_forward_hook(self.backbone),
            blocks[1].down.register_forward_hook(self.lift),
        ]

    def bind(self, batch, role, control):
        token_ids = batch.input_ids
        key = id(token_ids)
        if (key in self.batches or role not in ('query', 'document')
                or control.shape != (len(token_ids),) or not np.isin(control, [-1, 1]).all()):
            raise ValueError('Invalid sign plan')
        mask = batch.attention_mask.bool()
        take = mask
        if role == 'document' and self.skip:
            take = mask & ~torch.isin(token_ids, torch.tensor(self.skip, device=mask.device))
        s = torch.as_tensor(control, device=mask.device)
        options = {'Shared': torch.ones_like(s), 'Role': torch.full_like(s, 1 if role == 'query' else -1),
                   'Control': s}
        self.batches[key] = token_ids, mask, take, options

    def finish(self):
        if self.active is not None:
            if not self.seen or self.offset != len(self.tokens):
                raise ValueError('Missing adapter applications')
            self.active = None

    def begin(self, module, args, kwargs):
        self.finish()
        batch = kwargs['input_ids']
        ids, mask, take, options = self.batches[id(batch)]
        if batch is not ids or self.arm not in options:
            raise ValueError('Unknown layout')
        self.active = options[self.arm]
        self.mask = mask
        self.tokens = self.active[:, None].expand_as(take)[take]
        self.offset, self.seen = 0, False
        self.calls += 1

    def backbone(self, module, args, z):
        if self.active is None or self.seen:
            raise ValueError('Unexpected backbone call')
        self.seen = True
        if z.ndim == 3 and z.shape[:2] == self.mask.shape:
            return flip(z, self.active)
        if z.ndim == 2:
            full = self.active[:, None].expand_as(self.mask)
            return flip(z, full.reshape(-1) if len(z) == full.numel() else full[self.mask])
        raise ValueError('Backbone layout')

    def lift(self, module, args, z):
        if self.active is None or not self.seen or z.ndim != 2:
            raise ValueError('Unexpected lift call')
        start = self.offset
        self.offset += len(z)
        return flip(z, self.tokens[start:self.offset])

    def close(self):
        for handle in self.handles:
            handle.remove()
