"""Training-only exact background scorer, with CPU sparse parity checks."""

import numpy as np
import torch

from l1_encode import check
from l11_metrics import cut
from l2_partner import CAP, K, label_rows, top_background
from l2_view_anchor import front


def stage(data, documents, paired):
    """Only materialize the union of paired active columns, never online."""
    keys = data['keys'][:paired]
    vocabulary, local = np.unique(keys.ravel(), return_inverse=True)
    n = documents.shape[0]
    size = len(vocabulary) * n * 2
    check(size + (5 << 30) < torch.cuda.mem_get_info()[0], 'Training staging budget')
    bank = torch.empty((len(vocabulary), n), dtype=torch.float16, device='cuda')
    dt = documents.T.tocsr()
    for start in range(0, len(vocabulary), 64):
        sl = slice(start, start + 64)
        values = dt[vocabulary[sl]].toarray()
        packed = values.astype(np.float16)
        check(np.array_equal(packed.astype(float), values), 'D192 precision')
        bank[sl].copy_(torch.from_numpy(packed))
    return bank, torch.as_tensor(local.reshape(keys.shape), device='cuda', dtype=torch.long)


def lexical_cache(q, d):
    # Host-resident training cache; no gradients or query-to-query normalization.
    result = torch.empty((q.shape[0], d.shape[0]), dtype=torch.float64)
    dt = d.T.tocsr()
    for i in range(0, q.shape[0], 32):
        sl = slice(i, i + 32)
        result[sl].copy_(torch.from_numpy((q[sl].astype(float) @ dt).toarray()))
    return result


class Miner:
    def __init__(self, data, bank, keys, lex, gold):
        self.bank = bank
        self.keys = keys
        self.lex = lex
        self.device = keys.device
        self.own, self.valid, self.exclude = [torch.as_tensor(z, device=self.device) for z in label_rows(gold)]
        self.initial = torch.zeros_like(data['base'][:len(gold)])
        keep = data['keep'][:len(gold)]
        self.initial.scatter_(1, keep, data['base'][:len(gold)].gather(1, keep))
        check(keys.size(0) == len(gold) == len(lex) and lex.size(1) == bank.size(1), 'Rows')
        check(int(self.own.min()) >= 0 and int(self.own.max()) < bank.size(1), 'Target bounds')

    def full(self, keys, weights, lex, alpha):
        # Small chunks keep peak resident memory bounded regardless of the optimizer batch.
        matrix = self.bank[keys].double()
        return weights.double().unsqueeze(1).bmm(matrix).squeeze(1) + alpha * lex

    def gather(self, rows, ids):
        return self.bank[self.keys[rows, :, None], ids[:, None, :]].double()

    @torch.no_grad()
    def mine(self, row_ids, weights, keep, alpha, full=False):
        rows = torch.as_tensor(row_ids, device=self.device)
        host = torch.as_tensor(row_ids, device='cpu')
        keys = self.keys[rows].gather(1, keep)
        active = weights.gather(1, keep)
        lex = self.lex[host].to(self.device)
        score = torch.cat([self.full(k, w, l, alpha)
                           for k, w, l in zip(keys.split(4), active.split(4), lex.split(4), strict=True)])
        stored = score.clone() if full else None
        bg = top_background(score, self.exclude[rows])
        candidates = torch.cat([bg, self.own[rows]], dim=1)
        lex_score = lex.gather(1, candidates) * alpha
        selected = self.gather(rows, candidates)
        donor = rows ^ 1
        sibling = self.gather(donor, bg)
        partner = (self.initial[donor, :, None].double() * sibling).sum(1)
        partner += alpha * self.lex[host[:, None] ^ 1, bg.cpu()].to(self.device)
        return selected, lex_score, partner, self.valid[rows], bg, stored


def scores(weights, selected, lexical):
    return (weights[:, :, None].double() * selected).sum(1) + lexical


def certify(miner, q, d, lq, ld, data, alpha):
    anchor = cut(q, CAP).astype(float)
    dt = d.T.tocsr()
    lt = ld.T.tocsr()
    worst = np.zeros(3)
    for i in range(0, 256, 16):
        ids = np.arange(i, i + 16)
        left = (anchor[ids] @ dt).toarray()
        right = (lq[ids].astype(float) @ lt).toarray()
        target = left + alpha * right
        initial = miner.initial[ids]
        keys, lex, donor, _, bg, actual = miner.mine(ids, initial, data['keep'][ids], alpha, full=True)
        pool = bg.cpu().numpy()
        keep = miner.own[ids].cpu().numpy()
        joint = np.column_stack([pool, keep])
        partner = np.take_along_axis(target[np.arange(16) ^ 1], pool, axis=1)
        for j, (a, b) in enumerate(((actual.cpu().numpy(), target),
                                    (donor.cpu().numpy(), partner),
                                    (scores(initial, keys, lex).cpu().numpy(),
                                     np.take_along_axis(target, joint, axis=1)))):
            worst[j] = max(worst[j], np.max(np.abs(a - b)))
        for row, excl, live in zip(target, miner.exclude[ids].cpu().numpy(), pool, strict=True):
            row[excl] = -np.inf
            np.testing.assert_array_equal(np.sort(front(row, K)), live)
        if i + 16 in (32, 256):
            check(worst.max() < 1.e-10, 'Full CPU parity')
            print('Parity', i + 16, worst.tolist(), flush=True)
    return worst.tolist()
