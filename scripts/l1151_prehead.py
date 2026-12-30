"""Reproduce the frozen query head from all effective input tokens."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check
from l11_metrics import cut


def pool(values, columns, owners, n, gate, cap):
    width = len(gate)
    check(len(owners) == len(values) and values.shape == columns.shape, 'Token shape')
    check(owners.min() >= 0 and owners.max() < n, 'Owner range')
    bins = columns + owners[:, None] * width
    out = values.new_zeros(n * width, dtype=torch.float32)
    out = out.scatter_reduce(0, bins.flatten(), values.float().relu().flatten(),
                             reduce='amax', include_self=True)
    result = out.view(n, width) * gate.float().relu()
    if cap is not None:
        scores, keep = result.topk(min(cap, width), dim=1)
        result = torch.zeros_like(result).scatter(1, keep, scores)
    return result.half().float()


def replay(head, settings, tokens, owners, n):
    check(tokens.ndim == 2 and tokens.dtype == torch.float32, 'Token format')
    pairs = []
    for chunk in tokens.split(settings['head_chunk_size']):
        with torch.autocast(chunk.device.type, dtype=torch.bfloat16, enabled=chunk.is_cuda):
            scores = head(chunk)
            pairs.append(scores.topk(settings['token_k'], dim=-1))
    values, slots = (torch.cat(t) for t in zip(*pairs))
    return pool(values, slots, owners, n, head.gate_relu_phi,
                settings.get('query_max_active_dims'))


def truncate(dense):
    mat = sparse.csr_matrix(dense.detach().float().cpu().numpy())
    return cut(mat, 64)


def compare(old, new, df):
    check(old.shape == new.shape and np.all(np.diff(new.indptr) == 64), 'Support size')
    check(len(df) == old.shape[1] and np.all(df >= 0), 'DF')
    diff = (new.astype(float) - old.astype(float)).tocsr()
    diff.eliminate_zeros()
    delta = abs(diff.data)
    n = old.shape[0]
    count = old.multiply(new).getnnz(axis=1)
    traffic = [np.add.reduceat(df[x.indices], x.indptr[:-1]) for x in (old, new)]
    check(np.all(np.diff(old.indptr) == 64), 'Historical support')
    return dict(n=n, replaced=int(64 * n - count.sum()), changed=int(len(delta)),
                changed_queries=int(np.count_nonzero(np.diff(diff.indptr))),
                l1=float(delta.sum()), maximum=float(delta.max(initial=0.)),
                traffic=[int(x.sum()) for x in traffic],
                traffic_changes=int(np.count_nonzero(traffic[1] - traffic[0])))
