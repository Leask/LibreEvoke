"""Attach independent document states to sparse lexical slots."""

import re

import numpy as np
import torch

from l1_encode import check


def align(title, prefix, offsets, vocab, cols):
    # Fold per character to retain a map when a character expands.
    widths = np.array([len(c.casefold()) for c in title], dtype=int)
    edges = np.r_[0, widths.cumsum()]
    words = list(re.finditer(r'\w+', title.casefold()))
    label = np.full(edges[-1], -1, dtype=int)
    positions = {int(col): j for j, col in enumerate(cols)}
    where = []
    for i, word in enumerate(words):
        label[word.start():word.end()] = i
        where.append(positions.get(vocab.get(word[0]), -1))
    dest = np.full(len(offsets), -1, dtype=int)
    for i, (a, b) in enumerate(offsets):
        if b <= prefix:
            continue
        check(0 <= a <= b <= len(title) + prefix, 'Offset bounds')
        span = label[edges[max(a - prefix, 0)]:edges[b - prefix]]
        hit = span[span >= 0]
        if hit.size and hit[0] == hit[-1]:
            dest[i] = where[hit[0]]
    return dest


def pool(slots, h, size):
    valid = slots >= 0
    check(len(h) == len(slots) and np.all(slots[valid] < size), 'Slot bounds')
    sums = np.zeros((size, h.shape[1]), dtype='f')
    np.add.at(sums, slots[valid], h[valid])
    count = np.bincount(slots[valid], minlength=size)
    sums /= count.clip(min=1)[:, None]
    result = sums.astype('e')
    check(np.isfinite(result).all() and (result != 0).any(1).sum() == (count > 0).sum(),
          'Nonfinite or empty representation')
    return result, count


@torch.inference_mode()
def encode(strings, matrix, model, tok, vocab):
    prefix = model.settings['prompts']['document']
    packet = tok([prefix + s for s in strings], padding=True, truncation=False,
                 return_offsets_mapping=True, return_tensors='pt')
    offsets = packet.pop('offset_mapping').numpy()
    check(packet.input_ids.shape[1] <= 8192, 'Title too long')
    mask = packet.attention_mask.numpy().astype(bool)
    mask &= ~np.isin(packet.input_ids.numpy(), model.config.skip_token_ids or [])
    recording = []

    def remember(_, args):
        recording.append(args[0].detach().cpu().float().numpy())

    handle = model.head.register_forward_pre_hook(remember)
    try:
        model(input_ids=packet.input_ids.cuda(), attention_mask=packet.attention_mask.cuda(),
              task='document')
    finally:
        handle.remove()
    hidden = np.concatenate(recording)
    check(hidden.shape == (mask.sum(), 768), 'Token order or width')
    slots = []
    for i, text in enumerate(strings):
        a, b = matrix.indptr[i:i + 2]
        dest = align(text, len(prefix), offsets[i, mask[i]], vocab, matrix.indices[a:b])
        slots.append(np.where(dest < 0, -1, dest + a))
    return pool(np.concatenate(slots), hidden, matrix.nnz)


def inventory(q, d, keys, scale):
    index = d.copy().astype('int64')
    index.data = np.arange(d.nnz) + 1
    hit = q[keys[:, 0]].sign().multiply(index[keys[:, 1]]).tocoo()
    pos = hit.data.astype(int) - 1
    check((pos >= 0).all() and np.array_equal(d.indices[pos], hit.col), 'Term mismatch')
    owner = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    check(np.array_equal(owner[pos], keys[hit.row, 1]), 'Owner mismatch')
    term = np.asarray(q[keys[hit.row, 0], hit.col]).ravel().astype(float) * scale
    return hit.row, pos, term
