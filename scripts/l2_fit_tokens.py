"""Replay SlideOn FIT token vectors and validate frozen query-key owners."""

from contextlib import chdir
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa import SEED, source
from l2_fiqa_run import OLD, PINS, parent, run
from l2_marginal_run import SOURCE
from l2_word_context import similarity

WORDS = '045ae0f2e9ad11fe6ea657db558f26f0ad2634f53c8300e45e3e7d57188c4c68'


def locations(w, offsets):
    owners = w.data.astype(np.int64)
    lengths = np.diff(offsets)
    check(len(lengths) == w.shape[0] and offsets[0] == 0 and (lengths > 0).all(),
          'Offsets')
    rows = np.repeat(np.arange(w.shape[0]), np.diff(w.indptr))
    check(np.array_equal(w.data, owners) and (owners >= 1).all()
          and (owners <= lengths[rows]).all(), 'Frozen owner')
    return offsets[rows] + owners - 1


def same_owners(original, replay):
    check(original.shape == replay.shape and (original.data > 0).all(), 'Owner shapes')
    return int(original.nnz - (original != replay).multiply(original.sign()).count_nonzero())


def encode_batch(model, tok, rows):
    import torch
    from l12_witness import capture

    parts = []

    def hidden(_, args):
        parts.append(args[0].detach().float().cpu().numpy())

    prefix = model.settings['prompts']['query']
    lengths = tok([prefix + s for s in rows], truncation=False, return_length=True)['length']
    hook = model.head.register_forward_pre_hook(hidden)
    try:
        with torch.no_grad():
            v, w, _ = capture(model, tok, rows, 'query')
    finally:
        hook.remove()
    tokens = np.concatenate(parts).astype(np.float16)
    check(tokens.shape == (sum(lengths), 768) and np.isfinite(tokens).all(), 'Hidden')
    return v, w, tokens, lengths


def experiment(out):
    import torch
    import l12_witness as witness

    folder, _ = parent('f3901', SOURCE)
    words, info = parent('k4002', WORDS)
    qs, _, _, _, held, _, _ = source(OLD)
    ids = np.flatnonzero(~held)
    check(len(ids) == 3096 and info['source'] == SOURCE, 'FIT')
    q = sparse.load_npz(folder / 'q.npz')[ids]
    win = sparse.load_npz(folder / 'win.npz')[ids]
    check(np.array_equal(q.indptr, win.indptr) and np.array_equal(q.indices, win.indices),
          'Key ownership')
    lq = sparse.load_npz(folder / 'lq.npz')[ids]
    with np.load(words / 'context.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids) and np.array_equal(z['indptr'], lq.indptr)
              and np.array_equal(z['words'], lq.indices) and np.min(z['counts']) > 0,
              'Word identity')
    check(digest(Path(witness.__file__)) == PINS['l12_witness'], 'Witness')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    witness.idle()
    with chdir(OLD / 'code'):
        model, tok = witness.load_model()
    check(model.settings['prompts']['query'] == 'query: ', 'Query prefix')
    lengths, blocks, cos = [], [], []
    agree = 0
    for n in (32, 256, len(ids)):
        for i in range(len(lengths), n, 16):
            sl = slice(i, min(i + 16, n))
            v, w, x, sizes = encode_batch(model, tok, [qs[k] for k in ids[sl]])
            blocks.append(x)
            lengths.extend(sizes)
            cos.extend(similarity(v, q[sl]))
            agree += same_owners(win[sl], w)
        match = float(agree / win.indptr[n])
        mean, low = float(np.mean(cos)), float(np.min(cos))
        print('Aligned', n, match, mean, low, flush=True)
        check(mean >= .99 and low >= .90 and match >= .98, 'Reproduction')
    offsets = np.r_[0, np.cumsum(lengths)]
    tokens = np.vstack(blocks)
    at = locations(win, offsets)
    check(len(at) == q.nnz and offsets[-1] == len(tokens), 'Coverage')
    path = out / 'tokens.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, offsets=offsets, tokens=tokens)
    summary = dict(queries=len(ids), keys=len(at), owners=len(np.unique(at)), tokens=len(tokens),
                   agreement=match, min_cos=low, mean_cos=mean, peak=torch.cuda.max_memory_allocated())
    return dict(files={path.name: digest(path)}, source=SOURCE, words=WORDS, summary=summary)


if __name__ == '__main__':
    run('L2.44a-evidence', experiment, gpu=True)
