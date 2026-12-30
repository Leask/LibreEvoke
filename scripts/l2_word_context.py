"""L2.40b: frozen contextual features for FIT word actions only."""

from contextlib import chdir
from pathlib import Path
import re

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa import compact, source, terms
from l2_fiqa_run import OLD, PINS, parent, run
from l2_marginal_run import SOURCE

ACTION = '12dd2c2e3fe48187ddab8961dc8a39e4a83782c40f94344ccf74a1e9bb30eac2'


def align(text, offsets, vocab):
    """Map casefold expansions back to original character offsets."""
    folded = text.casefold()
    owner = [j for j, c in enumerate(text) for _ in c.casefold()]
    check(len(owner) == len(folded), 'Casefold')
    selected = {}
    for m in re.finditer(r'\w+', folded):
        word = m.group()
        if word not in vocab:
            continue
        a, b = owner[m.start()], owner[m.end() - 1] + 1
        positions = selected.setdefault(vocab[word], set())
        positions.update(t for t, (l, r) in enumerate(offsets) if l < r and l < b and r > a)
    keys = sorted(selected)
    return keys, [sorted(selected[k]) for k in keys]


def similarity(x, y):
    a, b = x.astype(float), y.astype(float)
    den = np.sqrt(a.power(2).sum(1).A1 * b.power(2).sum(1).A1)
    check((den > 0).all(), 'Empty code')
    return a.multiply(b).sum(1).A1 / den


def shifted(offsets, prefix):
    return [(max(0, a - len(prefix)), max(0, b - len(prefix))) for a, b in offsets]


def batch(model, tokenizer, rows, vocab, refs, words):
    import torch

    prefix = model.settings['prompts']['query']
    texts = [prefix + row for row in rows]
    enc = tokenizer(texts, return_offsets_mapping=True, return_tensors='pt',
                    padding=True, truncation=False)
    plain = tokenizer(texts, padding=True, truncation=False, return_tensors='pt')
    for name in ('input_ids', 'attention_mask'):
        check(torch.equal(enc[name], plain[name]), 'Offsets changed tokenization')
    parts = []

    def capture(_, args):
        parts.append(args[0].detach().float().cpu().numpy())

    hook = model.head.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            result = model(input_ids=enc.input_ids.to('cuda'),
                           attention_mask=enc.attention_mask.to('cuda'), task='query')
    finally:
        hook.remove()
    rep = result['sentence_embedding'].float().cpu().numpy()
    obs = compact(cut(sparse.csr_matrix(rep), 64), 64)
    mask = enc.attention_mask.numpy().astype(bool)
    offsets = enc.offset_mapping.numpy()
    vectors = np.concatenate(parts)
    check(vectors.shape == (mask.sum(), 768) and np.isfinite(vectors).all(), 'Head shape')
    x, sizes = [], []
    start = 0
    for j, row in enumerate(rows):
        end = start + int(mask[j].sum())
        keys, positions = align(row, shifted(offsets[j, mask[j]].tolist(), prefix), vocab)
        check(np.array_equal(keys, words.indices[words.indptr[j]:words.indptr[j + 1]]), 'Word order')
        for ids in positions:
            sizes.append(len(ids))
            x.append(vectors[start:end][ids].mean(0) if ids else np.zeros(768, dtype='f'))
        start = end
    return x, sizes, similarity(obs, refs)


def experiment(out):
    import torch
    import l12_witness as witness

    folder, receipt = parent('f3901', SOURCE)
    _, labels = parent('i4001', ACTION)
    check(labels['source'] == SOURCE and labels['summary']['passed'], 'Support')
    check(digest(Path(witness.__file__)) == PINS['l12_witness'], 'Witness')
    qs, _, docs, _, held, _, _ = source(OLD)
    ids = np.flatnonzero(~held)
    check(len(ids) == receipt['summary']['fit'] == 3096, 'Population')
    q = sparse.load_npz(folder / 'q.npz')[ids]
    lq = sparse.load_npz(folder / 'lq.npz')[ids]
    vocab = {t: j for j, t in enumerate(sorted({w for row in docs for w in terms(row)}))}
    check(len(vocab) == lq.shape[1], 'Vocabulary')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(23901)
    witness.idle()
    with chdir(OLD / 'code'):
        model, tokenizer = witness.load_model()
    check(model.settings['prompts']['query'] == 'query: ' and tokenizer.is_fast, 'Tokenizer')
    features, counts, cosines = [], [], []
    for n in (32, 256, len(ids)):
        for i in range(len(cosines), n, 16):
            sl = slice(i, min(i + 16, n))
            rows = [qs[k] for k in ids[sl]]
            vectors, sizes, sims = batch(model, tokenizer, rows, vocab, q[sl], lq[sl])
            features.extend(vectors)
            counts.extend(sizes)
            cosines.extend(sims)
        mean, low = float(np.mean(cosines)), float(np.min(cosines))
        coverage = float(np.count_nonzero(counts) / len(counts))
        print(n, len(counts), mean, low, coverage, flush=True)
        check(mean >= .99 and low >= .90 and coverage >= .99, 'Alignment or representation')
    check(len(counts) == lq.nnz and len(cosines) == len(ids), 'Rows')
    path = out / 'context.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, indptr=lq.indptr, words=lq.indices, counts=counts,
                 features=np.asarray(features, dtype='f'), cosines=cosines)
    summary = dict(queries=len(ids), keys=int(lq.nnz), mean=mean, minimum=low, coverage=coverage,
                   peak=torch.cuda.max_memory_allocated())
    return dict(summary=summary, action=ACTION, source=SOURCE, files={path.name: digest(path)})


if __name__ == '__main__':
    run('L2.40b-context', experiment, gpu=True)
