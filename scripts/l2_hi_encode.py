"""Collect the untouched Q64 and the token witnesses from the same call."""

import time

import numpy as np
from scipy import sparse
import torch
from torch.nn.functional import normalize

from l1_encode import check
from l2_depth_extract import setup
from l2_fiqa_run import matrix, parent, run
from l2_hi_supply import FIT, SUPPLY, load, verified
from l2_projection_fit import TAP
from l2_projection_trace import select
from l2_screen import MULTI
from l2_sw_encode import encode, marked, quantize, witness
from l2_teacher_panel import chunk, offline

ENCODE = 'L2.76c-mSlideOn'


def batch(model, tok, texts, marker):
    states, raw = [], []

    def capture(_, args, output):
        states.append(args[0])
        raw.append(output)

    data = marked(tok, texts, marker)
    hook = model.head.register_forward_hook(capture)
    try:
        z = model(**data, task='query')['sentence_embedding']
    finally:
        hook.remove()
    q = quantize(sparse.csr_matrix(z.float().cpu().numpy()), 64)
    nnz = np.diff(q.indptr)
    check(q.has_canonical_format and nnz.min() > 0 and nnz.max() <= 64, 'Budget')
    counts = data.attention_mask.sum(1).tolist()
    states, raw = torch.cat(states), torch.cat(raw)
    check(states.shape == (sum(counts), 128) and raw.shape == (sum(counts), 32768), 'Tap')
    ids = torch.as_tensor(q.indices, device=states.device, dtype=torch.long)
    rows = [select(h, s, k) for h, s, k in zip(
        states.split(counts), raw.split(counts), ids.split(nnz.tolist()), strict=True)]
    h, m, pos, ties = zip(*rows, strict=True)
    return q, torch.cat(h).cpu().numpy(), torch.stack(m).cpu().numpy(), sum(ties), sum(counts)


def queries(out, files, model, tok, texts):
    marker = tok.convert_tokens_to_ids(model.config.tokenizer_settings['query_prefix'])
    check(marker is not None and marker != tok.unk_token_id, 'Marker')
    rows, states, means = [], [], []
    ties = tokens = 0
    start = time.monotonic()
    for a in range(0, len(texts), 16):
        q, h, m, t, n = batch(model, tok, texts[a:a + 16], marker)
        rows.append(q)
        states.append(h)
        means.append(m)
        ties += t
        tokens += n
        b = a + len(m)
        if b in (32, 256, len(texts)):
            print('Query prefix', b, tokens, flush=True)
    elapsed = time.monotonic() - start
    q = sparse.vstack(rows, format='csr')
    h, m = np.vstack(states), np.vstack(means)
    check(h.shape == (q.nnz, 128) and m.shape == (len(texts), 128), 'Token rows')
    lengths = 1 + np.array(list(map(len, tok(texts[:32], truncation=False, padding=False).input_ids)))
    replay = witness(model, tok, 'query', texts[:32], q[:32], lengths, marker)
    chunk(out, files, 'witness.npz', h=h, mean=m)
    files['q.npz'] = matrix(out / 'q.npz', q)
    return dict(rows=len(texts), keys=q.nnz, minimum=int(np.min(np.diff(q.indptr))), ties=ties,
                tokens=tokens, seconds=elapsed, reference=replay)


@torch.no_grad()
def experiment(out):
    folder, meta, pin = verified('h7602', SUPPLY)
    check(meta['parent'] == FIT and meta['summary']['ready'], 'Overlap gate')
    topic, docs, _ = load(folder)
    texts = list(topic.values())
    articles = ['\n'.join(v).strip() for v in docs.values()]
    check(MULTI == 'ef8016025bfd0ea10e44ee27c4038a5852b1018a', 'Model mismatch')
    model, tok = setup()
    e = normalize(model.head.W_enc.T.float() @ model.head.lift.weight.float(), dim=1).cpu().numpy()
    trace, _ = parent('p7501', TAP)
    with np.load(trace / 'tokens.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['dictionary'], e)
    files = {}
    query = queries(out, files, model, tok, texts)
    documents = encode(out, model, tok, 'document', articles, files)
    return dict(parent=pin, files=files, model=MULTI, query=query, document=documents,
                summary=dict(questions=query['rows'], passages=documents['rows'],
                             peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    offline()
    run(ENCODE, experiment, gpu=True)
