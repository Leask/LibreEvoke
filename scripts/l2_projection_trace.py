"""Trace only Bengali FIT query tokens, keeping the original posting IDs."""

import time

import numpy as np
from scipy import sparse
import torch
from torch.nn.functional import normalize

from l1_encode import check
from l2_depth_extract import setup, source
from l2_fiqa_run import cos, parent, run
from l2_sw_encode import marked, quantize
from l2_teacher_panel import chunk, offline

PRIOR = '4fd7e207a05db93b191722dcaf5615f93240ad520dedff237d7fae0530edd3d4'
FOLDS = '7db539c547826bfe9ba35d11d3defc1aea61fbf192adfb64351afa0f7716a35b'
TRACE = 'L2.75a-projection-inputs'
SEED = 27501


def select(tokens, logits, keys):
    check(len(tokens) == len(logits) > 0 and len(keys) > 0, 'Missing tokens')
    subset = logits.index_select(1, keys)
    check(torch.isfinite(subset).all().item(), 'Non-finite logits')
    maxima, which = subset.max(dim=0)
    torch.testing.assert_close(logits[which, keys], maxima, atol=0., rtol=0.)
    h = normalize(tokens.float(), dim=1)
    check(float((h.norm(dim=1) - 1.).abs().max()) < 1.e-5, 'Token length')
    ties = int(((subset == maxima).sum(dim=0) > 1).sum())
    return h[which], h.mean(dim=0), which, ties


def trace(model, tok, texts, q):
    states, raw = [], []

    def capture(_, inputs, output):
        states.append(inputs[0])
        raw.append(output)

    marker = tok.convert_tokens_to_ids(model.config.tokenizer_settings['query_prefix'])
    check(marker is not None and marker != tok.unk_token_id, 'Marker')
    data = marked(tok, texts, marker)
    hook = model.head.register_forward_hook(capture)
    try:
        z = model(**data, task='query')['sentence_embedding']
    finally:
        hook.remove()
    similarity = cos(q, quantize(sparse.csr_matrix(z.float().cpu().numpy()), 64))
    check(similarity >= .95, 'Replay')
    n = data.attention_mask.sum(dim=1).tolist()
    states, raw = torch.cat(states), torch.cat(raw)
    check(states.shape == (sum(n), 128) and raw.shape == (sum(n), 32768), 'Tap')
    ids = torch.as_tensor(q.indices.reshape(len(texts), 64), dtype=torch.long, device=states.device)
    rows = [select(h, s, k) for h, s, k in zip(states.split(n), raw.split(n), ids, strict=True)]
    token, means, pos, ties = zip(*rows, strict=True)
    return (torch.stack(token).cpu().numpy(), torch.stack(means).cpu().numpy(),
            torch.stack(pos).cpu().numpy(), np.array(n), sum(ties), similarity)


@torch.no_grad()
def experiment(out):
    _, prev = parent('a7402', PRIOR)
    check(prev['parent'] == FOLDS and not prev['summary']['advance'], 'Prior')
    texts, q, panel = source()
    check(len(texts) == 531 and (np.diff(q.indptr) == 64).all(), 'Q64')
    model, tok = setup()
    e = normalize(model.head.W_enc.T.float() @ model.head.lift.weight.float(), dim=1).cpu().numpy()
    check(e.shape == (32768, 128), 'Dictionary')
    np.testing.assert_allclose(np.linalg.norm(e, axis=1), 1., atol=1.e-5)
    blocks, ties, floor = [], 0, 1.
    start = time.monotonic()
    for a in range(0, len(texts), 16):
        b = min(len(texts), a + 16)
        *batch, count, similarity = trace(model, tok, texts[a:b], q[a:b])
        blocks.append(batch)
        ties += count
        floor = min(similarity, floor)
        if b in (32, 256, len(texts)):
            print('Verified token traces', b, floor, flush=True)
    elapsed = time.monotonic() - start
    h, m, pos, n = (np.concatenate(x) for x in zip(*blocks, strict=True))
    check(h.shape == (531, 64, 128) and np.all((pos >= 0) & (pos < n[:, None])), 'Positions')
    files = {}
    chunk(out, files, 'tokens.npz', h=h, mean=m, pos=pos, length=n, dictionary=e,
          qid=panel['qid'], keys=q.indices.reshape(531, 64), weights=q.data.reshape(531, 64))
    return dict(parent=PRIOR, files=files, seed_trace=SEED, summary=dict(
        questions=len(n), keys=int(pos.size), ties=ties, replay=floor, seconds=elapsed,
        tokens=int(n.sum()), selected_tokens=sum(len(set(row)) for row in pos),
        peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    offline()
    run(TRACE, experiment, gpu=True)
