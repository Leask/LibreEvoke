"""Qwen3 yes/no teacher, original and length-matched displaced questions."""

from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import OLD, run, save
from l2_frontier_teacher import REV, TEACHER, encode, score
from l2_teacher_dense import STAGE as DENSE_STAGE
from l2_teacher_panel import SEED, SOURCE, chunk, device, offline, panel, prior, progress

DENSE = 't7011'
STAGE = 'L2.70b-cross'
HEADER = '<Instruct>: Given a question, retrieve passages that answer the question.'


def replay(model, tok, batch, values):
    # Singletons change the padding seen in the initial sorted batch.
    n = min(len(batch), 16)
    solo = np.array([score(model, tok, [x])[0] for x in batch[:n][::-1]])[::-1]
    den = np.linalg.norm(solo) * np.linalg.norm(values[:n])
    check(den > 0., 'Degenerate replay')
    agreement = float(solo @ values[:n] / den)
    check(agreement >= .995, 'Cross batch drift')
    return agreement


def experiment(out):
    import torch
    import l14_teacher as ce
    import transformers as hf

    questions, docs, rows, info = panel()
    previous, h, _ = prior(DENSE, DENSE_STAGE, SOURCE, info)
    with np.load(previous / 'scores.npz', allow_pickle=False) as z:
        for name, v in rows.items():
            np.testing.assert_array_equal(z[name], v)
    check(ce.REV == REV and digest(Path(ce.__file__)) == TEACHER, 'Qwen loader')
    folder = OLD / 'models/Qwen/Qwen3-Reranker-0.6B' / REV
    ce.verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = hf.AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    prefix, suffix = encode(tok, [ce.PREFIX, ce.SUFFIX])
    prompts = encode(tok, [HEADER + '\n<Query>: ' + q + '\n<Document>:' for q in questions])
    articles = encode(tok, [' ' + d for d in docs])
    check(max(map(len, prompts)) + max(map(len, articles)) + len(prefix) + len(suffix) < 2048, 'Capacity')
    files = {'panel.json': save(out / 'panel.json', info)}
    device()
    model, meta = hf.AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(meta.values()), 'Cross model load')
    model.eval().cuda()
    outputs = []
    n, owner, swap = len(questions), rows['owner'], rows['swap']
    for a in range(0, n, 32):
        b = min(n, a + 32)
        take = np.flatnonzero((owner >= a) & (owner < b))
        batch = [prefix + prompts[i] + articles[rows['take'][j]] + suffix
                 for j in take for i in (owner[j], swap[owner[j]])]
        values = score(model, tok, batch)
        check(np.isfinite(values).all() and values.std() > 0., 'Logits')
        if not a:
            agreement = replay(model, tok, batch, values)
        block = values.reshape(-1, 2)
        name = f'logits-{a:05d}.npz'
        chunk(out, files, name, values=block, edges=take)
        progress(out, files, name, a, b)
        outputs.append(block)
    values = np.vstack(outputs)
    check(values.shape == (len(owner), 2), 'Panel')
    chunk(out, files, 'scores.npz', values=values, **rows)
    return dict(parent=h, panel=info, teacher=TEACHER, revision=REV, header=HEADER, model_seed=SEED,
                files=files, torch=torch.__version__, transformers=hf.__version__,
                summary=dict(edges=len(owner), probe=agreement, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    offline()
    run(STAGE, experiment, gpu=True)
