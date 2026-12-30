"""WeMM text evidence on the fixed Bengali training judgments only."""

from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l11_encode import PINS, probe, wem
from l2_fiqa_run import OLD, run, save
from l2_teacher_panel import SEED, SOURCE, chunk, device, offline, panel, progress

PINS_SHA = 'ee36e27f5fca0f9601494109d606bd1f3a545961a9b398e235cc9e306bab60fb'
LOADER = 'a52c7d4710691e9c4cf1920e79889d7d94a7d40e9c2517caca0885c1dc872b3c'
STAGE = 'L2.70a-dense'


def normalized(encoder, texts, role):
    x = np.asarray(encoder(texts, role))
    length = np.linalg.norm(x, axis=1, keepdims=True)
    check(x.shape == (len(texts), 4096) and x.dtype == np.float32 and np.isfinite(x).all()
          and length.min() > 0., 'Embedding')
    return x / length


def collect(encoder, texts, role, out, files):
    blocks = []
    floor = 1.
    ticks = [0, 32, 256, *range(512, len(texts), 512), len(texts)]
    for a, b in zip(ticks[:-1], ticks[1:], strict=True):
        order = np.argsort([len(t) for t in texts[a:b]], kind='stable') + a
        v = np.empty((len(order), 4096), 'f4')
        for i in range(0, len(order), 4):
            ix = order[i:i + 4]
            v[ix - a] = normalized(encoder, [texts[k] for k in ix], role)
        if a == 0:
            solo = np.vstack([normalized(encoder, [t], role) for t in texts[:2]])
            floor = float(np.min((solo.astype(float) * v[:2]).sum(1)))
            check(floor >= .998, 'Batch drift on original texts')
        name = f'{role}-{a:05d}.npz'
        chunk(out, files, name, vectors=v, start=a, stop=b)
        blocks.append(v)
        progress(out, files, name, a, b)
    return np.vstack(blocks), floor


def aligned(q, d, rows):
    owner, take = rows['owner'], rows['take']
    result = np.empty((len(owner), 2))
    for a in range(0, len(owner), 256):
        sl = slice(a, a + 256)
        for j, ids in enumerate((owner[sl], rows['swap'][owner[sl]])):
            result[sl, j] = (q[ids].astype(float) * d[take[sl]].astype(float)).sum(1)
    check(np.isfinite(result).all() and result.std(0).min() > 0., 'Cosines')
    return result


def experiment(out):
    import torch
    import transformers as hf

    questions, passages, rows, info = panel()
    check(digest(PINS) == PINS_SHA and digest(Path(wem.__code__.co_filename)) == LOADER, 'Loader')
    files = {'panel.json': save(out / 'panel.json', info)}
    device()
    model = wem(OLD / 'text-v1/models/9B', '9B')
    stats = probe(model, 4)
    print('WeMM preflight', stats, flush=True)
    q, qmin = collect(model, questions, 'query', out, files)
    d, dmin = collect(model, passages, 'document', out, files)
    values = aligned(q, d, rows)
    chunk(out, files, 'scores.npz', values=values, **rows)
    return dict(parent=SOURCE, panel=info, loader=LOADER, pins=PINS_SHA, torch=torch.__version__,
                transformers=hf.__version__, probe=stats, files=files, model_seed=SEED,
                summary=dict(edges=len(values), qmin=qmin, dmin=dmin, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    offline()
    run(STAGE, experiment, gpu=True)
