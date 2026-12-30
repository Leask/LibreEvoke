"""Expand the cached WeMM passage table for the sole admitted slate."""

import gzip
import json
from pathlib import Path
import resource
import time

import numpy as np

from l1_encode import check, digest
from l2_depth_extract import WEMM
from l2_fiqa_run import CODE, OLD, parent, run
from l2_guard_eval import target
from l2_projection_mine import mine
from l2_projection_trace import FOLDS
from l2_teacher_dense import LOADER, PINS_SHA, collect, normalized
from l2_teacher_panel import PREFIX, SEED, SOURCE, chunk, device, offline, panel

EXPAND = 'L2.85a-Band-WeMM'
SLATES = {
    'Band': '3f2e99d61aeb8431ee680cd743809234843a3a195edd9e943d4d24df629082c5',
    'Bank': '8544369cf5193ca693832d0bbb98c6ec8be0bcace2f8d42ccd943766e9e918fc',
    'Head': '6da263acc21eed832819d7e08aa10aab68f70d48e38022a94d4942f54a781dc0',
}


def original():
    folder, src = parent('t7011', WEMM)
    check(src['parent'] == SOURCE and src['loader'] == LOADER and src['pins'] == PINS_SHA, 'Teacher')
    for name in ('l2_teacher_dense.py', 'l2_teacher_panel.py'):
        check(digest(CODE / name) == src['code'][name], 'Changed loader')
    return folder, src


def vectors(folder, role, n):
    parts, cursor = [], 0
    for path in sorted(folder.glob(role + '-*.npz')):
        with np.load(path, allow_pickle=False) as data:
            x = data['vectors']
            check(cursor == data['start'] and cursor + len(x) == data['stop'], 'Offset')
            cursor += len(x)
            check(x.shape[1] == 4096 and x.dtype == np.float32, 'Shape')
            np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1.e-5, rtol=0.)
            parts.append(x)
    check(cursor == n, 'Coverage')
    return np.vstack(parts)


def dedup(old, passages):
    slots = {}
    for i, text in enumerate(old):
        slots.setdefault(text, i)
    novel, indices = [], []
    for text in passages:
        if text not in slots:
            slots[text] = len(old) + len(novel)
            novel.append(text)
        indices.append(slots[text])
    return novel, np.array(indices, dtype='i8')


def material(data, old, new):
    folder, _ = parent('j6611', SOURCE)
    texts = {}
    needed = set(data['docid']) | set(new)
    with gzip.open(folder / 'docs.jsonl.gz', 'rb') as stream:
        for i, line in enumerate(stream):
            if i in needed:
                row = json.loads(line)
                texts[i] = (row['title'] + '\n' + row['text']).strip()[:PREFIX]
    check(len(texts) == len(needed) and all(texts.values()), 'Missing text')
    check([texts[j] for j in data['docid']] == old, 'Prefix drift')
    return texts


def prefix_guard(texts, data, fold, selected, sides):
    for k in range(5):
        held = data['take'][fold[data['owner']] == k]
        excluded = {texts[i] for i in data['docid'][held]}
        active = np.unique(selected[sides == k])
        check(not any(texts[i] in excluded for i in active), 'Shared teacher input')


def roster():
    texts, old, data, info = panel()
    q, index, _, _, key = target()
    full = np.empty((q.shape[0], index.shape[0]))
    docs = index.astype(float).T
    for i in range(0, len(full), 16):
        full[i:i + 16] = (q[i:i + 16].astype(float) @ docs).toarray()
    lists, sides, _, stats = mine(texts, data, full)
    check({k: v['sha'] for k, v in stats.items()} == SLATES, 'Slate drift')
    selected = lists['Band']
    unique = np.unique(selected)
    new = np.setdiff1d(unique, data['docid'])
    check((len(unique), len(new)) == (14636, 14148), 'Passages')
    inputs = material(data, old, new)
    folder, _ = parent('a7401', FOLDS)
    with np.load(folder / 'weights.npz', allow_pickle=False) as z:
        prefix_guard(inputs, data, z['fold'], selected, sides)
    novel, lookup = dedup(old, [inputs[j] for j in new])
    check(len(novel) > 256 and lookup.max() + 1 == len(old) + len(novel), 'Novel inputs')
    arrays = dict(docid=data['docid'], qid=data['qid'], selected=selected, sides=sides, new=new, lookup=lookup)
    return info, old, novel, arrays, key


def experiment(out):
    import torch
    import transformers as hf
    from l11_encode import PINS, probe, wem

    folder, src = original()
    check(torch.__version__ == src['torch'] and hf.__version__ == src['transformers'], 'Environment')
    check(digest(PINS) == PINS_SHA and digest(Path(wem.__code__.co_filename)) == LOADER, 'Loader')
    files = {}
    start = time.monotonic()
    info, old, novel, arrays, key = roster()
    check(info == src['panel'], 'Panel')
    chunk(out, files, 'nomination.npz', **arrays)
    old_vectors = vectors(folder, 'document', len(old))
    prepared = time.monotonic() - start
    print('Verified roster', len(novel), 'in', round(prepared, 2), flush=True)
    device()
    model = wem(OLD / 'text-v1/models/9B', '9B')
    stats = probe(model, 4)
    anchors = np.linspace(0, len(old) - 1, 8, dtype=int)
    anchor = np.vstack([normalized(model, [old[j]], 'document') for j in anchors])
    similarity = float((anchor.astype(float) * old_vectors[anchors]).sum(1).min())
    check(similarity >= .998, 'Anchor drift')
    print('Verified original anchor cosine', similarity, flush=True)
    x, floor = collect(model, novel, 'document', out, files)
    np.testing.assert_array_equal(x, vectors(out, 'document', len(novel)))
    return dict(parent=WEMM, stage_source=SOURCE, folds=FOLDS, index=key, slates=SLATES, files=files,
                torch=torch.__version__, transformers=hf.__version__, probe=stats, model_seed=SEED,
                loader=LOADER, pins=PINS_SHA, prepared=prepared,
                summary=dict(ready=True, added=len(novel), cached=14636 - len(novel), cosine=similarity,
                             solo=floor, peak=torch.cuda.max_memory_allocated(),
                             peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    offline()
    run(EXPAND, experiment, gpu=True)
