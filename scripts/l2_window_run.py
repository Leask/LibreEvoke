"""Generate two exposed FIT response tables and freeze the domain learners."""

import json
import resource

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_rank_credit_run import DATA, labels
from l2_teacher_panel import chunk, offline
from l2_tile_audit import HYBRID, SOURCE, check_sparse, inputs
import l2_tile_replay as fiqa
from l2_window import DISCOUNT, RATIOS, SEED, features, integrated, learn, target, utility

SOURCES = {'Antique': 'w7201', 'FiQA': 'w7202'}
STAGE = 'L2.72a-curves'
TRAINING = 'L2.72b-fit'


def corpus(name):
    if name == 'Antique':
        q, docs = inputs()
        rows = [np.asarray(v, dtype=int).reshape(-1, 2) for v in labels()]
        gold = [(r[:, 0], *target(r[:, 1], False)) for r in rows]
        groups = np.arange(len(gold))
        pins = dict(data=DATA, source=SOURCE, hybrid=HYBRID)
    else:
        check(name == 'FiQA', 'Domain')
        q, docs = fiqa.small_input()
        raw, _ = parent('f3901', fiqa.SOURCE)
        fit, _ = parent('m3901', fiqa.FIT)
        with np.load(fit / 'fit.npz', allow_pickle=False) as z:
            ids = z['ids']
        roles = json.loads((raw / 'roles.json').read_text())
        np.testing.assert_array_equal(ids, np.flatnonzero(~np.asarray(roles['held'])))
        judged = [np.asarray(roles['positives'][i], dtype=int) for i in ids]
        gold = [(r, *target(np.ones(len(r)), True)) for r in judged]
        groups = np.take(roles['component'], ids)
        pins = dict(source=fiqa.SOURCE, hybrid=fiqa.FIT)
    check((len(gold), len(np.unique(groups))) == ((1455, 1455) if name == 'Antique' else (3096, 3095)),
          'Exposure')
    check(q.shape[0] == len(gold), 'Question order')
    check_sparse(q, docs)
    thin = cut(docs[:, :32768].tocsr(), 96)
    compressed = sparse.hstack((thin, docs[:, 32768:]), format='csc')
    compressed.sort_indices()
    check_sparse(q, compressed)
    check(compressed.nnz == (50737729 if name == 'Antique' else 10377772), 'Posting counts')
    return q, docs, compressed, gold, groups, pins


def explicit(scores, idx, gain, hits):
    ordered = np.sort(scores)[::-1]
    dcg = recall = 0.
    for d, g, h in zip(idx, gain, hits, strict=True):
        if scores[d] > 0.:
            tie = np.flatnonzero(ordered == scores[d])
            dcg += g * DISCOUNT[tie[tie < 10]].sum() / len(tie)
            recall += h * (tie < 100).mean()
    return np.array([dcg, recall])


def channels(q, index, gold):
    sem = index[:, :32768].T.tocsr()
    word = index[:, 32768:].T.tocsr()
    left = q[:, :32768].astype(float)
    right = q[:, 32768:].astype(float)
    for a in range(0, len(gold), 16):
        x = (left[a:a + 16] @ sem).toarray()
        y = (right[a:a + 16] @ word).toarray()
        for j, (s, b) in enumerate(zip(x, y, strict=True), a):
            yield j, s, b


def curves(out):
    name, = [k for k, v in SOURCES.items() if v == CODE.name]
    q, full, index, gold, groups, pins = corpus(name)
    del full
    x = features(q, index)
    window = np.zeros((len(gold), 7))
    point = np.zeros_like(window)
    for i, s, b in channels(q, index, gold):
        idx, gain, hits = gold[i]
        window[i] = integrated(s, b, idx, gain, audit=i < 32)
        for j, scale in enumerate(RATIOS):
            scores = s + scale * b
            value = utility(scores, idx, gain, hits, depth=10)[0]
            if i < 32 and j == i % 7:
                check(abs(value - explicit(scores, idx, gain, hits)[0]) < 1.e-11, 'Center sort')
            point[i, j] = value
        if i + 1 in (32, 256, len(gold)):
            print(name, 'verified', i + 1, flush=True)
    files = {}
    chunk(out, files, 'curve.npz', x=x, window=window, point=point, groups=groups)
    return dict(inputs=pins, domain=name, files=files, summary=dict(n=len(x), groups=len(np.unique(groups))),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def restore(name, stage, file):
    path = ROOT / 'results' / name
    sig = digest(path / 'receipt.json')
    folder, meta = parent(name, sig)
    check(meta['stage'] == stage and meta['run'] == name, 'Source receipt')
    check(meta['code'] == {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}, 'Code identity')
    with np.load(folder / file, allow_pickle=False) as z:
        return sig, meta, dict(z)


def train(out):
    frozen, parents, summary = {}, {}, {}
    for name, job in SOURCES.items():
        sig, meta, table = restore(job, STAGE, 'curve.npz')
        check(meta['domain'] == name, 'Train domain')
        model = learn(table['x'], table['window'], table['point'])
        frozen.update({name + '_' + k: v for k, v in model.items()})
        parents[name] = sig
        summary[name] = dict(n=len(table['x']), variables=table['x'].shape[1])
    files = {}
    chunk(out, files, 'frozen.npz', **frozen)
    return dict(parents=parents, files=files, summary=summary, model_seed=SEED)


if __name__ == '__main__':
    offline()
    if CODE.name == 'w7203':
        run(TRAINING, train)
    else:
        run(STAGE, curves)
