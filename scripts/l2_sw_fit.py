"""Train four fixed-support passage encoders using judged competition."""

import json
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_answer_fit import scale
from l2_antique_encode import bounds
from l2_fiqa import bm25
from l2_fiqa_run import ROOT, matrix, parent, run
from l2_siblings import HEADS, SEED, feature_rows, fit, sibling
import l2_sw_encode as encoder
from l2_sw_supply import article


class PassageSource(NamedTuple):
    supply_id: str
    encoding_id: str
    stage: str
    module: ModuleType


SW = PassageSource('j6501', 'j6502', 'L2.65b-swahili-encoding', encoder)


def corpus(source=SW):
    pin, questions, docs, roles = source.module.prepare()
    root = ROOT / 'results' / source.encoding_id
    version = json.loads((root / 'done.json').read_text())['receipt']
    base, record = parent(source.encoding_id, version)
    check(record['parent'] == pin and record['stage'] == source.stage, 'Parent')
    for module in (encoder, source.module):
        path = Path(module.__file__)
        check(record['code'][path.name] == digest(path), 'Encoder')
    ids = roles['sets']['fit'] + roles['sets']['readout']
    topics = [questions[i].strip() for i in ids]
    texts = [(title + '\n' + body).strip() for title, body in docs.values()]
    _, page = np.unique([article(k) for k in docs], return_inverse=True)

    def read(role, n):
        ticks = bounds(n)
        parts = []
        for a, b in zip(ticks[:-1], ticks[1:], strict=True):
            part = sparse.load_npz(base / f'{role}-{a:06d}.npz')
            check(part.shape == (b - a, 32768), 'Passage shard')
            parts.append(part)
        return sparse.vstack(parts, format='csr')

    q = read('query', len(ids))
    d = read('document', len(page))
    return version, topics, texts, roles, page, q, d


def targets(roles, role, source=SW):
    check(role in ('fit', 'readout'), 'Role')
    _, docs, y = source.module.supply.load(ROOT / 'results' / source.supply_id)
    lookup = {k: i for i, k in enumerate(docs)}
    groups = []
    for i in roles['sets'][role]:
        use = roles['keep'][i] if role == 'fit' else y.get(i, {})
        groups.append([(lookup[k], y[i][k]) for k in use])
    return groups


def experiment(out, source=SW, lexical=bm25):
    version, topics, texts, roles, page, q, d = corpus(source)
    lq, ld = lexical(topics, texts)
    files = {k: matrix(out / k, v) for k, v in [('lq.npz', lq), ('ld.npz', ld)]}
    labels = targets(roles, 'fit', source)
    n = len(labels)
    owner, take, grades = np.array([(i, k, v) for i, g in enumerate(labels) for k, v in g]).T
    a, b = scale(q, d, n), scale(lq, ld, n)
    print('Scale', a, b, flush=True)
    alpha = .1 * a / b
    features, changed, fits, heads = [], {}, {}, {}
    for j, (channel, queries, documents) in enumerate([('semantic', q, d), ('lexical', lq.astype(float) * alpha, ld)]):
        data = sibling(documents, page, SEED + j)
        changed[channel] = float(np.mean(data[1] != data[2]))
        features.append(feature_rows(queries, documents, owner, take, data))
        del data
    for name in HEADS:
        x = np.column_stack([v[int(name == 'Sham')] for v in features])
        w, info = fit(x, grades, owner, a, name)
        heads[name] = w
        fits[name] = dict(weights=w.tolist(), **info)
    path = out / 'heads.npz'
    with path.open('xb') as f:
        np.savez(f, **heads)
    files[path.name] = digest(path)
    return dict(files=files, parent=version, fits=fits, changed=changed, rms=[a, b], shuffle_seed=SEED,
                summary=dict(alpha=alpha, training_questions=n, pairs=fits['Sibling']['pairs']))


if __name__ == '__main__':
    run('L2.65c-siblings', experiment)
