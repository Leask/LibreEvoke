"""Prepare a label-blind ESCI slate and an aligned sparse feature view."""

from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from l1_encode import MODELS, bind, check, digest, load_encoder, write_json
from l11_metrics import lexical
from l12_witness import idle
from l13_data import GAINS, SHA, assignment, encode, group, paired
from l13_scores import SIZE, slate, standardize

DATA = Path('data')
OUT = Path('results')
RAW = Path('../select-v13/data')
LIMIT = {'fit': 4096, 'tune': 1024, 'eval': 2048}
US = [('product_locale', '=', 'us'), ('small_version', '=', 1)]


def raw(name):
    p = RAW / f'shopping_queries_dataset_{name}.parquet'
    check(digest(p) == SHA[name], 'Source mismatch')
    return p


def sample():
    t = pq.read_table(raw('examples'), columns=['query', 'query_id', 'product_id', 'split'],
                      filters=US)
    rows, members = {}, defaultdict(list)
    for text, qid, pid, partition in zip(*(c.to_pylist() for c in t.columns)):
        uid = partition, qid
        check(rows.setdefault(uid, text) == text, 'Inconsistent query')
        members[uid].append(pid)
    groups = {'train': {}, 'test': {}}
    for uid in sorted(rows):
        groups[uid[0]].setdefault(group(rows[uid]), uid)
    selected = {}
    for split, n in LIMIT.items():
        if split == 'eval':
            keys = sorted(groups['test'].keys() - groups['train'].keys())
            partition = 'test'
        else:
            keys = sorted(k for k in groups['train'] if (
                assignment(k)[0] < 7 if split == 'fit' else assignment(k)[0] == 7))
            partition = 'train'
        check(len(keys) >= n, split)
        selected[split] = [groups[partition][k] for k in keys[:n]]
    chosen = [uid for values in selected.values() for uid in values]
    check(len({group(rows[uid]) for uid in chosen}) == len(chosen), 'Overlap')
    pids = sorted({p for uid in chosen for p in members[uid]})
    ids = {pid: i for i, pid in enumerate(pids)}
    tbl = pq.read_table(raw('products'), columns=['product_id', 'product_title'], filters=US[:1])
    titles = {}
    for pid, title in zip(*(c.to_pylist() for c in tbl.columns)):
        if pid in ids:
            check(pid not in titles, 'Duplicate product')
            titles[pid] = (title or '')[:500]
    check(len(titles) == len(pids), 'Missing product')
    docs = [[ids[p] for p in sorted(members[uid])] for uid in chosen]
    check(all(len(row) >= 5 and len(set(row)) == len(row) for row in docs), 'Pool')
    return dict(q=[rows[uid] for uid in chosen], qid=[int(uid[1]) for uid in chosen],
                d=[titles[p] for p in pids], pids=pids, docs=docs)


def bounds(split):
    a = sum(LIMIT[k] for k in list(LIMIT)[:list(LIMIT).index(split)])
    return range(a, a + LIMIT[split])


def grades(db, split):
    if split == 'eval':
        check((OUT / 'lock.json').exists(), 'Lock before test labels')
    part = 'test' if split == 'eval' else 'train'
    ids = [db['qid'][i] for i in bounds(split)]
    tab = pq.read_table(raw('examples'), columns=['query_id', 'product_id', 'esci_label'],
                        filters=US + [('split', '=', part), ('query_id', 'in', ids)])
    y = {(qid, pid): GAINS[tag] for qid, pid, tag in zip(*(c.to_pylist() for c in tab.columns))}
    check(len(y) == len(tab), 'Duplicated label')
    return [np.array([y[db['qid'][i], db['pids'][j]] for j in db['docs'][i]])
            for i in bounds(split)]


def vectors(rows, role, encoder):
    chunks = []
    start = time.monotonic()
    for offset in range(0, len(rows), 2048):
        path = DATA / f'{role}-{offset:06}.npz'
        if not path.exists():
            x = encode(rows[offset:offset + 2048], role, encoder)
            tmp = path.with_suffix('.tmp.npz')
            sparse.save_npz(tmp, x, compressed=False)
            tmp.replace(path)
        chunks.append(sparse.load_npz(path))
        if offset % 16384 == 0:
            print(role, offset, len(rows), round(time.monotonic() - start, 2))
    result = sparse.vstack(chunks)
    check(len(rows) == result.shape[0] and np.isfinite(result.data).all(), 'Bad vectors')
    return result


def prepare():
    import torch

    idle()
    start = time.monotonic()
    db = sample()
    path = DATA / 'panel.json'
    bind(path, db)
    bind(OUT / 'source.json', dict(raw=SHA, panel=digest(path),
                                   model=MODELS['slideon']['sha256'], code=digest(Path(__file__))))
    print('Sample:', len(db['q']), len(db['d']), sum(map(len, db['docs'])))
    idle()
    encoder, _, _ = load_encoder('slideon', Path('../models'))
    q = vectors(db['q'], 'query', encoder)
    d = vectors(db['d'], 'document', encoder)
    lq, ld = lexical([dict(text=v) for v in db['q']], [dict(text=v) for v in db['d']])
    cols = np.concatenate(db['docs'])
    rows = np.repeat(np.arange(len(db['q'])), list(map(len, db['docs'])))
    sem = np.empty(len(cols), 'f')
    bm = np.empty_like(sem)
    for i in range(0, len(cols), 4096):
        a = slice(i, i + 4096)
        sem[a] = paired(q, d, rows[a], cols[a])
        bm[a] = paired(lq, ld, rows[a], cols[a])
    offsets = np.r_[0, np.cumsum(list(map(len, db['docs'])))]
    fingerprint = {}
    for split in LIMIT:
        ids, features, base, lengths = [], [], [], []
        for i in bounds(split):
            a = slice(offsets[i], offsets[i + 1])
            ix, x, b = slate(standardize(sem[a]), standardize(bm[a]), cols[a])
            ids.append(np.pad(cols[a][ix], (0, SIZE - len(ix)), constant_values=-1))
            features.append(np.pad(x, ((0, SIZE - len(ix)), (0, 0))))
            base.append(np.pad(b, (0, SIZE - len(ix)), constant_values=-1000.))
            lengths.append(len(ix))
        path = DATA / f'{split}-base.npz'
        np.savez(path, ids=ids, x=features, start=base, lengths=lengths)
        fingerprint[split] = dict(sha=digest(path), n=len(ids), candidates=sum(lengths))
    files = {p.name: digest(p) for p in DATA.glob('*-??????.npz')}
    stats = dict(files=fingerprint, parts=files, total=len(cols), docs=len(db['d']),
                 no_title=db['d'].count(''), seconds=time.monotonic() - start,
                 peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    write_json(OUT / 'data.json', stats)
    print('Finished:', stats['files'], stats['seconds'])


def inputs():
    meta = json.loads((OUT / 'source.json').read_text())
    path = DATA / 'panel.json'
    check(meta['panel'] == digest(path), 'Panel mismatch')
    return json.loads(path.read_text())


def base(split):
    path = DATA / f'{split}-base.npz'
    h = json.loads((OUT / 'data.json').read_text())['files'][split]['sha']
    check(digest(path) == h, 'Slate mismatch')
    with np.load(path) as data:
        return dict(data)


if __name__ == '__main__':
    prepare()
