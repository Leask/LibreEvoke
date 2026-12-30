"""Frozen Q64/D384 feature extraction; do not open any preferences here."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch

from l1_encode import bind, check, digest
from l11_metrics import lexical
from l12_witness import idle, load_model
from l13_data import GAINS
from l14_data import US, raw
from l15_slates import OUT, receipt
from l19_context import SPEC, WIDTH, encode

DATA = Path('data')
FILTERS = US[:1] + [('split', '=', 'train'), ('small_version', '=', 0)]
ALPHA = 0.001687081469


def units(name):
    panel = 'dev' if name == 'pilot' else name
    catalog = receipt('catalog')
    check(digest(Path(__file__).with_name('l122_catalog.py')) == catalog['code'], 'Source drift')
    path = DATA / (panel + '.json')
    check(digest(path) == catalog['files'][panel], 'Panel drift')
    items = json.loads(path.read_text())['units']
    if name == 'pilot':
        idx = np.random.default_rng(12202).choice(len(items), min(128, len(items)), replace=False)
        return [items[i] for i in sorted(idx)]
    return items


def views(items):
    questions, docs, index = [], [], []
    for u in items:
        common = list(range(len(docs), len(docs) + len(u['b'])))
        docs.extend(u['b'])
        for q, support in zip(u['q'], u['a'], strict=True):
            questions.append(q)
            private = list(range(len(docs), len(docs) + len(support)))
            docs.extend(support)
            index.append(common + [-1] * (8 - len(common)) + private + [-1] * (6 - len(private)))
    check(len(set(docs)) == len(docs) and len(set(questions)) == len(questions), 'Identity overlap')
    return questions, docs, np.array(index)


def labels(name, role):
    """Read only the requested role, never used during feature extraction."""
    check(role in ('a', 'b'), 'Role')
    qs, docs, index = views(units(name))
    ids = index[:, 8:] if role == 'a' else index[:, :8]
    chosen = [docs[i] for i in np.unique(ids) if i >= 0]
    table = pq.read_table(raw('examples'), columns=['query_id', 'product_id', 'esci_label'],
                          filters=FILTERS + [('query_id', 'in', qs), ('product_id', 'in', chosen)])
    by = {(q, p): GAINS[y] for q, p, y in zip(*table.to_pydict().values())}
    check(len(by) == len(table), 'Duplicate judgment')
    return np.array([[by[q, docs[i]] if i >= 0 else -1. for i in row] for q, row in zip(qs, ids)])


def metadata(items):
    qs, docs, index = views(items)
    table = pq.read_table(raw('examples'), columns=['query_id', 'query'],
                          filters=FILTERS + [('query_id', 'in', qs)])
    names = dict(zip(*table.to_pydict().values()))
    title = pq.read_table(raw('products'), columns=['product_id', 'product_title'],
                          filters=US[:1] + [('product_id', 'in', docs)])
    titles = dict(zip(*title.to_pydict().values()))
    return [names[q] for q in qs], [titles[p][:500] for p in docs], index


def gather(d, index, ids):
    rows = index.clip(min=0).ravel()
    cols = np.repeat(ids, index.shape[1], 0)
    out = np.empty(cols.shape, 'f')
    for i in range(0, len(rows), 1024):
        sl = slice(i, i + 1024)
        out[sl] = d[rows[sl, None], cols[sl]].toarray()
    return out.reshape(*index.shape, ids.shape[1]) * (index >= 0)[:, :, None]


def extract(qtext, titles, index):
    from l11_metrics import cut

    lq, ld = lexical(*[[dict(text=t) for t in side] for side in (qtext, titles)])
    qr = np.repeat(np.arange(len(qtext)), index.shape[1])
    lex = np.asarray(lq[qr].multiply(ld[index.clip(min=0).ravel()]).sum(1)).reshape(index.shape)
    idle()
    model, tok = load_model()
    proj = torch.from_numpy(np.random.default_rng(1901).standard_normal((768, 48)).astype('f')).cuda()
    queries = encode(qtext, 'query', model, tok, proj)
    check((np.diff(queries['ptr']) == 64).all(), 'Short query support')
    q = queries['values'].reshape(-1, 64).astype('f')
    ids = queries['ids'].reshape(-1, 64).astype(int)
    check((q > 0).all() and np.isfinite(q).all(), 'Query weights')
    docs = []
    order = np.argsort(list(map(len, titles)), kind='stable')
    prefix = model.settings['prompts']['document']
    with torch.inference_mode():
        for i in range(0, len(order), 16):
            rows = [prefix + titles[j] for j in order[i:i + 16]]
            data = tok(rows, padding=True, truncation=False, return_tensors='pt').to('cuda')
            check(data.input_ids.shape[1] <= 8192, 'Length')
            x = model(input_ids=data.input_ids, attention_mask=data.attention_mask,
                      task='document')['sentence_embedding'].float().cpu().numpy()
            docs.append(sparse.csr_matrix(x))
            if i % 4096 == 0:
                print('Document', i, len(order))
    d = cut(sparse.vstack(docs, format='csr')[np.argsort(order)], 384)
    d.data = d.data.astype('e').astype('f')
    check(np.isfinite(d.data).all() and (d.data >= 0.).all(), 'Document weights')
    x = gather(d, index, ids)
    ref = sparse.csr_matrix((q.ravel(), ids.ravel(), queries['ptr']), shape=(len(q), WIDTH))
    for i in range(0, len(qr), 4096):
        sl = slice(i, i + 4096)
        ix = index.ravel()[sl]
        prod = ref[qr[sl]].multiply(d[ix.clip(min=0)])
        scores = np.asarray(prod.sum(1)).ravel() * (ix >= 0)
        test = np.sum(q[qr[sl]] * x.reshape(-1, 64)[sl], axis=1)
        check(np.allclose(scores, test, atol=1.e-6), 'Projected replay drift')
    return dict(q=q, ids=ids, x=x, lex=lex * (index >= 0), valid=index >= 0,
                origins=queries['origins'].reshape(-1, 64),
                info=queries['info'].reshape(len(q), 64, -1),
                context=queries['context'][queries['origins']].reshape(len(q), 64, -1))


def load(name):
    r = receipt(name)
    path = DATA / (name + '-features.npz')
    check(r['catalog'] == digest(OUT / 'catalog.json') and r['features'] == digest(path), 'Feature drift')
    check(r['code'] == digest(Path(__file__)), 'Encoding code drift')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('panel', choices=['pilot', 'dev'])
    name = parser.parse_args().panel
    torch.set_num_threads(1)
    path = DATA / (name + '-features.npz')
    check(not path.exists() and not (OUT / (name + '.json')).exists(), 'Existing extraction')
    idle()
    start = time.monotonic()
    qtext, titles, index = metadata(units(name))
    features = extract(qtext, titles, index)
    np.savez_compressed(path, **features)
    result = dict(catalog=digest(OUT / 'catalog.json'), features=digest(path), alpha=ALPHA,
                  queries=len(qtext), documents=len(titles), code=digest(Path(__file__)),
                  model=SPEC['sha256'], seconds=time.monotonic() - start)
    bind(OUT / (name + '.json'), result)
    print(result)


if __name__ == '__main__':
    main()
