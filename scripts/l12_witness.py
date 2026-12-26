"""L1.2: retain token witnesses beside, not inside, frozen SlideOn postings."""

import argparse
import contextlib
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import sparse

from l1_encode import MODELS, bind, check, digest, write_json
from l11_metrics import BUDGET, cut, load_vectors, unit

OLD = Path('../text-v1')
DATA = Path('data')
HASHES = {
    'label': 'c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef',
    'product': 'd993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6',
    'query': '63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95',
    'panel': '1e6ce907845bd1285701bb2cc7667f63285333586d0aa28eb15bc3ba5fb818cf',
    'fresh': 'd85423d84f1b2cdf19d608bfa4d2b75122c0ec5b5bcae74d88b5188b6c57f699',
}


def idle():
    status = subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True)
    used, util = map(int, status.strip().split(','))
    check(used < 256 and util < 6, 'GPU busy')


def wands():
    def rows(name):
        with (DATA / (name + '.csv')).open(newline='', encoding='utf-8') as f:
            yield from csv.DictReader(f, delimiter='\t')

    products = {}
    for row in rows('product'):
        key = row['product_id']
        check(key not in products and row['product_name'] is not None, key)
        products[key] = (row['product_name'] + ' ' + row['category hierarchy']).strip()
    ids = {key: i for i, key in enumerate(products)}
    queries = {}
    for row in rows('query'):
        key = row['query_id']
        check(key not in queries, key)
        queries[key] = dict(text=row['query'], domain='wands', id=key, grades={})
    for row in rows('label'):
        y = queries[row['query_id']]['grades']
        j = ids[row['product_id']]
        y.setdefault(j, set()).add({'Exact': 3, 'Partial': 1, 'Irrelevant': 0}[row['label']])
    conflicts = 0
    for q in queries.values():
        votes = q['grades']
        conflicts += sum(len(v) > 1 for v in votes.values())
        q['grades'] = {j: next(iter(v)) for j, v in votes.items() if len(v) == 1}
    print('WANDS products, queries, disputed pairs', len(ids), len(queries), conflicts)
    return dict(query=list(queries.values()),
                document=[dict(id=k, text=v) for k, v in products.items()])


def source(name):
    if name == 'wands':
        for k in ('product', 'query', 'label'):
            check(digest(DATA / (k + '.csv')) == HASHES[k], k)
        return wands()
    path = OLD / 'data' / (name + '.json')
    check(digest(path) == HASHES[name], name)
    return json.loads(path.read_text())


def load_model():
    from transformers import AutoTokenizer
    from l11_encode import verify

    spec = MODELS['slideon']
    folder = (Path('../models') / spec['name'] / spec['revision']).resolve()
    verify(folder, dict(files={**spec['blobs'], 'model.safetensors': spec['sha256']}))
    module = 'modeling_slideon'
    loader = importlib.util.spec_from_file_location(module, folder / (module + '.py'))
    lib = importlib.util.module_from_spec(loader)
    sys.modules[module] = lib
    loader.loader.exec_module(lib)
    model, info = lib.SlideOnModel.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True,
        attn_implementation='sdpa', dtype='auto', output_loading_info=True,
    )
    check(not any(info.values()), repr(info))
    return model.eval().to('cuda'), AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False)


def winners(ids, values, kept):
    """Use one-based valid-token ordinals so missing sparse entries stay zero."""
    atoms, inverse = np.unique(ids.ravel(), return_inverse=True)
    maximum = np.full(len(atoms), -np.inf)
    np.maximum.at(maximum, inverse, values.ravel())
    at = np.flatnonzero(values.ravel() == maximum[inverse])
    pos = np.full(len(atoms), 65535, np.int64)
    np.minimum.at(pos, inverse[at], 1 + at // ids.shape[1])
    take = np.searchsorted(atoms, kept)
    check((take < len(atoms)).all() and np.array_equal(atoms[take], kept)
          and (maximum[take] > 0).all() and (pos[take] < 65535).all(), 'Missing winner')
    return pos[take].astype(np.uint16)


def capture(model, token, rows, role):
    import torch

    chunks = []

    def hook(_, inputs, output):
        values, ids = output.topk(model.settings['token_k'], dim=-1)
        chunks.append((inputs[0], ids, values))

    batch = token([model.settings['prompts'][role] + s for s in rows],
                  padding=True, truncation=False, return_tensors='pt').to('cuda')
    mask = batch.attention_mask.bool()
    if role == 'document' and model.config.skip_token_ids:
        skip = torch.tensor(model.config.skip_token_ids, device='cuda')
        mask = mask & ~torch.isin(batch.input_ids, skip)
    handle = model.head.register_forward_hook(hook)
    try:
        rep = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                    task=role)['sentence_embedding'].float().cpu().numpy()
    finally:
        handle.remove()
    lengths = mask.sum(1).cpu().numpy()
    vectors, ids, weights = [torch.cat(col).cpu().numpy() for col in
                              zip(*[(x.float(), i, y.float()) for x, i, y in chunks])]
    check(sum(lengths) == len(ids) and min(lengths) > 0, 'Head mask')
    rep = cut(sparse.csr_matrix(rep), BUDGET[role == 'document'])
    check(np.isfinite(rep.data).all() and (np.diff(rep.indptr) > 0).all(), 'Bad vector')
    aligned, pooled = [], []
    end = 0
    for row, length in enumerate(lengths):
        start, end = end, end + length
        kept = rep.indices[rep.indptr[row]:rep.indptr[row + 1]]
        aligned.append(winners(ids[start:end], weights[start:end], kept))
        pooled.append(vectors[start:end].mean(0))
    return rep, sparse.csr_matrix((np.concatenate(aligned), rep.indices, rep.indptr),
                                  shape=rep.shape), unit(np.stack(pooled)).astype('f2')


def encode(name, db, model, token):
    import torch

    out = DATA / name
    out.mkdir(exist_ok=True)
    bind(out / 'sources.json', dict(inputs=HASHES, script=digest(Path(__file__)),
                                    weights=MODELS['slideon']['sha256']))
    report = {}
    for role in ('query', 'document'):
        start = time.perf_counter()
        texts = [row['text'] for row in db[role]]
        parts = []
        for chunk in range(0, len(texts), 512):
            group = texts[chunk:chunk + 512]
            order = np.argsort(list(map(len, group)), kind='stable')
            invert = np.argsort(order)
            rows = [capture(model, token, [group[i] for i in order[t:t + 16]], role)
                    for t in range(0, len(group), 16)]
            parts.append([(np.vstack(v) if i == 2 else sparse.vstack(v))[invert]
                          for i, v in enumerate(zip(*rows))])
            if chunk % 4096 == 0:
                print(name, role, chunk, round(time.perf_counter() - start, 2))
        x, w, m = [(np.vstack(v) if i == 2 else sparse.vstack(v))
                   for i, v in enumerate(zip(*parts))]
        if name != 'wands':
            with contextlib.chdir(OLD):
                ref = load_vectors(DATA / (name + '.json'), 'slideon', role, len(texts))
            check((ref != x).nnz == 0, 'Not identical to L1.1')
        check(np.array_equal(x.indices, w.indices)
              and np.array_equal(x.indptr, w.indptr), 'Witness alignment')
        path = out / (role + '.npz')
        np.savez(path, values=x.data, indices=x.indices, ptr=x.indptr, shape=x.shape,
                 winners=w.data, means=m)
        report[role] = dict(rows=len(texts), nnz=x.nnz, width=m.shape[1],
                            equal_to_previous=name != 'wands', digest=digest(path),
                            seconds=time.perf_counter() - start,
                            peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        print(name, role, report[role])
    write_json(Path('results') / ('encode-' + name + '.json'), report)


if __name__ == '__main__':
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=['panel', 'fresh', 'wands'])
    names = parser.parse_args().panels
    idle()
    with torch.inference_mode():
        encoder, tokenizer = load_model()
        for name in names:
            encode(name, source(name), encoder, tokenizer)
