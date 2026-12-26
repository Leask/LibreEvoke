"""Frozen SlideOn extraction: keep the token behind each retained posting."""

from contextlib import chdir
import csv
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

from l1_encode import MODELS, bind, check, digest
from l11_metrics import cut
from l12_witness import HASHES, idle, load_model
from l14_data import inputs
from l15_slates import DATA, LEGACY, OLD, OUT, receipt

SPEC = MODELS['slideon']
WIDTH = 32768
CHUNK = 2048


def group_features(x, owners, values, indices):
    """Match token-level peaks to retained atom IDs without mixing rows."""
    keys = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr)) * WIDTH + x.indices
    found = owners[:, None] * WIDTH + indices.astype('int64')
    loc = np.searchsorted(keys, found)
    pick = (loc < len(keys)) & (keys[loc.clip(max=len(keys) - 1)] == found) & (values > 0)
    ids, vals, pos = loc[pick], values[pick], np.where(pick)[0]
    peaks = np.zeros(len(keys), dtype='f')
    np.maximum.at(peaks, ids, vals)
    check((peaks > 0.).all(), 'Missing origin')
    first = np.full(len(keys), len(owners), dtype='int32')
    ties = vals == peaks[ids]
    np.minimum.at(first, ids[ties], pos[ties])
    mass = np.bincount(ids, vals)
    near = np.bincount(ids, vals * (abs(pos - first[ids]) <= 2))
    offsets = np.r_[0, np.bincount(owners, minlength=x.shape[0]).cumsum()]
    lengths = np.diff(offsets)[owners[first]]
    relative = (first - offsets[owners[first]]) / np.maximum(1, lengths - 1)
    stats = np.column_stack([peaks / mass, near / mass, np.log1p(np.bincount(ids)), relative])
    return first, stats.astype('e')


def neighborhood(hidden, owners):
    """Ordered left/right context; no padding or cross-document neighbors."""
    left, right = np.zeros_like(hidden), np.zeros_like(hidden)
    for k in (1, 2):
        same = (owners[k:] == owners[:-k])[:, None]
        left[k:] += hidden[:-k] * same / k
        right[:-k] += hidden[k:] * same / k
    return np.column_stack([hidden, right - left]).astype('e')


@torch.inference_mode()
def batch(texts, role, model, tok, projection):
    prefix = model.settings['prompts'][role]
    data = tok([prefix + s for s in texts], padding=True, truncation=False,
               return_tensors='pt').to('cuda')
    check(data.input_ids.shape[1] <= 8192, 'Length')
    capture = []

    def remember(_, args, output):
        v, k = output.topk(model.settings['token_k'], dim=-1)
        with torch.autocast('cuda', enabled=False):
            capture.append((args[0].float() @ projection, v.float(), k.int()))

    hook = model.head.register_forward_hook(remember)
    try:
        dense = model(input_ids=data.input_ids, attention_mask=data.attention_mask,
                      task=role)['sentence_embedding']
    finally:
        hook.remove()
    mask = data.attention_mask.bool()
    if role == 'document' and model.config.skip_token_ids:
        mask &= ~torch.isin(data.input_ids, torch.tensor(model.config.skip_token_ids, device='cuda'))
    owners = torch.where(mask)[0].cpu().numpy()
    vectors, values, indices = [torch.cat(parts).cpu().numpy() for parts in zip(*capture)]
    check(len(owners) == len(vectors), 'Mask')
    x = cut(sparse.csr_matrix(dense.float().cpu().numpy()), 64 if role == 'query' else 384)
    origins, stats = group_features(x, owners, values, indices)
    return x, origins, stats, neighborhood(vectors, owners)


def encode(rows, role, model, tok, projection):
    order = np.argsort(list(map(len, rows)), kind='stable')
    matrices, origin, info, contexts = [], [], [], []
    offset = 0
    for a in range(0, len(rows), 16):
        x, first, stats, hidden = batch([rows[i] for i in order[a:a + 16]], role,
                                        model, tok, projection)
        matrices.append(x)
        contexts.append(hidden)
        info.append(stats)
        origin.append(first + offset)
        offset += len(hidden)
    x = sparse.vstack(matrices, format='csr')
    pos = x.copy()
    pos.data = np.arange(x.nnz)
    rev = np.argsort(order)
    take = pos[rev].data
    x = x[rev]
    return dict(ptr=x.indptr, ids=x.indices.astype('uint16'), values=x.data.astype('e'),
                origins=np.concatenate(origin)[take], info=np.concatenate(info)[take],
                context=np.vstack(contexts))


def corpus(name):
    if name == 'esci':
        with chdir(OLD):
            db = inputs()
            return db['q'], db['d']
    check(name == 'wands', name)

    def rows(key):
        path = LEGACY / DATA / (key + '.csv')
        check(digest(path) == HASHES[key], key)
        with path.open(newline='', encoding='utf-8') as f:
            yield from csv.DictReader(f, delimiter='\t')

    queries = [r['query'] for r in rows('query')]
    docs = [(r['product_name'] + ' ' + r['category hierarchy']).strip() for r in rows('product')]
    return queries, docs


def prepare():
    idle()
    torch.set_num_threads(1)
    model, tok = load_model()
    check(model.settings['token_k'] == 32, 'Token support')
    proj = np.random.default_rng(1901).standard_normal((768, 48)).astype('f')
    projection = torch.from_numpy(proj).cuda()
    for name in ('esci', 'wands'):
        start = time.monotonic()
        files = {}
        for role, texts in zip(('query', 'document'), corpus(name), strict=True):
            for a in range(0, len(texts), CHUNK):
                tag = f'{name}-{role}-{a:06}'
                path = DATA / (tag + '.npz')
                meta = OUT / (tag + '.json')
                if meta.exists():
                    rec = receipt(tag)
                    check(rec['sha'] == digest(path) and rec['code'] == digest(Path(__file__)),
                          'Unbound shard')
                else:
                    check(not path.exists(), 'Unbound file')
                    rows = texts[a:a + CHUNK]
                    d = encode(rows, role, model, tok, projection)
                    same = None
                    if name == 'esci':
                        key = f'{role}-{a:06}.npz'
                        with chdir(OLD):
                            check(digest(DATA / key) == receipt('data')['parts'][key], 'Source')
                            old = sparse.load_npz(DATA / key)
                        same = (np.array_equal(old.indices, d['ids']) and
                                np.array_equal(old.indptr, d['ptr']) and
                                np.array_equal(old.data, d['values']))
                    np.savez(path, **d)
                    rec = dict(sha=digest(path), n=len(rows), postings=len(d['ids']),
                               equal=same, code=digest(Path(__file__)))
                    bind(meta, rec)
                files[path.name] = rec
                if a % 16384 == 0:
                    print(name, role, a, rec['equal'], round(time.monotonic() - start, 1))
        bind(OUT / (name + '.json'), dict(files=files, model=SPEC['sha256'],
                                          seconds=time.monotonic() - start,
                                          peak_mib=torch.cuda.max_memory_allocated() / 2**20))


if __name__ == '__main__':
    prepare()
