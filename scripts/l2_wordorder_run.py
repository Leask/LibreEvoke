"""L2.38: frozen US TRAIN teacher test. No tuning or upload."""

import fcntl
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow as pa
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
from l13_data import group
import l2_screen as base
from l2_supply_run import load, metadata, save
from l2_wordorder import SEED, assess, intervention, lexical

IDS = 'b68789131f8d9530bc7e656165e8b85514be70e80aa2bcbd087dffc19e52fc97'
GRADES = '4cafe750632e1cba506676710ee52b724150514012c73cb8d3f798aec4fb2159'
N = 2048


def parent(name, sha):
    folder = base.ROOT / 'results' / name
    check(not (folder / 'failure.json').exists(), 'Failed parent')
    check(json.loads((folder / 'done.json').read_text())['receipt'] == sha, 'Parent done')
    return folder, load(folder / 'receipt.json', sha)


def dataset():
    a, ai = parent('i3701', IDS)
    b, bi = parent('j3701', GRADES)
    check(bi['parent'] == IDS and bi['roster'] == ai['roster'], 'Join')
    rows = load(a / 'identities.json', ai['roster'])[1024:1024 + N]
    labels = load(b / 'grades.json', bi['grades'])[1024:1024 + N]
    check(len(rows) == len(labels) == N, 'Size')
    names = {q: key for q, key, _, _ in rows}
    pairs = {(q, p) for q, _, _, items in rows for p, _ in items}
    products = {p for _, p in pairs}
    cols = ['query_id', 'query', 'product_id', 'product_locale', 'split', 'small_version']
    query, titles = {}, {}
    for q, text, p, loc, split, small in metadata('examples', cols):
        if (q, p) in pairs:
            check((loc, split, small) == ('us', 'train', 0), 'Not US TRAIN')
            check(names[q] == group(text) and query.setdefault(q, text) == text, 'Query')
            pairs.remove((q, p))
    check(not pairs and len(query) == N, 'Missing question')
    for loc, p, t in metadata('products', ['product_locale', 'product_id', 'product_title']):
        if p in products:
            check(loc == 'us' and p not in titles and t, 'Product')
            titles[p] = t[:500]
    qs = [query[q] for q, _, _, _ in rows]
    docs = [titles[p] for _, _, _, items in rows for p, _ in items]
    sizes = np.array([len(items) for _, _, _, items in rows])
    check(len(docs) == len(products) and np.array_equal(sizes, list(map(len, labels))), 'Alignment')
    g = np.array(['ICSE'.index(c) for s in labels for c in s])
    check(sum(len(set(s)) > 1 for s in labels) == bi['summary']['groups']['2048']['strict_lists'], 'Count')
    return qs, intervention(qs), docs, sizes, g


def block(name, model, tok, qs, rev, docs, sizes):
    values = {}
    if name == 'teacher':
        for k, queries in [('teacher', qs), ('teacher_rev', rev), ('blank', [''] * len(qs))]:
            expanded = [q for q, n in zip(queries, sizes, strict=True) for _ in range(n)]
            values[k] = base.score(model, tok, expanded, docs)
        return values
    d = base.encode(model, tok, docs, 'document')
    compact = cut(d, 384)
    for suffix, x in [('', qs), ('_rev', rev)]:
        q = base.encode(model, tok, x, 'query')
        values[name + '_native' + suffix], _ = base.describe(q, d, sizes)
        values[name + suffix], _ = base.describe(cut(q, 64), compact, sizes)
        values[name + '_q' + suffix] = cut(q, 64)
    values[name + '_d'] = compact
    return values


def evaluate(out, dataset, blocks, n):
    qs, rev, docs, sizes, grades = dataset
    sizes = sizes[:n]
    count = int(sizes.sum())
    scores, costs = {}, {}
    for key in blocks[0]:
        pieces = [b[key] for b in blocks]
        if not sparse.issparse(pieces[0]):
            scores[key] = np.concatenate(pieces)
            check(len(scores[key]) == count and np.isfinite(scores[key]).all(), 'Score')
    for k in ('english', 'multi'):
        d = sparse.vstack([b[k + '_d'] for b in blocks], format='csr')
        for suffix in ('', '_rev'):
            q = sparse.vstack([b[k + '_q' + suffix] for b in blocks], format='csr')
            z, work = base.describe(q, d, sizes)
            check(np.array_equal(z, scores[k + suffix]), 'Reconstructed compact score')
            costs[k + suffix] = work
    grade = grades[:count]
    path = out / f'{n}.npz'
    with path.open('xb') as f:
        np.savez(f, **scores, grade=grade, sizes=sizes)
    return scores, costs, digest(path)


def replay(out, fingerprints, scores, sizes, grades):
    for n, sha in fingerprints.items():
        path = out / f'{n}.npz'
        check(digest(path) == sha, 'Prefix SHA')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(sizes[:n], z['sizes']), 'Prefix length')
            count = int(sizes[:n].sum())
            check(np.array_equal(grades[:count], z['grade']), 'Prefix grades')
            for key in scores:
                check(np.array_equal(z[key], scores[key][:count]), 'Prefix score')


@torch.no_grad()
def experiment(out):
    ds = dataset()
    qs, rev, docs, sizes, grades = ds
    same = np.array([q == r for q, r in zip(qs, rev, strict=True)])
    scores_lex = lexical(qs, docs, sizes)
    check(np.array_equal(scores_lex, lexical(rev, docs, sizes)), 'Lexical drift')
    blocks, saved = [], {}
    for n in base.STAGES:
        start = len(blocks)
        blocks.extend({} for _ in range(n // 32 - start))
        for name, loader in [('english', base.english), ('multi', base.multilingual),
                             ('teacher', base.reranker)]:
            model, tok = loader()
            for j in range(start, len(blocks)):
                s = slice(j * 32, (j + 1) * 32)
                a = int(sizes[:s.start].sum())
                b = a + int(sizes[s].sum())
                blocks[j].update(block(name, model, tok, qs[s], rev[s], docs[a:b], sizes[s]))
                blocks[j]['lexical'] = scores_lex[a:b]
                if j == start or (j + 1) % 8 == 0:
                    print('TRAIN', n, name, (j + 1) * 32, flush=True)
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
        scores, work, sha = evaluate(out, ds, blocks, n)
        saved[n] = sha
        replay(out, saved, scores, sizes, grades)
    check(n == N, 'End of screen')
    return dict(**assess(scores, grades, sizes, same), costs=work, panels=saved,
                titles=len(docs), queries=n)


def main():
    run, = sys.argv[1:]
    check(run == base.CODE.name and run.isalnum(), 'Name')
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU')
    with (base.ROOT / 'gpu0.lock').open('r') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / run
        out.mkdir()
        start = time.monotonic()
        try:
            pa.set_cpu_count(1)
            pa.set_io_thread_count(1)
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.manual_seed(SEED)
            torch.cuda.reset_peak_memory_stats()
            code = {p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()}
            deps = {k: digest(Path(m.__file__)) for k, m in list(sys.modules.items())
                    if k.startswith('l1') and getattr(m, '__file__', None)}
            meta = dict(stage='L2.38a', run=run, seed=SEED, code=code, deps=deps,
                        ids=IDS, grades=GRADES, gpu=torch.cuda.get_device_name(0),
                        torch=torch.__version__, transformers=base.hf.__version__,
                        teacher=base.ce.REV, english=base.MODELS['slideon']['revision'], multi=base.MULTI)
            meta['lock'] = save(out / 'lock.json', meta)
            results = experiment(out)
            receipt = dict(**meta, **results, seconds=time.monotonic() - start,
                           peak_bytes=torch.cuda.max_memory_allocated())
            sha = save(out / 'receipt.json', receipt)
            save(out / 'done.json', dict(receipt=sha))
            print(sha, results['summary'])
        except BaseException:
            save(out / 'failure.json', dict(traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
