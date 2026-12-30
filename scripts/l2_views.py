"""L2.52a: pair legacy TRAIN evidence views and restore the NG67 background."""

from collections import Counter, defaultdict
from contextlib import chdir
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import INPUTS, MODELS, check, digest
from l11_metrics import cut
from l2_evidence_supply import NG67, components, norm, roster
from l2_fiqa import CACHE, bm25, compact, sha
from l2_fiqa_run import OLD, PINS, cos, matrix, parent, run, save

SUPPLY = '2b136e0c713002fe04e98dcae77b22c613479e53187607080cadf593bba33dcc'
SEED = 25201
COUNT = 233009


def ordered_pairs(qs, gold, text, comp, panel=256):
    """Use a single pair per connected component, no matter how many aliases."""
    grouped = defaultdict(list)
    source = {}
    for i, (row, c) in enumerate(zip(qs, comp, strict=True)):
        check(source.setdefault(c, row['subset']) == row['subset'], 'Cross-source')
        grouped[c].append(i)
    pairs, other = defaultdict(list), defaultdict(list)
    for c, rows in sorted(grouped.items()):
        first = {}
        eligible = []
        for i in rows:
            keys = {text[p] for p in gold[i]}
            if len(keys) == 1:
                j = first.setdefault(next(iter(keys)), i)
                if norm(qs[i]['query']) != norm(qs[j]['query']):
                    eligible.append((j, i))
        if eligible:
            pairs[source[c]].append(min(eligible))
        else:
            other[source[c]].append(c)
    ids, folds = [], []
    for domain in sorted(set(source.values())):
        for i, pair in enumerate(pairs[domain]):
            ids.extend(pair)
            folds.extend([i % 5] * 2)
    size = len(ids)
    for domain in sorted(set(source.values())):
        order = sorted(other[domain], key=lambda c: sha(f'{SEED}/{c}'))
        check(len(order) >= panel, 'Short panel')
        ids.extend(grouped[c][0] for c in order[:panel])
        folds.extend(i % 5 for i in range(panel))
    groups = [comp[i] for i in ids]
    check(len(set(ids)) == len(ids) and len(set(groups)) == len(ids) - size // 2, 'Repeated component')
    check(len(set(zip(groups, folds))) == len(set(groups)), 'Fold leakage')
    return dict(ids=ids, folds=folds, groups=groups, paired=size,
                sources=[qs[i]['subset'] for i in ids], gold=[gold[i] for i in ids])


def manifest():
    folder = OLD / 'input'
    path = folder / 'NG-0067/data/documents.jsonl'
    original = folder / 'documents.jsonl'
    check(digest(path) == NG67 and digest(original) == INPUTS[original.name], 'Corpus provenance')
    docs, patched = [], []
    with path.open() as src, original.open() as saved:
        for i, line in enumerate(src):
            row = json.loads(line)
            v = json.loads(next(saved))
            full = row['text']
            check(v['source'] == 'ng67' and row['key'] == v['source_id']
                  and sha(full) == v['original_text_sha256'] and full.startswith(v['text'])
                  and len(full) == v['source_characters'] and len(v['text']) == v['visible_characters'],
                  'NG67 original')
            if full != v['text']:
                patched.append(i)
            docs.append(full)
    check(len(docs) == COUNT and len(patched) == 14685, 'Restoration count')
    return docs, np.asarray(patched)


def documents(name, size, total):
    folder = OLD / 'run' / name / 'slideon'
    identity, receipt = CACHE[name]
    meta = folder / 'identity.json'
    end = folder / 'complete.json'
    check(digest(meta) == identity and digest(end) == receipt, 'Cache origin')
    info = json.loads(meta.read_text())
    check(info['model'] == MODELS['slideon'], 'Weights')
    if name == 'enc-v1':
        check(info['inputs'] == INPUTS and not info['locked_test'], 'Input origin')
    rows, offset = [], 0
    for part in json.loads(end.read_text())['document']:
        if offset < size:
            f = folder / part['file']
            check(f.name == f'document-{offset:06d}.npz' and digest(f) == part['sha256'], 'Shard')
            raw = sparse.load_npz(f)
            check(raw.shape == (part['rows'], 32768) and raw.nnz == part['nnz'], 'Layout')
            rows.append(compact(raw[:size - offset], 192))
        offset += part['rows']
    check(offset == total, 'Cache coverage')
    result = sparse.vstack(rows, format='csr')
    check(result.shape[0] == size, 'Short background')
    return result


def restore(patched):
    base = documents('enc-v1', COUNT, 290609)
    delta = documents('delta-v1', len(patched), 25698)
    take = np.arange(COUNT)
    take[patched] = COUNT + np.arange(len(patched))
    return sparse.vstack([base, delta], format='csr')[take]


def batch(model, tok, queries, witness):
    import torch

    states, native = [], []

    def trace(_, args, output):
        values, keys = output.topk(model.settings['token_k'], dim=-1)
        states.append((args[0].float().cpu().numpy(), keys.cpu().numpy(), values.float().cpu().numpy()))

    def record(_, args, output):
        native.append(output['sentence_embedding'].float().cpu().numpy())

    hooks = [model.head.register_forward_hook(trace), model.register_forward_hook(record)]
    try:
        base, owners, _ = witness.capture(model, tok, queries, 'query')
    finally:
        for hook in hooks:
            hook.remove()
    check(len(native) == 1, 'Query forward')
    v = compact(sparse.csr_matrix(native[0]), 128)
    check((cut(v, 64) != base).nnz == 0, 'Q64 drift')
    rep, keys, w = [np.concatenate(col) for col in zip(*states)]
    prompt = model.settings['prompts']['query']
    counts = tok([prompt + s for s in queries], return_length=True, truncation=False)['length']
    check(sum(counts) == len(keys) and rep.shape == (sum(counts), 768), 'Token layout')
    at, start = [], 0
    for i, n in enumerate(counts):
        sl = slice(start, start + n)
        selected = v.indices[v.indptr[i]:v.indptr[i + 1]]
        at.append(witness.winners(keys[sl], w[sl], selected))
        start += n
    index = sparse.csr_matrix((np.concatenate(at), v.indices, v.indptr), shape=v.shape)
    check((index.multiply(base.sign()) != owners).nnz == 0, 'Witness')
    return v, index, rep.astype(np.float16), counts


def encode(out, query, docs, patched, d, files):
    import torch
    import l12_witness as witness

    check(digest(Path(witness.__file__)) == PINS['l12_witness'], 'Model loader')
    witness.idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    with chdir(OLD / 'code'):
        model, tok = witness.load_model()
    check(model.settings['query_max_active_dims'] is None, 'Unexpected cap')
    tested = np.r_[np.setdiff1d(np.arange(COUNT), patched)[:8], patched[:8]]
    vectors, marks, tokens, lengths = [], [], [], []
    with torch.no_grad():
        probes = sparse.vstack([witness.capture(model, tok, [docs[i]], 'document')[0] for i in tested])
        replay = cos(cut(probes, 192), d[tested])
        check(replay >= .99, 'D192 replay')
        previous = None
        start = 0
        for n in (32, 256, len(query)):
            for i in range(start, n, 16):
                v, w, t, counts = batch(model, tok, query[i:min(i + 16, n)], witness)
                vectors.append(v)
                marks.append(w)
                tokens.append(t)
                lengths.extend(counts)
            q = sparse.vstack(vectors, format='csr')
            win = sparse.vstack(marks, format='csr')
            if previous is not None:
                check((q[:start] != previous[0]).nnz == (win[:start] != previous[1]).nnz == 0, 'Prefix')
            else:
                single = sparse.vstack([witness.capture(model, tok, [s], 'query')[0] for s in query[:8]])
                anchor = cos(cut(q[:8], 64), single)
                check(anchor >= .99, 'Q64 replay')
            print('Verified', n, q.nnz, flush=True)
            previous, start = (q, win), n
    path = out / 'tokens.npz'
    hidden = np.concatenate(tokens)
    check(np.isfinite(hidden).all() and sum(lengths) == len(hidden), 'Token data')
    with path.open('xb') as f:
        np.savez(f, offsets=np.r_[0, np.cumsum(lengths)], states=hidden)
    files[path.name] = digest(path)
    for name, x in [('q', q), ('win', win)]:
        files[name + '.npz'] = matrix(out / (name + '.npz'), x)
    return dict(d_cos=replay, q_cos=anchor, tokens=len(hidden), query_keys=q.nnz,
                expanded=int((np.diff(q.indptr) > 64).sum()), peak=torch.cuda.max_memory_allocated())


def experiment(out):
    _, supply = parent('e5101', SUPPLY)
    check(supply['summary']['pilot'] and supply['documents'] == NG67, 'Supply')
    qs, gold, text = roster()
    comp = components(qs, gold, text)
    roles = ordered_pairs(qs, gold, text, comp)
    pairs = roles['paired']
    domains = Counter(roles['sources'][:pairs])
    check(domains == dict(fever=1510, nq=196) and len(roles['ids']) == 2474, 'Cohort')
    files = {'roles.json': save(out / 'roles.json', roles)}
    query = [qs[i]['query'] for i in roles['ids']]
    docs, patched = manifest()
    print('Restoring', len(query), len(docs), len(patched), flush=True)
    d = restore(patched)
    files['d.npz'] = matrix(out / 'd.npz', d)
    control = encode(out, query, docs, patched, d, files)
    print('Encoding complete', control, flush=True)
    lq, ld = bm25(query, docs)
    for name, x in [('lq', lq), ('ld', ld)]:
        files[name + '.npz'] = matrix(out / (name + '.npz'), x)
    return dict(parent=SUPPLY, cache=CACHE, files=files, view_seed=SEED,
                summary=dict(pairs=pairs // 2, panel=len(query) - pairs, document_keys=d.nnz,
                             lexical_keys=ld.nnz, **control))


if __name__ == '__main__':
    run('L2.52a-paired-corpus', experiment, gpu=True)
