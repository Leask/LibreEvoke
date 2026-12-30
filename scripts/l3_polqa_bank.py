"""Single-pass, fixed-source frozen mSlideOn packet for PolQA TRAIN."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from l3_polqa import account, census, enough, fetch, options, rows
from l3_supply import require


PIN = 'fe14ca7160b99311af4b574bcf57eadab4b4e1eeacb48e62f81ea6749ebc1059'
SIZES = {'query': 280, 'document': 2988}


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def frame():
    buf = fetch()
    require(digest(census(buf)) == PIN, 'Source census')
    _, slates, roots = account(rows(buf))
    counts = Counter(roots.values())
    groups = {q: [s for s in 'NZ' if enough(options(slate, True), s)]
              for q, slate in slates.items() if counts[roots[q]] == 1}
    selected = {q for q, used in groups.items() if used}
    qids = sorted(selected, key=lambda x: sha256(f'L322/q/{x}'.encode()).digest())
    owner = {pid: i for i, q in enumerate(qids) for pid, _, _ in slates[q]}
    pids = sorted(owner, key=lambda x: sha256(f'L322/d/{x}'.encode()).digest())
    require(len(qids) == 280 and len(owner) == 2988 == sum(len(slates[q]) for q in qids)
            and Counter(s for q in qids for s in groups[q]) == {'N': 142, 'Z': 204}, 'Frame')
    col = {pid: j for j, pid in enumerate(pids)}
    qs, docs, changed = {}, {}, set()
    for q, text, pid, wiki, original, *unused in rows(buf):
        if q in selected:
            qs[q] = text
        if pid in owner:
            docs[pid] = wiki
            if wiki != original:
                changed.add(pid)
    docs_q = [owner[p] for p in pids]
    layout = [[(col[p], p.partition('-')[0], s, g) for p, s, g in slates[q]]
              for q in qids]
    texts = dict(query=[qs[q] for q in qids], document=[docs[p] for p in pids])
    scope = dict(census=PIN, order=digest([qids, pids, layout, texts]),
                 mismatch=len(changed), sizes=SIZES)
    return texts, layout, docs_q, scope


def inputs(tok, texts, owners, role):
    from l3_visibility import CONTENT, payload, raw_inputs, witness

    items, seen, sizes = [], {}, []
    for j in range(0, len(texts), 8):
        block = texts[j:j + 8]
        ids = raw_inputs(tok, block)
        require(all(ids), 'Empty input')
        witness(tok, block, role, ids)
        for tokens in ids:
            i = len(items)
            code = payload(tokens, role)
            require(seen.setdefault(code, owners[i]) == owners[i], 'Cross-question alias')
            items.append(code)
            sizes.append(len(tokens))
    return items, dict(total=len(items), aliases=len(items) - len(seen),
                       max_tokens=max(sizes), truncated=sum(x > CONTENT for x in sizes),
                       tokens=sum(min(x, CONTENT) for x in sizes),
                       inputs=sha256(b''.join(sha256(x).digest() for x in items)).hexdigest())


def validate(keys, weights, role, n):
    width = 64 if role == 'query' else 192
    require(keys.shape == weights.shape == (n, width)
            and keys.dtype == np.int32 and weights.dtype == np.float32
            and np.min(keys) >= 0 and np.max(keys) < 32768
            and np.all(np.diff(keys, axis=1) > 0)
            and np.isfinite(weights).all() and weights.min() >= 0
            and weights.max(1).min() > 0
            and np.array_equal(weights, weights.astype('f2')), 'Code contract')


def hashes(keys, weights):
    return [sha256(a.tobytes()).hexdigest() for a in (keys, weights)]


def limits(start, bound):
    elapsed = time.monotonic() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        peak *= 1024
    require(peak < 6 * 2 ** 30 and elapsed < bound, 'Resource cap')
    return dict(seconds=elapsed, peak=peak)


def generate(model, basis, items, role, start):
    from l3_train_features import batch

    k, w, stages = [], [], {}
    for pos in range(0, len(items), 8):
        window = items[pos:pos + 8]
        x = batch(model, role, window, basis)
        validate(x['keys'], x['weights'], role, len(window))
        k.append(x['keys'])
        w.append(x['weights'])
        n = pos + len(window)
        info = limits(start, 2400)
        if n in (32, 256, len(items)):
            stages[str(n)] = dict(pins=hashes(np.concatenate(k), np.concatenate(w)), **info)
        if str(n) in stages or n % 512 == 0:
            print(role, n, round(info['seconds'], 2), info['peak'], flush=True)
    keys, weights = np.concatenate(k), np.concatenate(w)
    validate(keys, weights, role, len(items))
    for count, record in stages.items():
        require(record['pins'] == hashes(keys[:int(count)], weights[:int(count)]), 'Prefix')
    return keys, weights, stages


def file_sha(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def main(folder, source, path):
    from importlib.metadata import version
    import torch
    from l3_coupled_probe import MULTI, SOURCE
    from l3_query_origin import load

    start = time.monotonic()
    require(path.is_absolute() and path.resolve() == path
            and not os.path.lexists(path) and path.parent.stat().st_mode & 0o077 == 0,
            'New private packet')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(32201)
    versions = {pkg: version(pkg) for pkg in ('torch', 'tokenizers', 'transformers', 'numpy')}
    require(versions['torch'] == '2.9.1' and versions['transformers'] == '5.11.0'
            and versions['tokenizers'] == '0.22.2', 'Runtime')
    texts, _, doc_owner, scope = frame()
    model, tok = load(folder, source)
    witness, arrays, counts, windows = {}, {}, {}, {}
    for role in texts:
        owner = list(range(len(texts[role]))) if role == 'query' else doc_owner
        windows[role], witness[role] = inputs(tok, texts[role], owner, role)
    print('verified', json.dumps(witness, sort_keys=True), flush=True)
    with torch.inference_mode():
        lift = model.head.W_enc.T @ model.head.lift.weight
        basis = torch.nn.functional.normalize(lift, dim=1)
        for role in texts:
            k, w, counts[role] = generate(model, basis, windows[role], role, start)
            arrays[role + '_k'] = k
            arrays[role + '_w'] = w
    with path.open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    with np.load(path, allow_pickle=False) as packet:
        require(set(packet.files) == set(arrays)
                and all(np.array_equal(packet[key], v) for key, v in arrays.items()), 'Replay')
    return dict(scope=scope, witness=witness, stages=counts, versions=versions,
                model=MULTI, source=SOURCE, packet=file_sha(path), size=path.stat().st_size,
                **limits(start, 2400))


if __name__ == '__main__':
    print(json.dumps(main(*map(Path, sys.argv[1:])), sort_keys=True, allow_nan=False))
