"""L2.2a: deterministic replay of frozen compact codes and FIT budget match."""

import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
from l2_budget import calibrate, cost, gates, identities, lexical, match, report
from l2_metrics import describe
import l2_screen as base

PARENT = '935acf3b8574e936ef8c24ec8b229fad2f584cb0d6d157c63b79b7277e6bd666'
SOURCE = base.ROOT / 'results/r3'
FIT, N = 1536, 2048


def prepare(out):
    receipt = SOURCE / str(N) / 'receipt.json'
    check(digest(receipt) == PARENT, 'Parent receipt')
    parent = json.loads(receipt.read_text())
    done = json.loads((SOURCE / 'done.json').read_text())
    check(parent['passed'] and done['end'] == N and
          digest(SOURCE / 'lock.json') == parent['lock'], 'Incomplete parent')
    old = json.loads((SOURCE / 'lock.json').read_text())
    setup = base.setup()
    for k, v in old.items():
        if k == 'code':
            for path, sha in v.items():
                if path.endswith('.py') and not path.startswith('test_'):
                    check(setup[k][path] == sha, path)
        else:
            check(setup[k] == v, k)
    panels, refs, keys = {}, {}, {}
    for loc in base.MARKETS:
        info = parent['markets'][loc]
        check(info['teacher_candidate'] == (loc == 'jp'), 'Teacher branch')
        path = receipt.parent / (loc + '.npz')
        check(digest(path) == info['sha'], 'Scores')
        with np.load(path, allow_pickle=False) as data:
            refs[loc] = dict(data)
        panels[loc] = base.panel(loc, N, setup)
        qs, _, sizes, y = panels[loc]
        rows = json.loads((base.ROSTER / 'data' / (loc + '.json')).read_text())['rows']
        keys[loc] = qs, rows[:N]
        check(np.array_equal(sizes, refs[loc]['length'])
              and np.array_equal(y, refs[loc]['grade']), 'Label order')
    base.save(out / 'lock.json', dict(config=setup, parent=PARENT, fit=FIT, n=N,
                                      roles=identities(keys, FIT)))
    return panels, refs


@torch.inference_mode()
def replay(out, panels, refs, start):
    paths = {}
    for name, loader in [('english', base.english), ('multi', base.multilingual)]:
        model, tok = loader()
        for loc, (qs, docs, size, _) in panels.items():
            offset = 0
            queries, titles = [], []
            for i in range(0, N, 32):
                length = size[i:i + 32]
                end = offset + int(length.sum())
                q = cut(base.encode(model, tok, qs[i:i + 32], 'query'), 64)
                d = cut(base.encode(model, tok, docs[offset:end], 'document'), 384)
                dot, _ = describe(q, d, length)
                check(np.array_equal(dot, refs[loc][name][offset:end]),
                      f'Frozen replay: {name} {loc} {i}')
                queries.append(q)
                titles.append(d)
                offset = end
                if i == 0 or (i + 32) % 256 == 0:
                    print(name, loc, i + 32, end, round(time.monotonic() - start, 1))
            for role, buffers in [('q', queries), ('d', titles)]:
                path = out / f'{loc}-{name}-{role}.npz'
                with path.open('xb') as f:
                    sparse.save_npz(f, sparse.vstack(buffers, format='csr'), compressed=False)
                paths[path.name] = digest(path)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    base.save(out / 'codes.json', paths)


def analyze(out, loc, panel, ref):
    qs, docs, size, y = panel
    end = int(size[:FIT].sum())
    codes = {}
    for name in ('english', 'multi'):
        q, d = [sparse.load_npz(out / f'{loc}-{name}-{r}.npz') for r in ('q', 'd')]
        codes[name] = q, d
    q, d = codes['english']
    ceiling = cost(q[:FIT], d[:end])
    q, d = codes['multi']
    cap, violation = match(q[:FIT], d[:end], ceiling)
    codes['matched'] = q, cut(d, cap)
    lex = lexical(qs, docs, size, FIT, loc)
    dot, _ = describe(*codes['matched'], size)
    calibration = calibrate(dict(english=ref['english'][:end],
                                 matched=dot[:end], lexical=lex[:end]),
                            y[:end], size[:FIT])
    channel = out / (loc + '-lexical.npy')
    with channel.open('xb') as f:
        np.save(f, lex, allow_pickle=False)
    result = dict(cap=cap, violation=violation, lexical=digest(channel),
                  calibration=calibration)
    for tag, a, b in [('fit', slice(0, FIT), slice(0, end)),
                      ('dev', slice(FIT, N), slice(end, None))]:
        views = {k: (q[a], d[b]) for k, (q, d) in codes.items()}
        scores = dict(lexical=lex[b], teacher=ref['teacher'][b])
        result[tag] = report(scores, views, y[b], size[a], calibration)
    check(max(result['fit']['ratio']) <= 1., 'Cost match')
    result['gates'] = gates(loc, result['fit'], result['dev'])
    result['pilot'] = all(result['gates'].values())
    print(loc, cap, result['gates'], result['dev']['ratio'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    check(args.run.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0',
          'Run ID or GPU')
    guard = (base.ROOT / 'gpu0.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = base.ROOT / 'results' / args.run
    out.mkdir()
    start = time.monotonic()
    try:
        idle()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        panels, refs = prepare(out)
        replay(out, panels, refs, start)
        markets = {k: analyze(out, k, panels[k], refs[k]) for k in base.MARKETS}
        base.save(out / 'receipt.json', dict(
            markets=markets, elapsed=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            lock=digest(out / 'lock.json'), codes=digest(out / 'codes.json')))
        base.save(out / 'done.json', dict(status='diagnostic',
                                          receipt=digest(out / 'receipt.json')))
    except BaseException:
        base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
