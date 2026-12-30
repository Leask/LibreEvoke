"""Read only the JP A+B training products for the privileged evidence screen."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_evidence import augment, decide, extra, FIELDS, rotate
from l2_groups import build
from l2_groups_run import cohort
from l2_merge_run import source
from l2_probe_run import BUDGET, read, SOURCE
import l2_screen as base


def prepare():
    db, sha, sizes, keep, doc, _, _ = source()
    rows, frozen = cohort(db, sizes, keep)
    check(sha == '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6'
          and build(db['grade'], rows)[2] == [636, 558, 34828, 34133], 'Training roster')
    path = base.ROSTER / 'data/jp.json'
    check(digest(path) == read(BUDGET / 'lock.json')['config']['rows']['jp']
          and digest(base.raw('products')) == base.SHA['products'], 'Raw source')
    roster = read(path)['rows']
    ids = [d for i, _, _ in rows for d, _ in roster[i][2]]
    check(len(set(ids)) == len(ids) == 7055, 'Repeated IDs')
    table = pq.read_table(base.raw('products'), columns=['product_id', 'product_title', *FIELDS],
                          filters=[('product_locale', '=', 'jp'), ('product_id', 'in', ids)], use_threads=False)
    lookup = {k: (title, fields) for k, title, *fields in zip(*table.to_pydict().values(), strict=True)}
    check(len(table) == len(ids) and set(lookup) == set(ids), 'Missing product')
    titles = [lookup[k][0][:500] for k in ids]
    check(titles == [db['docs'][i] for i in np.flatnonzero(~doc)], 'Shifted titles')
    words = [extra(t, lookup[k][1]) for k, t in zip(ids, titles, strict=True)]
    swapped = rotate(words, sizes[~keep])
    q = [db['qs'][i] for i, a, b in rows for _ in range(b - a)]
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as f:
        check(np.array_equal(f['length'][:1536], sizes)
              and np.array_equal(f['grade'][:len(doc)], db['grade']), 'Teacher alignment')
        old = {k: f[k][:len(doc)] for k in ('teacher', 'blank')}
    baseline = dict(Title=old['teacher'][~doc], Hybrid=frozen)
    n = int(sizes[:32].sum())
    prefix = ([x for i, x in enumerate(db['qs'][:32]) for _ in range(sizes[i])], db['docs'][:n],
              old['teacher'][:n])
    return rows, prefix, baseline, (q, titles, words, swapped, baseline['Title'], old['blank'][~doc]), db['grade'][~doc]


@torch.inference_mode()
def run(out):
    cfg = base.setup()
    rows, prefix, baseline, inputs, grade = prepare()
    sizes = np.array([b - a for _, a, b in rows])
    base.save(out / 'lock.json', dict(training=rows, config=cfg, teacher=digest(SOURCE / 'jp.npz'),
                                     stages=[32, 128, 398]))
    model, tok = base.reranker()
    torch.cuda.reset_peak_memory_stats()
    qs, titles, ref = prefix
    check(np.array_equal(base.score(model, tok, qs, titles), ref), 'Original teacher drift')
    print('Original teacher verified', len(ref), flush=True)

    def teacher(q, doc):
        return base.score(model, tok, q, doc)

    files, counts, prefixes = {}, [], []
    collect = {k: [] for k in ('Own', 'Swap', 'Blank')}
    start = 0
    for i in range(0, len(rows), 32):
        stop = min(len(rows), i + 32)
        end = start + int(sizes[i:stop].sum())
        values, info = augment(teacher, *(v[start:end] for v in inputs))
        count = dict(lists=stop, end=end, **info)
        counts.append(count)
        path = out / f'scores-{stop:04d}.npz'
        with path.open('xb') as stream:
            np.savez(stream, **values)
        files[path.name] = digest(path)
        for k in collect:
            collect[k].append(values[k])
        start = end
        print(stop, end, info['calls'], flush=True)
        if stop in (32, 128, 398):
            for file, sig in files.items():
                check(digest(out / file) == sig, 'Shard changed')
            full = {k: np.concatenate(v) for k, v in collect.items()}
            check(all(len(v) == end and np.isfinite(v).all() and np.std(v) > 0. for v in full.values()),
                  'Bad prefix')
            check(sum(c['different'] for c in counts) > 0, 'Empty contrast')
            prefixes.append(dict(lists=stop, count=end, verified=len(files)))
    check(end == 7055 and len(prefixes) == 3, 'Incomplete')
    return dict(**decide({**baseline, **full}, grade, sizes), files=files, counts=counts,
                prefixes=prefixes, code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU or name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
