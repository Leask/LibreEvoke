"""L2.88c: frozen full-corpus WeMM vs sparse controls, CPU only."""

import json
import os
import resource
import time

import numpy as np

from l1_encode import check, digest
from l2_dense_capture import GIB, STAGE as CAPTURE, resources, windows
from l2_dense_inventory import BAND
from l2_fiqa_run import CODE, ROOT, parent, save
from l2_guard_eval import FIELDS, FINGERPRINT
from l2_projection_budget import KEYS, interval, outcome
from l2_projection_link import SOURCE as ARCHIVE
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint
from l2_projection_teacher import EXPAND, original, vectors
from l2_reference_input import ENCODER, LEXICAL, M, N, SEED, SLICE, controls, gold, index_for, queries
from l2_reference_metrics import centered, coefficient, signed
from l2_reference_wait import CAPTURE_PACKAGE, CAPTURE_RUN, LOCK, package, verify_prefix
from l2_teacher_panel import SOURCE, chunk

STAGE = 'L2.88c-full-reference'
ARMS = ('Token', 'Band', 'WeMM_BM25', 'WeMM', 'Hybrid', 'Lexical', 'Semantic')


def headroom(minimum=8):
    check(min(resources(ROOT)) >= minimum * GIB, 'Insufficient CPU headroom')


def lineage():
    path = ROOT / 'results' / CAPTURE_RUN
    pin = digest(path / 'receipt.json')
    root, record = parent(CAPTURE_RUN, pin)
    check(record['lock'] == LOCK and record['stage'] == CAPTURE and record['run'] == CAPTURE_RUN
          and package(ROOT / 'code' / CAPTURE_RUN) == CAPTURE_PACKAGE,
          'Unexpected encoding job')
    verify_prefix(root, record)
    locked = json.loads((root / 'lock.json').read_bytes())
    check(all(record[k] == v for k, v in locked.items()), 'Capture lock mismatch')
    for name, key in locked['code'].items():
        check(digest(CODE / name) == key, 'Source changed: ' + name)
    spec_file = CODE / 'l2-88a-inventory.json'
    spec = json.loads(spec_file.read_bytes())
    check(digest(spec_file) == record['inventory'] and spec['parent'] == record['parent'] == BAND
          and spec['source'] == SOURCE and spec['documents'] == M and spec['remaining'] == 279210,
          'Wrong inventory')
    z = record['summary']
    check(z['ready'] and z['added'] == 279210 and z['ids'] == M and z['peak'] <= 22 * GIB
          and min(z['anchor'], z['solo']) >= .998 and record['seconds'] < 18 * 3600,
          'Encoder gate')
    check({'32', '256', '4096', '279210'} <= set(record['timings']), 'Missing budgets')
    with np.load(root / 'mapping.npz', allow_pickle=False) as saved:
        slot, fresh = saved['slot'], saved['fresh']
    check(slot.shape == (M,) and fresh.shape == (279210,) and slot.dtype == fresh.dtype == '<i8'
          and fingerprint([slot]) == spec['slot_sha'] and fingerprint([fresh]) == spec['fresh_sha']
          and len(np.unique(slot)) == spec['unique'] and np.sum(slot < 17666) == spec['covered'],
          'Document identity')
    np.testing.assert_array_equal(slot[fresh], np.arange(17666, 17666 + len(fresh)))
    return pin, root, record, spec, slot


def blocks(folder, files, n):
    seen = {'mapping.npz'}
    for a, b in windows(n):
        name = f'document-{a:06d}.npz'
        side = name.replace('.npz', '.json')
        check(json.loads((folder / side).read_bytes()) == dict(file=name, sha=files[name], start=a, stop=b)
              and digest(folder / side) == files[side], 'Sidecar')
        seen.update((name, side))
        with np.load(folder / name, allow_pickle=False) as z:
            v = z['vectors']
            check(z['start'] == a and z['stop'] == b and v.shape == (b - a, 4096)
                  and v.dtype == np.float32 and np.isfinite(v).all(), 'Capture block')
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1., atol=1.e-5, rtol=0.)
            yield v
    check(seen == set(files), 'Unexpected artifact')


def dense(root, record, spec):
    base, old = original()
    more, cached = parent('w8501', BAND)
    check(cached['stage'] == EXPAND and cached['parent'] == spec['teacher']
          and old['panel']['fingerprint'] == FINGERPRINT and cached['stage_source'] == SOURCE,
          'FIT protocol')
    for key in ('loader', 'pins', 'torch', 'transformers'):
        check(record[key] == cached[key] == old[key], 'Teacher configuration')
    with np.load(base / 'scores.npz', allow_pickle=False) as z:
        data = dict(z)
    with np.load(more / 'nomination.npz', allow_pickle=False) as z:
        for key in ('qid', 'docid'):
            np.testing.assert_array_equal(z[key], data[key])
        sides = z['sides']
    teacher = vectors(base, 'query', N).astype(float)
    scores = np.empty((N, spec['cached_vectors'] + spec['remaining']), dtype='f8')
    cursor = 0

    def write(batch):
        nonlocal cursor
        end = cursor + len(batch)
        scores[:, cursor:end] = teacher @ batch.astype(float).T
        cursor = end

    write(vectors(base, 'document', 3530))
    aligned = scores[data['owner'], data['take']]
    np.testing.assert_allclose(aligned, data['values'][:, 0], rtol=0., atol=1.e-12)
    write(vectors(more, 'document', 14136))
    check(cursor == spec['cached_vectors'], 'Old slots')
    for j, part in enumerate(blocks(root, record['files'], spec['remaining'])):
        write(part)
        if j % 64 == 0:
            headroom()
            print('Scored slots', cursor, flush=True)
    check(cursor == scores.shape[1] and np.isfinite(scores).all(), 'Score coverage')
    return scores, data, sides


def slabs(queries, docs):
    for a in range(0, queries.shape[0], 16):
        yield from (queries[a:a + 16] @ docs).toarray()


def calibrate(scores, slots, rows, docs):
    a, b = [], []
    for i, lex in enumerate(slabs(rows, docs)):
        a.append(centered(scores[i, slots]))
        b.append(centered(lex))
    check(len(a) == len(scores), 'RMS coverage')
    return dict(scale=coefficient(a, b), dense_energy=sum(a), lexical_energy=sum(b),
                queries=len(a), documents=len(slots))


def evaluate(scores, slots, query, docs, labels, scale, expected):
    tables = {}
    for name, q in query.items():
        headroom()
        values, pure, blend = [], [], []
        for i, row in enumerate(slabs(q, docs)):
            values.append(outcome(row, labels[i], i < 32))
            if name == 'Lexical':
                cosine = scores[i, slots]
                pure.append(signed(cosine, labels[i], i < 32))
                blend.append(signed(cosine + scale * row, labels[i], i < 32))
        tables[name] = np.stack(values)
        np.testing.assert_allclose(tables[name], expected[name], rtol=0., atol=1.e-12)
        if pure:
            tables.update(WeMM=np.stack(pure), WeMM_BM25=np.stack(blend))
        print('Replayed', name, len(values), flush=True)
    check(set(tables) == set(ARMS), 'Systems')
    return tables


def experiment(out):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    headroom(16)
    pin, root, record, spec, slots = lineage()
    print('Parent verified', pin, flush=True)
    start = time.monotonic()
    scores, data, sides = dense(root, record, spec)
    files = {}
    with (out / 'cosines.npy').open('xb') as f:
        np.save(f, scores, allow_pickle=False)
    files['cosines.npy'] = digest(out / 'cosines.npy')
    copy = np.load(out / 'cosines.npy', mmap_mode='r', allow_pickle=False)
    for a in range(0, N, 8):
        np.testing.assert_array_equal(scores[a:a + 8], copy[a:a + 8])
    del copy
    q = queries(data['qid'])
    index = index_for(q)
    dense_seconds = time.monotonic() - start
    inverted = index.astype(float).T
    lexical = q.copy()
    lexical.data[lexical.indices < KEYS] = 0.
    lexical.eliminate_zeros()
    settings = calibrate(scores, slots, lexical, inverted)
    files['calibration.json'] = save(out / 'calibration.json', settings)
    print('Scale frozen', settings, flush=True)
    rows, expected, group, fold, draws, visits, work = controls(q, index, sides)
    table = evaluate(scores, slots, rows, inverted, gold(data), settings['scale'], expected)
    means = {k: dict(zip(FIELDS, table[k].mean(0).tolist(), strict=True)) for k in ARMS}
    delta = {a + '_vs_' + b: interval(table[a] - table[b], group, draws)
             for i, a in enumerate(ARMS) for b in ARMS[i + 1:]}
    chunk(out, files, 'retrieval.npz', group=group, fold=fold, visits=visits, qid=data['qid'], **table)
    check(all(digest(out / k) == v for k, v in files.items()), 'Readback')
    return dict(parent=pin, files=files, inventory=record['inventory'], order=spec['order'],
                encoder=ENCODER, lexical=LEXICAL, fit_rows=SLICE, teacher=spec['teacher'], more=BAND,
                prior=RETRIEVAL, band=ARCHIVE, means=means, differences=delta, work=work,
                scale=settings['scale'], bootstrap_seed=SEED, groups=len(set(group)),
                table_sha={k: fingerprint([v]) for k, v in table.items()},
                preparation_seconds=dense_seconds, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                summary=dict(ready=True, development_only=True, systems=len(table), topics=N, documents=M))
