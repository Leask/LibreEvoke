"""Read only verified L2.88 development artifacts. Emit no trainable model."""

import fcntl
import gzip
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np
import scipy

from l3_attribution import report
from l3_frontier import Topic, audit
from l3_verify import ARMS, REFERENCE, manifest, verify

CODE = Path(__file__).resolve().parent
HOME = CODE.parents[1]
STAGE = 'L3.0-joint-development'


def corpus_flags(spec):
    from l1_encode import digest
    from l2_fiqa_run import ROOT

    path = ROOT / 'results/j6611/docs.jsonl.gz'
    if digest(path) != spec['corpus']:
        raise ValueError('Corpus')
    flags = []
    with gzip.open(path, 'rb') as stream:
        for line in stream:
            row = json.loads(line)
            flags.append(len((row['title'] + '\n' + row['text']).strip()) > spec['limit'])
    if len(flags) != spec['documents'] or sum(flags) != spec['clipped']:
        raise ValueError('Truncation')
    return np.array(flags)


def prepare(pin):
    from l1_encode import check, digest
    from l2_dense_inventory import BAND
    from l2_fiqa_run import CODE as original_code, PINS, parent
    from l2_projection_link import SOURCE as ARCHIVE
    from l2_projection_match import RETRIEVAL
    from l2_projection_teacher import original
    from l2_reference_input import ENCODER, LEXICAL, M, N, SEED, SLICE, controls, gold, index_for, queries
    from l2_reference_score import STAGE as stage, headroom, lineage
    from l2_reference_wait import SCORE_RUN, package

    headroom(16)
    check(SCORE_RUN == 'd8804', 'Wrong successor')
    folder, rec = parent(SCORE_RUN, pin)
    lock = json.loads((folder / 'lock.json').read_bytes())
    check(rec['stage'] == stage and rec['run'] == SCORE_RUN and all(rec[k] == v for k, v in lock.items())
          and manifest(rec['code']) == package(original_code) == REFERENCE and rec['deps'] == PINS,
          'Reference package')
    for module, sha in PINS.items():
        if module in sys.modules:
            check(digest(Path(sys.modules[module].__file__)) == sha, 'Imported dependency')
    check(rec['summary'] == dict(ready=True, development_only=True, systems=7, topics=N, documents=M)
          and set(rec['files']) == {'retrieval.npz', 'cosines.npy', 'calibration.json'}, 'Completion')
    ancestor, _, meta, spec, slots = lineage()
    check(rec['parent'] == ancestor and rec['inventory'] == meta['inventory']
          and rec['order'] == spec['order'] and rec['lexical'] == LEXICAL and rec['encoder'] == ENCODER
          and rec['fit_rows'] == SLICE and rec['teacher'] == spec['teacher'] and rec['more'] == BAND
          and rec['prior'] == RETRIEVAL and rec['band'] == ARCHIVE and rec['bootstrap_seed'] == SEED,
          'Population or lineage')
    cal = json.loads((folder / 'calibration.json').read_bytes())
    check(cal['scale'] == rec['scale'] and (cal['queries'], cal['documents']) == (N, M), 'Scale')
    np.testing.assert_allclose(cal['scale'] ** 2, cal['dense_energy'] / cal['lexical_energy'], rtol=1.e-12)
    scores = np.load(folder / 'cosines.npy', mmap_mode='r', allow_pickle=False)
    check(scores.shape == (N, spec['cached_vectors'] + spec['remaining']) and scores.dtype == np.float64,
          'Slot count')
    with np.load(folder / 'retrieval.npz', allow_pickle=False) as z:
        frozen = dict(z)
    base, _ = original()
    more, _ = parent('w8501', BAND)
    with np.load(base / 'scores.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(frozen['qid'], z['qid'])
        truth = gold(z)
    q = queries(frozen['qid'])
    index = index_for(q)
    with np.load(more / 'nomination.npz', allow_pickle=False) as z:
        rows, expected, group, fold, draws, visits, work = controls(q, index, z['sides'])
    for key, array in dict(fold=fold, visits=visits).items():
        np.testing.assert_array_equal(frozen[key], array)
    check(work == rec['work'], 'Work changed')
    tables = {k: frozen[k] for k in ARMS}
    for key, saved in expected.items():
        np.testing.assert_allclose(tables[key], saved, rtol=0., atol=1.e-12)
    verify(tables, group, draws, rec, frozen_groups=frozen['group'])
    flags = corpus_flags(spec)
    repeated = np.bincount(slots, minlength=scores.shape[1]) > 1
    print('Verified reference, 21 contrasts, 243 groups', pin, flush=True)
    return (q, rows['Token'], index.astype(float).T, truth, scores, slots, flags, repeated,
            tables, visits, cal['scale'], group, draws)


def analyze(out, pin):
    from l1_encode import check, digest
    from l2_fiqa_run import save
    from l2_projection_budget import KEYS
    from l2_reference_input import N
    from l2_reference_score import headroom

    (q, token, inverted, truth, scores, slots, flags, repeated,
     tables, visits, scale, group, draws) = prepare(pin)
    path = out / 'topics.jsonl'
    results = []
    with path.open('x') as stream:
        for i, (ids, grades, _) in enumerate(truth):
            a, b = q.indptr[i:i + 2]
            keys = q.indices[a:b]
            check(sum(keys < KEYS) == 64 and np.all(keys[:64] < KEYS), 'Original Q64')
            topic = Topic(inverted[keys], q.data[a:b], token.data[a:a + 64], ids, grades)
            check(topic.postings.nnz == visits[i], 'DF-work')
            saved = {k: x[i] for k, x in tables.items()}
            item = audit(topic, scores[i, slots], scale, saved, slots, flags, repeated)
            item.update(topic=i, group=int(group[i]))
            stream.write(json.dumps(item, allow_nan=False, sort_keys=True) + '\n')
            results.append(item)
            if i + 1 in (32, 256, N):
                stream.flush()
                headroom()
                with path.open() as f:
                    check([json.loads(line) for line in f] == results, 'Readback')
                print('Verified topics', i + 1, digest(path), flush=True)
    check(len(results) == N and sum(len(row['positives']) for row in results) == 961,
          'Positive population')
    stats = {name + str(k): report(results, group, draws, k, name)
             for name in ('Token', 'Hybrid') for k in (10, 100)}
    for name, dense in [('Token', 'WeMM'), ('Hybrid', 'WeMM_BM25')]:
        for i, k in enumerate((10, 100)):
            delta = stats[name + str(k)]['net']['mean']
            np.testing.assert_allclose(delta, (tables[dense] - tables[name])[:, i].mean(),
                                       atol=1.e-12, rtol=0.)
    files = {path.name: digest(path), 'stats.json': save(out / 'stats.json', stats)}
    check(json.loads((out / 'stats.json').read_bytes()) == stats, 'Report readback')
    return dict(files=files, summary=dict(topics=N, positives=961, groups=len(set(group)),
                                          development_only=True, trained=False))


def main():
    name, pin, code_pin = sys.argv[1:]
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '-1' or name != CODE.name or HOME.name != 'L3'
            or name != 'j3002' or not all(len(x) == 64 for x in (pin, code_pin))):
        raise RuntimeError('Need isolated L3 CPU run with explicit reference and package pins')
    from l1_encode import digest
    from l2_fiqa_run import ROOT, save
    from l2_reference_wait import package

    if ROOT != HOME.parent / 'L2' or package(CODE) != code_pin:
        raise RuntimeError('Incorrect package or parent')
    with (ROOT / 'gpu0.lock').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_NB | fcntl.LOCK_EX)
        out = HOME / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            meta = dict(run=name, stage=STAGE, parent=pin, package=code_pin, reference=REFERENCE,
                        numpy=np.__version__, scipy=scipy.__version__)
            meta['lock'] = save(out / 'lock.json', meta)
            result = analyze(out, pin)
            if package(CODE) != code_pin or not all(digest(out / f) == v for f, v in result['files'].items()):
                raise RuntimeError('Local artifact changed')
            data = dict(**meta, **result, seconds=time.monotonic() - start,
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            sha = save(out / 'receipt.json', data)
            save(out / 'done.json', dict(receipt=sha))
            print('Verified', sha, result['summary'], flush=True)
        except BaseException:
            save(out / 'failure.json', dict(traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
