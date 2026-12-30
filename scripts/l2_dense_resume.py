"""Recover one attested prefix without changing the interrupted L2.88b run."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from l2_dense_capture import LIMIT, STAGE, encode, fitted_inputs, guard, resources, windows
from l2_dense_inventory import BAND


PRIOR_LOCK = '454d05e4fd5b0315ebd0b9cd9f22ee3613bb92850dcf873ffac5c7ad0f700a3d'
PRIOR_LOG = 'baf5fb887ab1670dc9e717b116d5bf311f23002f160c4536320900acb3d69ecd'
PREFIX = '50c1f279c4dbb3ab9ab144ad7597346f8a0542d48a8ba8b304432c56d2823bca'
MAPPING = '2382577b6b63e3a6cc16b4fb05a7a4d0c4e0b030f5596098c70e4b6aef6958b3'
BOUNDARY = 68608
COUNT = 136
PRIOR_SECONDS = 9900
PRIOR_LOGGED_PEAK = 19743684096
FICLONE = 0x40049409


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and path.resolve() == path, 'Not a regular source')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def snapshot(source, target, pin):
    # Never append to d8801 or share writable inodes across runs.
    with source.open('rb') as src, target.open('xb') as dst:
        fcntl.ioctl(dst.fileno(), FICLONE, src.fileno())
        os.fsync(dst.fileno())
    require(not target.samefile(source) and digest(target) == pin, 'Snapshot')


def sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_block(path, a, b):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {'start', 'stop', 'vectors'} and z['start'] == a
                and z['stop'] == b, 'Bounds')
        v = z['vectors']
        require(v.shape == (b - a, 4096) and v.dtype == np.float32
                and np.isfinite(v).all(), 'Block values')
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1., rtol=0., atol=1.e-5)
    return v


def attest(src, total, boundary, count, expected):
    require(src.resolve() == src, 'Source path')
    files, end = {}, 0
    chain = hashlib.sha256()
    for a, b in windows(total):
        if a >= boundary:
            break
        name = f'document-{a:06d}.npz'
        note = name.replace('.npz', '.json')
        doc = (src / note).read_bytes()
        chain.update(doc)
        files[note], files[name] = digest(src / note), digest(src / name)
        require(files[note] == hashlib.sha256(doc).hexdigest() and json.loads(doc) ==
                dict(file=name, start=a, stop=b, sha=files[name]), 'Sidecar')
        check_block(src / name, a, b)
        end = b
    require(end == boundary and len(files) == 2 * count and chain.hexdigest() == expected, 'Prefix')
    tail = {f'document-{end:06d}.{ext}' for ext in ('npz', 'json')}
    require({p.name for p in src.iterdir()} == set(files) | tail | {'mapping.npz', 'lock.json'},
            'Unexpected prior state')
    for key in tail:
        f = src / key
        require(f.is_file() and not f.is_symlink() and f.stat().st_size == 0, 'Unverified tail')
    return files


def check_prior(root, code):
    src = root / 'results/d8801'
    log = root / 'logs/d8801.log'
    require(digest(src / 'lock.json') == PRIOR_LOCK and digest(src / 'mapping.npz') == MAPPING
            and digest(log) == PRIOR_LOG, 'Prior identity')
    record = json.loads((src / 'lock.json').read_bytes())
    require(record['stage'] == STAGE and record['run'] == 'd8801', 'Stage')
    for name, pin in record['code'].items():
        require(digest(code / name) == pin, 'Parent code')
    times = {}
    for line in log.read_text().splitlines():
        if line.startswith('Budget verified '):
            tokens = line.split()
            times[tokens[2]] = float(tokens[4])
    require(times['32'] == 5.97 and times['256'] == 39.87 and times['4096'] == 658.45,
            'Early budget gates')
    require(times['65536'] == 8990.75 and max(times.values()) < PRIOR_SECONDS, 'Prior duration')
    return src, times


def restore(root, code, out, fresh, slots):
    src, times = check_prior(root, code)
    files = attest(src, len(fresh), BOUNDARY, COUNT, PREFIX)
    with np.load(src / 'mapping.npz', allow_pickle=False) as data:
        for k, values in [('slot', slots), ('fresh', fresh)]:
            np.testing.assert_array_equal(data[k], values, strict=True)
    files['mapping.npz'] = MAPPING
    for name, pin in files.items():
        snapshot(src / name, out / name, pin)
    sync(out)
    print('Reused verified prefix', COUNT, BOUNDARY, PREFIX, flush=True)
    return files, times


def budget(start, ready, stop, total, peak, free):
    now = time.monotonic()
    elapsed = PRIOR_SECONDS + now - start
    guard(*free, peak, elapsed, now - ready, stop, total)
    done = stop - BOUNDARY
    if done in (512, 4096) and (now - ready) * (total - stop) >= (LIMIT - elapsed) * done:
        raise RuntimeError('Resume projection')
    return PRIOR_SECONDS + now - ready


def flush_block(out, name):
    for key in (name, name.replace('.npz', '.json')):
        with (out / key).open('rb') as f:
            os.fsync(f.fileno())
    sync(out)


def corpus_source(root, pin):
    # Avoid parent() here: it also hashes question files outside the FIT slice.
    path = root / 'results/j6611'
    receipt = path / 'receipt.json'
    require(not (path / 'failure.json').exists() and digest(receipt) == pin
            and json.loads((path / 'done.json').read_bytes())['receipt'] == pin, 'Document catalog')
    meta = json.loads(receipt.read_bytes())
    require(meta['run'] == 'j6611' and meta['lock'] == digest(path / 'lock.json')
            and digest(path / 'docs.jsonl.gz') == meta['files']['docs.jsonl.gz'], 'Corpus')
    return path, meta


def experiment(out):
    import torch
    import transformers as hf
    from l1_encode import check
    from l11_encode import PINS, probe, wem
    from l2_fiqa_run import CODE, OLD, ROOT, parent
    from l2_projection_teacher import original, vectors
    from l2_teacher_dense import LOADER, PINS_SHA, normalized
    from l2_teacher_panel import SOURCE, chunk, device, progress

    start = time.monotonic()
    guard(*resources(ROOT), 0, 0, 0, 0, 1)
    ref = CODE / 'l2-88a-inventory.json'
    spec = json.loads(ref.read_bytes())
    check(digest(CODE / 'l2_dense_inventory.py') == spec['script'], 'Inventory pin')
    check(spec['parent'] == BAND and spec['source'] == SOURCE, 'Parent pins')
    check(spec['limit'] == 768 and spec['remaining'] == 279210, 'Reference population')
    base, source = original()
    check(digest(PINS) == PINS_SHA and digest(Path(wem.__code__.co_filename)) == LOADER, 'Loader')
    check(torch.__version__ == source['torch'] and hf.__version__ == source['transformers'], 'Environment')
    band, capture = parent('w8501', BAND)
    docs, roster = corpus_source(ROOT, SOURCE)
    check(capture['parent'] == spec['teacher'] and roster['files']['docs.jsonl.gz'] == spec['corpus'],
          'Cache ancestry')
    with np.load(band / 'nomination.npz', allow_pickle=False) as selected:
        old = selected['docid']
        texts, fresh, slots, ids, reftexts = fitted_inputs(docs / 'docs.jsonl.gz', selected, old, spec)
    check(CODE.name == out.name == 'd8803' and CODE == ROOT / 'code/d8803', 'Resume location')
    files, times = restore(ROOT, CODE, out, fresh, slots)
    device()
    model = wem(OLD / 'text-v1/models/9B', '9B')
    witness = probe(model, 4)

    def replay(samples, target):
        one = np.vstack([normalized(model, [t], 'document') for t in samples])
        similarity = float((one.astype(float) * target).sum(1).min())
        check(similarity >= .998, 'Batch drift')
        return similarity

    anchor = replay(reftexts, vectors(base, 'document', len(old))[ids])
    print('Verified anchors', anchor, flush=True)
    first = check_block(out / 'document-000000.npz', 0, 32)
    solo = replay(texts[:2], first[:2])
    print('Verified solo witnesses', solo, flush=True)
    ready = time.monotonic()
    for a, b in windows(len(texts)):
        if a < BOUNDARY:
            continue
        values = encode(model, texts[a:b], normalized)
        name = f'document-{a:06d}.npz'
        chunk(out, files, name, vectors=values, start=a, stop=b)
        progress(out, files, name, a, b)
        flush_block(out, name)
        peak = max(PRIOR_LOGGED_PEAK, torch.cuda.max_memory_allocated())
        cumulative = budget(start, ready, b, len(texts), peak, resources(ROOT))
        if b - BOUNDARY in (512, 4096) or b == len(texts) or b % 8192 == 0:
            times[str(b)] = cumulative
            print('Budget verified', b, 'seconds', round(cumulative, 2), 'peak', peak, flush=True)
    for name, pin in files.items():
        check(digest(out / name) == pin, 'Output changed: ' + name)
    check_prior(ROOT, CODE)
    check(len(files) == 1097, 'Manifest length')
    total = PRIOR_SECONDS + time.monotonic() - start
    check(total < LIMIT, 'Cumulative budget')
    recovery = dict(source='d8801', lock=PRIOR_LOCK, log=PRIOR_LOG, sha=PREFIX, mapping=MAPPING,
                    count=COUNT, reused=BOUNDARY, encoded=len(texts) - BOUNDARY,
                    prior_seconds_upper=PRIOR_SECONDS, cumulative_seconds_upper=total,
                    prior_logged_peak=PRIOR_LOGGED_PEAK, resumed_peak=torch.cuda.max_memory_allocated())
    return dict(recovery=recovery, parent=BAND, inventory=digest(ref), files=files, timings=times, loader=LOADER,
                probe=witness, pins=PINS_SHA, torch=torch.__version__, transformers=hf.__version__,
                summary=dict(ready=True, added=len(texts), ids=len(slots), anchor=anchor,
                             solo=solo, peak=peak))


if __name__ == '__main__':
    from l2_fiqa_run import run
    from l2_teacher_panel import offline

    offline()
    run(STAGE, experiment, gpu=True)
    from l2_fiqa_run import ROOT
    sync(ROOT / 'results/d8803')
