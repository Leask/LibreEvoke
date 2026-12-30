"""WeMM document pilot. Persist the reference, never the scheduling challenger."""

from hashlib import sha256
from io import BytesIO
import json
import math
import os
import time

import numpy as np

from l3_dense_batches import paired, screen, windows
from l3_dense_inventory import BLOCK, read_window, samples
from l3_supply import require
from l3_supply_run import encode, save, sha


def witness(texts, processor, tokenizer, render):
    """Untimed, independent processor check. Do not cache the predictor."""
    end = tokenizer.token_to_id('<embedding>')
    require(type(end) is int and end >= 0, 'Embedding token')
    actual = []
    for text in texts:
        batch = processor(text=text)
        ids = batch['input_ids']
        mask = batch['attention_mask']
        n = int(ids.shape[-1])
        require(n > 0 and tuple(ids.shape) == tuple(mask.shape) == (1, n)
                and tuple(batch['position_ids'].shape) == (3, 1, n), 'Processor shape')
        tokens = ids[0].tolist()
        expected = tokenizer.encode(render(text), add_special_tokens=False).ids
        require(tokens == expected and tokens[-1] == end
                and mask[0].tolist() == [1] * n, 'Processor tokens')
        actual.append(n)
    return actual


def prediction(texts, tokenizer, render):
    return [len(tokenizer.encode(render(t), add_special_tokens=False).ids) for t in texts]


def schedule(n, completed):
    """Admit precisely the disjoint pilot windows, not a prefix of equal size."""
    require(completed == samples(n) and completed[0] >= BLOCK, 'Pilot slots')
    accepted = {(a, a + BLOCK) for a in completed}
    all_steps = list(windows(n))
    require(len(accepted) == 16 and accepted.issubset(all_steps), 'Schedule')
    return [step for step in all_steps if step not in accepted]


def read(path):
    require(path.resolve() == path and path.is_file(), 'File')
    return path.read_bytes()


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put(folder, start, matrix, row, actual):
    """The sidecar is written last; incomplete pairs are not eligible."""
    path = folder / f'document-{start:07d}.npy'
    with path.open('xb') as stream:
        np.save(stream, matrix, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    meta = dict(row=row, lengths=actual, vector=sha(read(path)))
    pin = save(path.with_suffix('.json'), meta)
    sync_dir(folder)
    return pin


def check_arm(arm, keys, lengths):
    order = sorted(range(BLOCK), key=keys.__getitem__)
    padded = 4 * sum(max(lengths[i] for i in order[j:j + 4])
                     for j in range(0, BLOCK, 4))
    require(arm['order'] == sha(np.asarray(order, dtype='<i4'))
            and arm['padded'] == padded and len(bytes.fromhex(arm['output'])) == 32
            and math.isfinite(arm['seconds']) and arm['seconds'] > 0., 'Schedule evidence')


def read_one(folder, start, pin, texts):
    path = folder / f'document-{start:07d}.npy'
    raw = read(path.with_suffix('.json'))
    require(sha(raw) == pin, 'Sidecar')
    meta = json.loads(raw)
    row = meta['row']
    expected = sha(b''.join(sha256(t.encode()).digest() for t in texts))
    require(len(texts) == BLOCK and row['start'] == start
            and row['count'] == BLOCK and row['inputs'] == expected, 'Slot alignment')
    actual = meta['lengths']
    require(len(actual) == BLOCK and all(type(v) is int and 0 < v < 2 ** 31
                                         for v in actual), 'Length record')
    check_arm(row['chars'], list(map(len, texts)), actual)
    if row['tokens'] is not None:
        check_arm(row['tokens'], actual, actual)
        d = row['difference']
        require(math.isfinite(d['cosine']) and -1.000001 <= d['cosine'] <= 1.000001
                and math.isfinite(d['maximum']) and d['maximum'] >= 0., 'Drift range')
        if not d['changed']:
            require(d['maximum'] == 0. and d['cosine'] == 1., 'Bit identity')
    data = read(path)
    require(sha(data) == meta['vector'], 'File checksum')
    stream = BytesIO(data)
    x = np.load(stream, allow_pickle=False)
    require(x.dtype.str == '<f4' and x.flags.c_contiguous and x.shape == (BLOCK, 4096)
            and stream.tell() == len(data) and sha(x) == row['chars']['output']
            and np.isfinite(x).all()
            and np.all(np.abs(np.linalg.norm(x, axis=1) - 1.) <= 1.e-5), 'Reference')
    return x, row


def audit(folder, source, plan, result):
    """Recompute source binding, both stable permutations and elapsed decision."""
    n = len(plan.key)
    starts = samples(n)
    wanted = {f'document-{a:07d}.{ext}' for a in starts for ext in ('npy', 'json')}
    require(folder.is_dir() and folder.resolve() == folder
            and {f.name for f in folder.iterdir()} == wanted, 'File set')
    pins = result['manifests']
    require(len(pins) == len(starts) and result['chain'] == sha(encode(pins)), 'Manifest')
    rows = []
    with source.open('rb') as stream:
        for start, pin in zip(starts, pins, strict=True):
            texts = read_window(stream, plan, start, start + BLOCK)
            _, row = read_one(folder, start, pin, texts)
            rows.append(row)
    decision = screen(rows, n)
    rest = schedule(n, [row['start'] for row in rows])
    require(sum(b - a for a, b in rest) == decision['remaining']
            and encode(decision) == encode(result['screen']), 'Decision')
    return rest


def capture(folder, source, plan, teacher, guard):
    """The only repeated real forward is the explicitly paired challenge."""
    folder.mkdir()
    pins, rows = [], []
    trial = teacher.predict
    before = time.monotonic()
    with source.open('rb') as stream:
        for i, start in enumerate(samples(len(plan.key))):
            guard()
            texts = read_window(stream, plan, start, start + BLOCK)
            actual = teacher.check(texts)
            x, row = paired(i, start, texts, actual, teacher.encode, teacher.sync, trial)
            if trial and row['difference']['changed']:
                trial = None
            guard()
            pin = put(folder, start, x, row, actual)
            saved, _ = read_one(folder, start, pin, texts)
            require(saved.tobytes() == x.tobytes(), 'Readback')
            pins.append(pin)
            rows.append(row)
            print('Reference', i + 1, start, 'challenge', trial is not None, flush=True)
    result = dict(manifests=pins, chain=sha(encode(pins)), screen=screen(rows, len(plan.key)),
                  wall_seconds=time.monotonic() - before)
    audit(folder, source, plan, result)
    guard()
    return result
