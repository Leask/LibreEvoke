"""Independent input checks for the locked L2.88 FIT reference, before g3001.

No encoder, retrieval, labels or output files. The operator authenticates the
terminal runs and supplies their pins. Use the same exclusive CPU guard as for g3001.
"""

import fcntl
import gzip
import hashlib
import json
import os
import shutil

import numpy as np


INVENTORY = 'e1082a149b04ab4e248be123eff73fb3b7fdc06191eaaa87fb9cff8ca9076d81'
CAPTURE_LOCK = 'fe0f7d69b2a7f4218774426b45fd0577f229d94323e3ae9018cdf508db07fdfb'
DOCUMENTS = 297265
TOPICS = 531
WIDTH = 4096
OLD, NOMINATED, ADDED, FRESH = 3530, 14148, 14136, 279210
SLOTS = OLD + ADDED + FRESH
TOL = 1.e-12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def regular(p):
    require(p.resolve() == p and p.is_file(), 'Not a regular direct file')
    return p


def digest(path):
    with regular(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def receipt(folder, pin, expected):
    """Constrain paths before any read based on a manifest entry."""
    names = expected | {'receipt.json', 'lock.json', 'done.json'}
    require(folder.resolve() == folder and {p.name for p in folder.iterdir()} == names,
            'Directory membership')
    for name in names:
        regular(folder / name)
    require(digest(folder / 'receipt.json') == pin
            and json.loads((folder / 'done.json').read_bytes()) == {'receipt': pin},
            'Unverified receipt')
    meta = json.loads((folder / 'receipt.json').read_bytes())
    require(meta['run'] == folder.name and digest(folder / 'lock.json') == meta['lock']
            and set(meta['files']) == expected, 'Receipt contents')
    return meta


def check_mapping(keys, old, extra, lookup, slot, fresh):
    """Group equal prefixes first; rank classes by earliest competing source."""
    n = len(keys)
    require(all(isinstance(x, bytes) and len(x) == 32 for x in keys), 'Key width')
    for x in (old, extra, lookup, slot, fresh):
        require(x.ndim == 1 and x.dtype.kind in 'iu', 'Non-integer mapping')
    nominated = np.concatenate((old, extra)).astype(np.int64)
    require(len(old) and len(nominated) == len(set(nominated))
            and nominated.min() >= 0 and nominated.max() < n, 'Nominations')
    priority = np.concatenate((nominated, np.arange(n)))
    # Void type includes all 32 bytes, including zeros at either end.
    _, first, inverse = np.unique(np.asarray(keys, dtype='V32')[priority],
                                  return_index=True, return_inverse=True)
    order = first.argsort()
    initial = first[order]
    added = order[initial >= len(old)]
    target = first.copy()
    # Even duplicate t7011 inputs occupy physical rows. Only the first wins.
    target[added] = np.arange(len(added)) + len(old)
    reconstructed = target[inverse.reshape(-1)[-n:]]
    np.testing.assert_array_equal(reconstructed, slot)
    np.testing.assert_array_equal(reconstructed[extra], lookup)
    np.testing.assert_array_equal(priority[initial[initial >= len(nominated)]], fresh)
    return len(first), len(old) + len(added)


def windows(n):
    boundaries = (0, 32, 256, *range(512, n, 512), n)
    return zip(boundaries, boundaries[1:])


def names(role, size, digits):
    return {f'{role}-{a:0{digits}d}.{ext}' for a, _ in windows(size) for ext in ('json', 'npz')}


def vectors(folder, files, role, size, digits):
    for a, b in windows(size):
        name = f'{role}-{a:0{digits}d}'
        path = folder / (name + '.npz')
        side = folder / (name + '.json')
        note = dict(file=path.name, sha=files[path.name], start=a, stop=b)
        require(digest(side) == files[side.name] and digest(path) == files[path.name]
                and json.loads(side.read_bytes()) == note,
                'Vector identity')
        with np.load(path, allow_pickle=False) as data:
            block = data['vectors']
            require(set(data.files) == {'vectors', 'start', 'stop'} and data['start'] == a
                    and data['stop'] == b and block.shape == (b - a, WIDTH)
                    and block.dtype == np.float32, 'Vector shape')
        norms = np.linalg.norm(block.astype(float), axis=1)
        require(np.all(np.abs(norms - 1.) <= 1.e-5), 'Not normalized')
        yield block


def compare(queries, blocks, scores):
    """Reassociate the dot product and reverse the producer's operand order."""
    n, width = queries.shape
    require(queries.dtype == np.float32 and width >= 4 and width % 4 == 0 and n > 0
            and scores.ndim == 2 and scores.shape[0] == n and scores.dtype == np.float64,
            'Comparison layout')
    parts = [np.ascontiguousarray(x.T, dtype=float) for x in np.split(queries, 4, axis=1)]
    cursor, worst = 0, 0.
    for block in blocks:
        end = cursor + len(block)
        require(block.dtype == np.float32 and block.shape == (len(block), width)
                and cursor < end <= scores.shape[1], 'Document coverage')
        dots = np.zeros((len(block), n))
        for x, q in zip(np.split(block, 4, axis=1), parts, strict=True):
            dots += np.asarray(x, dtype=float) @ q
        error = float(np.abs(dots - scores[:, cursor:end].T).max())
        require(error <= TOL, 'Dot product differs')
        cursor = end
        worst = max(worst, error)
    require(cursor == scores.shape[1] and cursor > 0, 'Missing vector tail')
    return dict(cells=n * cursor, max_abs_error=worst)


def _inputs(root, cap_pin, score_pin):
    base, more, cap, score = (root / 'results' / run for run in ('t7011', 'w8501', 'd8803', 'd8804'))
    path = root / 'code/d8804/l2-88a-inventory.json'
    require(digest(path) == INVENTORY, 'Inventory')
    spec = json.loads(path.read_bytes())
    jobs = (
        (base, spec['teacher'], names('query', TOPICS, 5) | names('document', OLD, 5)
         | {'panel.json', 'scores.npz'}),
        (more, spec['parent'], names('document', ADDED, 5) | {'nomination.npz'}),
        (cap, cap_pin, names('document', FRESH, 6) | {'mapping.npz'}),
        (score, score_pin, {'cosines.npy', 'retrieval.npz', 'calibration.json'}),
    )
    t, w, c, s = (receipt(*job) for job in jobs)
    require(c['lock'] == CAPTURE_LOCK and c['parent'] == spec['parent']
            and c['inventory'] == s['inventory'] == INVENTORY and s['parent'] == cap_pin
            and s['stage'] == 'L2.88c-full-reference' and s['groups'] == 243
            and s['bootstrap_seed'] == 28201 and w['parent'] == s['teacher'] == spec['teacher']
            and s['summary'] == dict(ready=True, development_only=True, topics=TOPICS,
                                     documents=DOCUMENTS, systems=7), 'Lineage')
    for folder, meta, name in [(cap, c, 'mapping.npz'), (more, w, 'nomination.npz'),
                               (score, s, 'cosines.npy')]:
        require(digest(folder / name) == meta['files'][name], 'Artifact identity')
    corpus = root / 'results/j6611/docs.jsonl.gz'
    require(digest(corpus) == spec['corpus'], 'Document corpus')
    keys = []
    with gzip.open(corpus, 'rb') as stream:
        for line in stream:
            row = json.loads(line)
            text = (row['title'] + '\n' + row['text']).strip()[:768]
            require(text, 'Empty prefix')
            keys.append(hashlib.sha256(text.encode()).digest())
    with (np.load(more / 'nomination.npz', allow_pickle=False) as nominated,
          np.load(cap / 'mapping.npz', allow_pickle=False) as saved):
        old, extra = nominated['docid'], nominated['new']
        fresh, slot = saved['fresh'], saved['slot']
        require((len(keys), len(old), len(extra), len(fresh)) == (DOCUMENTS, OLD, NOMINATED, FRESH)
                and slot.dtype == fresh.dtype == '<i8'
                and hashlib.sha256(slot.tobytes()).hexdigest() == spec['slot_sha']
                and hashlib.sha256(fresh.tobytes()).hexdigest() == spec['fresh_sha'], 'Population')
        unique, count = check_mapping(keys, old, extra, nominated['lookup'], slot, fresh)
    require((unique, count) == (spec['unique'], SLOTS), 'Physical slots')
    del keys
    queries = np.vstack(list(vectors(base, t['files'], 'query', TOPICS, 5)))
    matrix = np.load(score / 'cosines.npy', mmap_mode='r', allow_pickle=False)
    require(matrix.shape == (TOPICS, SLOTS), 'Score dimensions')

    def documents():
        for folder, source, size, digits in ((base, t, OLD, 5), (more, w, ADDED, 5), (cap, c, FRESH, 6)):
            yield from vectors(folder, source['files'], 'document', size, digits)

    checked = compare(queries, documents(), matrix)
    require(digest(score / 'cosines.npy') == s['files']['cosines.npy']
            and all(digest(job / 'receipt.json') == pin for job, pin, _ in jobs), 'Inputs changed')
    return dict(**checked, documents=len(slot), slots=count, unique=unique, capture=cap_pin, score=score_pin)


def verify(root, cap_pin, score_pin):
    """Only after terminal and budget review. External supervisor enforces time/RSS."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1,
            'Isolated CPU only')
    require(root.name == 'L2' and root.resolve() == root
            and all((root / 'results' / job / 'done.json').is_file() for job in ('d8803', 'd8804')),
            'Not terminal')
    waiter = root / 'code/d8804/l2_reference_wait.py'
    with regular(waiter).open('rb') as owner, regular(root / 'gpu0.lock').open('rb') as lock:
        for f in owner, lock:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with open('/proc/meminfo') as stream:
            ram = next(int(s.split()[1]) for s in stream if s.startswith('MemAvailable:')) * 1024
        require(min(ram, shutil.disk_usage(root).free) >= 16 * 2 ** 30, 'Headroom')
        require(not any(os.path.lexists(root / 'logs' / (job + '.stop'))
                        for job in ('d8802', 'd8803', 'd8804')), 'Stop requested')
        return _inputs(root, cap_pin, score_pin)
