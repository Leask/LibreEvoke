"""Lossless, private document-term counts. No scores or label inputs."""

from collections import Counter
import ctypes as ct
import hashlib
import os

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from l3_supply import require
from l3_supply_run import sha


MAX = np.iinfo(np.int32).max
FILES = ('keys', 'lengths', 'indptr', 'indices', 'data')


def terms(probe, raw):
    """The set-returning query helper would discard TF and key order."""
    require(b'\0' not in raw, 'Embedded NUL')
    raw.decode('utf8')
    buf = ct.create_string_buffer(len(raw) * 16 + 128)
    used = probe.fun(raw, 0, buf, len(buf))
    require(0 <= used <= len(buf), 'Tokenizer length')
    if not used:
        return []
    data = buf.raw[:used]
    require(data[-1] == 0 and data[0] != 0 and b'\0\0' not in data, 'Token boundary')
    return data[:-1].decode('utf8').split('\0')


def key(term):
    return hashlib.sha256(term.encode()).digest()


def panel(i, n):
    return i <= 32 or i in (256, 32768, n) or i % 100000 == 0


def build(source, expected, tokenize, reference, progress):
    """Stream the ordered source directly into a bounded canonical CSR."""
    n, nnz = expected['rows'], expected['nnz']
    require(0 < n <= MAX and 0 < nnz <= MAX, 'Shape')
    ptr = np.zeros(n + 1, np.int32)
    ids = np.empty(nnz, np.int32)
    tf = np.empty(nnz, np.int32)
    lengths = np.empty(n, np.int32)
    header = next(source, b'')
    require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
    digest = hashlib.sha256(header)
    order = hashlib.sha256()
    seen, vocab, samples = set(), {}, {}
    pos = 0
    for i, line in enumerate(source, 1):
        digest.update(line)
        pid, sep, raw = line.rstrip(b'\r\n').partition(b'\t')
        require(i <= n and pid.isdigit() and pid not in seen and sep, 'Document ID')
        seen.add(pid)
        order.update(pid + b'\0')
        tokens = tokenize(raw)
        count = Counter(tokens)
        end = pos + len(count)
        require(end <= nnz and len(tokens) <= MAX, 'Count overflow')
        ids[pos:end] = [vocab.setdefault(k, len(vocab)) for k in count]
        tf[pos:end] = list(count.values())
        lengths[i - 1] = len(tokens)
        ptr[i] = pos = end
        if panel(i, n):
            counts, length = reference(raw.decode())
            require(count == counts and length == len(tokens), 'Probe parity')
            samples[i - 1] = {key(t): v for t, v in counts.items()}
            if i >= 32 or i == n:
                progress(i, pos, len(vocab))
    require(len(seen) == n and pos == nnz, 'Corpus counts')
    require(digest.hexdigest() == expected['source'], 'Source bytes')
    require(order.hexdigest() == expected['order'], 'Row order')
    del seen
    keys = np.empty(len(vocab), dtype='V32')
    for term, column in vocab.items():
        keys[column] = key(term)
    del vocab
    rows = csr_matrix((tf, ids, ptr), shape=(n, len(keys)), copy=False)
    rows.sort_indices()
    require(rows.has_canonical_format, 'Original CSR')
    return rows, lengths, keys, samples


def fingerprint(rows):
    return {k: sha(memoryview(getattr(rows, k)).cast('B'))
            for k in ('indptr', 'indices', 'data')}


def file_hash(path):
    require(path.resolve() == path and path.is_file(), 'Private array')
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(2 ** 20):
            h.update(chunk)
    return h.hexdigest()


def write(folder, rows, lengths, keys):
    postings = rows.tocsc()
    files = {}
    for name, values in zip(FILES, (keys, lengths, postings.indptr,
                                    postings.indices, postings.data), strict=True):
        path = folder / (name + '.npy')
        with path.open('xb') as out:
            np.save(out, values, allow_pickle=False)
            out.flush()
            os.fsync(out.fileno())
        files[name] = dict(size=path.stat().st_size, sha256=file_hash(path))
    return dict(files=files, shape=list(rows.shape), nnz=rows.nnz,
                original=fingerprint(rows), key_sha=sha(keys))


def read(folder, meta):
    arrays = {}
    for name in FILES:
        path = folder / (name + '.npy')
        spec = meta['files'][name]
        require(path.stat().st_size == spec['size'] and file_hash(path) == spec['sha256'],
                'Array identity')
        x = np.load(path, allow_pickle=False, mmap_mode='r')
        dtype = 'V32' if name == 'keys' else '<i4'
        require(x.dtype == np.dtype(dtype) and x.ndim == 1, 'Array format')
        arrays[name] = x
    keys, lengths, ptr, ids, tf = (arrays[k] for k in FILES)
    n, m = meta['shape']
    require(len(keys) == m and len(lengths) == n and sha(keys) == meta['key_sha'], 'Axes')
    ordered = np.sort(keys)
    require(not np.any(ordered[:-1] == ordered[1:]), 'Key collision')
    require(len(ptr) == m + 1 and ptr[0] == 0 and np.all(ptr[1:] > ptr[:-1])
            and ptr[-1] == len(ids) == len(tf) == meta['nnz'], 'Pointers')
    require(0 <= ids.min() and ids.max() < n and tf.min() > 0, 'Posting bounds')
    postings = csc_matrix((tf, ids, ptr), shape=(n, m), copy=False)
    require(postings.has_canonical_format, 'Posting order')
    return postings, lengths, keys


def verify(postings, lengths, keys, original, samples):
    rows = postings.tocsr()
    require(fingerprint(rows) == original, 'CSR round trip')
    # Repeated offsets are empty documents, not one-token reduceat slices.
    for start in range(0, len(lengths), 8192):
        ptr = rows.indptr[start:start + 8193]
        nz = np.flatnonzero(ptr[1:] > ptr[:-1])
        sums = np.zeros(len(ptr) - 1, np.int64)
        if len(nz):
            data = rows.data[ptr[0]:ptr[-1]]
            sums[nz] = np.add.reduceat(data, ptr[nz] - ptr[0], dtype=np.int64)
        require(np.array_equal(sums, lengths[start:start + len(sums)]), 'Length parity')
    for row, counts in samples.items():
        a, b = rows.indptr[row:row + 2]
        actual = {keys[j].tobytes(): int(v)
                  for j, v in zip(rows.indices[a:b], rows.data[a:b], strict=True)}
        require(actual == counts, 'Sample TF')


def queried_df(postings, keys, wanted):
    lookup = {key(t): t for t in wanted}
    require(len(lookup) == len(wanted), 'Query key collision')
    counts = Counter()
    for i, value in enumerate(keys):
        term = lookup.get(value.tobytes())
        if term is not None:
            counts[term] = int(postings.indptr[i + 1] - postings.indptr[i])
    return counts
