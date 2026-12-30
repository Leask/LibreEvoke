"""Small count-preservation and rejection cases; no real text or judgments."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import l3_lex_cache as cache
from l3_lex_work import work
from l3_supply_run import sha


TEXT = (b'pid\ttext\r\n81\tb a b\r\n9\t\n15\tb a b\n'
        b'47\t  a c c c  \n7\t\n')
PIN = dict(rows=5, nnz=6, source=sha(TEXT),
           order=sha(b'81\x009\x0015\x0047\x007\x00'))


def split(text):
    return text.decode().split()


def check(text):
    tokens = text.split()
    return Counter(tokens), len(tokens)


def scan(data=TEXT, reference=check, **kwargs):
    return cache.build(BytesIO(data), {**PIN, **kwargs}, split, reference, lambda *_: None)


class Fake:
    def __init__(self, seq):
        self.seq = seq

    def fun(self, raw, mode, buf, cap):
        assert mode == 0
        if isinstance(self.seq, int):
            return self.seq
        buf[:len(self.seq)] = self.seq
        return len(self.seq)


class Fixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()

    def write(self):
        rows, lengths, keys, samples = scan()
        meta = cache.write(self.folder, rows, lengths, keys)
        return meta, samples

    def test_repeated_and_empty(self):
        self.assertEqual(cache.terms(Fake(b'z\0z\0a\0'), b'ok'), ['z', 'z', 'a'])
        self.assertEqual(cache.terms(Fake(b''), b'empty'), [])

    def test_bad_tokens(self):
        for seq in (-1, -2, 8000, b'\0', b'\0x\0', b'x', b'x\0\0', b'\xff\0'):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                cache.terms(Fake(seq), b'example')
        for raw in (b'a\0b', b'\xff'):
            with self.assertRaises(ValueError):
                cache.terms(Fake(b''), raw)

    def test_layout_and_lengths(self):
        meta, samples = self.write()
        postings, sizes, keys = cache.read(self.folder, meta)
        self.assertEqual([v.tobytes() for v in keys], list(map(cache.key, 'bac')))
        self.assertEqual(sizes.tolist(), [3, 0, 3, 4, 0])
        self.assertEqual(postings.indptr.tolist(), [0, 2, 5, 6])
        self.assertEqual(postings.indices.tolist(), [0, 2, 0, 2, 3, 3])
        self.assertEqual(postings.data.tolist(), [2, 2, 1, 1, 1, 3])
        cache.verify(postings, sizes, keys, meta['original'], samples)
        self.assertFalse(sizes.flags.writeable)

    def test_input(self):
        for old, new in ((b'81\t', b'9\t'), (b'81\t', b'x\t'), (b'pid', b'qid'),
                         (b'  a', b' a'), (b'81\t', b'82\t')):
            with self.subTest(new=new), self.assertRaises(ValueError):
                scan(TEXT.replace(old, new))
        for kw in ({'order': 'bad'}, {'rows': 4}, {'rows': 6}, {'nnz': 5}, {'nnz': 7}):
            with self.assertRaises(ValueError):
                scan(**kw)
        with self.assertRaisesRegex(ValueError, 'Probe parity'):
            scan(reference=lambda _: (Counter(a=2, b=1), 3))

    def test_file_truncation_and_overwrite(self):
        meta, _ = self.write()
        with self.assertRaises(FileExistsError):
            self.write()
        path = self.folder / 'data.npy'
        with path.open('r+b') as f:
            f.truncate(path.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, 'Array identity'):
            cache.read(self.folder, meta)

    def test_same_total_corruption(self):
        meta, samples = self.write()
        post, sizes, keys = cache.read(self.folder, meta)
        wrong = post.copy()
        wrong.data[0] -= 1
        wrong.data[2] += 1
        with self.assertRaisesRegex(ValueError, 'CSR round trip'):
            cache.verify(wrong, sizes, keys, meta['original'], samples)
        with self.assertRaisesRegex(ValueError, 'Sample TF'):
            cache.verify(wrong, sizes, keys, cache.fingerprint(wrong.tocsr()), samples)
        with self.assertRaisesRegex(ValueError, 'Length parity'):
            cache.verify(post, np.roll(sizes, 1), keys, meta['original'], samples)

    def test_reject_noncanonical_postings(self):
        meta, _ = self.write()
        path = self.folder / 'indices.npy'
        ids = np.load(path, mmap_mode='r+')
        ids[1] = ids[0]
        ids.flush()
        meta['files']['indices']['sha256'] = cache.file_hash(path)
        with self.assertRaisesRegex(ValueError, 'Posting order'):
            cache.read(self.folder, meta)

    def test_reject_key_collision(self):
        rows, sizes, keys, _ = scan()
        keys[1] = keys[0]
        meta = cache.write(self.folder, rows, sizes, keys)
        with self.assertRaisesRegex(ValueError, 'Key collision'):
            cache.read(self.folder, meta)

    def test_replay(self):
        from l3_lex_cache_run import replay

        meta, _ = self.write()
        post, _, keys = cache.read(self.folder, meta)
        rows = {'II': [{'a', 'b'}, {'missing'}], 'PI': [{'c'}, {'b'}]}
        df = Counter(a=3, b=2, c=1)
        baseline = {k: work(v, df, 5) for k, v in rows.items()}
        self.assertEqual(replay(post, keys, rows, baseline), baseline)
        baseline['II']['p95'] -= 1
        with self.assertRaisesRegex(ValueError, 'DF replay'):
            replay(post, keys, rows, baseline)

    def test_chunk_boundary(self):
        n = 16385
        rows = cache.csr_matrix(([1, 3], ([0, n - 1], [0, 0])), shape=(n, 1), dtype=np.int32)
        lengths = np.zeros(n, dtype=np.int32)
        lengths[0], lengths[-1] = 1, 3
        cache.verify(rows.tocsc(), lengths, [], cache.fingerprint(rows), {})


if __name__ == '__main__':
    unittest.main()
