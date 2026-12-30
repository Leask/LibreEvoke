"""A renamed, interrupted or unbound TF output is not a valid training input."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import l3_lex_cache as cache
from l3_lex_score import Lexical
from l3_lex_verify import corpus_order, lengths_from_columns, load, lookup_work
from l3_supply_run import encode, save, sha
from test_l3_lex_cache import PIN, scan


class Admission(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.logs = root / 'logs'
        self.logs.mkdir()
        self.base = root / 'results/tf3001'
        self.base.mkdir(parents=True)
        rows, lengths, keys, _ = scan()
        meta = cache.write(self.base, rows, lengths, keys)
        package = sha(encode({}))
        lock = dict(run='tf3001', stage='L3.0-TF', cpu=[6], code={}, package=package, start=2)
        save(self.base / 'lock.json', lock)
        self.digest = save(self.base / 'receipt.json',
                           dict(lock, elapsed=1, cpu_seconds=1, maxrss_kib=1000,
                                inputs=PIN, arrays=meta, tokens=10, empty=2))
        save(self.base / 'done.json', dict(sha256=self.digest))
        start = dict(run='tf3001', cpu=6, start=1, timeout=3600, sha256=package)
        log = encode(start) + f'\nDone tf3001 {self.digest}\nExit 0\n'.encode()
        (self.logs / 'tf3001.log').write_bytes(log)
        save(self.logs / 'tf3001.exit.json', dict(start, end=4, code=0, log_sha256=sha(log)))

    def opened(self, **change):
        arguments = dict(digest=self.digest, source=PIN['source'], order=PIN['order'])
        return load(self.base, **(arguments | change))

    def test_private_read(self):
        post, lengths, _ = self.opened()
        for step in (1, 2, 5, 100):
            self.assertEqual(lengths_from_columns(post, lengths, block=step), (10, 2))
        with self.assertRaises(ValueError):
            post.data[0] = 9

    def test_inconsistent_distribution(self):
        post, lengths, _ = self.opened()
        with self.assertRaisesRegex(ValueError, 'Per-row'):
            lengths_from_columns(post, np.roll(lengths, 1))

    def test_external_pin(self):
        for field in ('digest', 'source', 'order'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.opened(**{field: '0' * 64})

    def test_forged_success(self):
        (self.logs / 'tf3001.log').write_bytes(b'{}\nExit 0\n')
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            self.opened()

    def test_failure_survives_done(self):
        save(self.base / 'failure.json', dict(error='Interrupted'))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.opened()

    def test_stop(self):
        (self.logs / 'tf3001.stop').touch()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.opened()

    def test_source_order_and_content(self):
        from test_l3_lex_cache import TEXT

        data = TEXT.replace(b'81\t', b'1\t').replace(b'7\t\n', b'70\t\n')
        expected = dict(rows=5, source=sha(data), order=sha(b'1\x009\x0015\x0047\x0070\x00'))
        path = self.base.parent / 'corpus'
        path.write_bytes(data)
        self.assertEqual(corpus_order(path, expected), expected['order'])
        with self.assertRaisesRegex(ValueError, 'Source identity'):
            corpus_order(path, dict(expected, source=sha(TEXT)))
        path.write_bytes(TEXT)
        with self.assertRaisesRegex(ValueError, 'Ascending'):
            corpus_order(path, PIN)

    def test_work_includes_unknowns(self):
        index = Lexical(*self.opened())
        rows = {'PI': [{'b', 'na'}, {'a'}, {'a', 'c'}], 'II': [{'na'}, {'nb'}, set()]}
        actual = lookup_work(index, rows)
        self.assertEqual(actual['PI']['requested'], 4)
        self.assertEqual(actual['PI']['present'], 3)
        self.assertEqual(actual['PI']['total'], 9)
        self.assertEqual(actual['II']['requested'], 2)
        self.assertEqual(actual['II']['total'], 0)
        self.assertEqual(actual['II']['zero'], 3)


if __name__ == '__main__':
    unittest.main()
