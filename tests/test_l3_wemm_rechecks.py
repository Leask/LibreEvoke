"""Count complete evidence checks, not OS I/O or timings. Synthetic only."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import l3_dense_admit as admit
import l3_dense_inventory as inv
from l3_dense_pilot import schedule
from l3_supply_run import encode, save, sha
from l3_wemm_cost import ROWS, WIDTH_BYTES
import l3_wemm_successor as successor
from l3_wemm_stream import seal
import test_l3_wemm_successor as fixture


REPORTS = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
CHILD = 'from test_l3_wemm_rechecks import child; child()'


@contextmanager
def meter():
    count = Counter()
    audit, load, unique = admit.audit, np.load, np.unique
    field, read = inv.field, Path.read_bytes

    def check(plan, rows, spec):
        count['attempts'] += 1
        result = audit(plan, rows, spec)
        count.update(passes=1, source_bytes=spec.size, rows=spec.rows)
        return result

    def array(path, *args, **kwargs):
        result = load(path, *args, **kwargs)
        if isinstance(path, Path) and path.name == 'mapping.npz':
            count['mapping_loads'] += 1
        return result

    def distinct(keys, *args, **kwargs):
        if getattr(keys, 'dtype', None) == np.dtype('V32'):
            count['unique_keys'] += len(keys)
        return unique(keys, *args, **kwargs)

    def line(raw):
        count['window_slots'] += 1
        return field(raw)

    def data(path):
        buf = read(path)
        if path.suffix == '.npy' and path.parent.name == 'vectors':
            name = path.parents[1].name
            count[name] += 1
            count[name + '_bytes'] += len(buf)
        return buf

    with (patch.object(admit, 'audit', check), patch.object(np, 'load', array),
          patch.object(np, 'unique', distinct), patch.object(inv, 'field', line),
          patch.object(Path, 'read_bytes', data)):
        yield count


def child():
    # Carry the counters into the real child instead of assuming its work.
    fixture.CHILD = CHILD
    mode = sys.argv[4]
    with meter() as count:
        fixture.child()
    save(Path.cwd() / (mode + '.count.json'), dict(count))


def scenario():
    raw = [(REPORTS / f'l3-0-{name}.json').read_bytes() for name in ('u3001', 'e3001')]
    spec = inv.contract(*raw)
    spans = schedule(spec.unique, inv.samples(spec.unique))
    groups = []
    used = 0
    for i, (a, b) in enumerate(spans):
        if used + b - a > ROWS:
            groups.append((i, used))
            used = 0
        used += b - a
    groups.append((len(spans), used))
    n = len(groups)

    def cost(opens):
        return dict(opens=opens, sequential_bytes=spec.size * opens,
                    rows=spec.rows * opens, unique_keys=2 * spec.unique * opens,
                    pilot_payload=ROWS * WIDTH_BYTES * opens)

    return dict(segments=n, initial=groups[:2], tail=groups[-1],
                remaining=sum(x[1] for x in groups), one_open=cost(n),
                three_opens=cost(3 * n), successor_only=cost(3),
                independent_new_read=(spec.unique - ROWS) * WIDTH_BYTES)


class Ledger(fixture.Fixture):
    @classmethod
    def setUpClass(cls):
        proposal = successor.proposal

        def measured(*args):
            with meter() as cls.offer:
                return proposal(*args)

        with patch.object(successor, 'proposal', measured):
            super().setUpClass()
        with patch.object(fixture, 'CHILD', CHILD):
            cls.follow = cls.launch(cls.next_run, 'none')

    def test_replay(self):
        counts = dict(proposal=self.offer)
        for mode in ('start', 'work'):
            file = self.root / (mode + '.count.json')
            counts[mode] = json.loads(file.read_bytes())
        with meter() as counts['audit']:
            parts, report = self.audit()
        self.assertFalse(report['authorized'])
        with fixture.locks(self.root) as pair, meter() as counts['seal']:
            summary = seal(self.ref, parts, lambda: fixture.pilot.retained(pair))
        old = json.loads((REPORTS / 'l3-5-successor.json').read_bytes())['synthetic']
        self.assertEqual(sha(encode(summary['vectors'])), old['window_hash'])
        self.assertEqual(counts['start'], {})
        tail = fixture.N - 2 * ROWS
        for stage, reads in (('proposal', 0), ('work', 2), ('audit', 1), ('seal', 1)):
            want = Counter(window_slots=2 * ROWS + (tail if reads else 0))
            if stage != 'seal':
                want.update(attempts=1, passes=1, source_bytes=self.ref.spec.size,
                            rows=fixture.N + 2, mapping_loads=2, unique_keys=2 * fixture.N)
            for name, windows, slots in (('th3501', 16, ROWS), ('ti3501', 18, ROWS),
                                         ('tj3501', 2 * reads, tail * reads)):
                if windows:
                    want[name] = windows
                    want[name + '_bytes'] = slots * WIDTH_BYTES + windows * 128
            self.assertEqual(dict(counts[stage]), dict(want), stage)
        model = scenario()
        self.assertEqual(model['initial'], [(18, ROWS), (34, ROWS)])
        self.assertEqual(model['remaining'], 2293105)
        self.assertEqual(model['tail'][0], 4481)
        if __name__ == '__main__':
            print(encode(dict(counts=counts, scenario=model,
                              window_hash=old['window_hash'])).decode())

    def test_reject(self):
        wrong = ('0' * 64, *self.follow[2][1:])
        with meter() as early, self.assertRaisesRegex(ValueError, 'Independent pins'):
            self.audit(wrong)
        self.assertEqual(early, {})
        path = self.ref.source
        raw = path.read_bytes()
        last = raw.rindex(b'\n', 0, -1) + 1
        self.assertEqual(raw[last:last + 6], b'17266\t')
        try:
            path.write_bytes(raw[:last] + b'9' + raw[last + 1:])
            with meter() as bad, self.assertRaisesRegex(ValueError, 'Documents'):
                self.audit()
            self.assertEqual(bad, Counter(attempts=1, mapping_loads=1,
                                          unique_keys=fixture.N))
        finally:
            path.write_bytes(raw)


if __name__ == '__main__':
    unittest.main()
