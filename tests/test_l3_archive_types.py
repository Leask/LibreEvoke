"""Offline type recovery for public aggregate reports, not production admission."""

from hashlib import sha256
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
ARCHIVES = {
    'tc3101': ('l3-1-first.json', 'fit', 'receipt_sha'),
    'tp3202': ('l3-2-policy.json', 'verified', 'pin'),
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def replay(receipt, kinds):
    remaining = iter(kinds)

    def decode(value):
        if type(value) is dict:
            return {key: decode(value[key]) for key in sorted(value)}
        if type(value) is list:
            return [decode(item) for item in value]
        if type(value) is not int:  # Never coerce a boolean or non-integral float.
            return value
        kind = next(remaining, None)
        if kind == 'i':
            return value
        if kind == 'd' and float(value) == value:
            return float(value)
        raise ValueError('Missing or invalid numeric type')

    recovered = decode(receipt)
    if next(remaining, None) is not None:
        raise ValueError('Unused numeric type')
    return sha256(canonical(recovered)).hexdigest()


class ArchiveTypes(unittest.TestCase):
    def test_original_bytes(self):
        observations = json.loads((ROOT / 'l3-4-receipts.json').read_bytes())['observations']
        self.assertEqual(set(observations), set(ARCHIVES))
        for run, (name, stage, key) in ARCHIVES.items():
            witness = observations[run]
            archive = (ROOT / name).read_bytes()
            self.assertEqual(sha256(archive).hexdigest(), witness['archive_sha256'])
            item = json.loads(archive)[stage]
            receipt = item['receipt']
            self.assertEqual(receipt['run'], run)
            self.assertEqual(item[key], witness['raw_sha256'])
            actual = sha256(canonical(receipt)).hexdigest()
            self.assertEqual(actual, witness['integer_rendering_sha256'])
            self.assertNotEqual(actual, item[key])
            kinds = witness['kinds']
            self.assertEqual(replay(receipt, kinds), item[key])
            for i, value in enumerate(kinds):
                other = 'i' if value == 'd' else 'd'
                altered = kinds[:i] + other + kinds[i + 1:]
                self.assertNotEqual(replay(receipt, altered), item[key])

    def test_strict_types(self):
        for kinds in ('i', 'iiX', 'iii', 'id'):
            with self.assertRaises(ValueError):
                replay([True, 0, 2**53 + 1, None], kinds)
        self.assertEqual(replay({'z': 3, 'a': [False, 1, 1.5]}, 'di'),
                         sha256(canonical({'a': [False, 1., 1.5], 'z': 3})).hexdigest())
