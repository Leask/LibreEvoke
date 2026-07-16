from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'materialize_m1961_m190_df_pruned_queries.py'
)
SPEC = importlib.util.spec_from_file_location('materialize_m1961', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class MaterializeM1961Tests(unittest.TestCase):
    def test_materialize_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            surface = run_root / 'surfaces' / 'toy'
            surface.mkdir(parents=True)
            documents = sparse.csr_matrix(np.asarray([
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]))
            queries = sparse.csr_matrix(np.asarray([[0.5, 0.4, 0.3]]))
            sparse.save_npz(surface / 'toy.sae.documents.npz', documents)
            sparse.save_npz(surface / 'toy.sae.queries.npz', queries)
            (surface / 'toy.query_ids.txt').write_text('q1\n')
            row = {
                'atom_ids': [0, 1, 2],
                'atom_impacts': [0.5, 0.4, 0.3],
                'id': 'q1',
                'metadata': {'route': 'source'},
                'text': 'query',
            }
            (surface / 'toy.sae.queries.jsonl').write_text(
                json.dumps(row) + '\n'
            )
            (surface / 'manifest.json').write_text(json.dumps({
                'checkpoint': {'signature': {'sha256': 'checkpoint'}},
                'schema': 'source',
            }))

            payload = MODULE.materialize(run_root, 'toy')
            verified = MODULE.verify(run_root, 'toy')

            output_path, _ = MODULE.output_paths(run_root, 'toy')
            output = json.loads(output_path.read_text())
            self.assertEqual(output['atom_ids'], [1, 2])
            self.assertEqual(payload, verified)
            self.assertEqual(payload['stats']['zero_query_count'], 0)
            self.assertAlmostEqual(
                payload['stats']['retained_touch_ratio'],
                1.0 / 6.0,
            )
            self.assertEqual(
                payload['stats']['source_touch_stats']['p95'],
                12.0,
            )
            self.assertEqual(
                payload['stats']['retained_touch_stats']['p95'],
                2.0,
            )
            self.assertAlmostEqual(
                payload['stats']['touch_reduction']['p95'],
                5.0 / 6.0,
            )

    def test_validate_row_rejects_support_drift(self) -> None:
        row = {
            'atom_ids': [1],
            'atom_impacts': [0.5],
            'id': 'q1',
        }
        with self.assertRaisesRegex(ValueError, 'supports differ'):
            MODULE.validate_row(
                row,
                expected_id='q1',
                expected_indices=np.asarray([2]),
                expected_values=np.asarray([0.5]),
            )


if __name__ == '__main__':
    unittest.main()
