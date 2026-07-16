from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'verify_m1960_surface_manifest.py'
)
SPEC = importlib.util.spec_from_file_location('m1960_verify', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def signature(path: Path) -> dict[str, object]:
    return {
        'name': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'size': path.stat().st_size,
    }


class M1960SurfaceManifestTest(unittest.TestCase):
    def make_surface(self, root: Path) -> None:
        dataset = 'tiny'
        outputs = []
        for name in MODULE.expected_output_names(dataset):
            path = root / name
            path.write_text(f'{name}\n', encoding='utf-8')
            outputs.append(signature(path))
        matrix_stats = {
            'columns': 16384,
            'empty_rows': 0,
            'max_nnz': 2,
            'mean_nnz': 2.0,
            'nnz': 4,
            'rows': 2,
        }
        manifest = {
            'checkpoint': {
                'signature': {
                    'sha256': MODULE.DEFAULT_CHECKPOINT_SHA256,
                },
            },
            'config': {
                'dataset': dataset,
                'document_active_k': 64,
                'feature_dim': 16384,
                'input_dim': 1024,
                'pplx_model': 'perplexity-ai/pplx-embed-v1-0.6B',
                'pplx_prefix': '',
                'query_active_k': 80,
                'query_k3': 8.0,
            },
            'inputs': {
                key: {'sha256': 'a' * 64, 'size': 1}
                for key in ('documents', 'qrels', 'queries')
            },
            'outputs': outputs,
            'schema': 'm1960_m190_checkpoint_surface_v1',
            'stats': {
                key: dict(matrix_stats)
                for key in (
                    'latent_documents',
                    'latent_queries',
                    'raw_documents',
                    'raw_queries',
                )
            },
        }
        (root / 'manifest.json').write_text(
            json.dumps(manifest),
            encoding='utf-8',
        )

    def verify(self, root: Path) -> dict[str, object]:
        return MODULE.verify_manifest(
            root,
            dataset='tiny',
            expected_checkpoint_sha256=MODULE.DEFAULT_CHECKPOINT_SHA256,
            document_active_k=64,
            query_active_k=80,
            feature_dim=16384,
            input_dim=1024,
        )

    def test_valid_surface_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_surface(root)
            result = self.verify(root)

        self.assertEqual(result['status'], 'verified')
        self.assertEqual(result['output_count'], 8)

    def test_modified_output_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_surface(root)
            (root / 'tiny.query_ids.txt').write_text(
                'modified\n',
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'size mismatch'):
                self.verify(root)


if __name__ == '__main__':
    unittest.main()
