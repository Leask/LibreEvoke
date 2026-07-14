import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import prune_m1920_checkpoint_surface as module


def write_surface(path: Path) -> None:
    with path.open('wb') as handle:
        np.savez_compressed(
            handle,
            data=np.asarray([0.01, 0.05, 0.06, 0.2], dtype=np.float32),
            indices=np.asarray([0, 2, 1, 2], dtype=np.int32),
            indptr=np.asarray([0, 2, 4], dtype=np.int32),
            shape=np.asarray([2, 3], dtype=np.int64),
            format=np.asarray(b'csr'),
        )


def test_prune_csr_rebuilds_indptr() -> None:
    arrays = {
        'data': np.asarray([0.01, 0.06, 0.2], dtype=np.float32),
        'indices': np.asarray([0, 1, 2], dtype=np.int32),
        'indptr': np.asarray([0, 1, 3], dtype=np.int32),
        'shape': np.asarray([2, 3], dtype=np.int64),
        'format': np.asarray(b'csr'),
    }

    result = module.prune_csr(arrays, threshold=0.05)

    assert result['data'].tolist() == pytest.approx([0.06, 0.2])
    assert result['indices'].tolist() == [1, 2]
    assert result['indptr'].tolist() == [0, 0, 2]


def test_run_writes_auditable_surface(tmp_path: Path) -> None:
    source = tmp_path / 'source.npz'
    output = tmp_path / 'output.npz'
    manifest = tmp_path / 'manifest.json'
    write_surface(source)

    payload = module.run(
        argparse.Namespace(
            input=source,
            output=output,
            threshold=0.05,
            manifest_output=manifest,
        )
    )

    assert payload['before']['nonzero'] == 4
    assert payload['after']['nonzero'] == 2
    assert payload['after']['max_df_ratio'] == 0.5
    assert json.loads(manifest.read_text())['output']['size'] > 0
