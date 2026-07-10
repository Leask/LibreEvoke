from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'evaluate_m1549_native_additive_top99_pg.py'
SPEC = importlib.util.spec_from_file_location('m1549_top99', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rename_policy_records_top99_identity() -> None:
    dataset = {
        'variants': {
            'dense': {},
            'additive_head95_bm25': {'quality': {}},
        }
    }

    result = MODULE.rename_policy(dataset)

    assert 'additive_head95_bm25' not in result['variants']
    assert 'additive_head99_bm25' in result['variants']
