from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "summarize_m1914_granite_transfer_native.py"
SPEC = importlib.util.spec_from_file_location("m1914_transfer_summary", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def native(quality: dict[str, float], p95: float = 10.0) -> dict:
    return {
        "quality": {"official_bmp": quality},
        "exactness": {
            "strict_boundary_match_ratio": 1.0,
            "returned_score_match_ratio": 1.0,
        },
        "latency": {"bmp": {"p95_ms": p95}},
        "index": {"bytes": 100},
    }


def test_transfer_gate_accepts_safe_macro_gain() -> None:
    parent_quality = {
        "ndcg_at_10": 0.3,
        "map_at_100": 0.2,
        "recall_at_100": 0.6,
        "mrr_at_20": 0.4,
        "candidate_upper_bound": 0.8,
        "touched_upper_bound": 0.8,
    }
    calibrated_quality = {
        **parent_quality,
        "ndcg_at_10": 0.31,
        "map_at_100": 0.21,
        "recall_at_100": 0.599,
    }
    rows = [
        {
            "dataset": dataset,
            "parent": native(parent_quality),
            "calibrated": native(calibrated_quality),
            "parent_quality": parent_quality,
            "calibrated_quality": calibrated_quality,
            "delta": MODULE.delta(parent_quality, calibrated_quality),
        }
        for dataset in MODULE.DATASETS
    ]
    result = MODULE.transfer_gate(rows)
    assert result["pass"]


def test_transfer_gate_rejects_two_head_harms_on_one_row() -> None:
    parent_quality = {
        "ndcg_at_10": 0.3,
        "map_at_100": 0.2,
        "recall_at_100": 0.6,
        "mrr_at_20": 0.4,
        "candidate_upper_bound": 0.8,
        "touched_upper_bound": 0.8,
    }
    harmed = {
        **parent_quality,
        "ndcg_at_10": 0.298,
        "map_at_100": 0.198,
        "recall_at_100": 0.601,
    }
    rows = [
        {
            "dataset": dataset,
            "parent": native(parent_quality),
            "calibrated": native(harmed),
            "parent_quality": parent_quality,
            "calibrated_quality": harmed,
            "delta": MODULE.delta(parent_quality, harmed),
        }
        for dataset in MODULE.DATASETS
    ]
    result = MODULE.transfer_gate(rows)
    assert not result["pass"]
    assert result["severe_head_harm"]
