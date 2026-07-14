from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "train_m1905_paired_standard_splade_full_ramp.py"
SPEC = importlib.util.spec_from_file_location("m1905_full_ramp", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
m1905 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = m1905
SPEC.loader.exec_module(m1905)


def metrics(pairwise: float, top1: float, max_df: float, nnz: float) -> dict:
    return {
        "pairwise_agreement": pairwise,
        "positive_top1": top1,
        "document_cost": {
            "max_df": max_df,
            "mean_nonzero": nnz,
        },
    }


def branch(step: int, row: dict | None) -> dict:
    return {
        "selected_step": step,
        "confirmation": row,
    }


def test_comparison_gate_requires_post_ramp_checkpoints() -> None:
    result = m1905.comparison_gate(
        branch(4000, metrics(0.80, 0.50, 0.5, 100)),
        branch(4000, metrics(0.81, 0.52, 0.5, 100)),
        ramp_steps=6000,
    )
    assert not result["comparable_post_ramp_checkpoints"]
    assert result["decision"] == "inconclusive_missing_post_ramp_checkpoint"


def test_comparison_gate_detects_standard_only_post_ramp_survivor() -> None:
    result = m1905.comparison_gate(
        branch(6000, metrics(0.80, 0.50, 0.5, 100)),
        branch(4000, metrics(0.81, 0.52, 0.5, 100)),
        ramp_steps=6000,
    )
    assert result["standard_splade_dominates"]
    assert not result["sae_specific_progress"]
    assert result["decision"] == "standard_splade_only_post_ramp_survivor"


def test_comparison_gate_detects_sae_only_post_ramp_survivor() -> None:
    result = m1905.comparison_gate(
        branch(4000, metrics(0.80, 0.50, 0.5, 100)),
        branch(6000, metrics(0.81, 0.52, 0.5, 100)),
        ramp_steps=6000,
    )
    assert result["sae_specific_progress"]
    assert not result["standard_splade_dominates"]
    assert result["decision"] == "sae_only_post_ramp_survivor"


def test_comparison_gate_detects_sae_specific_progress() -> None:
    result = m1905.comparison_gate(
        branch(6000, metrics(0.80, 0.50, 0.50, 100)),
        branch(8000, metrics(0.82, 0.53, 0.51, 110)),
        ramp_steps=6000,
    )
    assert result["sae_specific_progress"]
    assert not result["standard_splade_dominates"]
    assert result["decision"] == "sae_specific_progress"


def test_comparison_gate_rejects_costly_ranking_gain() -> None:
    result = m1905.comparison_gate(
        branch(6000, metrics(0.80, 0.50, 0.50, 100)),
        branch(8000, metrics(0.82, 0.53, 0.60, 130)),
        ramp_steps=6000,
    )
    assert not result["sae_specific_progress"]
    assert result["decision"] == "inconclusive_non_dominating_frontiers"


def test_locked_config_rejects_schedule_drift() -> None:
    args = argparse.Namespace(
        smoke=False,
        train_rows=10_000,
        selection_rows=128,
        confirmation_rows=512,
        ir_steps=10_000,
        ir_batch_size=8,
        ir_learning_rate=2.0e-5,
        weight_decay=0.01,
        ir_warmup_steps=40,
        flops_ramp_steps=5_999,
        lambda_query=0.06,
        lambda_document=0.04,
        margin_weight=0.05,
        max_grad_norm=1.0,
        query_max_length=32,
        document_max_length=256,
        eval_batch_size=2,
        seed=1903,
    )
    with pytest.raises(ValueError, match="flops_ramp_steps"):
        m1905.validate_locked_config(args)


def test_prepare_staging_restarts_owned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    staging = tmp_path / "run.partial"
    staging.mkdir()
    (staging / "partial.json").write_text(
        json.dumps(
            {
                "schema": m1905.PARTIAL_SCHEMA,
                "target": str(output_dir.resolve()),
            }
        ),
        encoding="utf-8",
    )
    discard = staging / "discard.pt"
    discard.write_text("partial output", encoding="utf-8")

    actual = m1905.prepare_staging(output_dir)

    assert actual == staging
    assert not discard.exists()
    marker = json.loads((staging / "partial.json").read_text(encoding="utf-8"))
    assert marker["schema"] == m1905.PARTIAL_SCHEMA


def test_prepare_staging_rejects_unowned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    staging = tmp_path / "run.partial"
    staging.mkdir()
    (staging / "unrelated.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unowned"):
        m1905.prepare_staging(output_dir)

    assert (staging / "unrelated.txt").read_text(encoding="utf-8") == "keep"
