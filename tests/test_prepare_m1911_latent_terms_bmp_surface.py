from __future__ import annotations

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "prepare_m1911_latent_terms_bmp_surface.py"
SPEC = importlib.util.spec_from_file_location("m1911_surface", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_load_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = MODULE.TopKSAE(
        input_dim=4,
        latent_dims=MODULE.native.LOCKED_LATENT_DIMS,
        active_k=MODULE.native.LOCKED_ACTIVE_K,
        decoder_bias=torch.zeros(4),
    )
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "schema": MODULE.CHECKPOINT_SCHEMA,
            "config": {
                "latent_dims": MODULE.native.LOCKED_LATENT_DIMS,
                "active_k": MODULE.native.LOCKED_ACTIVE_K,
            },
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    restored, config = MODULE.load_checkpoint(
        checkpoint,
        input_dim=4,
        device=torch.device("cpu"),
    )
    assert restored.latent_dims == MODULE.native.LOCKED_LATENT_DIMS
    assert int(config["active_k"]) == MODULE.native.LOCKED_ACTIVE_K


def test_locked_prefixes() -> None:
    args = Namespace(
        dataset="fiqa",
        bm25_k1=8.0,
        bm25_b=0.7,
        candidate_k=1_000,
        document_prefix="wrong: ",
        query_prefix=MODULE.QUERY_PREFIX,
    )
    with pytest.raises(ValueError, match="prefixes"):
        MODULE.validate_args(args)


def test_prepare_staging_restarts_owned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "surface"
    staging = tmp_path / "surface.partial"
    staging.mkdir()
    (staging / "partial.json").write_text(
        json.dumps(
            {
                "schema": MODULE.PARTIAL_SCHEMA,
                "target": str(output_dir.resolve()),
            }
        ),
        encoding="utf-8",
    )
    discard = staging / "discard.txt"
    discard.write_text("partial output", encoding="utf-8")

    actual = MODULE.prepare_staging(output_dir)

    assert actual == staging
    assert not discard.exists()
    marker = json.loads((staging / "partial.json").read_text(encoding="utf-8"))
    assert marker["schema"] == MODULE.PARTIAL_SCHEMA
    assert marker["target"] == str(output_dir.resolve())


def test_prepare_staging_rejects_unowned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "surface"
    staging = tmp_path / "surface.partial"
    staging.mkdir()
    (staging / "unrelated.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unowned"):
        MODULE.prepare_staging(output_dir)

    assert (staging / "unrelated.txt").read_text(encoding="utf-8") == "keep"
