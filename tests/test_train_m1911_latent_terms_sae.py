from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "train_m1911_latent_terms_sae.py"
SPEC = importlib.util.spec_from_file_location("m1911_sae", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_learning_rate_schedule() -> None:
    assert MODULE.learning_rate_scale(1, 100, 10) == 0.1
    assert MODULE.learning_rate_scale(10, 100, 10) == 1.0
    assert math.isclose(MODULE.learning_rate_scale(100, 100, 10), 0.0)


def test_topk_sae_shape_and_decoder_norm() -> None:
    model = MODULE.TopKSAE(
        input_dim=4,
        latent_dims=8,
        active_k=2,
        decoder_bias=torch.zeros(4),
    )
    inputs = torch.randn(3, 4)
    reconstruction, values, indices, pre = model(inputs)
    assert reconstruction.shape == inputs.shape
    assert values.shape == (3, 2)
    assert indices.shape == (3, 2)
    assert pre.shape == (3, 8)
    assert torch.all(values >= 0)
    model.normalize_decoder()
    norms = torch.linalg.vector_norm(model.decoder_weight, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1.0e-6)


def test_aux_loss_is_finite() -> None:
    model = MODULE.TopKSAE(
        input_dim=4,
        latent_dims=8,
        active_k=2,
        decoder_bias=torch.zeros(4),
    )
    inputs = torch.randn(3, 4)
    reconstruction, _values, _indices, pre = model(inputs)
    dead = torch.tensor([True, True, False, False, False, False, False, False])
    loss = MODULE.aux_loss(
        model,
        inputs,
        reconstruction,
        pre,
        dead,
        aux_k=2,
    )
    assert torch.isfinite(loss)


def test_chunked_decoder_matches_materialized_reference() -> None:
    torch.manual_seed(7)
    model = MODULE.TopKSAE(
        input_dim=5,
        latent_dims=23,
        active_k=3,
        decoder_bias=torch.zeros(5),
    )
    indices = torch.stack((torch.randperm(23)[:19], torch.randperm(23)[:19]))
    expected_values = torch.rand(2, 19, requires_grad=True)
    expected_weight = model.decoder_weight.detach().clone().requires_grad_(True)
    expected = torch.einsum(
        "bk,bkh->bh",
        expected_values,
        expected_weight[indices],
    )
    expected.sum().backward()

    actual_values = expected_values.detach().clone().requires_grad_(True)
    actual = model.decode_sparse(actual_values, indices, add_bias=False)
    actual.sum().backward()

    assert torch.allclose(actual, expected.detach(), atol=1.0e-7)
    assert torch.allclose(actual_values.grad, expected_values.grad, atol=1.0e-7)
    assert torch.allclose(
        model.decoder_weight.grad,
        expected_weight.grad,
        atol=1.0e-7,
    )


def test_resume_round_trip_restores_training_state(tmp_path: Path) -> None:
    model = MODULE.TopKSAE(
        input_dim=4,
        latent_dims=8,
        active_k=2,
        decoder_bias=torch.zeros(4),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    identity = {"seed": 1911, "surface": {"tokens": 8}}
    expected = model.encoder_bias.detach().clone()
    path = tmp_path / "seed.resume.pt"
    MODULE.save_resume(
        path,
        identity=identity,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=5,
        epoch=1,
        batch_index=2,
        tokens_seen=20,
        last_active=torch.arange(8),
        history=[{"step": 5}],
    )
    with torch.no_grad():
        model.encoder_bias.add_(1.0)
    payload = MODULE.load_resume(
        path,
        identity=identity,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )
    assert payload["step"] == 5
    assert payload["epoch"] == 1
    assert payload["batch_index"] == 2
    assert torch.equal(model.encoder_bias, expected)


def test_resume_rejects_identity_drift(tmp_path: Path) -> None:
    model = MODULE.TopKSAE(
        input_dim=4,
        latent_dims=8,
        active_k=2,
        decoder_bias=torch.zeros(4),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    path = tmp_path / "seed.resume.pt"
    MODULE.save_resume(
        path,
        identity={"seed": 1911},
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=0,
        epoch=0,
        batch_index=0,
        tokens_seen=0,
        last_active=torch.zeros(8, dtype=torch.int64),
        history=[],
    )
    try:
        MODULE.load_resume(
            path,
            identity={"seed": 1912},
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
    except ValueError as exc:
        assert "identity mismatch" in str(exc)
    else:
        raise AssertionError("resume identity drift should fail")
