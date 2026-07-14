from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "train_m1914_granite_fixed_support_calibrator.py"
SPEC = importlib.util.spec_from_file_location("m1914_train", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def simple_features() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    term_ids = torch.full((1, 9, 2), -1, dtype=torch.long)
    query = torch.zeros((1, 9, 2))
    document = torch.zeros((1, 9, 2))
    term_ids[0, 0, 0] = 3
    query[0, 0, 0] = 2.0
    document[0, 0, 0] = 5.0
    term_ids[0, 1, 0] = 4
    query[0, 1, 0] = 3.0
    document[0, 1, 0] = 2.0
    return term_ids, query, document


@pytest.mark.parametrize("branch", MODULE.BRANCHES)
def test_initial_calibrator_matches_frozen_dot_product(branch: str) -> None:
    model = MODULE.FixedSupportCalibrator(branch)
    term_ids, query, document = simple_features()
    scores = model(term_ids, query, document)
    assert scores[0, :2].tolist() == pytest.approx([10.0, 6.0])
    assert scores[0, 2:].tolist() == pytest.approx([0.0] * 7)


def test_diagonal_scale_changes_only_existing_support() -> None:
    model = MODULE.FixedSupportCalibrator("diagonal")
    with torch.no_grad():
        model.raw_term_log_scale[4] = 10.0
    term_ids, query, document = simple_features()
    scores = model(term_ids, query, document)
    assert scores[0, 0].item() == pytest.approx(10.0)
    assert scores[0, 1].item() > 6.0
    assert scores[0, 2:].detach().tolist() == pytest.approx([0.0] * 7)


def test_eligibility_requires_ranking_improvement() -> None:
    baseline = {
        "positive_pairwise": 0.7,
        "teacher_top1_agreement": 0.5,
    }
    kl_only = {
        "positive_pairwise": 0.7,
        "teacher_top1_agreement": 0.5,
        "finite": 1.0,
    }
    improved = dict(kl_only, positive_pairwise=0.71)
    assert not MODULE.eligible(kl_only, baseline)
    assert MODULE.eligible(improved, baseline)


def test_selection_key_prioritizes_pairwise_before_kl() -> None:
    left = {
        "positive_pairwise": 0.71,
        "teacher_top1_agreement": 0.5,
        "positive_top1": 0.4,
        "teacher_kl": 2.0,
    }
    right = dict(left, positive_pairwise=0.70, teacher_kl=0.1)
    assert MODULE.selection_key(left) > MODULE.selection_key(right)
