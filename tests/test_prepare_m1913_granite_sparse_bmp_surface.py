from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "prepare_m1913_granite_sparse_bmp_surface.py"
SPEC = importlib.util.spec_from_file_location("m1913_surface", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_load_model_uses_compatible_torch_dtype_keyword(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *_args: object, **_kwargs: object) -> object:
            return object()

    class FakeModel:
        @classmethod
        def from_pretrained(cls, *_args: object, **kwargs: object) -> "FakeModel":
            captured.update(kwargs)
            return cls()

        def to(self, _device: torch.device) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

        def parameters(self) -> list[torch.Tensor]:
            return []

    transformers = types.SimpleNamespace(
        AutoModelForMaskedLM=FakeModel,
        AutoTokenizer=FakeTokenizer,
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    MODULE.load_model(Path("/tmp/model"), torch.device("cpu"))

    assert captured["torch_dtype"] == torch.float32
    assert "dtype" not in captured


def test_select_active_dimensions_matches_topk_values() -> None:
    pooled = torch.tensor([[0.0, 4.0, 2.0, 3.0, 1.0]])
    values, indices = MODULE.select_active_dimensions(pooled, 3)
    assert values.tolist() == [[4.0, 3.0, 2.0]]
    assert indices.tolist() == [[1, 3, 2]]


def test_select_active_dimensions_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="vocabulary range"):
        MODULE.select_active_dimensions(torch.zeros(1, 5), 6)


def test_sparse_statistics_reports_native_shape() -> None:
    matrix = sparse.csr_matrix(
        ([1.0, 2.0, 3.0], [0, 1, 1], [0, 2, 3]),
        shape=(2, 4),
    )
    result = MODULE.sparse_statistics(matrix)
    assert result["rows"] == 2
    assert result["nonzeros"] == 3
    assert result["mean_nonzero"] == 1.5
    assert result["active_vocabulary"] == 2
    assert result["max_df_ratio"] == 1.0
