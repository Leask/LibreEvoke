from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "prepare_m1911_nomic_activation_cache.py"
SPEC = importlib.util.spec_from_file_location("m1911_cache", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakeTokenizer:
    def __call__(self, text: str, *, add_special_tokens: bool) -> dict:
        assert not add_special_tokens
        return {"input_ids": list(range(1, len(text.split()) + 1))}

    @staticmethod
    def num_special_tokens_to_add(*, pair: bool) -> int:
        assert not pair
        return 2

    @staticmethod
    def build_inputs_with_special_tokens(values: list[int]) -> list[int]:
        return [101, *values, 102]

    @staticmethod
    def get_special_tokens_mask(
        values: list[int],
        *,
        already_has_special_tokens: bool,
    ) -> list[int]:
        assert already_has_special_tokens
        assert values[0] == 101
        assert values[-1] == 102
        return [1, *([0] * (len(values) - 2)), 1]


def test_stable_bucket_is_deterministic() -> None:
    first = MODULE.stable_bucket(7, "the same text")
    second = MODULE.stable_bucket(7, "the same text")
    changed = MODULE.stable_bucket(8, "the same text")
    assert first == second
    assert first != changed
    assert 0 <= first < 10_000


def test_passage_ids_preserve_all_content() -> None:
    tokenizer = FakeTokenizer()
    passages = MODULE.passage_ids(
        tokenizer,
        "a b c d e f g h i",
        prefix="document prefix",
        max_length=8,
    )
    assert len(passages) == 3
    assert all(len(row) <= 8 for row in passages)
    content_tokens = sum(len(row) - 4 for row in passages)
    assert content_tokens == 9


def test_activation_token_count_excludes_only_special_tokens() -> None:
    tokenizer = FakeTokenizer()
    token_ids = tokenizer.build_inputs_with_special_tokens([1, 2, 3])
    assert MODULE.activation_token_count(tokenizer, token_ids) == 3


def test_prepare_staging_restarts_only_owned_partial(tmp_path: Path) -> None:
    target = tmp_path / "cache"
    first = MODULE.prepare_staging(target)
    (first / "discard-me").write_text("partial", encoding="utf-8")
    second = MODULE.prepare_staging(target)
    assert first == second
    assert not (second / "discard-me").exists()
    marker = MODULE.json.loads((second / "partial.json").read_text(encoding="utf-8"))
    assert marker["schema"] == MODULE.PARTIAL_SCHEMA


def test_prepare_staging_refuses_unowned_partial(tmp_path: Path) -> None:
    target = tmp_path / "cache"
    partial = tmp_path / "cache.partial"
    partial.mkdir()
    with pytest.raises(RuntimeError, match="unowned"):
        MODULE.prepare_staging(target)
