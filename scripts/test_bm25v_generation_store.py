#!/usr/bin/env python3

from __future__ import annotations

import tempfile
from pathlib import Path

import benchmark_bm25v_oracle as oracle
import bm25v_generation_store as store


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def generation(generation_id: int) -> oracle.QuantizedVectorGeneration:
    docs = [
        oracle.Document(1, (), (), (0.0, 1.0, 2.0), 2024, 'test'),
        oracle.Document(2, (), (), (1.0, 2.0, 3.0), 2024, 'test'),
        oracle.Document(3, (), (), (2.0, 3.0, 4.0), 2024, 'test'),
    ]
    return oracle.build_quantized_vector_generation(
        docs,
        [],
        levels=256,
        generation_id=generation_id,
    )


def segment_files(root: Path) -> list[str]:
    return sorted(path.name for path in root.glob(f'*{store.SEGMENT_SUFFIX}'))


def assert_crash_preserves_old_generation(crash_at: str) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        first = store.publish_generation(root, generation(1))

        try:
            store.publish_generation(root, generation(2), crash_at=crash_at)
        except RuntimeError:
            pass
        else:
            raise AssertionError('simulated crash should raise RuntimeError')

        recovered = store.recover_store(root)

        assert_true(recovered is not None, 'old generation should recover')
        assert_true(
            recovered.generation_id == first.generation_id,
            'recovery should keep the old generation before manifest publish',
        )
        assert_true(
            segment_files(root) == [first.segment_file],
            'recovery should remove uncommitted segment files',
        )


def test_publish_and_recover_current_generation() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        published = store.publish_generation(root, generation(1))
        recovered = store.recover_store(root)

        assert_true(recovered is not None, 'generation should recover')
        assert_true(
            recovered.generation_id == published.generation_id,
            'recovered generation should match published generation',
        )
        assert_true(
            segment_files(root) == [published.segment_file],
            'only active segment should remain after recovery',
        )


def test_publish_replaces_old_generation_atomically() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        store.publish_generation(root, generation(1))
        second = store.publish_generation(root, generation(2))
        recovered = store.recover_store(root)

        assert_true(recovered is not None, 'new generation should recover')
        assert_true(
            recovered.generation_id == second.generation_id,
            'new manifest should point at the new generation',
        )
        assert_true(
            segment_files(root) == [second.segment_file],
            'old segment should be retired after new publish',
        )


def test_crash_after_segment_tmp_preserves_old_generation() -> None:
    assert_crash_preserves_old_generation('after_segment_tmp')


def test_crash_after_segment_publish_preserves_old_generation() -> None:
    assert_crash_preserves_old_generation('after_segment_publish')


def test_crash_after_manifest_tmp_preserves_old_generation() -> None:
    assert_crash_preserves_old_generation('after_manifest_tmp')


def main() -> None:
    test_publish_and_recover_current_generation()
    test_publish_replaces_old_generation_atomically()
    test_crash_after_segment_tmp_preserves_old_generation()
    test_crash_after_segment_publish_preserves_old_generation()
    test_crash_after_manifest_tmp_preserves_old_generation()
    print('bm25v generation store tests passed')


if __name__ == '__main__':
    main()
