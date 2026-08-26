from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AM_SOURCE = (ROOT / 'src' / 'ii42_am.c').read_text(encoding='utf-8')
BENCHMARK_SOURCE = (
    ROOT / 'scripts' / 'benchmark_semantic_essential_maxscore.py'
).read_text(encoding='utf-8')
LIFECYCLE_SOURCE = (
    ROOT / 'scripts' / 'test_convergent_sae_lifecycle_smoke.py'
).read_text(encoding='utf-8')


def test_alpha_mass_profile_is_hidden_and_disabled_by_default() -> None:
    assert 'ii42.test_build_semantic_document_alpha_mass' in AM_SOURCE
    assert 'static double ii42_test_build_semantic_document_alpha_mass = 1.0;' in (
        AM_SOURCE
    )
    assert 'GUC_NOT_IN_SAMPLE' in AM_SOURCE
    profile_definition = AM_SOURCE.split(
        '"ii42.test_build_semantic_document_alpha_mass"',
        1,
    )[1].split(');', 1)[0]
    assert 'PGC_POSTMASTER' in profile_definition


def test_alpha_mass_profile_covers_build_and_eventual_completion() -> None:
    assert 'ii42_am_semantic_pair_alpha_mass_keep_count(' in AM_SOURCE
    assert (
        'target = ii42_test_build_semantic_document_alpha_mass * total;'
        in AM_SOURCE
    )
    assert 'keep = Min(keep, index + 1);' in AM_SOURCE


def test_native_benchmark_records_alpha_mass_and_index_size() -> None:
    assert "'--build-alpha-mass'" in BENCHMARK_SOURCE
    assert "'build_alpha_mass': args.build_alpha_mass" in BENCHMARK_SOURCE
    assert "'index_size_bytes': built_index_size_bytes" in BENCHMARK_SOURCE
    assert "'--runtime-accelerator'" in BENCHMARK_SOURCE
    assert "'runtime_accelerator_count':" in BENCHMARK_SOURCE
    assert "'--exact-only'" in BENCHMARK_SOURCE
    assert "'--product-route'" in BENCHMARK_SOURCE
    assert "'product_route': args.product_route" in BENCHMARK_SOURCE
    assert 'product route requires exact-only evaluation' in BENCHMARK_SOURCE
    assert "'accelerator_activation_rate':" in BENCHMARK_SOURCE
    assert "'accelerator_forward_bytes_mean':" in BENCHMARK_SOURCE
    assert "'map_100': average_precision" in BENCHMARK_SOURCE


def test_native_benchmark_preserves_empty_documents() -> None:
    assert 'row_text(row, allow_empty=True)' in BENCHMARK_SOURCE
    assert "text = row_text(query)" in BENCHMARK_SOURCE


def test_lifecycle_smoke_can_exercise_alpha_mass_profile() -> None:
    assert "'--build-alpha-mass'" in LIFECYCLE_SOURCE
    assert (
        'ii42.test_build_semantic_document_alpha_mass = '
        in LIFECYCLE_SOURCE
    )
    assert "'build_alpha_mass': args.build_alpha_mass" in LIFECYCLE_SOURCE
