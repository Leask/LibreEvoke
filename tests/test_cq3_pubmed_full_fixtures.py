from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures' / 'cq3_pubmed_full'
TRACE_SOURCE = (ROOT / 'src' / 'ii42_am.c').read_text(encoding='utf-8')


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding='utf-8')


def test_run_fixture_records_complete_hits_and_memory() -> None:
    source = fixture('run.sql')

    assert "SET application_name = :'route';" in source
    assert 'FOR attempt_index IN 1..10 LOOP' in source
    assert 'SELECT count(*)::int4' in source
    assert 'FROM pg_backend_memory_contexts' in source
    assert 'ii42_query_trace_internal()' in source


def test_compare_uses_only_exported_trace_fields() -> None:
    source = fixture('compare.sql')
    trace_fields = (
        'memory_bytes',
        'filtered_bmp_allowed_blocks',
        'filtered_bmp_allowed_superblocks',
        'filtered_bmp_matching_ref_count',
        'filtered_bmp_matching_super_ref_count',
        'semantic_bmp_ref_reads',
        'semantic_bmp_record_reads',
        'blocks_considered',
        'blocks_scored',
        'blocks_skipped',
        'semantic_bmp_postings_examined',
        'postings_examined',
        'documents_examined',
        'semantic_bmp_query_bytes',
        'semantic_bmp_direct_flat_filtered',
    )

    for field in trace_fields:
        assert f"trace->>'{field}'" in source
        assert f'\\"{field}\\"' in TRACE_SOURCE
    assert "trace->>'topk_complete'" not in source
    assert 'bool_and(hit_count = 50)' in source


def test_compare_requires_bit_identical_scores() -> None:
    source = fixture('compare.sql')

    assert 'baseline.doc_ord IS DISTINCT FROM candidate.doc_ord' in source
    assert 'float8send(baseline.score) IS DISTINCT FROM' in source
    assert 'float8send(candidate.score)' in source
