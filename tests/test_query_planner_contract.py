from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def current_sql() -> str:
    control = (REPO_ROOT / 'ii42.control').read_text(encoding='utf-8')
    version = control.split("default_version = '", 1)[1].split("'", 1)[0]
    return (REPO_ROOT / 'sql' / f'ii42--{version}.sql').read_text(
        encoding='utf-8'
    )


def test_top_k_query_functions_use_bounded_row_estimates() -> None:
    sql = current_sql()

    function_names = (
        'ii42_query_ids',
        'ii42_query_tokens',
        'ii42_field_aware_query_tokens',
        'ii42_field_aware_query',
        'ii42_query',
    )

    for function_name in function_names:
        start = sql.index(f'CREATE FUNCTION {function_name}(')
        end = sql.find('\nCREATE FUNCTION ', start + 1)
        if end < 0:
            end = len(sql)
        assert 'ROWS 100' in sql[start:end]

    search_start = sql.index(
        'CREATE FUNCTION ii42_search(\n'
        '    index_name regclass,\n'
        '    query_text text,\n'
        '    k int4,'
    )
    search_end = sql.find('\nCREATE FUNCTION ', search_start + 1)
    assert 'ROWS 100' in sql[search_start:search_end]


def test_planner_native_probe_is_isolated_and_fail_closed() -> None:
    sql = current_sql()
    planner = (REPO_ROOT / 'src' / 'ii42_planner.c').read_text(
        encoding='utf-8'
    )

    assert 'CREATE FUNCTION ii42_search(index_name regclass' in sql
    assert 'COMMENT ON FUNCTION ii42_search(regclass, text, text[], real[])' in sql
    assert 'LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE' in sql
    assert 'PG_FUNCTION_INFO_V1(ii42_search_marker)' in planner
    assert 'strcmp(function_name, "ii42_search") == 0' in planner
    assert 'function->funcresulttype != FLOAT4OID' in planner
    assert 'create_upper_paths_hook = ii42_create_upper_paths' in planner
    assert 'ii42_previous_upper_paths_hook(' in planner
    assert 'stage != UPPERREL_ORDERED' in planner
    assert 'ii42.enable_planner_native' in planner
    assert 'true,\n        PGC_USERSET' in planner
    assert 'table_tuple_fetch_row_version(' in planner
    assert 'SPI_execute_with_args(' not in planner
    assert 'ii42_am_query_text(' in planner
    assert 'create_projection_path(' in planner
    assert 'path->custom_restrictinfo = list_copy(' in planner
    assert 'path->path.parent = output_relation' in planner
    assert 'path->path.pathtarget = root->upper_targets[UPPERREL_ORDERED]' in planner
    assert 'scan->scan.scanrelid = scan_relation_id' in planner
    assert 'SelfItemPointerAttributeNumber' in planner
    assert 'bms_num_members(root->all_baserels) != 1' in planner
    assert 'list_length(query->sortClause) != 1' in planner
    assert 'query->limitOption != LIMIT_OPTION_COUNT' in planner
    assert 'query->hasForUpdate' in planner
    assert 'query->hasRowSecurity' in planner
    assert 'contain_var_clause(argument)' in planner
    assert 'contain_volatile_functions(argument)' in planner
    assert 'root->glob->relationOids = lappend_oid(' in planner
    assert 'ExecInitNode(' in planner
    assert 'ExecReScan(' in planner
    assert 'ExecEndNode(' in planner
    assert 'getExtensionOfObject(ProcedureRelationId' in planner
    assert 'index->relam == ii42_am_oid' in planner
    assert 'index->indpred == NIL || index->predOK' not in planner
    assert "rows outside a partial index\n             * predicate" in planner
    assert 'ii42_am_sae_enabled(index_relation)' in planner


def test_planner_native_filter_materializes_exact_membership() -> None:
    planner = (REPO_ROOT / 'src' / 'ii42_planner.c').read_text(
        encoding='utf-8'
    )

    assert 'ii42_build_filter_tid_path(' in planner
    assert 'ii42_planner_collect_allowed_tid_keys(' in planner
    assert 'ii42_filter_sort_unique_tid_keys(keys, count)' in planner
    assert 'state->filter_plan == NULL ? NULL : allowed_tid_keys' in planner
    assert 'allowed_tid_count,' in planner
    assert 'scan->scan.plan.qual = copyObject(filter_quals);' in planner
    assert 'Allowed TIDs' in planner

    assert 'candidate_first' not in planner
    assert 'CANDIDATE_FIRST' not in planner
    assert 'II42_PLANNER_PREFIX_' not in planner
    assert 'ii42_planner_prefix_' not in planner


def test_search_overloads_keep_one_unambiguous_product_name() -> None:
    sql = current_sql()

    assert (
        'CREATE FUNCTION ii42_search(index_name regclass, query_text text)\n'
        'RETURNS real'
    ) in sql
    assert (
        '    field_names text[],\n'
        '    field_weights real[]\n'
        ')\n'
        'RETURNS real\n'
        "AS 'MODULE_PATHNAME', 'ii42_search_marker'"
    ) in sql
    assert (
        '    query_text text,\n'
        '    k int4,\n'
        '    weight_mask real[] DEFAULT NULL'
    ) in sql
    assert (
        '    field_names text[],\n'
        '    field_weights real[],\n'
        '    k int4\n'
        ')\n'
        'RETURNS SETOF ii42_result_hit'
    ) in sql
    assert (
        'CREATE FUNCTION ii42_search(\n'
        '    index_name regclass,\n'
        '    query_text text,\n'
        '    k int4 DEFAULT 10,\n'
        '    weight_mask'
    ) not in sql
    assert (
        'CREATE FUNCTION ii42_search(\n'
        '    index_name regclass,\n'
        '    query_text text,\n'
        '    field_names text[],\n'
        '    field_weights real[] DEFAULT NULL,\n'
        '    k int4 DEFAULT 10\n'
        ')\n'
        'RETURNS SETOF ii42_result_hit'
    ) not in sql


def test_adjacent_upgrade_is_catalog_only() -> None:
    upgrade = (
        REPO_ROOT / 'sql' / 'ii42--0.2.4--0.2.5.sql'
    ).read_text(encoding='utf-8')

    assert upgrade.count('DROP FUNCTION ii42_search(') == 2
    assert upgrade.count('CREATE FUNCTION ii42_search(') == 4
    assert 'CREATE OR REPLACE FUNCTION ii42_search(' not in upgrade
    assert 'COMMENT ON FUNCTION ii42_search(regclass, text)' in upgrade
    assert (
        'COMMENT ON FUNCTION ii42_search(regclass, text, text[], real[])'
        in upgrade
    )
    assert 'CREATE ACCESS METHOD' not in upgrade
    assert 'CREATE OPERATOR CLASS' not in upgrade
    assert 'ALTER TABLE' not in upgrade
    assert 'REINDEX' not in upgrade
