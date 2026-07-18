#!/usr/bin/env python3

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CURRENT_SQL_PATH = REPO_ROOT / 'sql/ii42--0.1.2.sql'
AM_SOURCE_PATH = REPO_ROOT / 'src/ii42_am.c'
LIFECYCLE_SMOKE_PATH = (
    REPO_ROOT / 'scripts/test_p2_mutable_lifecycle_smoke.py'
)

PRODUCT_DOCS = (
    'README.md',
    'docs/api-reference.md',
    'docs/architecture-and-design.md',
    'docs/functions.md',
    'docs/index-parameters.md',
    'docs/query-semantics.md',
    'docs/testing-and-validation.md',
    'docs/examples/model-backed-index-quickstart.md',
    'docs/examples/model-backed-operations-guide.md',
    'docs/examples/model-backed-query-api-reference.md',
)

PUBLIC_PRODUCT_FUNCTIONS = (
    'ii42_search',
    'ii42_index_options',
    'ii42_index_status',
    'ii42_index_maintain',
    'ii42_index_maintain_due',
    'ii42_index_drop',
)

RETIRED_PUBLIC_PREFIXES = (
    'ii42_model_',
    'ii42_sae_',
    'ii42_index_model_',
)

RETIRED_SIDECAR_OPTIONS = (
    'generation_table',
    'generation_id',
    'semantic_overlay_table',
    'semantic_debt_table',
    'document_id_column',
    'document_identity_table',
)


def function_definition_count(sql: str, name: str) -> int:
    return len(re.findall(rf'CREATE FUNCTION {name}\(', sql))


def function_block(sql: str, name: str, next_name: str) -> str:
    match = re.search(
        rf'CREATE FUNCTION {name}\([\s\S]*?(?=CREATE FUNCTION {next_name}\()',
        sql,
    )
    if match is None:
        return ''
    return match.group(0)


def check_sql_contract(errors: list[str]) -> None:
    sql = CURRENT_SQL_PATH.read_text(encoding='utf-8')

    for name in PUBLIC_PRODUCT_FUNCTIONS:
        count = function_definition_count(sql, name)
        if count != 1:
            errors.append(
                f'{CURRENT_SQL_PATH.name}: expected one {name}, found {count}'
            )

    for retired_name in (
        'ii42_index_drop_sae_internal',
        'ii42_index_model_delta_status',
        'ii42_index_model_delta_store',
        'ii42_index_model_delta_load',
        'ii42_index_model_delta_clear',
    ):
        if retired_name in sql:
            errors.append(
                f'{CURRENT_SQL_PATH.name}: retired entrypoint remains: '
                f'{retired_name}'
            )

    required = (
        'CREATE FUNCTION ii42_index_generation_status_internal(',
        "AS 'MODULE_PATHNAME', "
        "'ii42_index_generation_status_internal_c'",
        "'payload_owner', 'index_relation'",
        "'lifecycle', 'postgresql_index'",
        "jsonb_build_array('bm25s', 'semantic')",
    )
    for needle in required:
        if needle not in sql:
            errors.append(
                f'{CURRENT_SQL_PATH.name}: unified contract lacks {needle!r}'
            )

    for prefix in RETIRED_PUBLIC_PREFIXES:
        if re.search(rf'CREATE FUNCTION {prefix}', sql):
            errors.append(
                f'{CURRENT_SQL_PATH.name}: retired API is still installed: '
                f'{prefix}*'
            )

    options_block = function_block(
        sql,
        'ii42_index_options_internal',
        'ii42_index_options',
    )
    maintain_block = function_block(
        sql,
        'ii42_index_maintain_due',
        'ii42_op_score_ids',
    )
    for block_name, block in (
        ('ii42_index_options_internal', options_block),
        ('ii42_index_maintain_due', maintain_block),
    ):
        if not block:
            errors.append(f'{CURRENT_SQL_PATH.name}: missing {block_name}')
            continue
        for option in RETIRED_SIDECAR_OPTIONS:
            if option in block:
                errors.append(
                    f'{CURRENT_SQL_PATH.name}: {block_name} still depends '
                    f'on {option}'
                )
        if 'ii42_model_semantic_' in block or 'ii42_sae_' in block:
            errors.append(
                f'{CURRENT_SQL_PATH.name}: {block_name} still invokes a '
                'split lifecycle family'
            )


def check_c_contract(errors: list[str]) -> None:
    source = AM_SOURCE_PATH.read_text(encoding='utf-8')
    required = (
        'ii42_am_semantic_builder_begin(',
        'ii42_am_semantic_builder_finish(',
        'ii42_am_generation_manifest',
        'ii42_am_publish_replacement_generation(',
        'ii42_am_schedule_refresh(indexRelation)',
    )
    for needle in required:
        if needle not in source:
            errors.append(f'{AM_SOURCE_PATH.name}: missing {needle!r}')

    retired_active_symbols = (
        'ii42_am_semantic_bridge_configured',
        'ii42_am_try_publish_sql_semantic_delta_generation',
        'ii42_am_try_maintain_sql_semantic_delta',
        'ii42_am_sql_semantic_plan_due',
        'ii42_am_publish_tail_generation',
        'ii42_am_publish_tail_generation_from_index',
        'ii42_index_model_delta_store',
        'ii42_index_model_delta_load',
        'ii42_index_model_delta_clear',
        'model_delta_generation',
    )
    for symbol in retired_active_symbols:
        if symbol in source:
            errors.append(
                f'{AM_SOURCE_PATH.name}: retired scheduler remains: {symbol}'
            )

    relopt_table = re.search(
        r'static const relopt_parse_elt ii42_relopt_elems\[\][\s\S]*?\n\};',
        source,
    )
    if relopt_table is None:
        errors.append(f'{AM_SOURCE_PATH.name}: reloption table not found')
    else:
        for option in RETIRED_SIDECAR_OPTIONS:
            if f'"{option}"' in relopt_table.group(0):
                errors.append(
                    f'{AM_SOURCE_PATH.name}: sidecar reloption remains: '
                    f'{option}'
                )


def check_lifecycle_smoke(errors: list[str]) -> None:
    smoke = LIFECYCLE_SMOKE_PATH.read_text(encoding='utf-8')
    required = (
        'sae = true',
        'consistency = realtime',
        'consistency = eventual',
        'ii42_index_maintain(',
        'ii42_index_drop(',
        'legacy_split_api_is_not_public',
        'unified_generation_ready',
        "generation.get('atomic') is True",
        'VACUUM p2_mutable.docs',
        'REINDEX INDEX p2_mutable.docs_idx',
        'cold_restart_preserves_results',
    )
    for needle in required:
        if needle not in smoke:
            errors.append(
                f'{LIFECYCLE_SMOKE_PATH.name}: missing gate {needle!r}'
            )
    for prefix in RETIRED_PUBLIC_PREFIXES:
        if f'SELECT {prefix}' in smoke:
            errors.append(
                f'{LIFECYCLE_SMOKE_PATH.name}: calls retired API {prefix}'
            )


def check_product_docs(errors: list[str]) -> None:
    required = (
        'ii42_search',
        'ii42_index_status',
        'ii42_index_drop',
    )
    for relative in PRODUCT_DOCS:
        path = REPO_ROOT / relative
        if not path.is_file():
            errors.append(f'{relative}: missing product documentation')
            continue
        text = path.read_text(encoding='utf-8')
        for needle in required:
            if needle not in text:
                errors.append(f'{relative}: missing {needle}')
        for prefix in RETIRED_PUBLIC_PREFIXES:
            if f'SELECT {prefix}' in text or f'FROM {prefix}' in text:
                errors.append(
                    f'{relative}: documents retired application API {prefix}'
                )
        for option in RETIRED_SIDECAR_OPTIONS:
            if f'`{option}`' in text or f'{option} =' in text:
                errors.append(
                    f'{relative}: documents retired sidecar option {option}'
                )


def main() -> int:
    errors: list[str] = []
    check_sql_contract(errors)
    check_c_contract(errors)
    check_lifecycle_smoke(errors)
    check_product_docs(errors)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print('product convergence inventory ok')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
