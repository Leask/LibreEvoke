#!/usr/bin/env python3

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_PATH = REPO_ROOT / 'ii42.control'
CONTROL_TEXT = CONTROL_PATH.read_text(encoding='utf-8')
VERSION_MATCH = re.search(
    r"^default_version = '([^']+)'$",
    CONTROL_TEXT,
    re.MULTILINE,
)
if VERSION_MATCH is None:
    raise RuntimeError('ii42.control has no default_version')
CURRENT_VERSION = VERSION_MATCH.group(1)
CURRENT_SQL_PATH = REPO_ROOT / f'sql/ii42--{CURRENT_VERSION}.sql'
MAKEFILE_PATH = REPO_ROOT / 'Makefile'
DOCKERFILE_PATH = (
    REPO_ROOT / 'packaging/docker/postgres18/Dockerfile'
)
RELEASE_ZIP_PATH = REPO_ROOT / 'scripts/build_release_zip.sh'
RELEASE_DOCKER_PATH = REPO_ROOT / 'scripts/build_release_docker_image.sh'
SYNC_PUBLIC_WORKFLOW_PATH = REPO_ROOT / '.github/workflows/sync-public.yml'
ONNXRUNTIME_VERSION_PATH = REPO_ROOT / 'packaging/onnxruntime.version'
ONNXRUNTIME_CHECKSUM_PATH = REPO_ROOT / 'packaging/onnxruntime.sha256'
ONNXRUNTIME_INSTALLER_PATH = REPO_ROOT / 'scripts/install_onnxruntime_c.sh'
AM_SOURCE_PATH = REPO_ROOT / 'src/ii42_am.c'
SAE_SOURCE_PATH = REPO_ROOT / 'src/ii42_sae_blockmax.c'
LIFECYCLE_SMOKE_PATH = (
    REPO_ROOT / 'scripts/test_p2_mutable_lifecycle_smoke.py'
)
MATURITY_SUITE_PATH = REPO_ROOT / 'scripts/run_product_maturity_suite.py'
PRIVILEGE_SMOKE_PATH = (
    REPO_ROOT / 'scripts/test_runtime_service_privilege_smoke.py'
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
        "WHEN sae_enabled THEN 'bm25s_sae'",
        "ELSE 'bm25s'",
        "jsonb_build_array('identity_map', 'unified_posting')",
        'REVOKE EXECUTE ON FUNCTION ii42_runtime_service_query_atoms(',
        'REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_query(',
        'REVOKE EXECUTE ON FUNCTION ii42_generation_cache_clear()',
        'REVOKE EXECUTE ON FUNCTION ii42_index_touch_maintenance()',
        'REVOKE EXECUTE ON FUNCTION ii42_index_maintain_due(integer)',
        'REVOKE EXECUTE ON FUNCTION ii42_index_try_maintenance_lock(',
        'REVOKE EXECUTE ON FUNCTION ii42_index_runtime_plan_internal(',
        'REVOKE EXECUTE ON FUNCTION '
        'ii42_index_checkout_validate_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_index_options_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_index_runtime_signature_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_index_generation_signature_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_encode_text_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_encode_document_batch_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_index_semantic_query_internal(',
        'REVOKE EXECUTE ON FUNCTION ii42_search_semantic_internal(',
        'LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE',
        'PERFORM ii42_index_options(index_name);',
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
    search_block = function_block(
        sql,
        'ii42_search',
        'ii42_prepared_query',
    )
    maintain_block = function_block(
        sql,
        'ii42_index_maintain_due',
        'ii42_op_score_ids',
    )
    if not search_block:
        errors.append(f'{CURRENT_SQL_PATH.name}: missing ii42_search')
    elif 'SECURITY DEFINER' not in search_block:
        errors.append(
            f'{CURRENT_SQL_PATH.name}: ii42_search cannot reach revoked '
            'internal helpers safely'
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


def check_install_contract(errors: list[str]) -> None:
    makefile = MAKEFILE_PATH.read_text(encoding='utf-8')
    required_makefile_contract = (
        'II42_EXTENSION_VERSION := $(shell sed -n',
        'sql/ii42--$(II42_EXTENSION_VERSION).sql',
        '$(wildcard sql/ii42--*--*.sql)',
    )
    if not all(item in makefile for item in required_makefile_contract):
        errors.append(
            f'{MAKEFILE_PATH.name}: extension install and upgrade SQL '
            'contract is incomplete'
        )
    if 'wildcard sql/ii42--*.sql' in makefile:
        errors.append(
            f'{MAKEFILE_PATH.name}: legacy extension versions are packaged'
        )
    for rpath in ('-Wl,-rpath,@loader_path', r'-Wl,-rpath,\$$ORIGIN'):
        if rpath not in makefile:
            errors.append(
                f'{MAKEFILE_PATH.name}: missing relative runtime path '
                f'{rpath}'
            )
    versioned_sql = {
        path.name
        for path in (REPO_ROOT / 'sql').glob('ii42--*.sql')
    }
    if CURRENT_SQL_PATH.name not in versioned_sql:
        errors.append(
            f'sql/: missing current install SQL {CURRENT_SQL_PATH.name}'
        )
    install_pattern = re.compile(
        r'^ii42--([0-9]+\.[0-9]+\.[0-9]+)\.sql$'
    )
    upgrade_pattern = re.compile(
        r'^ii42--([0-9]+\.[0-9]+\.[0-9]+)--'
        r'([0-9]+\.[0-9]+\.[0-9]+)\.sql$'
    )
    install_versions: set[str] = set()
    upgrade_edges: dict[str, set[str]] = {}
    for filename in versioned_sql:
        install_match = install_pattern.fullmatch(filename)
        if install_match is not None:
            install_versions.add(install_match.group(1))
            continue
        upgrade_match = upgrade_pattern.fullmatch(filename)
        if upgrade_match is None:
            errors.append(f'sql/: invalid extension SQL name {filename}')
            continue
        source_version, target_version = upgrade_match.groups()
        upgrade_edges.setdefault(source_version, set()).add(target_version)
    current_version = CURRENT_SQL_PATH.name.removeprefix(
        'ii42--'
    ).removesuffix('.sql')
    for source_version in sorted(install_versions - {current_version}):
        reachable = {source_version}
        frontier = [source_version]
        while frontier:
            version = frontier.pop()
            for target in upgrade_edges.get(version, set()):
                if target not in reachable:
                    reachable.add(target)
                    frontier.append(target)
        if current_version not in reachable:
            errors.append(
                'sql/: no upgrade path from '
                f'{source_version} to {current_version}'
            )

    if not ONNXRUNTIME_VERSION_PATH.read_text(
        encoding='utf-8',
    ).strip():
        errors.append('packaging/onnxruntime.version is empty')
    checksum_lines = ONNXRUNTIME_CHECKSUM_PATH.read_text(
        encoding='utf-8',
    ).splitlines()
    required_archives = (
        'onnxruntime-linux-aarch64-',
        'onnxruntime-linux-x64-',
        'onnxruntime-osx-arm64-',
    )
    for archive_prefix in required_archives:
        if not any(archive_prefix in line for line in checksum_lines):
            errors.append(
                'packaging/onnxruntime.sha256 lacks '
                f'{archive_prefix}*'
            )
    installer = ONNXRUNTIME_INSTALLER_PATH.read_text(encoding='utf-8')
    if 'packaging/onnxruntime.version' not in installer:
        errors.append('ONNX Runtime installer ignores the pinned version')
    if 'packaging/onnxruntime.sha256' not in installer:
        errors.append('ONNX Runtime installer ignores pinned checksums')
    dockerfile = DOCKERFILE_PATH.read_text(encoding='utf-8')
    if 'install-onnxruntime-c' not in dockerfile:
        errors.append('Docker image duplicates or omits the runtime installer')
    release_zip = RELEASE_ZIP_PATH.read_text(encoding='utf-8')
    for required_release_item in (
        'runtime_stage_dir',
        'ONNXRUNTIME-LICENSE',
        'Git tree: ${git_tree_state}',
        '--allow-dirty',
        'refusing to build a release from a dirty Git worktree',
        'zip -qry',
    ):
        if required_release_item not in release_zip:
            errors.append(
                'release zip does not preserve the bundled runtime contract: '
                f'{required_release_item}'
            )
    release_docker = RELEASE_DOCKER_PATH.read_text(encoding='utf-8')
    for required_release_item in (
        '--allow-dirty',
        'refusing to build a release from a dirty Git worktree',
        'II42_GIT_COMMIT=${git_commit}',
        'II42_GIT_TREE_STATE=${git_tree_state}',
    ):
        if required_release_item not in release_docker:
            errors.append(
                'Docker release does not preserve clean provenance: '
                f'{required_release_item}'
            )
    for required_label in (
        'org.opencontainers.image.revision="${II42_GIT_COMMIT}"',
        'io.ii42.git-tree-state="${II42_GIT_TREE_STATE}"',
    ):
        if required_label not in dockerfile:
            errors.append(
                f'Docker image lacks provenance label: {required_label}'
            )

    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    if f'--version {CURRENT_VERSION}' not in readme:
        errors.append('README Docker build version does not match control')

    sync_public = SYNC_PUBLIC_WORKFLOW_PATH.read_text(encoding='utf-8')
    if "vars.PUBLIC_REPO_SYNC_ENABLED == 'true'" not in sync_public:
        errors.append('public repository sync lacks an explicit enable gate')
    if 'PUBLIC_REPO_SYNC_TOKEN' not in sync_public:
        errors.append('public repository sync lacks an explicit token')


def check_active_scripts(errors: list[str]) -> None:
    retired_call = re.compile(
        r'\b(?:SELECT|FROM|PERFORM|CALL)\s+'
        r'(?:[A-Za-z_][A-Za-z0-9_$]*\.)?'
        r'ii42_(?:model_|sae_generation_|index_model_)'
    )
    for path in sorted((REPO_ROOT / 'scripts').glob('*')):
        if not path.is_file() or path.suffix not in {'.py', '.sh'}:
            continue
        if path.name.startswith(('research_', 'test_research_')):
            continue
        text = path.read_text(encoding='utf-8')
        if retired_call.search(text):
            errors.append(
                f'{path.relative_to(REPO_ROOT)}: calls a retired split API'
            )


def check_c_contract(errors: list[str]) -> None:
    source = AM_SOURCE_PATH.read_text(encoding='utf-8')
    sae_source = SAE_SOURCE_PATH.read_text(encoding='utf-8')
    required = (
        'ii42_am_semantic_builder_begin(',
        'ii42_am_semantic_builder_finish(',
        'ii42_am_generation_manifest',
        'ii42_am_publish_replacement_generation(',
        'ii42_am_schedule_refresh(indexRelation)',
        'must be superuser to clear the ii42 generation cache',
        'ii42.onnxruntime_intra_op_threads',
    )
    for needle in required:
        if needle not in source:
            errors.append(f'{AM_SOURCE_PATH.name}: missing {needle!r}')

    if 'SetIntraOpNumThreads' not in sae_source:
        errors.append(
            f'{SAE_SOURCE_PATH.name}: missing ONNX CPU thread control'
        )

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
        'II42_AM_SHARED_GENERATION_SEMANTIC_DELTA',
        'shared_preload_semantic_delta_entries',
    )
    for symbol in retired_active_symbols:
        if symbol in source:
            errors.append(
                f'{AM_SOURCE_PATH.name}: retired scheduler remains: {symbol}'
            )

    for path, worker_source in (
        (AM_SOURCE_PATH, source),
        (SAE_SOURCE_PATH, sae_source),
    ):
        for prefix in (
            'PG_FUNCTION_INFO_V1(ii42_model_',
            'PG_FUNCTION_INFO_V1(ii42_sae_',
            'PG_FUNCTION_INFO_V1(ii42_index_model_',
        ):
            if prefix in worker_source:
                errors.append(
                    f'{path.name}: retired C export remains: {prefix}'
                )
        if 'Template1DbOid' in worker_source:
            errors.append(
                f'{path.name}: background worker still pins template1'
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
        "generation.get('contract_signature')",
        'bm25_build_options_are_generation_bound',
        'bm25_contract_drift_forces_heap_rebuild',
        'aborted_dml_does_not_publish_generation',
        'savepoint_rollback_does_not_publish_generation',
        'savepoint_commit_publishes_generation',
        'nonindexed_hot_update_preserves_generation',
        'bm25_aborted_dml_is_hidden_and_converges',
        'bm25_savepoint_rollback_is_hidden_and_converges',
        'VACUUM p2_mutable.docs',
        'REINDEX INDEX p2_mutable.docs_idx',
        'cold_restart_preserves_results',
        'crash_restart_preserves_results',
        'bm25_crash_restart_preserves_results',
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


def check_maturity_suite(errors: list[str]) -> None:
    suite = MATURITY_SUITE_PATH.read_text(encoding='utf-8')
    required = (
        'scripts/test_extension_regression_temp_pg.py',
        'scripts/test_extension_schema_smoke.py',
        'scripts/test_v2_crash_smoke.py',
        'scripts/test_runtime_service_temp_pg.py',
        'scripts/test_replication_lifecycle_smoke.py',
        'scripts/test_payload_health_corruption_smoke.py',
        'scripts/test_onnxruntime_resource_soak.py',
        'scripts/test_model_lifecycle_medium_perf.py',
        'scripts/benchmark_ii42_product_path.py',
    )
    for needle in required:
        if needle not in suite:
            errors.append(
                f'{MATURITY_SUITE_PATH.name}: missing product gate {needle!r}'
            )


def check_privilege_smoke(errors: list[str]) -> None:
    smoke = PRIVILEGE_SMOKE_PATH.read_text(encoding='utf-8')
    required = (
        'direct encoder should require source table SELECT privilege',
        'direct BM25 query should require source table SELECT privilege',
        'cache state should require source table SELECT privilege',
        'cache residency should require source table SELECT privilege',
        'index details should require source table SELECT privilege',
        'index policy should require source table SELECT privilege',
        'BM25 product search should reject row-level security',
        'model product search should reject row-level security',
        'application role should not use the internal semantic scorer',
        'application role should not use the build-only batch encoder',
    )
    for needle in required:
        if needle not in smoke:
            errors.append(
                f'{PRIVILEGE_SMOKE_PATH.name}: missing gate {needle!r}'
            )

    sql = CURRENT_SQL_PATH.read_text(encoding='utf-8')
    status_contract = (
        'CREATE FUNCTION ii42_index_status(index_name regclass)\n'
        'RETURNS jsonb\n'
        'LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE'
    )
    if status_contract not in sql:
        errors.append(
            f'{CURRENT_SQL_PATH.name}: status must use the guarded '
            'SECURITY DEFINER artifact-audit contract'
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
    check_install_contract(errors)
    check_active_scripts(errors)
    check_c_contract(errors)
    check_lifecycle_smoke(errors)
    check_maturity_suite(errors)
    check_privilege_smoke(errors)
    check_product_docs(errors)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print('product convergence inventory ok')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
