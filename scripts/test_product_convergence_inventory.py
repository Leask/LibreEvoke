#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import re
import subprocess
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
LEGACY_INSTALL_SQL_PATH = REPO_ROOT / 'sql/ii42--0.1.2.sql'
LEGACY_UPGRADE_SQL_PATH = (
    REPO_ROOT / 'sql/ii42--0.1.2--0.2.0.sql'
)
MAKEFILE_PATH = REPO_ROOT / 'Makefile'
DOCKERFILE_PATH = (
    REPO_ROOT / 'packaging/docker/postgres18/Dockerfile'
)
RELEASE_ZIP_PATH = REPO_ROOT / 'scripts/build_release_zip.sh'
RELEASE_DOCKER_PATH = REPO_ROOT / 'scripts/build_release_docker_image.sh'
PROJECT_LICENSE_PATH = REPO_ROOT / 'LICENSE'
SYNC_PUBLIC_WORKFLOW_PATH = REPO_ROOT / '.github/workflows/sync-public.yml'
ONNXRUNTIME_VERSION_PATH = REPO_ROOT / 'packaging/onnxruntime.version'
ONNXRUNTIME_CHECKSUM_PATH = REPO_ROOT / 'packaging/onnxruntime.sha256'
ONNXRUNTIME_INSTALLER_PATH = REPO_ROOT / 'scripts/install_onnxruntime_c.sh'
AM_SOURCE_PATH = REPO_ROOT / 'src/ii42_am.c'
SAE_SOURCE_PATH = REPO_ROOT / 'src/ii42_sae_blockmax.c'
LIFECYCLE_SMOKE_PATH = (
    REPO_ROOT / 'scripts/test_p2_mutable_lifecycle_smoke.py'
)
REPLICATION_SMOKE_PATH = (
    REPO_ROOT / 'scripts/test_replication_lifecycle_smoke.py'
)
MATURITY_SUITE_PATH = REPO_ROOT / 'scripts/run_product_maturity_suite.py'
PRIVILEGE_SMOKE_PATH = (
    REPO_ROOT / 'scripts/test_runtime_service_privilege_smoke.py'
)
RESEARCH_ARTIFACT_README_PATH = (
    REPO_ROOT / 'docs/research-artifacts/README.md'
)
RESEARCH_ARTIFACT_MANIFEST_PATH = (
    REPO_ROOT / 'docs/research-artifacts/manifest.jsonl'
)
RESEARCH_SOURCE_README_PATH = (
    REPO_ROOT / 'docs/research-source/README.md'
)
RESEARCH_SOURCE_MANIFEST_PATH = (
    REPO_ROOT / 'docs/research-source/manifest.jsonl'
)

PRODUCT_DOCS = (
    'README.md',
    'docs/README.md',
    'docs/api-reference.md',
    'docs/architecture-and-design.md',
    'docs/functions.md',
    'docs/index-parameters.md',
    'docs/query-semantics.md',
    'docs/testing-and-validation.md',
    'docs/upgrading.md',
    'docs/examples/model-backed-index-quickstart.md',
    'docs/examples/model-backed-operations-guide.md',
    'docs/examples/model-backed-query-api-reference.md',
)

OWNER_ONLY_DIAGNOSTIC_DOCS = (
    'docs/hybrid-fusion-engine.md',
    'docs/hybrid-search.md',
    'docs/multi-field-search.md',
    'docs/performance/reports/hybrid-fusion-benchmark.md',
)

RETIRED_PUBLIC_DOC_PHRASES = (
    'The public fusion function',
    'Application queries should use that public',
    'Use the public C-backed function in application queries',
    'When an application needs to combine two query-scoped result sets',
    'use the named form in real applications',
    'let an application retrieve',
)

PUBLIC_PRODUCT_FUNCTIONS = (
    'ii42_search',
    'ii42_index_options',
    'ii42_index_status',
    'ii42_index_maintain',
    'ii42_index_maintain_due',
    'ii42_index_drop',
)

RESTRICTED_QUERY_SIGNATURES = (
    'ii42_query_ids(regclass,int4[],int4,real[])',
    'ii42_query_tokens(regclass,text[],int4,real[])',
    'ii42_field_aware_query_tokens(regclass,text[],text[],real[],int4)',
    'ii42_field_aware_query(regclass,text,text[],real[],int4)',
    'ii42_query(regclass,text,int4,real[],boolean,text[],boolean,boolean)',
    'ii42_prepared_query(regclass,text,boolean,text[],boolean,boolean)',
    'ii42_ranked_query(ii42_result_prepared_query,int4,real[])',
    (
        'ii42_ranked_query('
        'regclass,text,int4,real[],boolean,text[],boolean,boolean)'
    ),
    'ii42_fusion_weighted_query(ii42_result_prepared_query,real)',
    (
        'ii42_fusion_weighted_query('
        'regclass,text,real,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_fusion_weighted_queries('
        'regclass[],text,real[],boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_fusion_field_query('
        'text,ii42_result_fusion_weighted_query)'
    ),
    'ii42_fusion_field_query(text,ii42_result_prepared_query,real)',
    (
        'ii42_fusion_field_query('
        'text,regclass,text,real,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_fusion_field_queries('
        'text[],regclass[],text,real[],boolean,text[],boolean,boolean)'
    ),
    'ii42_query_prepared(ii42_result_prepared_query,int4,real[])',
    'ii42_filter_query(ii42_result_ranked_query)',
    'ii42_order_tokens(ii42_result_prepared_query)',
    'ii42_order_tokens(ii42_result_ranked_query)',
    'ii42_order_tokens(regclass,text,boolean,text[],boolean,boolean)',
    (
        'ii42_op_match_prepared_query('
        'text[],ii42_result_prepared_query)'
    ),
    (
        'ii42_op_match_prepared_query('
        'varchar[],ii42_result_prepared_query)'
    ),
    (
        'ii42_op_match_prepared_query_scalar('
        'text,ii42_result_prepared_query)'
    ),
    (
        'ii42_op_match_prepared_query_scalar('
        'varchar,ii42_result_prepared_query)'
    ),
    'ii42_match_prepared_query(text[],ii42_result_prepared_query)',
    'ii42_match_prepared_query(varchar[],ii42_result_prepared_query)',
    'ii42_match_prepared_query(text,ii42_result_prepared_query)',
    'ii42_match_prepared_query(varchar,ii42_result_prepared_query)',
    (
        'ii42_match_query('
        'text[],regclass,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_match_query('
        'varchar[],regclass,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_match_query('
        'text,regclass,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_match_query('
        'varchar,regclass,text,boolean,text[],boolean,boolean)'
    ),
    'ii42_score_prepared_query(text[],ii42_result_prepared_query)',
    'ii42_score_prepared_query(varchar[],ii42_result_prepared_query)',
    'ii42_score_prepared_query(text,ii42_result_prepared_query)',
    'ii42_score_prepared_query(varchar,ii42_result_prepared_query)',
    (
        'ii42_score_query('
        'text[],regclass,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_score_query('
        'varchar[],regclass,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_score_query('
        'text,regclass,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_score_query('
        'varchar,regclass,text,boolean,text[],boolean,boolean)'
    ),
    'ii42_fusion(ii42_result_hit[],real,ii42_result_hit[],real,int4)',
    'ii42_fusion(ii42_result_hit[],int4)',
    (
        'ii42_fusion_query('
        'text[],regclass[],text,real[],int4,int4,real[],boolean,text[],'
        'boolean,boolean)'
    ),
    (
        'ii42_fusion_query('
        'regclass[],text,real[],int4,int4,real[],boolean,text[],boolean,'
        'boolean)'
    ),
    (
        'ii42_fusion_query_fields('
        'ii42_result_fusion_field_query[],int4,int4,real[])'
    ),
    (
        'ii42_fusion_query_weighted('
        'ii42_result_fusion_weighted_query[],int4,int4,real[])'
    ),
    (
        'ii42_fusion_query_weighted('
        'ii42_result_fusion_weighted_query[],text,int4,int4,real[])'
    ),
    'ii42_hybrid_candidate(text,tid,real,int4,real,text,text)',
    'ii42_hybrid_bm25_candidate(text,tid,real,int4,real,text)',
    'ii42_hybrid_vector_candidate(text,tid,real,int4,real,text)',
    (
        'ii42_hybrid_bm25_candidates('
        'text,regclass,text,real,int4,text,boolean,text[],boolean,boolean)'
    ),
    (
        'ii42_hybrid_fuse_candidates('
        'ii42_result_hybrid_candidate[],int4,text,real,real)'
    ),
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

RETIRED_UBMX_PRODUCT_MARKERS = (
    'UBMX_UNIFIED_MAGIC',
    'SAE_GENERATION_PAYLOAD_UNIFIED',
    'ii42_unified_payload_query',
)

RETIRED_RESEARCH_FUNCTIONS = (
    'ii42_bytea_sha256',
    'ii42_evidence_atom_query',
    'ii42_evidence_atom_query_relation_delta',
    'ii42_evidence_atom_validate',
    'ii42_evidence_atom_profile',
    'ii42_evidence_atom_dump_docs',
    'ii42_evidence_atom_dump_docs_with_ids',
    'ii42_evidence_atom_query_by_id',
    'ii42_evidence_atom_query_by_id_with_ids',
    'ii42_evidence_atom_build_generation',
    'ii42_evidence_atom_build_compact_generation',
    'ii42_evidence_atom_build_generation_from_table',
    'ii42_evidence_atom_build_compact_generation_from_table',
    'ii42_evidence_atom_table_status',
)

RETIRED_C_ENTRYPOINTS = (
    'ii42_highlight_tokens',
    'ii42_index_describe',
    'ii42_index_maintenance_policy',
    'ii42_index_maintenance_policy_details',
    'ii42_index_maintenance_state',
    'ii42_recommend_maintenance_policy',
    'ii42_search_query',
    'ii42_snippet_tokens',
)

RETIRED_UPGRADE_SIGNATURES = (
    'ii42_unified_payload_query(bytea,text,tid[])',
    'ii42_unified_payload_query_by_id(regclass,text,text,tid[])',
    'ii42_bytea_sha256(bytea)',
    'ii42_evidence_atom_query(bytea,int4[],real[],int4,tid[])',
    (
        'ii42_evidence_atom_query_relation_delta('
        'regclass,text,int8,int4[],real[],int4)'
    ),
    'ii42_evidence_atom_validate(bytea)',
    'ii42_evidence_atom_profile(bytea)',
    'ii42_evidence_atom_dump_docs(bytea)',
    'ii42_evidence_atom_dump_docs_with_ids(bytea)',
    (
        'ii42_evidence_atom_query_by_id('
        'regclass,text,int4[],real[],int4,tid[])'
    ),
    (
        'ii42_evidence_atom_query_by_id_with_ids('
        'regclass,text,int4[],real[],int4,tid[])'
    ),
    (
        'ii42_evidence_atom_build_generation('
        'int4,text[],text[],int2[],int4[],int4[],real[],int4[],int4[],'
        'real[])'
    ),
    (
        'ii42_evidence_atom_build_compact_generation('
        'int4,int4,int4,int4[],int4[],real[],int4[],int4[],real[])'
    ),
    (
        'ii42_evidence_atom_build_generation_from_table('
        'regclass,name,name,name,int4,name)'
    ),
    (
        'ii42_evidence_atom_build_compact_generation_from_table('
        'regclass,name,name,name,int4,name)'
    ),
    (
        'ii42_evidence_atom_table_status('
        'regclass,name,name,name,name)'
    ),
)

ROOT_RESEARCH_ARTIFACT_RE = re.compile(
    r'(?:ii42-m.*\.(?:json|jsonl|md|sha256|txt)|m[0-9].*\.json)'
)
RESEARCH_ARTIFACT_MANIFEST_SHA256 = (
    '8ec1fa4dfe4fbdd1ca79a024ad0669a0b8ac15feaf282dd1c711819dd54051dd'
)
RESEARCH_SOURCE_MANIFEST_SHA256 = (
    '70e0904f86b1cf15c753857e751f25b8df14151d5439a793036b580639c921cd'
)
RESEARCH_SCRIPT_RE = re.compile(
    r'(?:^research_|^test_research_|(?:^|_)m[0-9]{2,})',
    re.IGNORECASE,
)
RETIRED_SOURCE_PATHS = {
    Path('scripts/collect_ii42_official_beir15_comparison.py'),
    Path('scripts/benchmark_hybrid_fusion.py'),
    Path('scripts/summarize_p2_beir15_native_matrix.py'),
    Path('scripts/summarize_p2_mteb10_native_matrix.py'),
    Path('scripts/summarize_p2_product_matrix.py'),
    Path('scripts/test_bounded_fast_overlay_smoke.py'),
    Path('scripts/test_v2_replication_smoke.py'),
    Path('scripts/test_v2_restart_smoke.py'),
    Path('tests/test_native_query_filters.py'),
}

RETIRED_RESEARCH_C_MARKERS = (
    'EATMH001',
    'generic_blob',
    'ii42_shared_resident',
)
RETIRED_LOCAL_SOURCE_ROOTS = (
    '/Users/' 'leask/Documents/II/ii42',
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


def compact_sql(sql: str) -> str:
    return re.sub(r'\s+', '', sql).lower()


def check_sql_contract(errors: list[str]) -> None:
    sql = CURRENT_SQL_PATH.read_text(encoding='utf-8')

    for path in (CURRENT_SQL_PATH, LEGACY_INSTALL_SQL_PATH):
        install_sql = path.read_text(encoding='utf-8')
        for marker in RETIRED_UBMX_PRODUCT_MARKERS:
            if marker in install_sql:
                errors.append(
                    f'{path.name}: retired UBMX product surface remains: '
                    f'{marker}'
                )
        for function_name in RETIRED_RESEARCH_FUNCTIONS:
            if re.search(
                rf'CREATE (?:OR REPLACE )?FUNCTION {function_name}\(',
                install_sql,
            ):
                errors.append(
                    f'{path.name}: retired research function remains: '
                    f'{function_name}'
                )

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
        "'mutable_delta'",
        "'tombstones'",
        "WHEN relation_kind = 'I' THEN '[]'::jsonb",
        'REVOKE EXECUTE ON FUNCTION ii42_runtime_service_query_atoms(',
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

    target_version = CURRENT_SQL_PATH.name.removeprefix(
        'ii42--'
    ).removesuffix('.sql')
    acl_paths = [CURRENT_SQL_PATH]
    acl_paths.extend(
        sorted((REPO_ROOT / 'sql').glob(f'ii42--*--{target_version}.sql'))
    )
    for path in acl_paths:
        compact = compact_sql(path.read_text(encoding='utf-8'))
        for signature in RESTRICTED_QUERY_SIGNATURES:
            required_acl = compact_sql(
                'REVOKE EXECUTE ON FUNCTION '
                f'{signature} FROM PUBLIC;'
            )
            if required_acl not in compact:
                errors.append(
                    f'{path.name}: diagnostic query remains public: '
                    f'{signature}'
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

    legacy_upgrade = compact_sql(
        LEGACY_UPGRADE_SQL_PATH.read_text(encoding='utf-8')
    )
    for signature in RETIRED_UPGRADE_SIGNATURES:
        required_drop = compact_sql(
            f'DROP FUNCTION IF EXISTS {signature};'
        )
        if required_drop not in legacy_upgrade:
            errors.append(
                f'{LEGACY_UPGRADE_SQL_PATH.name}: retired research function '
                f'is not dropped: {signature}'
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
    if not PROJECT_LICENSE_PATH.is_file():
        errors.append('repository lacks the project LICENSE')
    for required_release_item in (
        'runtime_stage_dir',
        'II42-LICENSE',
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
        for source_root in RETIRED_LOCAL_SOURCE_ROOTS:
            if source_root in text:
                errors.append(
                    f'{path.relative_to(REPO_ROOT)}: references retired '
                    f'local source root {source_root}'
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

    for marker in RETIRED_UBMX_PRODUCT_MARKERS:
        if marker in sae_source:
            errors.append(
                f'{SAE_SOURCE_PATH.name}: retired UBMX runtime remains: '
                f'{marker}'
            )
    if re.search(r'\b(?:Ubmx|ubmx_)', sae_source):
        errors.append(
            f'{SAE_SOURCE_PATH.name}: retired UBMX implementation remains'
        )
    for marker in RETIRED_RESEARCH_C_MARKERS:
        for path, worker_source in (
            (AM_SOURCE_PATH, source),
            (SAE_SOURCE_PATH, sae_source),
        ):
            if marker in worker_source:
                errors.append(
                    f'{path.name}: retired research runtime remains: '
                    f'{marker}'
                )
    for function_name in RETIRED_RESEARCH_FUNCTIONS:
        c_export = f'PG_FUNCTION_INFO_V1({function_name})'
        if c_export in sae_source:
            errors.append(
                f'{SAE_SOURCE_PATH.name}: retired C export remains: '
                f'{function_name}'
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
        for function_name in RETIRED_C_ENTRYPOINTS:
            marker = f'PG_FUNCTION_INFO_V1({function_name})'
            if marker in worker_source:
                errors.append(
                    f'{path.name}: retired C export remains: '
                    f'{function_name}'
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
        'drop_reports_complete_relation_payloads',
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


def check_replication_smoke(errors: list[str]) -> None:
    smoke = REPLICATION_SMOKE_PATH.read_text(encoding='utf-8')
    required = (
        'update_and_insert_replay',
        'delete_and_update_replay',
        'UPDATE docs_bm25',
        'INSERT INTO docs_bm25',
        'DELETE FROM docs_bm25',
        'INSERT INTO docs_semantic',
        'UPDATE docs_semantic',
        'DELETE FROM docs_semantic',
        'REINDEX INDEX docs_bm25_idx',
        'REINDEX INDEX docs_semantic_idx',
        "summary['checks']['drop'] = 'ok'",
    )
    for needle in required:
        if needle not in smoke:
            errors.append(
                f'{REPLICATION_SMOKE_PATH.name}: missing gate {needle!r}'
            )


def check_privilege_smoke(errors: list[str]) -> None:
    smoke = PRIVILEGE_SMOKE_PATH.read_text(encoding='utf-8')
    required = (
        'direct encoder should require source table SELECT privilege',
        'direct BM25 query should require source table SELECT privilege',
        'application role can execute diagnostic query functions',
        'application role can execute alternate top-k routes',
        'application role should not execute direct BM25 diagnostics',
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

    for path in sorted((REPO_ROOT / 'docs').rglob('*.md')):
        text = path.read_text(encoding='utf-8')
        for phrase in RETIRED_PUBLIC_DOC_PHRASES:
            if phrase in text:
                errors.append(
                    f'{path.relative_to(REPO_ROOT)}: documents owner-only '
                    f'query helpers as public: {phrase!r}'
                )

    for relative in OWNER_ONLY_DIAGNOSTIC_DOCS:
        path = REPO_ROOT / relative
        if not path.is_file():
            errors.append(f'{relative}: missing diagnostic documentation')
            continue
        text = path.read_text(encoding='utf-8')
        normalized = re.sub(r'\s+', ' ', text).lower()
        for needle in (
            'Owner-only',
            'not',
            'granted to',
            '`PUBLIC`',
            'ii42_search',
        ):
            if needle.lower() not in normalized:
                errors.append(
                    f'{relative}: missing diagnostic ACL boundary {needle!r}'
                )


def repository_inventory_paths() -> tuple[Path, ...]:
    result = subprocess.run(
        [
            'git',
            '-C',
            str(REPO_ROOT),
            'ls-files',
            '--cached',
            '--others',
            '--exclude-standard',
            '-z',
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return tuple(
            Path(value)
            for value in result.stdout.split('\0')
            if value and (REPO_ROOT / value).is_file()
        )
    return tuple(
        path.relative_to(REPO_ROOT)
        for path in REPO_ROOT.rglob('*')
        if path.is_file() and '.git' not in path.parts
    )


def check_repository_layout(errors: list[str]) -> None:
    for path in (
        RESEARCH_ARTIFACT_README_PATH,
        RESEARCH_ARTIFACT_MANIFEST_PATH,
        RESEARCH_SOURCE_README_PATH,
        RESEARCH_SOURCE_MANIFEST_PATH,
    ):
        if not path.is_file():
            errors.append(
                f'{path.relative_to(REPO_ROOT)}: missing research archive '
                'contract'
            )

    if RESEARCH_ARTIFACT_MANIFEST_PATH.is_file():
        content = RESEARCH_ARTIFACT_MANIFEST_PATH.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != RESEARCH_ARTIFACT_MANIFEST_SHA256:
            errors.append(
                'docs/research-artifacts/manifest.jsonl: digest does not '
                'match the frozen archive'
            )
        line_count = len(content.splitlines())
        if line_count != 1401:
            errors.append(
                'docs/research-artifacts/manifest.jsonl: expected 1401 '
                f'artifacts, found {line_count}'
            )

    if RESEARCH_SOURCE_MANIFEST_PATH.is_file():
        content = RESEARCH_SOURCE_MANIFEST_PATH.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != RESEARCH_SOURCE_MANIFEST_SHA256:
            errors.append(
                'docs/research-source/manifest.jsonl: digest does not match '
                'the frozen archive'
            )
        line_count = len(content.splitlines())
        if line_count != 1595:
            errors.append(
                'docs/research-source/manifest.jsonl: expected 1595 source '
                f'files, found {line_count}'
            )

    for relative in repository_inventory_paths():
        if relative.name == '.DS_Store':
            errors.append(f'{relative}: operating-system metadata is tracked')
        if relative in RETIRED_SOURCE_PATHS:
            errors.append(f'{relative}: retired source path is tracked')
        if relative.parts and relative.parts[0] in {'runs', 'outputs'}:
            errors.append(
                f'{relative}: generated research output is tracked'
            )
        if (
            len(relative.parts) == 1
            and ROOT_RESEARCH_ARTIFACT_RE.fullmatch(relative.name)
        ):
            errors.append(
                f'{relative}: root-level research artifact is tracked'
            )
        if (
            relative.parts
            and relative.parts[0] == 'scripts'
            and RESEARCH_SCRIPT_RE.search(relative.name)
        ):
            errors.append(
                f'{relative}: historical research script is tracked'
            )
        if relative.parts and relative.parts[0] == 'patches':
            errors.append(
                f'{relative}: one-off research patch is tracked'
            )


def main() -> int:
    errors: list[str] = []
    check_sql_contract(errors)
    check_install_contract(errors)
    check_active_scripts(errors)
    check_c_contract(errors)
    check_lifecycle_smoke(errors)
    check_maturity_suite(errors)
    check_replication_smoke(errors)
    check_privilege_smoke(errors)
    check_product_docs(errors)
    check_repository_layout(errors)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print('product convergence inventory ok')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
