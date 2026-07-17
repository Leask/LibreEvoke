#!/usr/bin/env python3

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

ACTIVE_DOCS = [
    'README.md',
    'docs/architecture-and-design.md',
    'docs/research-reports/designs/ii42-sae-productization-plan.md',
    'docs/research-reports/designs/ii42-mutable-hybrid-index-plan.md',
    'docs/research-reports/m1900-m1999/'
    'ii42-p2.1-end-to-end-product-health-audit-report.md',
    'docs/api-reference.md',
    'docs/connection-memory.md',
    'docs/functions.md',
    'docs/index-policy.md',
    'docs/testing-and-validation.md',
]

ACTIVE_DIRS = [
    'sql',
    'src',
    'docs/examples',
]

ACTIVE_SCRIPT_GLOBS = [
    'scripts/benchmark_*.py',
    'scripts/create_runtime_fixture.py',
    'scripts/run_product_maturity_suite.py',
    'scripts/test_*.py',
]

SKIP_SCRIPT_PATTERNS = [
    re.compile(r'scripts/research_sae_'),
    re.compile(r'scripts/test_research_sae_'),
    re.compile(r'scripts/test_product_convergence_inventory\.py$'),
]

RETIRED_MILESTONE_RE = re.compile(
    r'(?<![A-Za-z0-9_])(?:'
    r'A150|A160|A170|A171|A172|A173|A180|A190|A200|A211|'
    r'a150|a160|a170|a171|a172|a173|a180|a190|a200|a211|'
    r'ii42_a150|ii42_a172|ii42_a173|ii42_a211'
    r')(?![A-Za-z0-9_])'
)

RETIRED_TEXT_PATTERNS = [
    re.compile(r'query_time_encoder_fallback_policy'),
    re.compile(r'runtime privilege'),
    re.compile(r'per-backend model loading'),
    re.compile(r'product skeleton'),
    re.compile(r'read-only product'),
    re.compile(r'single-slot bounded-wait'),
]

NATIVE_SEMANTIC_ALLOWED_FILES = {
    'scripts/test_model_registry_smoke.py',
    'scripts/test_runtime_service_temp_pg.py',
    'scripts/test_model_lifecycle_medium_perf.py',
}

PRODUCT_QUERY_SMOKE_FILES = [
    'scripts/test_onnxruntime_smoke.py',
    'scripts/test_runtime_service_required_smoke.py',
    'scripts/test_runtime_service_temp_pg.py',
    'scripts/test_runtime_service_privilege_smoke.py',
    'scripts/test_runtime_service_restart_smoke.py',
    'scripts/test_model_generation_build_job_smoke.py',
    'scripts/test_model_generation_build_job_restart_smoke.py',
    'scripts/test_model_lifecycle_medium_perf.py',
    'scripts/benchmark_ii42_product_path.py',
]

DELEGATED_PRODUCT_QUERY_SMOKE_FILES = {
    'scripts/test_model_generation_build_job_restart_smoke.py':
        'assert_published_sql(',
}


def rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def active_paths() -> list[Path]:
    paths: set[Path] = set()
    for item in ACTIVE_DOCS:
        path = REPO_ROOT / item
        if path.exists():
            paths.add(path)
    for item in ACTIVE_DIRS:
        root = REPO_ROOT / item
        if not root.exists():
            continue
        for path in root.rglob('*'):
            if path.suffix in {'.c', '.h', '.sql', '.md'}:
                paths.add(path)
    for pattern in ACTIVE_SCRIPT_GLOBS:
        for path in REPO_ROOT.glob(pattern):
            relative = rel(path)
            if any(skip.search(relative) for skip in SKIP_SCRIPT_PATTERNS):
                continue
            paths.add(path)
    return sorted(paths)


def allowed_retired_milestone(path: str, line: str) -> bool:
    return (
        path == 'docs/research-reports/designs/ii42-mutable-hybrid-index-plan.md'
        and 'ii42-mutable-hybrid-index-a200-a211-research-archive.md' in line
    )


def allowed_native_semantic(path: str, line: str) -> bool:
    if path == 'docs/research-reports/designs/ii42-mutable-hybrid-index-plan.md':
        return (
            'no native semantic lifecycle' in line
            or 'native-semantic' in line
        )
    if path not in NATIVE_SEMANTIC_ALLOWED_FILES:
        return False
    return (
        "LIKE '%native_semantic%'" in line
        or 'ii42_index_native_semantic_delta_status' in line
        or 'native semantic lifecycle' in line
    )


def check_retired_terms(errors: list[str]) -> None:
    for path in active_paths():
        relative = rel(path)
        text = path.read_text(encoding='utf-8')
        for line_no, line in enumerate(text.splitlines(), start=1):
            if RETIRED_MILESTONE_RE.search(line):
                if not allowed_retired_milestone(relative, line):
                    errors.append(
                        f'{relative}:{line_no}: retired milestone token: '
                        f'{line.strip()}'
                    )
            for pattern in RETIRED_TEXT_PATTERNS:
                if pattern.search(line):
                    errors.append(
                        f'{relative}:{line_no}: retired product wording: '
                        f'{line.strip()}'
                    )
            if 'native_semantic' in line or 'native semantic lifecycle' in line:
                if not allowed_native_semantic(relative, line):
                    errors.append(
                        f'{relative}:{line_no}: native semantic residue: '
                        f'{line.strip()}'
                    )


def check_product_query_smokes(errors: list[str]) -> None:
    for item in PRODUCT_QUERY_SMOKE_FILES:
        path = REPO_ROOT / item
        if not path.exists():
            errors.append(f'{item}: missing product smoke file')
            continue
        text = path.read_text(encoding='utf-8')
        if 'ii42_model_query_text(' in text:
            errors.append(
                f'{item}: product smoke should use ii42_model_search(...), '
                'not lower-level ii42_model_query_text(...)'
            )
        delegated_marker = DELEGATED_PRODUCT_QUERY_SMOKE_FILES.get(item)
        if delegated_marker is not None and delegated_marker in text:
            continue
        if 'ii42_model_search(' not in text:
            errors.append(
                f'{item}: product smoke does not exercise ii42_model_search(...)'
            )


def check_runtime_status_contract(errors: list[str]) -> None:
    sql = (REPO_ROOT / 'sql/ii42--0.1.0.sql').read_text(encoding='utf-8')
    c_source = (REPO_ROOT / 'src/ii42_sae_blockmax.c').read_text(
        encoding='utf-8'
    )
    if "'query_time_encoder_service_policy'" not in sql:
        errors.append('sql/ii42--0.1.0.sql: missing service policy status key')
    if 'query_time_encoder_fallback_policy' in sql:
        errors.append('sql/ii42--0.1.0.sql: fallback policy key returned')
    compact_c_source = re.sub(r'\s+', '', c_source)
    if 'api_version' not in c_source or 'ii42_model_v1' not in c_source:
        errors.append(
            'src/ii42_sae_blockmax.c: runtime status lacks ii42_model_v1'
        )
    if 'operation' not in c_source or 'runtime_service_status' not in c_source:
        errors.append(
            'src/ii42_sae_blockmax.c: runtime status lacks operation'
        )
    if not re.search(
        r'backend_model_loading_allowed\\":false',
        compact_c_source,
    ):
        errors.append(
            'src/ii42_sae_blockmax.c: runtime status must disable backend '
            'model loading'
        )
    if not re.search(r'queue_policy\\":\\"fifo_bounded', compact_c_source):
        errors.append(
            'src/ii42_sae_blockmax.c: runtime status lacks FIFO queue policy'
        )
    if not re.search(r'queue_timeout_policy\\":\\"none', compact_c_source):
        errors.append(
            'src/ii42_sae_blockmax.c: runtime status must disable queue '
            'timeout policy'
        )
    for counter in (
        'canceled_requests',
        'orphan_responses',
        'worker_recoveries',
    ):
        if counter not in compact_c_source:
            errors.append(
                f'src/ii42_sae_blockmax.c: runtime status lacks {counter}'
            )
    if 'runtime service timed out' in compact_c_source:
        errors.append(
            'src/ii42_sae_blockmax.c: runtime service still has request '
            'timeout wording'
        )


def check_testing_docs(errors: list[str]) -> None:
    text = (REPO_ROOT / 'docs/testing-and-validation.md').read_text(
        encoding='utf-8'
    )
    compact_text = re.sub(r'\s+', ' ', text)
    required = [
        'Optional direct-debug ONNX Runtime ABI smoke',
        'This smoke does not validate the shared runtime worker path',
        'Focused runtime-service smokes',
        'test_runtime_service_required_smoke.py',
        'test_runtime_service_temp_pg.py',
        'test_runtime_service_privilege_smoke.py',
        'ii42_model_search(...)',
        'bounded FIFO queue',
    ]
    for needle in required:
        if needle not in compact_text:
            errors.append(
                f'docs/testing-and-validation.md: missing "{needle}"'
            )


def check_mutable_product_contract(errors: list[str]) -> None:
    sql_files = (
        'sql/ii42--0.1.1.sql',
        'sql/ii42--0.1.0--0.1.1.sql',
    )
    for item in sql_files:
        text = (REPO_ROOT / item).read_text(encoding='utf-8')
        public_searches = re.findall(
            r'CREATE(?: OR REPLACE)? FUNCTION ii42_model_search\(',
            text,
        )
        if len(public_searches) != 1:
            errors.append(
                f'{item}: expected exactly one ii42_model_search definition, '
                f'found {len(public_searches)}'
            )
        for function_name in (
            'ii42_model_mutable_contract_status',
            'ii42_model_drop_index',
        ):
            definitions = re.findall(
                rf'CREATE(?: OR REPLACE)? FUNCTION {function_name}\(',
                text,
            )
            if len(definitions) != 1:
                errors.append(
                    f'{item}: expected exactly one {function_name} '
                    f'definition, found {len(definitions)}'
                )
        if text.count('ii42_model_mutable_contract_status(index_name)') < 2:
            errors.append(
                f'{item}: deployment and product search must share the '
                'mutable contract authority'
            )
        if "EXECUTE format('DROP INDEX %I.%I'" not in text:
            errors.append(
                f'{item}: official teardown does not own index drop'
            )

    current_sql = (REPO_ROOT / sql_files[0]).read_text(encoding='utf-8')
    upgrade_sql = (REPO_ROOT / sql_files[1]).read_text(encoding='utf-8')
    for function_name in (
        'ii42_model_mutable_contract_status',
        'ii42_model_deployment_status',
        'ii42_model_search',
        'ii42_model_drop_index',
    ):
        pattern = re.compile(
            rf'(CREATE(?: OR REPLACE)? FUNCTION {function_name}\(.*?)'
            r'(?=\nCREATE(?: OR REPLACE)? FUNCTION |\Z)',
            re.DOTALL,
        )
        current_match = pattern.search(current_sql)
        upgrade_match = pattern.search(upgrade_sql)
        if current_match is None or upgrade_match is None:
            errors.append(
                f'{function_name}: cannot compare install/upgrade definitions'
            )
            continue
        current_block = current_match.group(1)
        upgrade_block = upgrade_match.group(1).replace(
            'CREATE OR REPLACE FUNCTION ',
            'CREATE FUNCTION ',
            1,
        )
        if current_block != upgrade_block:
            errors.append(
                f'{function_name}: current install and upgrade definitions '
                'have drifted'
            )

    medium_smoke = (
        REPO_ROOT / 'scripts/test_model_lifecycle_medium_perf.py'
    ).read_text(encoding='utf-8')
    if 'ii42_model_drop_index(' not in medium_smoke:
        errors.append(
            'scripts/test_model_lifecycle_medium_perf.py: teardown must use '
            'ii42_model_drop_index(...)'
        )
    for item in (
        'README.md',
        'docs/architecture-and-design.md',
        'docs/api-reference.md',
        'docs/examples/model-backed-operations-guide.md',
        'docs/functions.md',
        'docs/testing-and-validation.md',
    ):
        text = (REPO_ROOT / item).read_text(encoding='utf-8')
        for function_name in (
            'ii42_model_search',
            'ii42_model_mutable_contract_status',
            'ii42_model_drop_index',
        ):
            if function_name not in text:
                errors.append(
                    f'{item}: missing model product API {function_name}'
                )


def main() -> int:
    errors: list[str] = []
    check_retired_terms(errors)
    check_product_query_smokes(errors)
    check_runtime_status_contract(errors)
    check_testing_docs(errors)
    check_mutable_product_contract(errors)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print('product convergence inventory ok')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
