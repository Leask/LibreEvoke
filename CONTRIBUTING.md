# Contributing

This file is the canonical contributor guide for build, testing, release, and
submission requirements.

Before contributing, review the [Code of Conduct](CODE_OF_CONDUCT.md),
[support policy](SUPPORT.md), and [security policy](SECURITY.md). Suspected
vulnerabilities must use private security reporting rather than a public
issue.

## Submitting Changes

- Keep each pull request focused on one coherent change and explain its
  user-visible behavior, compatibility boundary, and operational impact.
- Add or update tests for behavior changes. Include the exact validation
  commands and results in the pull request description.
- Update current documentation and `CHANGELOG.md` when a change affects the
  public API, defaults, storage contract, migration, packaging, or deployment.
- Do not commit local build trees, generated release packages, model
  checkouts, credentials, or machine-specific configuration.
- Use [SUPPORT.md](SUPPORT.md) for usage questions and reproducible bug-report
  requirements. Report security issues through [SECURITY.md](SECURITY.md).

## Build From Source

Build the extension with the PostgreSQL development files for the target
PostgreSQL major installed:

```bash
make
make install
make installcheck
```

If `pg_config` is not on `PATH`, pass it explicitly:

```bash
make PG_CONFIG=/path/to/pg_config
make install PG_CONFIG=/path/to/pg_config
make installcheck PG_CONFIG=/path/to/pg_config
```

The default build is fail-closed: `pkg-config libonnxruntime` must resolve the
exact version pinned by `packaging/onnxruntime.version`, currently 1.29.0. A
system SDK with another version is rejected rather than silently linked. Use
the checksum-locked installer when the pinned SDK is not already available:

```bash
ort_version="$(tr -d '[:space:]' < packaging/onnxruntime.version)"
ort_prefix="$PWD/.artifacts/onnxruntime-${ort_version}"
./scripts/install_onnxruntime_c.sh \
    --prefix "$ort_prefix"
export PKG_CONFIG_PATH="$ort_prefix/lib/pkgconfig"
```

`scripts/build_release_zip.sh` is stricter: by default it installs and selects
the checksum-locked pinned SDK under `.artifacts`, so the host's system
`pkg-config` selection cannot determine a release artifact. For an existing or
offline SDK, pass `--onnxruntime-prefix`; the script validates that prefix
against the repository pin before compiling.

`II42_ENABLE_ONNXRUNTIME=0` is reserved for explicit lexical-only diagnostics
and CI coverage; such a binary cannot serve SAE query encoding and must not be
deployed to a query-serving PostgreSQL instance.

For Homebrew PostgreSQL 18 on macOS, that often looks like:

```bash
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
make install PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
make installcheck PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
```

After installation, create the extension in a target database:

```sql
CREATE EXTENSION ii42;
```

If you need a non-`public` extension schema, choose it when creating the
extension:

```sql
CREATE EXTENSION ii42 WITH SCHEMA ext;
```

The extension is not relocatable after creation because SQL helper functions
capture the extension schema for safe wrapper resolution.

## Testing

The main local validation entry points are:

```bash
cmake -S . -B build_tmp -DCMAKE_BUILD_TYPE=Release
cmake --build build_tmp
ctest --test-dir build_tmp --output-on-failure
make installcheck
```

Current validation coverage includes:

- standalone unit tests
- PostgreSQL `pg_regress` integration tests
- maintenance-state and policy regression coverage
- restart smoke
- crash-recovery smoke
- physical-replication smoke
- package-bound `psql_bm25s` source-table migration smoke
- concurrent maintenance stability smoke and broader stress runs

For the full test matrix, smoke scripts, schema-placement checks, hybrid-search
coverage, and benchmark validation gates, see
[Testing and Validation](docs/testing-and-validation.md).

## Release Automation

Release ZIPs and Docker images always carry the frozen milestone checkout.
Provide it with `--model-checkout`, `II42_MILESTONE_MODEL_CHECKOUT`, or the
ignored local path `.artifacts/ii42-milestone-model`. The builder validates
`packaging/milestone-model.json`, every artifact digest, runtime ABI, provider,
and exact file inventory before staging it under PostgreSQL's shared-data
directory. GitHub release workflows fetch the same archive from the protected
`II42_MILESTONE_MODEL_URL` repository variable and optionally verify
`II42_MILESTONE_MODEL_ARCHIVE_SHA256` before the content-level validation.

The 382 MiB checkout is deliberately not stored in ordinary Git history.
Changing the milestone requires a reviewed lock update, full native lifecycle
qualification, and a new immutable release artifact.

Validate the qualified checkout and build that deterministic release asset
with:

```bash
python3 scripts/validate_milestone_model_checkout.py \
    --checkout /path/to/milestone-checkout
python3 scripts/build_milestone_model_archive.py \
    --checkout /path/to/milestone-checkout \
    --output dist/ii42-p2.2-nfcorpus-v2.zip
```

Publish the immutable ZIP, then set `II42_MILESTONE_MODEL_URL` and
`II42_MILESTONE_MODEL_ARCHIVE_SHA256` as repository variables. Release jobs
fail closed if the archive digest or its content-level lock does not match.

Current release line:

- extension version: read `default_version` from `ii42.control`
- supported release targets:
  - PostgreSQL `17`
  - PostgreSQL `18`
  - Docker image based on official `postgres:18`
- validated artifact formats:
  - `.zip`
  - a local PostgreSQL 18 container image; the planned publication target is
    `ghcr.io/intelligent-internet/ii42`

Automation model in this development repository:

- pushes and pull requests build and test on GitHub Actions
- a manual `CI` dispatch runs the same full matrix for a candidate commit
- release-branch pushes build PostgreSQL 17/18 ZIP packages and a PostgreSQL
  18 Docker image as a dry run
- tag pushes or manual dispatches repeat the same release dry run
- a successful release-branch dry run can sync the validated source tree to
  the planned public repository
- this repository does not currently publish GitHub Releases or container
  images; public publication remains an external provisioning gate

Current workflows:

- `CI`
  - runs on push to `main`, push to `release`, pull requests, and manual
    dispatch
  - builds and tests PostgreSQL `17` and `18`
  - builds and smoke-tests the PostgreSQL `18` Docker image without publishing
    it
- `Release Dry Run`
  - runs on tag push matching `v*` or manual dispatch
  - rebuilds and validates packages without publishing them
- `Release Branch Dry Run`
  - runs on pushes to `release` or manual dispatch
  - validates the same package and Docker surfaces before public sync
- `Sync Public Repository`
  - runs only after a successful release-branch dry run and matching CI
  - requires `Intelligent-Internet/ii42` and `PUBLIC_REPO_SYNC_TOKEN` to be
    provisioned before it can publish the source tree
  - remains disabled unless the repository variable
    `PUBLIC_REPO_SYNC_ENABLED` is exactly `true`

The current release practice is:

1. Merge validated changes to `main`.
2. Review the complete current install catalog, then bump its version with
   `scripts/bump_extension_version.py`. The package contains only that current
   install SQL; it does not carry transitions between II-42 beta versions.
3. Fast-forward or merge `main` into `release` and require CI plus the
   release-branch dry run to pass.
4. Provision and validate the public repository before enabling source sync
   or any public package/container publication.

Detailed benchmark evidence and release-readiness checks should link to
[Performance and Benchmarks](docs/performance/README.md) and
[Testing and Validation](docs/testing-and-validation.md) rather than
duplicating their contents here.

Storage and lifecycle changes must preserve the current
[Convergent Segmented Index](docs/convergent-segmented-index.md) contract.
Historical implementation decisions and acceptance evidence are preserved in
the [development record](docs/archive/engineering/convergent-segmented-index-development-record.md);
current release qualification belongs in
[Testing and Validation](docs/testing-and-validation.md).

Release and deployment changes must preserve the
[BM25 migration contract](docs/upgrading.md). The mutable lifecycle suite must
continue to prove that a current `sae = false` relation fails closed during
the reloption transition and becomes a valid `sae = true` page-native index
only after `REINDEX` publishes the matching checked root.
