# Pre-Release Cleanup Guide

This guide records reusable cleanup rules for future public releases.

## Goal

The goal of pre-release cleanup is to make the repository safe,
understandable, and reproducible for public users without publishing
unnecessary development history.

Cleanup should remove or rewrite material that is useful during private
development but harmful, confusing, or irrelevant in a public release.
It should not remove public evidence that is needed to verify release
claims.

## Cleanup Principles

1. Do not publish local development details.

   Remove local absolute paths, machine-specific notes, private cache
   locations, temporary directories, local branch names, local-only
   workflow assumptions, and shell commands that only work in one
   developer environment.

2. Do not publish secrets or operational credentials.

   Search for keys, tokens, passwords, service account material,
   private URLs, private registries, and generated configuration with
   credentials. Public benchmark environment details can remain only
   when they are part of the reproducibility contract.

3. Do not publish private competitive-analysis material.

   Third-party projects can appear as benchmark comparison targets when
   the measured path, versions, hardware, workload, and scope are clear.
   Avoid publishing private competitive-analysis reports, process notes,
   or language that implies implementation copying.

4. Keep benchmark claims scoped.

   Public benchmark pages should identify the exact current public
   matrix, dataset set, hardware, PostgreSQL version, `top_k`, measured
   paths, and dates. They should say that numbers are benchmark context,
   not universal claims about other projects.

5. Keep only current public benchmark artifacts.

   Public raw data should be enough to verify the published matrix.
   Remove one-off diagnostics, stale matrices, branch-comparison output,
   status matrices, launch manifests, failed experiments, local-machine
   runs, and optimization-campaign notes unless they are explicitly part
   of the public release evidence.

6. Use neutral attribution wording.

   For `bm25s`, use wording such as "Python reference implementation"
   or "algorithmic starting point" rather than "upstream" when the
   project is not a downstream fork. State clearly when no source code is
   vendored or copied.

7. Avoid exposing AI-assisted development workflow details.

   Do not publish prompts, context packets, agent run logs, coding-agent
   work instructions, failed branch notes, keep-or-reject scratchpads, or
   private harness material unless a specific public engineering article
   is intentionally reviewed and released.

8. Remove internal research-process phrasing from public technical docs.

   Public technical reports should state design decisions directly.
   Avoid phrases such as "research notes", "studying mature systems",
   "absorbed from", or "kept those ideas" when they do not cite a
   public source and could imply private copying.

9. Preserve semantic accuracy over marketing simplicity.

   Do not overstate correctness, freshness, durability, or benchmark
   meaning. For example, if a feature has `realtime`, `eventual`, and
   `manual` policies, describe the query contract for each policy rather
   than making one absolute statement.

10. Keep shipped documents aligned.

    README, performance docs, technical report, API docs, release notes,
    and raw benchmark data must use the same names, dates, matrix scope,
    and measured-path labels.

## File Classification

During cleanup, classify each file into one of these groups.

- Ship: required source, extension SQL, public docs, release packaging,
  current benchmark evidence, tests, and examples.
- Rewrite: useful public content that needs safer wording, current
  names, scoped benchmark claims, or removal of private process context.
- Delete: competitive analysis, drafts, one-off diagnostics, stale raw
  artifacts, local manifests, private workflow notes, and scripts whose
  only purpose was a private development campaign.
- Keep local only: reference drafts, external blog drafts, private
  release notes, or review packets that help the maintainer but should
  not enter the repository.
- Private archive: development evidence that may be useful internally
  but is not needed by public users.

## Review Workflow

1. Establish the release boundary.

   Identify the last known clean point or release base:

   ```bash
   git log --oneline --reverse <base>^..HEAD
   git diff --stat <base>^..HEAD
   git diff --name-status <base>^..HEAD
   ```

2. Inspect the release artifact, not only the working tree.

   Check tracked files, packaging scripts, release zip staging, Docker
   build context, and generated assets. A file that is not imported by
   code can still be published if it is tracked or packaged.

3. Run broad text scans.

   Suggested search patterns:

   ```bash
   rg -n '(/home/|/Users/|C:\\|/tmp/|TODO|FIXME|draft|internal|private|secret|token|password|key)'
   rg -n '(Claude|Codex|ChatGPT|Copilot|prompt|agent|harness|research notes)'
   rg -n '(competitive|competitor|copy|copied|vendor|upstream|inspired|studying|absorbed)'
   rg -n '(ParadeDB|pg_search|TensorChord|vchord_bm25|VectorChord)'
   ```

   These searches find candidates. They do not decide automatically.
   Some matches are valid public API names, benchmark labels, or
   documented third-party comparison targets.

4. Review benchmark evidence.

   Keep one current public benchmark reference and the raw cells needed
   to verify it. Remove older diagnostics and internal campaign data.
   Check that filenames, JSON engine names, charts, README tables, and
   technical-report text use the same labels.

5. Normalize third-party and reference-project language.

   Recommended patterns:

   - "Python reference implementation `bm25s`"
   - "public benchmark comparison targets"
   - "third-party engine names identify measured paths"
   - "numbers are not universal claims outside this benchmark scope"
   - "`psql_bm25s` is not a wrapper around `bm25s`"
   - "no source code from `bm25s` is vendored or copied"

   Avoid:

   - "upstream" when the project is not a fork
   - "competitor X is slower" without benchmark scope
   - "studied X and kept those ideas"
   - private comparative reports in public docs

6. Reconcile technical claims.

   Check that public docs match the implementation and each other:

   - supported input types
   - default options
   - consistency policies
   - query exactness and freshness guarantees
   - benchmark path names
   - build-time, QPS, quality, and index-size metric meanings
   - release package name and version

7. Verify public docs after edits.

   Run targeted scans again and inspect diffs:

   ```bash
   rg -n '(research notes|studying mature|absorbed from|upstream_bm25s|index-size matrices)' docs README.md scripts
   git diff --stat
   git diff -- docs README.md scripts
   git status --short
   ```

8. Keep cleanup changes reviewable.

   Group related cleanup changes by purpose so reviewers can separate
   content deletion, wording cleanup, benchmark-data changes, release
   metadata changes, and packaging changes.

## Release Cleanup Checklist

Before tagging a public release:

- [ ] Run `git status --short` and account for every tracked and
  untracked file.
- [ ] Confirm local-only reference docs are untracked, ignored, or kept
  outside the repository.
- [ ] Inspect `git diff --name-status <previous-release>..HEAD`.
- [ ] Remove stale benchmark diagnostics, private comparison reports,
  local manifests, and branch experiment outputs.
- [ ] Confirm public benchmark pages point to one current reference
  matrix and its raw backing cells.
- [ ] Confirm third-party names appear only as scoped benchmark targets,
  integration references, or dependency names.
- [ ] Replace unsafe wording such as "upstream", "competitor",
  "studying", "copied", or "research notes" when it is not a precise
  public claim.
- [ ] Search for absolute paths, secrets, local environment details,
  prompts, and AI-agent workflow artifacts.
- [ ] Check README, technical report, performance docs, and release
  package metadata for consistent version and benchmark wording.
- [ ] Verify semantic claims about consistency, exactness, durability,
  replication, and maintenance against the current docs and code.
- [ ] Build or inspect the release artifact to confirm only intended
  files ship.
- [ ] Commit cleanup in small, reviewable slices.

## What Not To Clean Away

Do not remove material only because it mentions public third-party
projects, benchmark datasets, or public corpora. These can be valid
release content when they are necessary for reproducibility and are
presented with clear scope.

Open datasets and public indexes are not themselves a leak when they are
intended release artifacts. Still inspect their metadata for local paths,
private source URLs, credentials, or private environment information.
