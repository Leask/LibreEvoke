# SAE Research Report Archive

Date: 2026-05-26

This directory contains closed or superseded SAE research reports, plans,
roadmaps, design notes, and decision summaries that were previously stored in
the repository root. Each archived file records a decision, negative result,
benchmark result, design handoff, or supersession by a later milestone.

The root directory is intentionally kept small:

- `README.md` remains the project entrypoint.
- `sae-current-status-and-engineering-readiness-report.md` remains the active
  state entrypoint.
- `sae-m130-bm25-sae-super-recall-plan.md` remains the canonical completed
  candidate/training gate.
- `sae-m130-bm25-sae-results-report.md` remains the current M130 candidate
  result.
- `sae-m150-broad-stage-a-from-scratch-plan.md` remains the active broad
  Stage-A exploration plan.
- `sae-m150-execution-control-plan.md` remains the live M150 execution control
  and machine-assignment plan.

Historical bare filenames in older notes should be read as paths under this
archive unless the file still exists in the repository root.

## 2026-05-26 Root Cleanup

The May 26 cleanup moved the closed M27-M129 plan/report ladder, the M130
initial wiring note, the M140 quick probe, and the pre-M150 current-status
snapshot into this archive. The current work is now intentionally split into:

- M130: best completed candidate and comparison baseline.
- M150: active broad-data Stage-A reset and materialization/training route.

M140 remains useful evidence for downstream admission/ranking, but it is not an
active root-level plan.

## Archived Reports

### Closed Plans, Roadmaps, And Design Summaries

- `sae-converged-research-and-engineering-plan.md`
- `sae-latent-sparse-retrieval-research-plan.md`
- `sae-m27-exploration-closure-plan.md`
- `sae-milestone22-sae-splade-concept-roadmap.md`
- `sae-native-index-design-exploration-summary.md`
- `sae-over-dense-embeddings-implementation-plan.md`
- `sae-phase5-archived-explorations.md`
- `sae-phase5-gap-exploration-plan.md`
- `sae-splade-vs-current-training-benefit-analysis.md`
- `sae-text-to-sparse-atoms-training-plan.md`
- `unified-sparse-block-max-native-index-design.md`
- `unified-sparse-impact-index-design.md`

### Direction And Early Validation

- `rlt-sae-recent-literature-technical-review.zh.md`
- `sae-latent-sparse-retrieval-literature-and-project-report.md`
- `sae-latent-sparse-retrieval-direction-report.md`
- `sae-scifact-first-phase-report.md`
- `sae-snowflake-mps-prototype-report.md`
- `sae-quality-matrix-report.md`
- `unified-sparse-larger-validation-report.md`
- `sae-retrieval-aware-training-report.md`
- `sae-splade-baseline-report.md`

### Deep Fusion And Unified Sparse Design

- `bm25-sae-deep-fusion-exploration-report.md`
- `sae-milestone2-deep-fusion-results-report.md`
- `sae-milestone2-followup-experiments-report.md`
- `sae-milestone3-fusion-training-report.md`
- `sae-milestone4-evidence-payload-report.md`
- `sae-milestone5-evidence-c-reader-report.md`
- `sae-milestone6-pg-evidence-atom-report.md`
- `sae-milestone7-pg-generation-cache-report.md`
- `sae-milestone8-pg-workspace-and-exploration-report.md`
- `sae-unified-payload-pg-readonly-report.md`
- `sae-pre-sql-unified-exploration-report.md`
- `sae-unified-impact-next-phase-report.md`

### Candidate Budget, Full15, And Matrix Work

- `sae-candidate-budget-gate-report.md`
- `sae-candidate-budget-training-and-physical-report.md`
- `sae-full-beir-shared-teacher-training-report.md`
- `sae-full15-bm25-sae-candidate-union-report.md`
- `sae-full15-candidate-budget-training-report.md`
- `sae-full15-candidate-budget-physical-cost-report.md`
- `sae-full15-gap-adaptive-gate-report.md`
- `sae-full15-native-bm25-sae-union-readiness-report.md`
- `sae-full15-unified-native-payload-simulator-report.md`
- `sae-full15-unified-payload-c-readonly-report.md`
- `sae-generalization-matrix-report.md`
- `sae-bm25-vs-sae-current-matrix-report.md`
- `sae-bm25-dense-sae-current-matrix-report.md`
- `sae-next-training-frontier-report.md`
- `ii42-m160a-simple-loss-pae-probe-report.zh.md`

### Text-To-Atoms And Concept Vocabulary

- `sae-text-to-sparse-atoms-training-report.md`
- `sae-text-to-sparse-atoms-plan-execution-report.md`
- `sae-text-to-sparse-atoms-five-step-training-report.md`
- `sae-milestone22-exploration-report.md`
- `sae-milestone22-token-level-training-report.md`
- `sae-milestone22-deployment-sweep-report.md`
- `sae-milestone22-full15-miss-taxonomy-report.md`
- `sae-milestone22-focused-semantic-coverage-report.md`
- `sae-milestone22-focused-objective-sweep-report.md`
- `sae-milestone24-16384-distillation-report.md`
- `sae-milestone26-softsae-adaptive-sparsity-report.md`

### Native Block-Max And Read-Only Payload Phases

- `sae-block-max-sql-sidecar-report.md`
- `sae-block-max-c-reader-report.md`
- `sae-block-max-phase25-report.md`
- `sae-block-max-phase26-real-benchmark-report.md`
- `sae-block-max-phase3-pg-readonly-report.md`
- `sae-block-max-phase31-compact-generation-layout-report.md`
- `sae-block-max-phase32-wand-impact-report.md`
- `sae-block-max-phase33-packed-microblock-report.md`
- `sae-block-max-phase34-packed-reader-report.md`
- `sae-block-max-phase35-pg-query-plan-report.md`
- `sae-block-max-phase36-38-report.md`
- `sae-block-max-phase39-resident-generation-report.md`
- `sae-block-max-phase40-readonly-index-surface-report.md`
- `sae-block-max-phase44-entry-visitation-report.md`
- `sae-block-max-phase45-superblock-skip-report.md`
- `sae-block-max-phase46-impact-ordered-skip-report.md`
- `sae-block-max-phase47-candidate-budget-rerank-report.md`
- `sae-block-max-phase48-native-candidate-rerank-report.md`
- `sae-block-max-phase49-doc-vector-rerank-report.md`
- `sae-block-max-phase410-impact-head-rerank-report.md`
- `sae-block-max-phase411-v4-quality-cost-sweep-report.md`
- `sae-block-max-phase412-416-pg-v4-candidate-report.md`

### Closed Milestone And Engineering Reports

- `sae-m9-m13-exploration-report.md`
- `sae-m14-m17-exploration-report.md`
- `sae-m18-m20-engineering-report.md`
- `sae-m20-real-corpus-pilot-report.md`
- `sae-m21-runtime-evidence-atom-mainline-report.md`
- `sae-milestone25-consolidated-results-report.md`
- `sae-phase5-gap-exploration-report.md`
