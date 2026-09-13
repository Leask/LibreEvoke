# SAE / II-42 Research Report Archive

Updated: 2026-09-13

This directory is the canonical archive for research plans, experiment reports,
design notes, milestone summaries, and route-closure documents. Research
Markdown files no longer live in the repository root.

Historical files whose names contain `plan` or `roadmap` are experiment
records, not active engineering TODO authorities. Active NG protocols are
explicitly linked from [Model Planning](../../model-planning.md); they govern
research only, not production changes. Current storage and
lifecycle behavior is defined by the
[Convergent Segmented Index](../../convergent-segmented-index.md).

The bilingual model technical reports have been promoted out of this archive:
[English](../../technical-report-ii42-model.md) and
[Traditional Chinese](../../technical-report-ii42-model-zh.md). Historical evaluation
reports stay below; detailed active follow-up is in
[Model Planning](../../model-planning.md), subordinate to the product roadmap.

The archive is organized by experiment number so that each directory remains
small enough to browse on GitHub. Files without an II-42 experiment number use
the `designs/` or `milestones/` collections. The older pre-numbered SAE archive
remains directly in this directory to preserve its established links.

Machine-readable evidence is not part of the product source tree. The frozen
archive, checksums, and path mapping are documented in
[Research Artifacts](../artifacts/README.md). Small fixtures required
by tests remain under `tests/fixtures/research/`; active experiment output
belongs under the ignored `runs/` directory.

## Numbered Stages

The next-generation `NG-xxxx` sequence is independent of the historical M
sequence. [NG-0066 training-duration review](ng0001-ng0099/ng0066-training-duration-review.zh.md)
records three completed training-order seeds, exposed-DEV limitations,
all-positive rank harm, and the proposed data-breadth comparison. It does not
qualify a new product model or authorize scoring the locked test.

[NG-0068 supervision review](ng0001-ng0099/ng0068-supervision-and-ranking-review.zh.md)
records TRAIN-only teacher/label conflicts and blinded human-review preparation.
[NG-0069 breadth protocol](ng0001-ng0099/ng0069-matched-exposure-breadth-plan.zh.md)
fixes the next matched-query-exposure comparison; teacher preparation is not
training completion or model qualification. The
[NG-0069 execution contract](ng0001-ng0099/ng0069-execution-contract.zh.md)
records verified preparation and the bounded three-seed training/evaluation pipeline.
[NG-0069 dense evaluation diagnosis](ng0001-ng0099/ng0069-dense-evaluation-cost-review.zh.md)
records the cost-canary stop and TRAIN-only CPU profiling, not a model-quality result.
[NG-0069 final breadth review](ng0001-ng0099/ng0069-final-breadth-review.zh.md)
passes the three-seed breadth gate but records the remaining dense quality gap
and consistent representation densification. Native cost is not qualified.

[NG-0071 global-boundary ranking design](ng0001-ng0099/ng0071-global-boundary-ranking-plan.zh.md)
synthesizes the historical geometry, routing, mature-model, masking, cost and
supervision evidence into a four-arm mature-base ranking experiment. Its
configuration and tested objective reference do not constitute a launched
trainer or a qualified model. It leaves the frozen NG69 protocol unchanged.
[NG-0071 preparation review](ng0001-ng0099/ng0071-preparation-review.zh.md)
records TRAIN-only supervision coverage, provenance-only selection repair,
teacher-target saturation, real-base CPU VJP/update/reload validation and the
remaining global-snapshot/four-arm execution gates.
[NG-0071 global preflight contract](ng0001-ng0099/ng0071-global-preflight-contract.zh.md)
specifies the zero-update TRAIN-only full-corpus witness and supervision audit.
[NG-0071 final pilot review](ng0001-ng0099/ng0071-final-pilot-review.zh.md)
records the failed NQ floor despite macro improvement and lower cost proxies.
[NG-0072 cross-code diagnosis](ng0001-ng0099/ng0072-retention-diagnosis-review.zh.md)
and [NG-0073 actual-gradient replay](ng0001-ng0099/ng0073-gradient-replay-review.zh.md)
separate representation drift from direct score-gradient requests.
[NG-0074 uniform control](ng0001-ng0099/ng0074-uniform-control-review.zh.md)
does not repair NQ generalization; its completion and mirror status are explicit.
[NG-0075 parameter-update diagnosis](ng0001-ng0099/ng0075-parameter-update-diagnosis-review.zh.md)
qualifies local displacement measurements but identifies missing rival coverage.
[NG-0076 authentic midpoint](ng0001-ng0099/ng0076-authentic-midpoint-review.zh.md)
uses original checkpoints/cached documents and independent full-corpus ranking
to locate early NQ front-rank loss despite perfect Recall@100 on8 TRAIN queries.
The [NG-0077 trusted-margin plan](ng0001-ng0099/ng0077-trusted-margin-retention-plan.zh.md)
has a [completed CPU anchor and numerical review](ng0001-ng0099/ng0077-trusted-margin-preparation-review.zh.md):
45,175 anchors retain all660 positive denominators, with complete trusted
initial-top10 coverage in the existing pools. No new training run or qualified
model is implied. The [no-optimizer CUDA canary](ng0001-ng0099/ng0077-cuda-canary-protocol.zh.md)
stopped at its first document-cache value comparison, before loss/VJP or
training. The completed [batch-context diagnosis](ng0001-ng0099/ng0077-batch-context-diagnostic.zh.md)
recovers exact cached values inoriginal corpus batches and exact failed values
incandidate-pool batches. It preserves the failed gate; the separately frozen
[context-correct score/noise/VJP canary](ng0001-ng0099/ng0077-context-qualified-canary.zh.md)
has now passed all12 queries and shared-VJP fixtures, with closed/mirrored
receipts and an independent CPU raw-code/score review. The next
[matched96-update study](ng0001-ng0099/ng0077-matched-retention-pilot.zh.md)
fixes lambda0/1 and a768-query TRAIN-only endpoint before outcomes; its first
execution stage is training-only, not a new quality or native-cost result.
Both training arms have now closed. The separate
[TRAIN-only endpoint protocol](ng0001-ng0099/ng0077-endpoint-protocol.zh.md)
requires full mirrored training evidence, independent actual-loss/gradient
review, fresh768-query encodings and unchanged full-corpus quality gates.
The [NG-0077 final retention review](ng0001-ng0099/ng0077-final-retention-review.zh.md)
records completed execution but failed quality gates: K-Z sentinel nDCG
+0.001364 with an interval crossing zero, continued HotpotQA/NQ harm, and
strong pilot fitting without reliable transfer. Lower semantic NNZ/query-DF
are not a total native-cost result. The next step is a TRAIN-only boundary
coverage audit, not lambda tuning or automatic expansion of the failed pilot.
The [NG-0078 boundary-coverage protocol](ng0001-ng0099/ng0078-boundary-coverage-plan.zh.md)
fixes all768 TRAIN identities and complete endpoint heads before new reductions;
it distinguishes actual positive DCG loss from noncausal pair/coverage counts.
No new model inference, training, DEV or locked-test scoring is performed.
The [completed NG-0078 review](ng0001-ng0099/ng0078-boundary-coverage-review.zh.md)
finds that most measured NQ Pilot front-rank harm already involves trusted
in-pool pairs, while cross-query original-positive harm remains substantial.
It prioritizes controlled query-supervision breadth, not a larger candidate K
or another retention-weight sweep. Full CPU closure and Mac mirroring passed.
The [NG-0079 breadth protocol](ng0001-ng0099/ng0079-query-breadth-plan.zh.md)
fixes 384 queries repeated four times versus 1,536 distinct queries once,
with the original D objective and static initial witnesses. Both arms start
fresh from common NG3; query exposure and per-update domain sequences match,
but actual token/document work must still be measured. CPU preparation is
not a training result, and exposed TRAIN_SENTINEL is not an independent holdout.
The [NG-0079 execution contract](ng0001-ng0099/ng0079-training-execution.zh.md)
records closed witness preparation, independent scalar review and the frozen
eight-phase training graph. Both fresh96 prefixes must reproduce the historical
model and optimizer state exactly before either arm continues to384 updates.
The separate [NG79 terminal evaluation contract](ng0001-ng0099/ng0079-endpoint-protocol.zh.md)
fixes1920 TRAIN-only queries, fresh384 encodings, independent actual-loss and
endpoint review, and the unchanged79079-bootstrap/domain/cost gates. It does not
claim that a new endpoint job or quality result already exists.

| Stage | Documents |
| --- | ---: |
| [NG0001-NG0099](ng0001-ng0099/) | 43 |
| [M0100-M0199](m0100-m0199/) | 51 |
| [M0200-M0299](m0200-m0299/) | 2 |
| [M0300-M0399](m0300-m0399/) | 76 |
| [M0400-M0499](m0400-m0499/) | 30 |
| [M0500-M0599](m0500-m0599/) | 77 |
| [M0600-M0699](m0600-m0699/) | 236 |
| [M0700-M0799](m0700-m0799/) | 137 |
| [M0800-M0899](m0800-m0899/) | 50 |
| [M1000-M1099](m1000-m1099/) | 8 |
| [M1100-M1199](m1100-m1199/) | 191 |
| [M1200-M1299](m1200-m1299/) | 100 |
| [M1300-M1399](m1300-m1399/) | 36 |
| [M1400-M1499](m1400-m1499/) | 3 |
| [M1500-M1599](m1500-m1599/) | 74 |
| [M1600-M1699](m1600-m1699/) | 37 |
| [M1700-M1799](m1700-m1799/) | 30 |
| [M1800-M1899](m1800-m1899/) | 14 |
| [M1900-M1999](m1900-m1999/) | 93 |

Numbers absent from this table currently have no root-level research Markdown
documents to archive. New reports should be written directly to the matching
stage directory rather than added to the repository root.

## Curated Collections

- [Design documents](designs/)
- [Historical hybrid Vector/BM25 deployment design](designs/ii42-hybrid-vector-bm25-use-case-design.md)
- [Historical online-maintenance design](designs/ii42-online-maintenance-future-plan.md)
- [Milestone and current-state summaries](milestones/)
- [M1900-M1951 learned-sparse milestone](m1900-m1999/ii42-m1900-m1951-learned-sparse-one-index-milestone.md)
- [M1934 unseen-transfer report](m1900-m1999/ii42-m1934-fixed-budget-unseen-transfer-report.md)

## Legacy Archive

The early SAE archive remains directly in this directory. It uses pre-M100,
phase, milestone, or descriptive naming and covers the original SAE, SPLADE,
block-max, candidate-budget, PostgreSQL, and unified-payload work. Keeping
those stable avoids rewriting a large historical link graph while numbered
M100-and-later reports stay in their matching stage directories.

Historical bare Markdown filenames should be interpreted relative to this
archive. Bare JSON, JSONL, checksum, checkpoint, or log filenames should be
looked up by `original_path` in the
[research artifact manifest](../artifacts/manifest.jsonl). For
numbered II-42 documents, use the experiment number to select the matching
report stage directory.

## Archive Rules

- Do not delete experiment reports when a route closes; move them here.
- Keep reports, plans, and conclusions as Markdown.
- Keep raw evidence under ignored `runs/` while active, then freeze it in the
  external artifact archive.
- Write new numbered reports directly into their stage directory.
- Update links and runner output defaults when moving a document.
- Create a new stage directory only when the first report in that range exists.
