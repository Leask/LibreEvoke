# ii42 M160A PAE-Style Geometry Probe Plan

This document defines a checkpoint-level geometry probe plan for the M160A SAE
retriever line. The goal is to explain how training stages and loss choices
change the sparse score geometry before paying the cost of full-corpus
evaluation.

PAE reference: https://arxiv.org/html/2605.07915

## Purpose

The current simple-loss C6 run is a loss-ablation probe, but the same probe
framework should compare all useful M160A checkpoints:

```text
Stage-A -> broad Stage-B -> simple-loss C6 -> complex-loss C6
```

The question is not only whether a checkpoint improves final retrieval metrics.
The question is what kind of geometry changed:

- Did semantic neighbor quality improve?
- Did qrel positives move from missed to covered-but-low-ranked?
- Did atoms become more discriminative, or just higher-fanout?
- Did the checkpoint preserve dense embedding score geometry?
- Did local query stability degrade?
- Did active atom usage collapse into a small set of generic atoms?

These probes do not replace full-corpus eval. They are early diagnostic reads
that explain why a full eval result moved.

## PAE Mapping

PAE's image-generation metrics should not be copied literally. In this project
there is no downstream diffusion denoiser. The useful adaptation is:

| PAE idea | Retrieval adaptation | Why it matters here |
| --- | --- | --- |
| GSQ: global semantic quality | GSQ-R: qrel and dense-neighborhood quality of SAE rankings | SAE atoms must form useful semantic neighborhoods |
| SSC: spatial/structural consistency | SSC-R: query-doc shared atom discriminativeness | Shared atoms should behave like learned sparse terms, not fanout noise |
| LPC: local path continuity | LPC-R: stability under same-intent query perturbations / near neighbors | Active atoms should not jump for small intent-preserving changes |
| eRank: latent capacity utilization | eRank-R: atom usage, DF, fanout, dead/collapsed atoms | Top-k sparse retrieval can fail if useful capacity collapses or high-DF atoms dominate |

Important caveat: local smoothness is not a primary optimization target for this
retrieval system. Sharp boundaries are acceptable when intent changes. LPC-R is
only a brittleness probe.

## Checkpoint Matrix

Use the same corpus, qrels, active-k, DF filter, and fixed fusion policy for all
checkpoints. Otherwise the probe confounds representation changes with
deployment policy changes.

Recommended fixed probe configuration:

```text
corpus_root=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
fixed_score_fusion_sae_weight=1.0
fixed_score_fusion_bm25_weight=0.45
query_batch_size=64
doc_batch_size=2048
```

Also record the learned checkpoint fusion weights separately. They are useful
metadata, but the core geometry matrix should use fixed weights.

## Completed Fixed-Profile Full Eval

Completed on 2026-06-04 for the three locally relevant Stage-B/C endpoints:

```text
eval_root=/home/huoju/leask/runs/ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1
probe_root=/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1
```

The full eval used the fixed probe configuration above, with fixed fusion
weights `SAE=1.0` and `BM25=0.45`. This is the comparison to use for the
current simple-loss vs complex-loss decision; older full eval artifacts used
different `active_k`, DF caps, or fusion weights and are not apples-to-apples.

| Checkpoint | BM25+SAE R@100 | MRR@20 | NDCG@10 | MAP@100 | SAE R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.3114 | 0.2784 | 0.2066 | 0.1412 | 0.2943 |
| `complex_c6` | 0.3354 | 0.2980 | 0.2249 | 0.1504 | 0.3279 |
| `simple_c6` | 0.3334 | 0.3342 | 0.2416 | 0.1599 | 0.3378 |

Full-eval reading:

- `simple_c6` has the best ranking quality: highest MRR@20, NDCG@10, MAP@100,
  and SAE-only R@100.
- `complex_c6` has the highest BM25+SAE R@100, but only by `0.0019` absolute
  over `simple_c6`, while ranking quality is much lower.
- `broad_stageb` is a useful clean baseline but is behind both C6 variants on
  full-corpus recall and ranking.
- Dense-only in the same run is `R@100=0.3132`, `MRR@20=0.2992`. Simple C6
  BM25+SAE beats dense on both recall and MRR under this fixed profile.

## Completed PAE-Style Probe

Implemented and ran the rankings-artifact probe:

```text
scripts/research_sae_m160_pae_geometry_probe.py
```

Command:

```bash
python3 scripts/research_sae_m160_pae_geometry_probe.py \
  --eval-root /home/huoju/leask/runs/ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1 \
  --output-dir /home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1 \
  --top-k 100
```

Generated artifacts:

```text
/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1/checkpoint_manifest.json
/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1/geometry_matrix.md
/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1/per_checkpoint/*/pae_geometry_probe.json
```

Probe matrix:

| Checkpoint | dense-hit / BM25+SAE-miss | Dense positives preserved | Dense/BM25+SAE Jaccard | Spearman union | Pairwise inversion | SAE postings touched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.0406 | 0.7443 | 0.3428 | 0.2933 | 0.2965 | 2241565 |
| `complex_c6` | 0.0237 | 0.7637 | 0.3358 | 0.2754 | 0.3014 | 2318261 |
| `simple_c6` | 0.0214 | 0.7779 | 0.3268 | 0.2571 | 0.3026 | 2093146 |

Probe reading:

- GSQ-R improves strongly from `broad_stageb` to both C6 checkpoints.
  `simple_c6` has the lowest dense-hit/BM25+SAE-miss rate and preserves the
  largest share of dense-hit positives in BM25+SAE top100.
- `simple_c6` has the lowest sparse fanout in this fixed profile, despite the
  best ranking quality. This is a good sign: the simple loss did not get its
  gain by increasing postings pressure.
- Rank-geometry preservation against dense is highest for `broad_stageb` by
  Jaccard/Spearman/inversion, which is expected because C6 supervision changes
  the geometry away from the original dense ordering. The useful signal is that
  `simple_c6` changes dense ordering more while improving qrel ranking quality.
- `complex_c6` mainly buys a tiny R@100 edge. The probe does not show a
  compensating geometry advantage for the more complex loss under this fixed
  profile.

Limits of this completed probe:

- It is a rankings-artifact probe over full eval top100. It does not recompute
  atom-level shared contribution, eRank atom entropy, or deep SAE@1000
  coverage.
- The result is enough for the current simple-vs-complex endpoint decision.
  Atom utility and deep coverage remain follow-up probes if later results look
  inconsistent.

## Completed Follow-Up Probes

Completed on 2026-06-04 after the initial rankings-artifact matrix.

Added script:

```text
scripts/research_sae_m160_followup_geometry_probe.py
```

Output root:

```text
/home/huoju/leask/runs/ii42-m160a-followup-geometry-probes-v1
```

The follow-up pass runs four probes in one sparse-encoding pass per checkpoint:

- deep SAE@1000 coverage;
- atom-level positive/negative shared contribution utility;
- dense-neighbor query local continuity;
- utilization/fanout, including atom DF entropy/Gini and top-1% postings share.

Stage-A checkpoints were synced from `192.168.100.11` and added to the fixed
profile full-eval matrix:

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1
```

Updated fixed-profile checkpoint matrix now includes:

```text
stagea_v1_best
stagea_v1_latest
stagea_cont_e3_best
stagea_cont_e3_latest
broad_stageb
complex_c6
simple_c6
```

Follow-up summary:

| Checkpoint | SAE R@100 | SAE R@1000 | BM25+SAE atom margin | active atom Jaccard | top1% postings share |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stagea_v1_best` | 0.2724 | 0.3911 | 0.1156 | 0.1321 | 0.0922 |
| `stagea_v1_latest` | 0.2887 | 0.4154 | 0.1052 | 0.1182 | 0.1644 |
| `stagea_cont_e3_best` | 0.2896 | 0.4294 | 0.1186 | 0.1271 | 0.1355 |
| `stagea_cont_e3_latest` | 0.2911 | 0.4321 | 0.1184 | 0.1278 | 0.1374 |
| `broad_stageb` | 0.2943 | 0.4387 | 0.1219 | 0.1482 | 0.1582 |
| `complex_c6` | 0.3279 | 0.4903 | 0.1192 | 0.1510 | 0.1536 |
| `simple_c6` | 0.3378 | 0.4960 | 0.1253 | 0.1475 | 0.1461 |

Reading:

- `simple_c6` keeps the best SAE@1000 deep coverage, not only the best top100
  ranking.
- `simple_c6` has the strongest BM25+SAE atom-level positive/negative margin,
  mainly by lowering false-positive shared-atom contribution.
- `simple_c6` does not show local-continuity collapse relative to
  `broad_stageb` or `complex_c6`.
- `simple_c6` has lower top-1% postings share than both `broad_stageb` and
  `complex_c6`, so its gain does not appear to come from high-fanout generic
  atoms.
- Stage-A continuation already has much of the deep coverage, but Stage-B and
  C6 are what turn it into usable top100 retrieval geometry.

Chinese report:

```text
docs/research-reports/ii42-m160a-simple-loss-pae-probe-report.zh.md
```

### Core Checkpoints

| Probe name | Local path | Remote path | Include? | Notes |
| --- | --- | --- | --- | --- |
| `m160a_stagea_v1_best` | not synced | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt` | yes, after sync | Stage-A best, remote summary best step 129000 |
| `m160a_stagea_v1_latest` | not synced | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt` | optional | Stage-A latest after best; useful for overtraining check |
| `m160a_stagea_cont_e3_best` | not synced | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt` | yes, after sync | Clean broad Stage-B initializer used by M160A direct Stage-B |
| `m160a_stagea_cont_e3_latest` | not synced | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_latest.pt` | optional | Continuation latest; useful for best-vs-latest geometry drift |
| `m160a_broad_stageb` | `/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt` | same | yes | Clean broad Stage-B baseline |
| `m160a_simple_c6` | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt` after run | same after run | yes, after run | Simple supervised C6 loss probe; run 9000 steps for matched comparison with complex C6 |
| `m160a_complex_c6` | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt` | same | yes | Current complex C6 checkpoint |

### Optional Historical Branches

These are useful if the core matrix does not explain the observed movement:

| Probe name | Remote checkpoint | Why include |
| --- | --- | --- |
| `m160a_c6_fullsurface` | `/home/huoju/leask/runs/ii42-m160a-c6-style-fullsurface-v1/bm25sae_stageb_best.pt` | Failed mixed broad/C6 surface; useful contrast for over-mixed supervision |
| `m160_reset_b0..b8` | `/home/huoju/leask/runs/bm25sae-m160-stageb-reset-*/bm25sae_stageb_best.pt` and `/home/huoju/leask/runs/bm25sae-m160-stageb-b*/bm25sae_stageb_best.pt` | Historical M160 variants; use only if diagnosing old branch decisions |

## Remote Checkpoint Discovery

Remote host checked:

```text
host=192.168.100.11
hostname=gx10-0aa9
root=/home/huoju/leask/runs
```

Found missing M160A Stage-A checkpoints on remote:

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_latest.pt
```

Each file is about 134 MB. The Stage-A run directories are about 258 MB each.
They should be synced before running the full core checkpoint matrix locally.

No step-by-step intermediate checkpoint series was found for M160A Stage-A or
C6, only `best` and `latest` artifacts plus `events.jsonl`. Therefore this
plan compares discrete stage checkpoints and cannot reconstruct a complete
within-run geometry trajectory unless future training saves interval
checkpoints.

## Probe Metrics

### P0: GSQ-R Semantic Neighborhood Quality

This is the first required probe because retrieval quality depends directly on
whether sparse neighborhoods contain relevant documents.

Metrics:

```text
dense_hit_sae_miss_rate
bm25_dense_hit_sae_miss_rate
sae_deep_recovery@200/@500/@1000
candidate_hit_score_low_rate
qrel first-hit rank bucket
SAE top-k overlap with dense and BM25+dense
```

Existing scripts:

- `scripts/research_sae_m130_miss_taxonomy.py`
- `scripts/research_sae_m150_deep_sparse_coverage.py`
- `scripts/research_sae_m160_pae_geometry_probe.py` for the completed
  rankings-artifact GSQ-R matrix over fixed-profile full eval outputs.

Expected reading:

- If a checkpoint converts dense-hit/SAE-miss into candidate-hit-score-low, the
  representation is starting to cover the positive but ranking/fusion still
  needs work.
- If deep SAE@1000 recovers positives that SAE@100 misses, the bottleneck is
  top-k compression/ranking, not total sparse coverage.
- If deep coverage also fails, the sparse geometry lacks those positives.

### P0: SSC-R Atom Discriminative Structure

This is the second required probe because SAE atoms are serving-time inverted
index terms.

Metrics:

```text
positive_shared_atom_contribution
hard_negative_shared_atom_contribution
atom_win_loss_utility
high_df_atom_positive_share
high_df_atom_false_positive_share
effective_shared_atoms_per_positive
```

Existing scripts:

- `scripts/research_sae_m150_atom_win_loss_rerank.py`
- `scripts/research_sae_m150_atom_utility_probe.py`

Required adaptation:

- Generalize script names/output from M150-specific reports to M160A checkpoint
  matrix paths.
- Emit one row per checkpoint with top positive atoms, top false-positive atoms,
  and shared-atom utility summary.

Expected reading:

- Good geometry should increase positive atom utility without increasing
  high-DF false-positive utility.
- A simple-loss checkpoint that improves candidate rows by boosting generic
  atoms should show worse false-positive atom contribution and fanout.

### P1: Dense Geometry Preservation

This is not a PAE metric name, but it is the most direct way to detect whether
removing `teacher_kl`, reconstruction, and complement losses destroyed the
embedding-prior score geometry.

Metrics:

```text
dense_vs_sae_spearman_on_candidate_rows
dense_vs_fused_spearman_on_candidate_rows
pairwise_inversion_rate
positive_vs_hard_negative_margin_delta
dense_top_positive_preservation_rate
sae_only_vs_fused_rank_disagreement
```

Completed lightweight script:

```text
scripts/research_sae_m160_pae_geometry_probe.py
```

Inputs:

```text
--eval-root
--output-dir
--checkpoint NAME=DIR ...
--top-k 100
```

Expected reading:

- If simple C6 improves CE but sharply increases pairwise inversion against
  dense, the complex loss was protecting the original score geometry.
- If simple C6 and complex C6 preserve dense geometry similarly, teacher KL may
  be redundant on this surface.

Remaining optional heavy version:

```text
scripts/research_sae_m160_geometry_preservation_probe.py
```

This would operate on candidate rows or freshly encoded sparse vectors and
measure score-level Spearman/margins rather than rank-artifact overlap and
inversion.

### P1: LPC-R Retrieval Local Continuity

This is a brittleness probe, not a primary target.

Metrics:

```text
active_atom_jaccard_for_query_near_neighbors
weighted_sparse_cosine_for_query_near_neighbors
top_k_overlap_for_query_near_neighbors
score_delta_per_dense_embedding_delta
first_positive_rank_drift
```

Preferred input pairs:

1. Query paraphrase / duplicate pairs if available, especially Quora dev.
2. Dense-nearest query pairs within each dataset.
3. Small embedding perturbations only as a fallback synthetic test.

Required new script:

```text
scripts/research_sae_m160_local_continuity_probe.py
```

Expected reading:

- Same-intent pairs should keep substantial atom and top-k overlap.
- Low continuity after simple loss, especially with good candidate eval, is a
  warning that the checkpoint may overfit narrow rows.

### P2: eRank-R Atom Capacity And Fanout Utilization

Do not optimize for using all 16384 atoms uniformly. Retrieval only exposes
top-k atoms, so the useful questions are collapse, fanout, and discriminative
capacity.

Metrics:

```text
dead_atom_ratio
atom_df_entropy
atom_df_gini
top_1_percent_atoms_postings_share
mean_postings_per_query
mean_accumulator_entries_per_query
query_active_atom_usage_entropy
doc_active_atom_usage_entropy
positive_atom_false_positive_overlap
```

Existing partial coverage:

- full-corpus evaluator sparse stats
- active-k/fanout sweep scripts
- `sparse_df_counter` utilities in `research_sae_m110_full_corpus_index_eval.py`

Required new output:

```text
geometry_utilization_summary.json
```

Current completed output:

```text
/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1/geometry_matrix.json
```

This records postings touched and accumulator entries from the full evaluator.
Atom entropy, Gini, and dead-atom ratios still require a fresh sparse-vector
scan and remain optional follow-up work.

Expected reading:

- A useful checkpoint can have many dead atoms; this is not automatically bad.
- Bad signs are high top-1-percent postings share, rising accumulator entries,
  and increasing overlap between positive atoms and false-positive atoms.

## Execution Plan

1. Sync missing Stage-A checkpoint directories from remote if the core matrix
   will include Stage-A:

   ```bash
   rsync -a 192.168.100.11:/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1 /home/huoju/leask/runs/
   rsync -a 192.168.100.11:/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1 /home/huoju/leask/runs/
   ```

2. Run the simple-loss C6 probe if it has not completed. Use 9000 steps for a
   matched comparison with complex C6. Use `STAGE_C_EVAL_EVERY=1000` because
   the intermediate curve is less important than the final matched checkpoint.
   To produce only the checkpoint first and postpone full-corpus eval, set
   `SKIP_FULL_EVAL=1`.

   ```bash
   SKIP_FULL_EVAL=1 STAGE_C_EVAL_EVERY=1000 scripts/run_ii42_m160a_stageb_direct_c6_simple_loss_local_continue.sh
   ```

3. Build a checkpoint manifest:

   ```json
   {
     "m160a_stagea_cont_e3_best": ".../bm25sae_stagea_best.pt",
     "m160a_broad_stageb": ".../bm25sae_stageb_best.pt",
     "m160a_simple_c6": ".../bm25sae_stageb_best.pt",
     "m160a_complex_c6": ".../bm25sae_stageb_best.pt"
   }
   ```

4. Run P0 probes first:

   - GSQ-R miss/deep coverage.
   - SSC-R atom win/loss and DF/fanout summary.

5. Run P1 probes only if P0 movement needs explanation:

   - Dense geometry preservation.
   - Local continuity.

6. Run P2 utilization summary for any checkpoint that looks surprisingly good
   on candidate rows or surprisingly bad on full-corpus eval.

7. Produce a matrix report:

   ```text
   /home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1/
     checkpoint_manifest.json
     geometry_matrix.json
     geometry_matrix.md
     per_checkpoint/
       m160a_broad_stageb/
       m160a_simple_c6/
       m160a_complex_c6/
   ```

## Interpretation Guide

| Observation | Likely meaning |
| --- | --- |
| Simple C6 candidate metrics improve, GSQ-R deep coverage worsens | Simple loss overfit the C6 candidate surface |
| Simple C6 improves GSQ-R and SSC-R without fanout growth | Complex loss may be partly redundant |
| Complex C6 has better dense preservation than simple C6 | `teacher_kl` / reconstruction probably protect score geometry |
| Complex C6 improves candidate rows but worsens utilization/fanout | Loss repaired ranking but damaged sparse index shape |
| Broad Stage-B has better deep coverage but C6 has better top-20 ranking | C6 is compressing/reranking, not expanding coverage |
| Stage-A has good utilization but weak GSQ-R | SAE compression is healthy but not retrieval-aligned yet |
| Stage-A latest worse than Stage-A best on utilization or continuity | Stage-A overtraining changed sparse geometry even before Stage-B |

## Future Training Change

Current historical runs mostly save only `best` and `latest`. Add interval
checkpointing for future geometry studies:

```text
--save-every 1000
```

Suggested artifact names:

```text
bm25sae_stageb_step_1000.pt
bm25sae_stageb_step_2000.pt
...
```

This is the only way to compare within-run geometry evolution instead of only
stage endpoints.
