# SAE M130 BM25+SAE Super-Recall Initial Report

Date: 2026-05-23

## Current State

M130 starts from the saved M129 frontier:

| Profile | SAE Postings / Query | Recall@100 | MRR@10 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M125 teacher-coverage w1.0 | 36,743 | 0.4269 | 0.5035 | 0.3729 | 0.2388 |
| M128 recall-tune w1.0 | 35,113 | 0.4261 | 0.5077 | 0.3755 | 0.2401 |

M128 is the current top-rank profile. M125 remains the current balanced
Recall@100 profile.

## M130 Changes Started

- Added a BM25+dense row to the M110 full-corpus evaluator.
- Added optional per-query ranking export for miss taxonomy.
- Added an M130 miss taxonomy script to classify where BM25+SAE loses dense or
  BM25+dense relevant hits.
- Started distributed pplx TEI setup:
  - `homeai` GPU1: primary pplx endpoint with TEI `cuda-1.9`.
  - `spark`: secondary pplx endpoint with the local `tei-cuda:arm64` image,
    because the official TEI CUDA image does not publish a Linux ARM64
    manifest.
- TEI status:
  - `homeai` TEI reached model startup but did not become healthy on RTX 3090
    GPU1; the initial `65536/128` config OOMed and lower `4096/8` still reset
    requests.
  - `spark` ARM64 TEI failed with CUDA illegal address and was stopped.
  - PyTorch/SentenceTransformer with `transformers==4.57.3` succeeds on
    `homeai` GPU1 and returns `(2, 1024)` float32 arrays with int8-like
    unnormalized values, so M130 should use batch materialization first.

## First Validation Targets

1. Run pplx batch materialization through the pinned PyTorch route on `homeai`
   GPU1 while keeping `spark` for training.
2. Run the M110 evaluator with `--write-rankings` to produce BM25, dense,
   BM25+dense, BM25+SAE, and ranking JSONL.
3. Run `research_sae_m130_miss_taxonomy.py` over that ranking JSONL.
4. Use taxonomy results to decide whether the next training change should
   prioritize candidate coverage, scoring calibration, or fanout suppression.
