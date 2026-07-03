# M569 Overlap-Guarded M551 Source

M569 converts the M568 conservative-overlap analysis into explicit
guarded result artifacts.  For each task/seed, the added source uses
the learned M551-family source only when its `dense_overlap_at_100`
does not regress against `dense_topk128_sparse`; otherwise it falls
back to `dense_topk128_sparse` for that task.

The gate decision is qrels-free.  Held-out qrels metrics are only
aggregated after the source has been selected.

## Mean Delta vs Dense Top128 Sparse

| Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M551 learned | +0.002207 | +0.002997 | +0.003792 | -0.001533 | +0.001149 |
| M569 guarded | +0.003528 | +0.003074 | +0.002937 | +0.000899 | +0.001982 |

## Gate Summary

- accepted task-seed cells: `14`
- fallback task-seed cells: `7`
- fallback cells with learned MRR regression: `4`
- fallback cells with learned NDCG regression: `4`

## Seed Macro Deltas

| Seed | Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 551 | M551 learned | +0.005789 | +0.004245 | +0.005603 | +0.003343 | +0.002400 |
| 551 | M569 guarded | +0.005302 | +0.003893 | +0.005093 | +0.002971 | +0.002452 |
| 552 | M551 learned | +0.003306 | +0.001746 | -0.000194 | -0.001953 | +0.001872 |
| 552 | M569 guarded | +0.003092 | +0.001601 | +0.000334 | -0.001330 | +0.002109 |
| 553 | M551 learned | -0.002474 | +0.003001 | +0.005968 | -0.005988 | -0.000824 |
| 553 | M569 guarded | +0.002190 | +0.003727 | +0.003385 | +0.001055 | +0.001384 |

## Gate Decisions

| Seed | Accepted Tasks | Fallback Tasks |
| ---: | --- | --- |
| 551 | nfcorpus, fiqa, scidocs, scifact, trec-covid, webis-touche2020 | arguana |
| 552 | nfcorpus, fiqa, scidocs, scifact, trec-covid | arguana, webis-touche2020 |
| 553 | fiqa, scidocs, scifact | arguana, nfcorpus, trec-covid, webis-touche2020 |

## Generated Guarded Result Files

- `outputs/m569_overlap_guarded_source/guarded_results/m551_m566_m551_resid025_official1024_beir7_seed551__m569_overlap_guarded_m551.json`
- `outputs/m569_overlap_guarded_source/guarded_results/m551_m566_m551_resid025_official1024_beir7_seed552__m569_overlap_guarded_m551.json`
- `outputs/m569_overlap_guarded_source/guarded_results/m551_m566_m551_resid025_official1024_beir7_seed553__m569_overlap_guarded_m551.json`

## Interpretation

M569 is the current production-shaped successor to M551/M566.  It does
not claim the learned source is safe everywhere; it makes safety
explicit by retaining dense-topk behavior on task-seed cells where the
teacher-overlap surface detects regression.  If the next BEIR8 run
keeps the same positive NDCG/MAP/Recall/MRR profile, this line should
be promoted ahead of further pairwise or frozen-LM judge probes.
