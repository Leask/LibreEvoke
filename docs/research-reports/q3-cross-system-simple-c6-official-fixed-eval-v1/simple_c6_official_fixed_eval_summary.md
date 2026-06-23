# simple_c6 official fixed eval summary

run_name=ii42-q3-cross-system-simple-c6-official-fixed-eval-v1
output_dir=/home/huoju/leask/runs/ii42-q3-cross-system-simple-c6-official-fixed-eval-v1

| checkpoint | source | R@100 | MRR@20 | NDCG@10 | MAP@100 |
|---|---|---:|---:|---:|---:|
| b2_recall020 | bm25_sae_score_fusion | 0.695917 | 0.617909 | 0.530884 | 0.434030 |
| b2_recall020 | sae | 0.685793 | 0.594257 | 0.512823 | 0.416650 |
| b2_recall020 | bm25 | 0.542257 | 0.483124 | 0.402163 | 0.316752 |
| simple_c6 | bm25_sae_score_fusion | 0.693780 | 0.617513 | 0.527867 | 0.431800 |
| simple_c6 | sae | 0.687235 | 0.593236 | 0.507673 | 0.410964 |
| simple_c6 | bm25 | 0.542257 | 0.483124 | 0.402163 | 0.316752 |
