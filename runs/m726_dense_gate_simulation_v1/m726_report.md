# M726 Dense-Only Gate Simulation

M726 simulates confidence gates over M722/M725 per-query native replay outputs.  Gates use dense-equivalence metrics only; qrels metrics are used only for post-hoc evaluation.

## Summary

| Root | Gate | Accepted | O@100-gain accepted | dNDCG@10 | dMAP@100 | dR@100 | dMRR@20 | dO@100 | dO@256 | dCUB | dSupport cos |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1` | `all_candidate` | 1.000 | 1.000 | -0.000221 | -0.000422 | +0.000191 | -0.000723 | +0.005918 | +0.000206 | +0.000054 | -0.000044 |
| `m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1` | `head_nonneg` | 0.912 | 0.910 | -0.000066 | -0.000393 | +0.000202 | -0.000392 | +0.005397 | +0.000181 | +0.000037 | -0.000040 |
| `m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1` | `head_nonneg_support99999` | 0.005 | 0.000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| `m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1` | `dense_all_nonneg` | 0.708 | 0.735 | +0.000150 | -0.000198 | +0.000168 | +0.000008 | +0.004646 | +0.000897 | +0.000027 | -0.000031 |
| `m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1` | `o100_gain_head_nonneg` | 0.466 | 0.910 | +0.000119 | -0.000029 | +0.000312 | -0.000023 | +0.005791 | +0.000110 | +0.000014 | -0.000021 |
| `m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1` | `o100_gain_dense_all_nonneg` | 0.376 | 0.735 | +0.000187 | -0.000013 | +0.000188 | +0.000010 | +0.004646 | +0.000497 | +0.000023 | -0.000017 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1` | `all_candidate` | 1.000 | 1.000 | -0.000158 | -0.000356 | -0.000119 | -0.000702 | +0.003249 | +0.000173 | +0.000003 | -0.000011 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1` | `head_nonneg` | 0.952 | 0.968 | -0.000158 | -0.000359 | -0.000131 | -0.000705 | +0.003155 | +0.000167 | +0.000003 | -0.000010 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1` | `head_nonneg_support99999` | 0.009 | 0.007 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000053 | +0.000000 | +0.000002 | -0.000000 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1` | `dense_all_nonneg` | 0.817 | 0.876 | -0.000007 | -0.000185 | -0.000094 | -0.000371 | +0.003200 | +0.000554 | -0.000003 | -0.000009 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1` | `o100_gain_head_nonneg` | 0.319 | 0.968 | +0.000076 | -0.000074 | -0.000008 | -0.000036 | +0.003553 | +0.000088 | -0.000010 | -0.000004 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1` | `o100_gain_dense_all_nonneg` | 0.288 | 0.876 | +0.000076 | -0.000068 | +0.000026 | -0.000036 | +0.003200 | +0.000210 | -0.000010 | -0.000003 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1` | `all_candidate` | 1.000 | 1.000 | +0.000055 | -0.000079 | +0.000007 | -0.000336 | +0.001729 | +0.000123 | +0.000005 | -0.000003 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1` | `head_nonneg` | 0.975 | 0.984 | +0.000055 | -0.000078 | +0.000007 | -0.000336 | +0.001702 | +0.000117 | +0.000005 | -0.000003 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1` | `head_nonneg_support99999` | 0.975 | 0.984 | +0.000055 | -0.000078 | +0.000007 | -0.000336 | +0.001702 | +0.000117 | +0.000005 | -0.000003 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1` | `dense_all_nonneg` | 0.900 | 0.945 | +0.000055 | -0.000087 | -0.000009 | -0.000336 | +0.001880 | +0.000307 | +0.000005 | -0.000002 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1` | `o100_gain_head_nonneg` | 0.187 | 0.984 | +0.000068 | -0.000003 | -0.000024 | +0.000000 | +0.001971 | +0.000053 | -0.000004 | -0.000001 |
| `m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1` | `o100_gain_dense_all_nonneg` | 0.180 | 0.945 | +0.000068 | +0.000001 | +0.000009 | +0.000000 | +0.001880 | +0.000083 | -0.000004 | -0.000001 |

## Interpretation

No nontrivial dense-only gate clears the strict full promotion gate.  However, at least one gate is a near-pass: rank metrics and dense overlap improve while candidate upper bound only regresses within 1e-5.  This is a bounded diagnostic signal, not a promotion.
