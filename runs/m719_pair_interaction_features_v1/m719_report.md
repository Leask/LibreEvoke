# M719 Pair-Interaction Feature Audit

M719 adds direct dense-boundary positive/negative document atom interaction features and measures target-set recovery before any native scorer replay or deeper training.

## Training

- Train rows: 92160
- Target positive share: 0.024512
- Pair-HGB target AUC: 0.997423
- Risk positive share: 0.022222
- Pair-HGB risk AUC: 0.997286

## Interpretation

M719 finds promising pair-interaction separation: pair_hgb_rp0_b64 reaches eval target recall 0.924540 with negative-only 0.017578. Train a native-gated selector on these features.

## Eval Selection Surface

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 40 | 0.924540 | 0.569531 | 0.017578 |
| `pair_hgb_rp05_b64` | 40 | 0.890932 | 0.548828 | 0.006250 |
| `pair_hgb_rp1_b64` | 40 | 0.860495 | 0.530078 | 0.001172 |
| `pair_hgb_rp0_b32` | 40 | 0.678503 | 0.835938 | 0.005469 |
| `pair_hgb_rp05_b32` | 40 | 0.636018 | 0.783594 | 0.000000 |
| `pair_hgb_rp1_b32` | 40 | 0.629677 | 0.775781 | 0.000000 |
| `pair_net_impact_b64` | 40 | 0.580850 | 0.357812 | 0.010547 |
| `pair_candidate_align_b64` | 40 | 0.576411 | 0.355078 | 0.010547 |
| `pair_count_delta_b64` | 40 | 0.485732 | 0.299219 | 0.014844 |
| `pair_positive_share_b64` | 40 | 0.481928 | 0.296875 | 0.002344 |
| `pair_hgb_rp0_b16` | 40 | 0.387445 | 0.954688 | 0.001563 |
| `pair_hgb_rp05_b16` | 40 | 0.384908 | 0.948438 | 0.000000 |

## Train Selection Surface

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 60 | 0.937419 | 0.561719 | 0.026042 |
| `pair_hgb_rp05_b64` | 60 | 0.907432 | 0.543750 | 0.008594 |
| `pair_hgb_rp1_b64` | 60 | 0.879618 | 0.527083 | 0.001302 |
| `pair_hgb_rp0_b32` | 60 | 0.697088 | 0.835417 | 0.002604 |
| `pair_hgb_rp05_b32` | 60 | 0.660148 | 0.791146 | 0.000000 |
| `pair_hgb_rp1_b32` | 60 | 0.654498 | 0.784375 | 0.000000 |
| `pair_net_impact_b64` | 60 | 0.601043 | 0.360156 | 0.011979 |
| `pair_candidate_align_b64` | 60 | 0.598435 | 0.358594 | 0.012240 |
| `pair_count_delta_b64` | 60 | 0.495871 | 0.297135 | 0.016146 |
| `pair_positive_share_b64` | 60 | 0.471534 | 0.282552 | 0.004687 |
| `pair_net_impact_b32` | 60 | 0.395915 | 0.474479 | 0.003125 |
| `pair_hgb_rp0_b16` | 60 | 0.394176 | 0.944792 | 0.003125 |

## All Selection Surface

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 100 | 0.932182 | 0.564844 | 0.022656 |
| `pair_hgb_rp05_b64` | 100 | 0.900722 | 0.545781 | 0.007656 |
| `pair_hgb_rp1_b64` | 100 | 0.871841 | 0.528281 | 0.001250 |
| `pair_hgb_rp0_b32` | 100 | 0.689531 | 0.835625 | 0.003750 |
| `pair_hgb_rp05_b32` | 100 | 0.650335 | 0.788125 | 0.000000 |
| `pair_hgb_rp1_b32` | 100 | 0.644404 | 0.780937 | 0.000000 |
| `pair_net_impact_b64` | 100 | 0.592831 | 0.359219 | 0.011406 |
| `pair_candidate_align_b64` | 100 | 0.589479 | 0.357187 | 0.011562 |
| `pair_count_delta_b64` | 100 | 0.491748 | 0.297969 | 0.015625 |
| `pair_positive_share_b64` | 100 | 0.475761 | 0.288281 | 0.003750 |
| `pair_hgb_rp0_b16` | 100 | 0.391439 | 0.948750 | 0.002500 |
| `pair_net_impact_b32` | 100 | 0.386282 | 0.468125 | 0.004375 |

## Eval Feature AUC

| Feature | Target AUC | Risk AUC with negative score |
| --- | ---: | ---: |
| `pair_negative_abs` | 0.430618 | 0.025509 |
| `pair_negative_impact` | 0.430618 | 0.025509 |
| `pair_negative_count` | 0.430582 | 0.034425 |
| `pair_count_delta` | 0.114821 | 0.893002 |
| `pair_signed_count_delta` | 0.114821 | 0.893002 |
| `pair_candidate_align` | 0.080035 | 0.927859 |
| `pair_abs_delta` | 0.080003 | 0.927995 |
| `pair_net_impact` | 0.080003 | 0.927995 |
| `pair_positive_share` | 0.040607 | 0.464251 |
| `pair_abs_ratio` | 0.040333 | 0.464570 |
| `pair_positive_count` | 0.034523 | 0.455132 |
| `pair_positive_abs` | 0.024144 | 0.455712 |

## Train Feature AUC

| Feature | Target AUC | Risk AUC with negative score |
| --- | ---: | ---: |
| `pair_negative_abs` | 0.446326 | 0.026024 |
| `pair_negative_impact` | 0.446326 | 0.026024 |
| `pair_negative_count` | 0.446187 | 0.034674 |
| `pair_count_delta` | 0.098216 | 0.893672 |
| `pair_signed_count_delta` | 0.098216 | 0.893672 |
| `pair_candidate_align` | 0.074763 | 0.922091 |
| `pair_abs_delta` | 0.074699 | 0.922075 |
| `pair_net_impact` | 0.074699 | 0.922075 |
| `pair_positive_share` | 0.038364 | 0.466187 |
| `pair_abs_ratio` | 0.038153 | 0.466438 |
| `pair_positive_count` | 0.033805 | 0.457700 |
| `pair_positive_abs` | 0.024669 | 0.458190 |

## Dataset Surfaces

### arguana

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 25 | 0.926901 | 0.594375 | 0.012500 |
| `pair_hgb_rp05_b64` | 25 | 0.884016 | 0.566875 | 0.002500 |
| `pair_hgb_rp1_b64` | 25 | 0.862573 | 0.553125 | 0.000000 |
| `pair_hgb_rp0_b32` | 25 | 0.669591 | 0.858750 | 0.001250 |
| `pair_hgb_rp05_b32` | 25 | 0.649123 | 0.832500 | 0.000000 |
| `pair_hgb_rp1_b32` | 25 | 0.643275 | 0.825000 | 0.000000 |
| `pair_net_impact_b64` | 25 | 0.564327 | 0.361875 | 0.006250 |
| `pair_candidate_align_b64` | 25 | 0.561404 | 0.360000 | 0.006250 |
| `pair_positive_share_b64` | 25 | 0.461988 | 0.296250 | 0.001250 |
| `pair_count_delta_b64` | 25 | 0.461988 | 0.296250 | 0.008125 |
| `pair_net_impact_b32` | 25 | 0.393762 | 0.505000 | 0.002500 |
| `pair_candidate_align_b32` | 25 | 0.392788 | 0.503750 | 0.002500 |

### cqadupstack

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 25 | 0.934737 | 0.555000 | 0.039375 |
| `pair_hgb_rp05_b64` | 25 | 0.918947 | 0.545625 | 0.015625 |
| `pair_hgb_rp1_b64` | 25 | 0.893684 | 0.530625 | 0.003125 |
| `pair_hgb_rp0_b32` | 25 | 0.681053 | 0.808750 | 0.007500 |
| `pair_hgb_rp05_b32` | 25 | 0.657895 | 0.781250 | 0.000000 |
| `pair_hgb_rp1_b32` | 25 | 0.652632 | 0.775000 | 0.000000 |
| `pair_net_impact_b64` | 25 | 0.605263 | 0.359375 | 0.015625 |
| `pair_candidate_align_b64` | 25 | 0.600000 | 0.356250 | 0.016250 |
| `pair_positive_share_b64` | 25 | 0.503158 | 0.298750 | 0.010625 |
| `pair_count_delta_b64` | 25 | 0.496842 | 0.295000 | 0.022500 |
| `pair_hgb_rp0_b16` | 25 | 0.391579 | 0.930000 | 0.005000 |
| `pair_hgb_rp05_b16` | 25 | 0.385263 | 0.915000 | 0.000000 |

### fiqa

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 25 | 0.935078 | 0.603125 | 0.013125 |
| `pair_hgb_rp05_b64` | 25 | 0.889535 | 0.573750 | 0.003750 |
| `pair_hgb_rp1_b64` | 25 | 0.865310 | 0.558125 | 0.001250 |
| `pair_hgb_rp0_b32` | 25 | 0.671512 | 0.866250 | 0.002500 |
| `pair_hgb_rp05_b32` | 25 | 0.637597 | 0.822500 | 0.000000 |
| `pair_hgb_rp1_b32` | 25 | 0.632752 | 0.816250 | 0.000000 |
| `pair_net_impact_b64` | 25 | 0.584302 | 0.376875 | 0.011250 |
| `pair_candidate_align_b64` | 25 | 0.583333 | 0.376250 | 0.011250 |
| `pair_count_delta_b64` | 25 | 0.492248 | 0.317500 | 0.015000 |
| `pair_positive_share_b64` | 25 | 0.460271 | 0.296875 | 0.000000 |
| `pair_net_impact_b32` | 25 | 0.391473 | 0.505000 | 0.005000 |
| `pair_candidate_align_b32` | 25 | 0.383721 | 0.495000 | 0.005000 |

### scidocs

| Variant | Queries | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: |
| `pair_hgb_rp0_b64` | 25 | 0.932184 | 0.506875 | 0.025625 |
| `pair_hgb_rp05_b64` | 25 | 0.913793 | 0.496875 | 0.008750 |
| `pair_hgb_rp1_b64` | 25 | 0.866667 | 0.471250 | 0.000625 |
| `pair_hgb_rp0_b32` | 25 | 0.743678 | 0.808750 | 0.003750 |
| `pair_hgb_rp05_b32` | 25 | 0.658621 | 0.716250 | 0.000000 |
| `pair_hgb_rp1_b32` | 25 | 0.650575 | 0.707500 | 0.000000 |
| `pair_net_impact_b64` | 25 | 0.622989 | 0.338750 | 0.012500 |
| `pair_candidate_align_b64` | 25 | 0.618391 | 0.336250 | 0.012500 |
| `pair_count_delta_b64` | 25 | 0.520690 | 0.283125 | 0.016875 |
| `pair_positive_share_b64` | 25 | 0.480460 | 0.261250 | 0.003125 |
| `pair_hgb_rp0_b16` | 25 | 0.422989 | 0.920000 | 0.002500 |
| `pair_hgb_rp05_b16` | 25 | 0.412644 | 0.897500 | 0.000000 |

