# M720 Pair-Interaction Native Replay

M720 replays the M719 pair-interaction selector through the native P1.3 / M549U signed-dot scorer. This tests whether the target-set recovery signal actually moves dense-boundary pairs.

## Training

- Train rows: 1197337
- Target positive share: 0.027284
- Pair-HGB target AUC: 0.997694
- Risk positive share: 0.024722
- Pair-HGB risk AUC: 0.997574

## Interpretation

M720 passes the canary gate: pair_hgb_rp1_b64_s0.02 improves eval pair success 0.000000->0.180574, fixed/regressed 686/0, top95 0.993463, target recall 0.885529, negative-only 0.001449.

## Eval Surface

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.180574 | 0.000000 | 686 | 0 | 0.993463 | 0.885529 | 0.532227 | 0.001449 |

## Train Surface

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.180356 | 0.000000 | 1155 | 0 | 0.993238 | 0.880733 | 0.536483 | 0.001471 |

## All Surface

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.180437 | 0.000000 | 1841 | 0 | 0.993322 | 0.882499 | 0.534902 | 0.001463 |

## Dataset Surfaces

### arguana

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.172680 | 0.000000 | 134 | 0 | 0.994105 | 0.876404 | 0.536250 | 0.000781 |

### climate-fever

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.185853 | 0.000000 | 134 | 0 | 0.996632 | 0.916910 | 0.539687 | 0.000000 |

### cqadupstack

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.189373 | 0.000000 | 139 | 0 | 0.992770 | 0.881365 | 0.497159 | 0.002052 |

### dbpedia-entity

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.164575 | 0.000000 | 118 | 0 | 0.992803 | 0.881178 | 0.534439 | 0.000478 |

### fever

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.149616 | 0.000000 | 117 | 0 | 0.994842 | 0.891973 | 0.602500 | 0.000313 |

### fiqa

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.208661 | 0.000000 | 159 | 0 | 0.993474 | 0.875706 | 0.532813 | 0.000625 |

### hotpotqa

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.218593 | 0.000000 | 174 | 0 | 0.993474 | 0.891131 | 0.593437 | 0.001406 |

### msmarco

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.243802 | 0.000000 | 59 | 0 | 0.990823 | 0.932584 | 0.399038 | 0.001603 |

### nfcorpus

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.176768 | 0.000000 | 140 | 0 | 0.989895 | 0.855297 | 0.568906 | 0.001563 |

### nq

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.184673 | 0.000000 | 147 | 0 | 0.993368 | 0.870679 | 0.637500 | 0.000469 |

### quora

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.159895 | 0.000000 | 122 | 0 | 0.993474 | 0.877619 | 0.451562 | 0.001094 |

### scidocs

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.147208 | 0.000000 | 116 | 0 | 0.994526 | 0.881737 | 0.552188 | 0.002344 |

### scifact

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.209596 | 0.000000 | 166 | 0 | 0.991789 | 0.862856 | 0.525937 | 0.003594 |

### trec-covid

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.159794 | 0.000000 | 62 | 0 | 0.992211 | 0.900427 | 0.395625 | 0.005625 |

### webis-touche2020

| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | Target recall | Target selected | Negative-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_hgb_rp1_b64_s0.02` | 0.152542 | 0.000000 | 54 | 0 | 0.993770 | 0.907248 | 0.470982 | 0.002870 |
