# M706 Budgeted Selector Failure Attribution

M706 compares M705 learned atom selections with the M704 oracle target/risk structure. It does not run another native ranking sweep.

## Model Stats

| Rows | Positives | Positive share | AUC | Impact MAE |
| ---: | ---: | ---: | ---: | ---: |
| 388608 | 9553 | 0.024583 | 0.829882 | 0.110391 |

## Eval Surface

| Budget | Target visibility | Learned target recall | Oracle target recall | Learned visible recall | Learned negative-only | Oracle negative-only | Oracle overlap | Target rank frac | Candidate sign | Predicted sign |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 0.982671 | 0.153701 | 0.635901 | 0.156412 | 0.194635 | 0.000000 | 0.266553 | 0.196377 | 1.000000 | 1.000000 |
| 48 | 0.982671 | 0.241853 | 0.935958 | 0.246118 | 0.163670 | 0.000000 | 0.466182 | 0.196377 | 1.000000 | 1.000000 |
| 96 | 0.982671 | 0.365982 | 0.982671 | 0.372436 | 0.124715 | 0.000000 | 0.721176 | 0.196377 | 1.000000 | 1.000000 |
| 192 | 0.982671 | 0.518742 | 0.982671 | 0.527890 | 0.091039 | 0.000000 | 0.845427 | 0.196377 | 1.000000 | 1.000000 |
| 384 | 0.982671 | 0.701639 | 0.982671 | 0.714012 | 0.062429 | 0.000000 | 0.851830 | 0.196377 | 1.000000 | 1.000000 |

## Train Surface

| Budget | Target visibility | Learned target recall | Oracle target recall | Learned visible recall | Learned negative-only | Oracle negative-only | Oracle overlap | Target rank frac | Candidate sign | Predicted sign |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 0.985252 | 0.154909 | 0.608292 | 0.157228 | 0.183136 | 0.000000 | 0.273715 | 0.180693 | 1.000000 | 1.000000 |
| 48 | 0.985252 | 0.246700 | 0.931931 | 0.250393 | 0.155962 | 0.000000 | 0.443511 | 0.180693 | 1.000000 | 1.000000 |
| 96 | 0.985252 | 0.370875 | 0.985252 | 0.376426 | 0.121665 | 0.000000 | 0.711668 | 0.180693 | 1.000000 | 1.000000 |
| 192 | 0.985252 | 0.524340 | 0.985252 | 0.532189 | 0.090127 | 0.000000 | 0.839736 | 0.180693 | 1.000000 | 1.000000 |
| 384 | 0.985252 | 0.715037 | 0.985252 | 0.725741 | 0.062150 | 0.000000 | 0.851727 | 0.180693 | 1.000000 | 1.000000 |

## All Surface

| Budget | Target visibility | Learned target recall | Oracle target recall | Learned visible recall | Learned negative-only | Oracle negative-only | Oracle overlap | Target rank frac | Candidate sign | Predicted sign |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 0.984339 | 0.154482 | 0.618061 | 0.156940 | 0.187343 | 0.000000 | 0.271094 | 0.186233 | 1.000000 | 1.000000 |
| 48 | 0.984339 | 0.244985 | 0.933356 | 0.248883 | 0.158782 | 0.000000 | 0.451807 | 0.186233 | 1.000000 | 1.000000 |
| 96 | 0.984339 | 0.369144 | 0.984339 | 0.375017 | 0.122781 | 0.000000 | 0.715147 | 0.186233 | 1.000000 | 1.000000 |
| 192 | 0.984339 | 0.522359 | 0.984339 | 0.530670 | 0.090461 | 0.000000 | 0.841818 | 0.186233 | 1.000000 | 1.000000 |
| 384 | 0.984339 | 0.710297 | 0.984339 | 0.721598 | 0.062252 | 0.000000 | 0.851765 | 0.186233 | 1.000000 | 1.000000 |

## Dataset Surface (All Splits)

### arguana

| Budget | Learned target recall | Oracle target recall | Learned negative-only | Oracle overlap |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 0.127803 | 0.589188 | 0.167917 | 0.227917 |
| 48 | 0.199801 | 0.924763 | 0.140625 | 0.389167 |
| 96 | 0.319133 | 0.978326 | 0.110312 | 0.686250 |
| 192 | 0.456652 | 0.978326 | 0.083333 | 0.827708 |
| 384 | 0.647235 | 0.978326 | 0.058724 | 0.838333 |

### cqadupstack

| Budget | Learned target recall | Oracle target recall | Learned negative-only | Oracle overlap |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 0.150204 | 0.619320 | 0.203704 | 0.268519 |
| 48 | 0.248980 | 0.940408 | 0.170665 | 0.456019 |
| 96 | 0.386667 | 0.985850 | 0.133523 | 0.730219 |
| 192 | 0.550748 | 0.985850 | 0.097748 | 0.850379 |
| 384 | 0.742585 | 0.985850 | 0.066840 | 0.854877 |

### fiqa

| Budget | Learned target recall | Oracle target recall | Learned negative-only | Oracle overlap |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 0.165997 | 0.626774 | 0.181250 | 0.282917 |
| 48 | 0.266131 | 0.927711 | 0.160417 | 0.479167 |
| 96 | 0.390629 | 0.988487 | 0.123958 | 0.724375 |
| 192 | 0.556091 | 0.988487 | 0.091719 | 0.847865 |
| 384 | 0.746185 | 0.988487 | 0.061380 | 0.854375 |

### scidocs

| Budget | Learned target recall | Oracle target recall | Learned negative-only | Oracle overlap |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 0.176766 | 0.640045 | 0.196667 | 0.305000 |
| 48 | 0.269478 | 0.941636 | 0.163542 | 0.482917 |
| 96 | 0.384809 | 0.985200 | 0.123438 | 0.719896 |
| 192 | 0.531695 | 0.985200 | 0.089115 | 0.841406 |
| 384 | 0.710416 | 0.985200 | 0.062109 | 0.859505 |

## Interpretation

M706 attributes M705 failure to incomplete target recovery: b384 learned target recall is 0.701639 vs oracle 0.982671, gap 0.281032; negative-only selection is 0.062429. A query-conditioned or setwise selector is required before another scale-up.
