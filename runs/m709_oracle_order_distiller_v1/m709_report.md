# M709 Oracle-Order Distiller

M709 trains regressors to reproduce the M704 safe-fill oracle order. This tests listwise/order supervision before native reranking.

## Model Stats

| Representation | Rows | Target positives | Positive share | Target AUC | Label MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `raw` | 388608 | 9553 | 0.024583 | 0.822990 | 0.195095 |
| `conditioned` | 388608 | 9553 | 0.024583 | 0.831781 | 0.191622 |

## Eval Surface

| Variant | Budget | Target visibility | Target recall | Oracle target recall | Negative-only | Oracle overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_conditioned_b384` | 384 | 0.982671 | 0.700603 | 0.982671 | 0.062339 | 0.851224 |
| `order_raw_b384` | 384 | 0.982671 | 0.700603 | 0.982671 | 0.062339 | 0.851224 |
| `order_conditioned_b192` | 192 | 0.982671 | 0.516858 | 0.982671 | 0.090860 | 0.829730 |
| `order_raw_b192` | 192 | 0.982671 | 0.516858 | 0.982671 | 0.090860 | 0.829730 |
| `order_conditioned_b96` | 96 | 0.982671 | 0.359672 | 0.982671 | 0.124715 | 0.688035 |
| `order_raw_b96` | 96 | 0.982671 | 0.359672 | 0.982671 | 0.124715 | 0.688035 |
| `order_conditioned_b48` | 48 | 0.982671 | 0.242324 | 0.935958 | 0.159960 | 0.453054 |
| `order_raw_b48` | 48 | 0.982671 | 0.242324 | 0.935958 | 0.159960 | 0.453054 |
| `order_conditioned_b24` | 24 | 0.982671 | 0.152759 | 0.635901 | 0.190782 | 0.264127 |
| `order_raw_b24` | 24 | 0.982671 | 0.152759 | 0.635901 | 0.190782 | 0.264127 |

## Train Surface

| Variant | Budget | Target visibility | Target recall | Oracle target recall | Negative-only | Oracle overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_conditioned_b384` | 384 | 0.985252 | 0.718905 | 0.985252 | 0.061888 | 0.850672 |
| `order_raw_b384` | 384 | 0.985252 | 0.718905 | 0.985252 | 0.061888 | 0.850672 |
| `order_conditioned_b192` | 192 | 0.985252 | 0.553888 | 0.985252 | 0.087893 | 0.827188 |
| `order_raw_b192` | 192 | 0.985252 | 0.553888 | 0.985252 | 0.087893 | 0.827188 |
| `order_conditioned_b96` | 96 | 0.985252 | 0.406663 | 0.985252 | 0.117486 | 0.691967 |
| `order_raw_b96` | 96 | 0.985252 | 0.406663 | 0.985252 | 0.117486 | 0.691967 |
| `order_conditioned_b48` | 48 | 0.985252 | 0.279187 | 0.931931 | 0.149292 | 0.454010 |
| `order_raw_b48` | 48 | 0.985252 | 0.279187 | 0.931931 | 0.149292 | 0.454010 |
| `order_conditioned_b24` | 24 | 0.985252 | 0.174763 | 0.608292 | 0.169055 | 0.304595 |
| `order_raw_b24` | 24 | 0.985252 | 0.174763 | 0.608292 | 0.169055 | 0.304595 |

## All Surface

| Variant | Budget | Target visibility | Target recall | Oracle target recall | Negative-only | Oracle overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_conditioned_b384` | 384 | 0.984339 | 0.712429 | 0.984339 | 0.062053 | 0.850874 |
| `order_raw_b384` | 384 | 0.984339 | 0.712429 | 0.984339 | 0.062053 | 0.850874 |
| `order_conditioned_b192` | 192 | 0.984339 | 0.540786 | 0.984339 | 0.088979 | 0.828118 |
| `order_raw_b192` | 192 | 0.984339 | 0.540786 | 0.984339 | 0.088979 | 0.828118 |
| `order_conditioned_b96` | 96 | 0.984339 | 0.390037 | 0.984339 | 0.120131 | 0.690528 |
| `order_raw_b96` | 96 | 0.984339 | 0.390037 | 0.984339 | 0.120131 | 0.690528 |
| `order_conditioned_b48` | 48 | 0.984339 | 0.266145 | 0.933356 | 0.153195 | 0.453660 |
| `order_raw_b48` | 48 | 0.984339 | 0.266145 | 0.933356 | 0.153195 | 0.453660 |
| `order_conditioned_b24` | 24 | 0.984339 | 0.166978 | 0.618061 | 0.177005 | 0.289787 |
| `order_raw_b24` | 24 | 0.984339 | 0.166978 | 0.618061 | 0.177005 | 0.289787 |

## Interpretation

M709 order distillation does not recover M704 target coverage. Best order_conditioned_b384 has target recall 0.700603 vs oracle 0.982671, gap 0.282068, negative-only 0.062339.
