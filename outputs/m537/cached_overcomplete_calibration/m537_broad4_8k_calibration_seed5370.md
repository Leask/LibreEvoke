# M537 Cached Overcomplete Calibration Diagnostic

M537 uses M531 cached raw/teacher denseout pairs. It does not train
a text encoder and uses no queries, qrels, BM25, route positives, or
ranking losses.

## Macro

| Method | Selection | Top128 | Top512 | Cosine |
| --- | ---: | ---: | ---: | ---: |
| `diagonal` | 0.993515 | 0.936192 | 0.999306 | 0.991271 |
| `raw` | 0.993518 | 0.937071 | 0.999307 | 0.991237 |
| `ridge` | 0.993944 | 0.919661 | 0.999366 | 0.990623 |

## Per Task

| Task | Raw Selection | Diagonal Selection | Ridge Selection | Raw Cos | Ridge Cos |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.990730 | 0.990673 | 0.990955 | 0.990654 | 0.989716 |
| `ArguAna` | 0.995381 | 0.995413 | 0.995770 | 0.993680 | 0.993205 |
| `SCIDOCS` | 0.995075 | 0.995060 | 0.995239 | 0.992826 | 0.992185 |
| `TRECCOVID` | 0.992886 | 0.992912 | 0.993813 | 0.987788 | 0.987385 |
