# M700 Dense-Boundary Atom Admission

M700 trains only an atom-admission diagnostic model from M653 qrels-free dense-boundary labels. It does not optimize qrels, BM25, or a reranker.

## Atom Model

| Split | Rows | Positives | Positive share | AUC |
| --- | ---: | ---: | ---: | ---: |
| train | 97152 | 6700 | 0.068964 | 0.706494 |
| eval | 56064 | 3644 | 0.064997 | 0.710223 |

## Eval Selection Surface

| Mode | Rows | Visibility | Full-hit rows | Negative-only share | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_top48` | 146 | 0.244490 | 0 | 0.157820 | 1298 | 5309 |
| `raw_top96` | 146 | 0.360143 | 1 | 0.120291 | 1912 | 5309 |
| `raw_top192` | 146 | 0.508947 | 1 | 0.089755 | 2702 | 5309 |
| `raw_top384` | 146 | 0.686382 | 2 | 0.061626 | 3644 | 5309 |
| `model_top48` | 146 | 0.246562 | 0 | 0.160959 | 1309 | 5309 |
| `model_top96` | 146 | 0.364852 | 0 | 0.125856 | 1937 | 5309 |
| `model_top192` | 146 | 0.517612 | 0 | 0.092930 | 2748 | 5309 |
| `model_top384` | 146 | 0.686382 | 2 | 0.061626 | 3644 | 5309 |
| `label_visible_all` | 146 | 0.686382 | 2 | 0.000000 | 3644 | 5309 |

## Interpretation

M700 finds a candidate-interface ceiling: label-visible eval visibility is only 0.686382, below the 0.80 compiler gate. The atom model gives top192 visibility 0.517612 vs raw 0.508947, but risk rises from 0.089755 to 0.092930. Do not launch compiler training; change target construction or atom features first.

## Decision

Do not launch compiler training yet. Improve atom features, target construction, or protected-head modeling first.
