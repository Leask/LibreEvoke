# M700 Dense-Boundary Atom Admission

M700 trains only an atom-admission diagnostic model from M653 qrels-free dense-boundary labels. It does not optimize qrels, BM25, or a reranker.

## Atom Model

| Split | Rows | Positives | Positive share | AUC |
| --- | ---: | ---: | ---: | ---: |
| train | 388608 | 9537 | 0.024541 | 0.816099 |
| eval | 224256 | 5220 | 0.023277 | 0.816738 |

## Eval Selection Surface

| Mode | Rows | Visibility | Full-hit rows | Negative-only share | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_top48` | 146 | 0.244867 | 0 | 0.162100 | 1300 | 5309 |
| `raw_top96` | 146 | 0.367301 | 0 | 0.122860 | 1950 | 5309 |
| `raw_top192` | 146 | 0.522509 | 0 | 0.089219 | 2774 | 5309 |
| `raw_top384` | 146 | 0.691091 | 0 | 0.061465 | 3669 | 5309 |
| `model_top48` | 146 | 0.246186 | 0 | 0.162671 | 1307 | 5309 |
| `model_top96` | 146 | 0.367678 | 0 | 0.125642 | 1952 | 5309 |
| `model_top192` | 146 | 0.523262 | 0 | 0.091039 | 2778 | 5309 |
| `model_top384` | 146 | 0.707666 | 0 | 0.062857 | 3757 | 5309 |
| `label_visible_all` | 146 | 0.983236 | 87 | 0.000000 | 5220 | 5309 |

## Interpretation

M700 shows candidate visibility is sufficient, but the current linear atom admission model does not recover it. Improve atom features/model before compiler training.

## Decision

Do not launch compiler training yet. Improve atom features, target construction, or protected-head modeling first.
