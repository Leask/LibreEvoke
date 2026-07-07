# M701 Dense-Boundary Target Attribution

M701 diagnoses why M700 could not expose enough dense-boundary target atoms. It varies source-document breadth, doc-atom head width, and candidate-atom cap without using qrels, BM25 as an objective, rerankers, or learned gates.

## Aggregate Best Modes

| Mode | Rows | Visibility | Negative-only share | Full-hit rows |
| --- | ---: | ---: | ---: | ---: |
| `source1000_head48_cap4096` | 399 | 0.999467 | 0.017492 | 393 |
| `source768_head48_cap4096` | 399 | 0.999400 | 0.017690 | 392 |
| `source1000_head24_cap4096` | 399 | 0.997268 | 0.018906 | 363 |
| `source384_head48_cap4096` | 399 | 0.996268 | 0.019152 | 352 |
| `source768_head24_cap4096` | 399 | 0.996068 | 0.019472 | 347 |
| `source1000_head12_cap4096` | 399 | 0.986538 | 0.022169 | 259 |
| `source768_head24_cap1536` | 399 | 0.985671 | 0.022307 | 249 |
| `source768_head48_cap1536` | 399 | 0.984272 | 0.022297 | 237 |
| `source1000_head48_cap1536` | 399 | 0.983539 | 0.022292 | 235 |
| `source1000_head24_cap1536` | 399 | 0.983539 | 0.022305 | 228 |
| `source384_head48_cap1536` | 399 | 0.983472 | 0.022284 | 242 |
| `source1000_head12_cap1536` | 399 | 0.983206 | 0.022719 | 240 |

## Source-Doc Coverage

| Source size | Positive docs in support | Negative docs in support |
| ---: | ---: | ---: |
| 384 | 655 / 1490 | 647 / 1449 |
| 768 | 847 / 1490 | 852 / 1449 |
| 1000 | 862 / 1490 | 865 / 1449 |

## Interpretation

M701 finds an interface path over the compiler gate: source1000_head48_cap4096 reaches 0.999467 visibility vs baseline 0.689370. Test admission risk and compiler training on this expanded interface next.

## Dataset Summaries

### arguana

| Mode | Visibility | Negative-only share | Full-hit rows |
| --- | ---: | ---: | ---: |
| `source1000_head48_cap4096` | 0.999502 | 0.018324 | 99 |
| `source768_head48_cap4096` | 0.999502 | 0.018469 | 99 |
| `source1000_head24_cap4096` | 0.997509 | 0.019640 | 91 |
| `source768_head24_cap4096` | 0.996512 | 0.020097 | 87 |
| `source384_head48_cap4096` | 0.996014 | 0.019510 | 85 |
| `source1000_head12_cap4096` | 0.986298 | 0.022667 | 60 |

### cqadupstack

| Mode | Visibility | Negative-only share | Full-hit rows |
| --- | ---: | ---: | ---: |
| `source1000_head48_cap4096` | 0.999728 | 0.017593 | 98 |
| `source768_head48_cap4096` | 0.999728 | 0.017794 | 98 |
| `source1000_head24_cap4096` | 0.998095 | 0.018592 | 92 |
| `source768_head24_cap4096` | 0.997007 | 0.019214 | 89 |
| `source384_head48_cap4096` | 0.997007 | 0.019772 | 89 |
| `source1000_head12_cap4096` | 0.990204 | 0.021224 | 72 |

### fiqa

| Mode | Visibility | Negative-only share | Full-hit rows |
| --- | ---: | ---: | ---: |
| `source1000_head48_cap4096` | 0.999197 | 0.016608 | 98 |
| `source768_head48_cap4096` | 0.999197 | 0.016830 | 98 |
| `source384_head48_cap4096` | 0.997055 | 0.018252 | 92 |
| `source1000_head24_cap4096` | 0.996519 | 0.018141 | 90 |
| `source768_head24_cap4096` | 0.996252 | 0.018707 | 89 |
| `source768_head24_cap1536` | 0.990094 | 0.021191 | 74 |

### scidocs

| Mode | Visibility | Negative-only share | Full-hit rows |
| --- | ---: | ---: | ---: |
| `source1000_head48_cap4096` | 0.999441 | 0.017439 | 98 |
| `source768_head48_cap4096` | 0.999162 | 0.017660 | 97 |
| `source1000_head24_cap4096` | 0.996928 | 0.019252 | 90 |
| `source384_head48_cap4096` | 0.994973 | 0.019070 | 86 |
| `source768_head24_cap4096` | 0.994415 | 0.019867 | 82 |
| `source768_head24_cap1536` | 0.986596 | 0.022064 | 62 |
