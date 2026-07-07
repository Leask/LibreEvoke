# M603 Native Surface Matrix

- Surface: `m673_shared15_available4`
- Datasets: `cqadupstack, nfcorpus, quora, webis-touche2020`
- Recommendation: keep P1-a010 as frozen default; fixed-alpha rows incomplete.

## Macro

| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25` | 4 | 349 | 0.698137 | 0.626559 | 0.756713 | 0.803408 | - | 0.876284 |
| `dense` | 4 | 349 | 0.747263 | 0.681996 | 0.784005 | 0.863784 | - | 0.879404 |
| `P1-a0125` | 4 | 349 | 0.753530 | 0.686432 | 0.815674 | 0.861858 | - | 0.914194 |
| `P1-a0125+M670` | 4 | 349 | 0.753530 | 0.686723 | 0.819308 | 0.861858 | - | 0.914194 |

## Evaluation Split Macros

Rows are split so previously used datasets are regression evidence, not clean promotion evidence.

### seen_regression

| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25` | 4 | 349 | 0.698137 | 0.626559 | 0.756713 | 0.803408 | - | 0.876284 |
| `dense` | 4 | 349 | 0.747263 | 0.681996 | 0.784005 | 0.863784 | - | 0.879404 |
| `P1-a0125` | 4 | 349 | 0.753530 | 0.686432 | 0.815674 | 0.861858 | - | 0.914194 |
| `P1-a0125+M670` | 4 | 349 | 0.753530 | 0.686723 | 0.819308 | 0.861858 | - | 0.914194 |

### clean_heldout

No rows.

### unknown

No rows.


## Per Dataset

| Dataset | Split | Source | Queries | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cqadupstack` | `seen_regression` | `BM25` | 100 | 0.581025 | 0.492196 | 0.803905 | 0.648477 | - | 0.965120 |
| `cqadupstack` | `seen_regression` | `dense` | 100 | 0.815039 | 0.751297 | 0.941462 | 0.860790 | - | 0.974000 |
| `cqadupstack` | `seen_regression` | `P1-a0125` | 100 | 0.748746 | 0.683583 | 0.943755 | 0.825324 | - | 0.994928 |
| `cqadupstack` | `seen_regression` | `P1-a0125+M670` | 100 | 0.748746 | 0.683737 | 0.946557 | 0.825324 | - | 0.994928 |
| `nfcorpus` | `seen_regression` | `BM25` | 100 | 0.373710 | 0.181654 | 0.271223 | 0.606943 | - | 0.561070 |
| `nfcorpus` | `seen_regression` | `dense` | 100 | 0.383439 | 0.178799 | 0.295174 | 0.644754 | - | 0.629606 |
| `nfcorpus` | `seen_regression` | `P1-a0125` | 100 | 0.399758 | 0.192287 | 0.339804 | 0.639607 | - | 0.663852 |
| `nfcorpus` | `seen_regression` | `P1-a0125+M670` | 100 | 0.399758 | 0.192736 | 0.347712 | 0.639607 | - | 0.663852 |
| `quora` | `seen_regression` | `BM25` | 100 | 0.959117 | 0.944204 | 0.991771 | 0.958214 | - | 0.995714 |
| `quora` | `seen_regression` | `dense` | 100 | 0.964587 | 0.957982 | 0.970000 | 0.970000 | - | 0.970000 |
| `quora` | `seen_regression` | `P1-a0125` | 100 | 0.989482 | 0.986289 | 1.000000 | 0.982500 | - | 1.000000 |
| `quora` | `seen_regression` | `P1-a0125+M670` | 100 | 0.989482 | 0.986289 | 1.000000 | 0.982500 | - | 1.000000 |
| `webis-touche2020` | `seen_regression` | `BM25` | 49 | 0.878697 | 0.888183 | 0.959952 | 1.000000 | - | 0.983230 |
| `webis-touche2020` | `seen_regression` | `dense` | 49 | 0.825987 | 0.839907 | 0.929384 | 0.979592 | - | 0.944009 |
| `webis-touche2020` | `seen_regression` | `P1-a0125` | 49 | 0.876134 | 0.883568 | 0.979139 | 1.000000 | - | 0.997996 |
| `webis-touche2020` | `seen_regression` | `P1-a0125+M670` | 49 | 0.876134 | 0.884129 | 0.982962 | 1.000000 | - | 0.997996 |
