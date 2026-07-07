# M603 Native Surface Matrix

- Surface: `m671_native_available4_identity`
- Datasets: `cqadupstack, nfcorpus, quora, webis-touche2020`
- Recommendation: keep P1-a010 as frozen default; fixed-alpha rows incomplete.
- Warning: source query counts differ; this matrix is not an apples-to-apples promotion surface.
- Warning: source query identities differ or are missing; this matrix is not a same-query promotion surface.

## Macro

| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25` | 4 | 349 | 0.698137 | 0.626559 | 0.756713 | 0.803408 | - | 0.876284 |
| `dense` | 4 | 349 | 0.747263 | 0.681996 | 0.784005 | 0.863784 | - | 0.879404 |
| `P1-a0125-fixed-union` | 4 | 452 | 0.477223 | 0.396965 | 0.632207 | 0.595441 | - | 0.874013 |
| `P1-a0125+M670` | 4 | 452 | 0.477223 | 0.397312 | 0.636589 | 0.595441 | - | 0.874013 |

## Evaluation Split Macros

Rows are split so previously used datasets are regression evidence, not clean promotion evidence.

### seen_regression

| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25` | 4 | 349 | 0.698137 | 0.626559 | 0.756713 | 0.803408 | - | 0.876284 |
| `dense` | 4 | 349 | 0.747263 | 0.681996 | 0.784005 | 0.863784 | - | 0.879404 |
| `P1-a0125-fixed-union` | 4 | 452 | 0.477223 | 0.396965 | 0.632207 | 0.595441 | - | 0.874013 |
| `P1-a0125+M670` | 4 | 452 | 0.477223 | 0.397312 | 0.636589 | 0.595441 | - | 0.874013 |

### clean_heldout

No rows.

### unknown

No rows.


## Per Dataset

| Dataset | Split | Source | Queries | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cqadupstack` | `seen_regression` | `BM25` | 100 | 0.581025 | 0.492196 | 0.803905 | 0.648477 | - | 0.965120 |
| `cqadupstack` | `seen_regression` | `dense` | 100 | 0.815039 | 0.751297 | 0.941462 | 0.860790 | - | 0.974000 |
| `cqadupstack` | `seen_regression` | `P1-a0125-fixed-union` | 40 | 0.394767 | 0.362473 | 0.726438 | 0.377976 | - | 0.914782 |
| `cqadupstack` | `seen_regression` | `P1-a0125+M670` | 40 | 0.394767 | 0.362473 | 0.726438 | 0.377976 | - | 0.914782 |
| `nfcorpus` | `seen_regression` | `BM25` | 100 | 0.373710 | 0.181654 | 0.271223 | 0.606943 | - | 0.561070 |
| `nfcorpus` | `seen_regression` | `dense` | 100 | 0.383439 | 0.178799 | 0.295174 | 0.644754 | - | 0.629606 |
| `nfcorpus` | `seen_regression` | `P1-a0125-fixed-union` | 323 | 0.303955 | 0.139258 | 0.286350 | 0.514180 | - | 0.660948 |
| `nfcorpus` | `seen_regression` | `P1-a0125+M670` | 323 | 0.303955 | 0.139531 | 0.289895 | 0.514180 | - | 0.660948 |
| `quora` | `seen_regression` | `BM25` | 100 | 0.959117 | 0.944204 | 0.991771 | 0.958214 | - | 0.995714 |
| `quora` | `seen_regression` | `dense` | 100 | 0.964587 | 0.957982 | 0.970000 | 0.970000 | - | 0.970000 |
| `quora` | `seen_regression` | `P1-a0125-fixed-union` | 40 | 0.930690 | 0.906363 | 1.000000 | 0.939583 | - | 1.000000 |
| `quora` | `seen_regression` | `P1-a0125+M670` | 40 | 0.930690 | 0.906363 | 1.000000 | 0.939583 | - | 1.000000 |
| `webis-touche2020` | `seen_regression` | `BM25` | 49 | 0.878697 | 0.888183 | 0.959952 | 1.000000 | - | 0.983230 |
| `webis-touche2020` | `seen_regression` | `dense` | 49 | 0.825987 | 0.839907 | 0.929384 | 0.979592 | - | 0.944009 |
| `webis-touche2020` | `seen_regression` | `P1-a0125-fixed-union` | 49 | 0.279480 | 0.179767 | 0.516040 | 0.550024 | - | 0.920323 |
| `webis-touche2020` | `seen_regression` | `P1-a0125+M670` | 49 | 0.279480 | 0.180881 | 0.530023 | 0.550024 | - | 0.920323 |
