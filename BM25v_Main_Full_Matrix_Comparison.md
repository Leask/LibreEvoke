# BM25v vs Current Main Full Quality Matrix

Generated at: `2026-05-14T01:49:25+00:00`

## Scope

This is the full current-main quality matrix aligned with the current `bm25v`
branch results that are actually comparable today.

Important distinction:

- current main matrix is the existing PG18 BEIR matrix over the full local BEIR
  corpora: 15 datasets x 5 engines;
- BM25v matrix currently covers qrels-aware Snowflake 2k fixtures for
  `scifact`, `fiqa`, `scidocs`, and `quora`;
- missing BM25v datasets are marked as not covered rather than filled with
  synthetic numbers.

## Coverage

| Dataset | main docs | main eval queries | BM25v covered |
| --- | --- | --- | --- |
| arguana | 8674 | 1406 | no |
| climate-fever | 5416593 | 1535 | no |
| cqadupstack | 457199 | 13145 | no |
| dbpedia-entity | 4635922 | 400 | no |
| fever | 5416568 | 6666 | no |
| fiqa | 57638 | 648 | yes |
| hotpotqa | 5233329 | 7405 | no |
| msmarco | 8841823 | 43 | no |
| nfcorpus | 3633 | 323 | no |
| nq | 2681468 | 3452 | no |
| quora | 522931 | 10000 | yes |
| scidocs | 25657 | 1000 | yes |
| scifact | 5183 | 300 | yes |
| trec-covid | 171332 | 50 | no |
| webis-touche2020 | 382545 | 49 | no |

## Current Main Full Matrix

| Dataset | Docs | Eval queries | Path | Corpus | Recall@100 | NDCG@10 | MAP@100 | P@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | 8674 | 1406 | main upstream bm25s | main full corpus | 0.965861 | 0.365549 | 0.252356 | 0.075960 |
| arguana | 8674 | 1406 | main psql_bm25s ids | main full corpus | 0.965861 | 0.365598 | 0.252415 | 0.075960 |
| arguana | 8674 | 1406 | main psql_bm25s text | main full corpus | 0.965861 | 0.365598 | 0.252415 | 0.075960 |
| arguana | 8674 | 1406 | main pg_search | main full corpus | 0.916074 | 0.305955 | 0.210043 | 0.065363 |
| arguana | 8674 | 1406 | main vchord_bm25 | main full corpus | 0.958037 | 0.359682 | 0.248417 | 0.074893 |
| climate-fever | 5416593 | 1535 | main upstream bm25s | main full corpus | 0.366602 | 0.136125 | 0.102038 | 0.042866 |
| climate-fever | 5416593 | 1535 | main psql_bm25s ids | main full corpus | 0.366602 | 0.136125 | 0.102038 | 0.042866 |
| climate-fever | 5416593 | 1535 | main psql_bm25s text | main full corpus | 0.366602 | 0.136125 | 0.102038 | 0.042866 |
| climate-fever | 5416593 | 1535 | main pg_search | main full corpus | 0.386699 | 0.142067 | 0.106361 | 0.045603 |
| climate-fever | 5416593 | 1535 | main vchord_bm25 | main full corpus | 0.378404 | 0.140251 | 0.104642 | 0.044886 |
| cqadupstack | 457199 | 13145 | main upstream bm25s | main full corpus | 0.554278 | 0.299429 | 0.272325 | 0.048847 |
| cqadupstack | 457199 | 13145 | main psql_bm25s ids | main full corpus | 0.554278 | 0.299398 | 0.272286 | 0.048847 |
| cqadupstack | 457199 | 13145 | main psql_bm25s text | main full corpus | 0.554278 | 0.299398 | 0.272286 | 0.048847 |
| cqadupstack | 457199 | 13145 | main pg_search | main full corpus | 0.550815 | 0.300509 | 0.273492 | 0.048855 |
| cqadupstack | 457199 | 13145 | main vchord_bm25 | main full corpus | 0.550330 | 0.300726 | 0.273415 | 0.048962 |
| dbpedia-entity | 4635922 | 400 | main upstream bm25s | main full corpus | 0.447218 | 0.280150 | 0.211289 | 0.265750 |
| dbpedia-entity | 4635922 | 400 | main psql_bm25s ids | main full corpus | 0.447218 | 0.280333 | 0.210995 | 0.265750 |
| dbpedia-entity | 4635922 | 400 | main psql_bm25s text | main full corpus | 0.447218 | 0.280333 | 0.210995 | 0.265750 |
| dbpedia-entity | 4635922 | 400 | main pg_search | main full corpus | 0.453750 | 0.283720 | 0.216911 | 0.268250 |
| dbpedia-entity | 4635922 | 400 | main vchord_bm25 | main full corpus | 0.453610 | 0.284499 | 0.217150 | 0.268500 |
| fever | 5416568 | 6666 | main upstream bm25s | main full corpus | 0.849433 | 0.481096 | 0.428417 | 0.071212 |
| fever | 5416568 | 6666 | main psql_bm25s ids | main full corpus | 0.849396 | 0.481099 | 0.428418 | 0.071212 |
| fever | 5416568 | 6666 | main psql_bm25s text | main full corpus | 0.849396 | 0.481099 | 0.428418 | 0.071212 |
| fever | 5416568 | 6666 | main pg_search | main full corpus | 0.863292 | 0.512503 | 0.459777 | 0.074437 |
| fever | 5416568 | 6666 | main vchord_bm25 | main full corpus | 0.863767 | 0.512110 | 0.459256 | 0.074407 |
| fiqa | 57638 | 648 | main upstream bm25s | main full corpus | 0.559333 | 0.251390 | 0.204074 | 0.069907 |
| fiqa | 57638 | 648 | main psql_bm25s ids | main full corpus | 0.559333 | 0.251390 | 0.204074 | 0.069907 |
| fiqa | 57638 | 648 | main psql_bm25s text | main full corpus | 0.559333 | 0.251390 | 0.204074 | 0.069907 |
| fiqa | 57638 | 648 | main pg_search | main full corpus | 0.558940 | 0.250446 | 0.203391 | 0.068827 |
| fiqa | 57638 | 648 | main vchord_bm25 | main full corpus | 0.554193 | 0.251747 | 0.203625 | 0.069753 |
| hotpotqa | 5233329 | 7405 | main upstream bm25s | main full corpus | 0.758609 | 0.568863 | 0.485787 | 0.119905 |
| hotpotqa | 5233329 | 7405 | main psql_bm25s ids | main full corpus | 0.758609 | 0.568935 | 0.485873 | 0.119905 |
| hotpotqa | 5233329 | 7405 | main psql_bm25s text | main full corpus | 0.758609 | 0.568935 | 0.485873 | 0.119905 |
| hotpotqa | 5233329 | 7405 | main pg_search | main full corpus | 0.775962 | 0.592661 | 0.509416 | 0.124173 |
| hotpotqa | 5233329 | 7405 | main vchord_bm25 | main full corpus | 0.771573 | 0.588403 | 0.504973 | 0.123376 |
| msmarco | 8841823 | 43 | main upstream bm25s | main full corpus | 0.424792 | 0.400528 | 0.321242 | 0.576744 |
| msmarco | 8841823 | 43 | main psql_bm25s ids | main full corpus | 0.424681 | 0.399566 | 0.322542 | 0.576744 |
| msmarco | 8841823 | 43 | main psql_bm25s text | main full corpus | 0.424681 | 0.399566 | 0.322542 | 0.576744 |
| msmarco | 8841823 | 43 | main pg_search | main full corpus | 0.450588 | 0.409654 | 0.352602 | 0.590698 |
| msmarco | 8841823 | 43 | main vchord_bm25 | main full corpus | 0.439321 | 0.409299 | 0.334575 | 0.583721 |
| nfcorpus | 3633 | 323 | main upstream bm25s | main full corpus | 0.247385 | 0.322984 | 0.153257 | 0.231889 |
| nfcorpus | 3633 | 323 | main psql_bm25s ids | main full corpus | 0.250320 | 0.323549 | 0.153491 | 0.232198 |
| nfcorpus | 3633 | 323 | main psql_bm25s text | main full corpus | 0.250376 | 0.323549 | 0.153523 | 0.232198 |
| nfcorpus | 3633 | 323 | main pg_search | main full corpus | 0.248589 | 0.321494 | 0.152306 | 0.231269 |
| nfcorpus | 3633 | 323 | main vchord_bm25 | main full corpus | 0.246806 | 0.320867 | 0.151839 | 0.230341 |
| nq | 2681468 | 3452 | main upstream bm25s | main full corpus | 0.742999 | 0.284945 | 0.240891 | 0.052115 |
| nq | 2681468 | 3452 | main psql_bm25s ids | main full corpus | 0.742999 | 0.284895 | 0.240757 | 0.052144 |
| nq | 2681468 | 3452 | main psql_bm25s text | main full corpus | 0.742999 | 0.284895 | 0.240757 | 0.052144 |
| nq | 2681468 | 3452 | main pg_search | main full corpus | 0.750579 | 0.293278 | 0.248742 | 0.053244 |
| nq | 2681468 | 3452 | main vchord_bm25 | main full corpus | 0.749372 | 0.293539 | 0.249110 | 0.053216 |
| quora | 522931 | 10000 | main upstream bm25s | main full corpus | 0.977072 | 0.804463 | 0.763035 | 0.121630 |
| quora | 522931 | 10000 | main psql_bm25s ids | main full corpus | 0.977481 | 0.805617 | 0.764325 | 0.121840 |
| quora | 522931 | 10000 | main psql_bm25s text | main full corpus | 0.977481 | 0.805617 | 0.764325 | 0.121840 |
| quora | 522931 | 10000 | main pg_search | main full corpus | 0.978611 | 0.807545 | 0.766172 | 0.122300 |
| quora | 522931 | 10000 | main vchord_bm25 | main full corpus | 0.976993 | 0.806885 | 0.765833 | 0.122030 |
| scidocs | 25657 | 1000 | main upstream bm25s | main full corpus | 0.364583 | 0.157766 | 0.107680 | 0.081600 |
| scidocs | 25657 | 1000 | main psql_bm25s ids | main full corpus | 0.364583 | 0.157766 | 0.107680 | 0.081600 |
| scidocs | 25657 | 1000 | main psql_bm25s text | main full corpus | 0.364583 | 0.157766 | 0.107680 | 0.081600 |
| scidocs | 25657 | 1000 | main pg_search | main full corpus | 0.360700 | 0.156668 | 0.106604 | 0.080500 |
| scidocs | 25657 | 1000 | main vchord_bm25 | main full corpus | 0.361583 | 0.156094 | 0.106604 | 0.080200 |
| scifact | 5183 | 300 | main upstream bm25s | main full corpus | 0.912667 | 0.686300 | 0.643906 | 0.090667 |
| scifact | 5183 | 300 | main psql_bm25s ids | main full corpus | 0.912667 | 0.686300 | 0.643906 | 0.090667 |
| scifact | 5183 | 300 | main psql_bm25s text | main full corpus | 0.912667 | 0.686300 | 0.643906 | 0.090667 |
| scifact | 5183 | 300 | main pg_search | main full corpus | 0.912667 | 0.681904 | 0.639747 | 0.090000 |
| scifact | 5183 | 300 | main vchord_bm25 | main full corpus | 0.912667 | 0.676634 | 0.635034 | 0.089333 |
| trec-covid | 171332 | 50 | main upstream bm25s | main full corpus | 0.112143 | 0.598797 | 0.335377 | 0.650000 |
| trec-covid | 171332 | 50 | main psql_bm25s ids | main full corpus | 0.112143 | 0.599357 | 0.335270 | 0.650000 |
| trec-covid | 171332 | 50 | main psql_bm25s text | main full corpus | 0.112143 | 0.599357 | 0.335270 | 0.650000 |
| trec-covid | 171332 | 50 | main pg_search | main full corpus | 0.110377 | 0.590345 | 0.323984 | 0.642000 |
| trec-covid | 171332 | 50 | main vchord_bm25 | main full corpus | 0.110757 | 0.589526 | 0.327132 | 0.646000 |
| webis-touche2020 | 382545 | 49 | main upstream bm25s | main full corpus | 0.555749 | 0.325883 | 0.210544 | 0.304082 |
| webis-touche2020 | 382545 | 49 | main psql_bm25s ids | main full corpus | 0.555749 | 0.325883 | 0.210632 | 0.304082 |
| webis-touche2020 | 382545 | 49 | main psql_bm25s text | main full corpus | 0.555749 | 0.325883 | 0.210632 | 0.304082 |
| webis-touche2020 | 382545 | 49 | main pg_search | main full corpus | 0.560007 | 0.334735 | 0.212000 | 0.310204 |
| webis-touche2020 | 382545 | 49 | main vchord_bm25 | main full corpus | 0.558933 | 0.337910 | 0.214049 | 0.312245 |

## Current BM25v Matrix

| Dataset | Docs | Eval queries | Variant | Corpus | Recall@100 | NDCG@10 | MAP@100 | P@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | 2000 | 50 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.960000 | 0.753111 | 0.713802 | 0.102000 |
| scifact | 2000 | 50 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.980000 | 0.821107 | 0.782093 | 0.110000 |
| scifact | 2000 | 50 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.980000 | 0.821107 | 0.782093 | 0.110000 |
| scifact | 2000 | 50 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.980000 | 0.821107 | 0.782093 | 0.110000 |
| scifact | 2000 | 50 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.980000 | 0.821107 | 0.782093 | 0.110000 |
| fiqa | 2000 | 50 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.798825 | 0.483813 | 0.427832 | 0.136000 |
| fiqa | 2000 | 50 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.950254 | 0.659266 | 0.596862 | 0.196000 |
| fiqa | 2000 | 50 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.950254 | 0.659266 | 0.596862 | 0.196000 |
| fiqa | 2000 | 50 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.950254 | 0.659266 | 0.596862 | 0.196000 |
| fiqa | 2000 | 50 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.950254 | 0.659266 | 0.596862 | 0.196000 |
| scidocs | 2000 | 50 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.521000 | 0.282650 | 0.197666 | 0.148000 |
| scidocs | 2000 | 50 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.658000 | 0.353461 | 0.263947 | 0.180000 |
| scidocs | 2000 | 50 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.658000 | 0.353461 | 0.263947 | 0.180000 |
| scidocs | 2000 | 50 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.658000 | 0.353461 | 0.263947 | 0.180000 |
| scidocs | 2000 | 50 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.658000 | 0.353461 | 0.263947 | 0.180000 |
| quora | 2000 | 50 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.985238 | 0.907681 | 0.879584 | 0.200000 |
| quora | 2000 | 50 | BM25v exact fused oracle | BM25v qrels-aware fixture | 1.000000 | 0.948307 | 0.929835 | 0.206000 |
| quora | 2000 | 50 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 1.000000 | 0.948307 | 0.929835 | 0.206000 |
| quora | 2000 | 50 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 1.000000 | 0.948307 | 0.929835 | 0.206000 |
| quora | 2000 | 50 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 1.000000 | 0.948307 | 0.929835 | 0.206000 |

## Overlapping Dataset Delta

Delta uses current main `psql_bm25s_text` versus BM25v integrated graph
tail `0.10`.

| Dataset | main recall | BM25v recall | delta recall | main NDCG | BM25v NDCG | delta NDCG | main MAP | BM25v MAP | delta MAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | 0.559333 | 0.950254 | 0.390921 | 0.251390 | 0.659266 | 0.407876 | 0.204074 | 0.596862 | 0.392788 |
| quora | 0.977481 | 1.000000 | 0.022519 | 0.805617 | 0.948307 | 0.142690 | 0.764325 | 0.929835 | 0.165510 |
| scidocs | 0.364583 | 0.658000 | 0.293417 | 0.157766 | 0.353461 | 0.195695 | 0.107680 | 0.263947 | 0.156268 |
| scifact | 0.912667 | 0.980000 | 0.067333 | 0.686300 | 0.821107 | 0.134806 | 0.643906 | 0.782093 | 0.138188 |

## Interpretation

This report is the honest state of comparability:

- main has a complete 15-dataset lexical quality matrix;
- BM25v currently has strong qrels-aware evidence on four Snowflake fixtures;
- the four overlapping dataset names are not corpus-identical because main
  uses full BEIR corpora while BM25v uses qrels-aware 2k fixtures;
- therefore the delta table is directional, not a strict apples-to-apples
  replacement for a future full BM25v 15-dataset matrix.

The next required step for a strict comparison is to generate qrels-aware
Snowflake fixtures for the remaining BEIR datasets, then run BM25v with the
same 15-dataset coverage.

## Evidence Artifacts

- `docs/performance/data/diagnostics/pg18-beir-quality-matrix-current-2026-05-06.json`
- `docs/performance/data/diagnostics/bm25v-phase4-recall-matrix-2k-snowflake.json`
- `scripts/report_bm25v_main_full_matrix_comparison.py`
