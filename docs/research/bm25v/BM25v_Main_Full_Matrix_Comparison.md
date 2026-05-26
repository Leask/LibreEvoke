# BM25v vs Current Main Full Quality Matrix

Generated at: `2026-05-16T15:35:52+00:00`

## Scope

This is the full current-main quality matrix aligned with the current `bm25v`
branch results that are actually comparable today.

Important distinction:

- current main matrix is the existing PG18 BEIR matrix over the full local BEIR
  corpora: 15 datasets x 5 engines;
- BM25v matrix covers qrels-aware PostgreSQL-exported Snowflake fixtures:
  15 datasets, up to 5k docs per dataset, and up to 100 qrels-bearing queries
  per dataset;
- main full-corpus versus BM25v fixture rows are directional references, not a
  strict apples-to-apples full-corpus replacement;
- the strict comparison in this report is the within-fixture delta between
  `BM25v fixture lexical baseline` and `BM25v integrated graph tail 0.10`.

## Coverage

| Dataset | main docs | main eval queries | BM25v covered |
| --- | --- | --- | --- |
| arguana | 8674 | 1406 | yes |
| climate-fever | 5416593 | 1535 | yes |
| cqadupstack | 457199 | 13145 | yes |
| dbpedia-entity | 4635922 | 400 | yes |
| fever | 5416568 | 6666 | yes |
| fiqa | 57638 | 648 | yes |
| hotpotqa | 5233329 | 7405 | yes |
| msmarco | 8841823 | 43 | yes |
| nfcorpus | 3633 | 323 | yes |
| nq | 2681468 | 3452 | yes |
| quora | 522931 | 10000 | yes |
| scidocs | 25657 | 1000 | yes |
| scifact | 5183 | 300 | yes |
| trec-covid | 171332 | 50 | yes |
| webis-touche2020 | 382545 | 49 | yes |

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
| arguana | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.960000 | 0.331900 | 0.230947 | 0.070000 |
| arguana | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 1.000000 | 0.408996 | 0.279466 | 0.085000 |
| arguana | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 1.000000 | 0.408996 | 0.279466 | 0.085000 |
| arguana | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 1.000000 | 0.408996 | 0.279466 | 0.085000 |
| arguana | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 1.000000 | 0.408996 | 0.279466 | 0.085000 |
| climate-fever | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.700000 | 0.351297 | 0.295115 | 0.106000 |
| climate-fever | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.890833 | 0.438606 | 0.367017 | 0.137000 |
| climate-fever | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.890833 | 0.438606 | 0.367038 | 0.137000 |
| climate-fever | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.890833 | 0.438606 | 0.367039 | 0.137000 |
| climate-fever | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.890833 | 0.438606 | 0.367040 | 0.137000 |
| cqadupstack | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.678565 | 0.418726 | 0.351959 | 0.133000 |
| cqadupstack | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.822591 | 0.527611 | 0.449519 | 0.183000 |
| cqadupstack | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.822591 | 0.527611 | 0.449519 | 0.183000 |
| cqadupstack | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.822591 | 0.527611 | 0.449519 | 0.183000 |
| cqadupstack | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.822591 | 0.527611 | 0.449519 | 0.183000 |
| dbpedia-entity | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.766792 | 0.508879 | 0.494303 | 0.444000 |
| dbpedia-entity | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.908722 | 0.617859 | 0.652544 | 0.539000 |
| dbpedia-entity | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.908722 | 0.617859 | 0.652544 | 0.539000 |
| dbpedia-entity | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.908722 | 0.617859 | 0.652544 | 0.539000 |
| dbpedia-entity | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.908722 | 0.617859 | 0.652544 | 0.539000 |
| fever | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.995000 | 0.966958 | 0.956791 | 0.105000 |
| fever | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 1.000000 | 0.992441 | 0.990909 | 0.108000 |
| fever | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 1.000000 | 0.992441 | 0.990909 | 0.108000 |
| fever | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 1.000000 | 0.992441 | 0.990909 | 0.108000 |
| fever | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 1.000000 | 0.992441 | 0.990909 | 0.108000 |
| fiqa | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.648079 | 0.387175 | 0.341588 | 0.109000 |
| fiqa | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.805139 | 0.524666 | 0.474018 | 0.150000 |
| fiqa | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.805139 | 0.524666 | 0.474018 | 0.150000 |
| fiqa | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.805139 | 0.524666 | 0.474018 | 0.150000 |
| fiqa | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.805139 | 0.524666 | 0.474018 | 0.150000 |
| hotpotqa | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.955000 | 0.875072 | 0.825732 | 0.178000 |
| hotpotqa | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 1.000000 | 0.928831 | 0.899671 | 0.189000 |
| hotpotqa | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 1.000000 | 0.928831 | 0.899671 | 0.189000 |
| hotpotqa | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 1.000000 | 0.928831 | 0.899671 | 0.189000 |
| hotpotqa | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 1.000000 | 0.928831 | 0.899671 | 0.189000 |
| msmarco | 5000 | 43 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.736178 | 0.577996 | 0.786929 | 0.946512 |
| msmarco | 5000 | 43 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.810359 | 0.682647 | 0.921105 | 0.983721 |
| msmarco | 5000 | 43 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.810359 | 0.682647 | 0.921105 | 0.983721 |
| msmarco | 5000 | 43 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.810359 | 0.682647 | 0.921105 | 0.983721 |
| msmarco | 5000 | 43 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.810359 | 0.682647 | 0.921105 | 0.983721 |
| nfcorpus | 3633 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.263427 | 0.324227 | 0.158990 | 0.220000 |
| nfcorpus | 3633 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.330353 | 0.377071 | 0.196633 | 0.259000 |
| nfcorpus | 3633 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.330687 | 0.377071 | 0.196668 | 0.259000 |
| nfcorpus | 3633 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.330687 | 0.377071 | 0.196668 | 0.259000 |
| nfcorpus | 3633 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.330687 | 0.377071 | 0.196668 | 0.259000 |
| nq | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.960000 | 0.482131 | 0.411317 | 0.085000 |
| nq | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 1.000000 | 0.673512 | 0.594487 | 0.107000 |
| nq | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 1.000000 | 0.673512 | 0.594487 | 0.107000 |
| nq | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 1.000000 | 0.673512 | 0.594487 | 0.107000 |
| nq | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 1.000000 | 0.673512 | 0.594487 | 0.107000 |
| quora | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.990865 | 0.913388 | 0.892180 | 0.195000 |
| quora | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.999825 | 0.945972 | 0.928395 | 0.205000 |
| quora | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.999825 | 0.945972 | 0.928395 | 0.205000 |
| quora | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.999825 | 0.945972 | 0.928395 | 0.205000 |
| quora | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.999825 | 0.945972 | 0.928395 | 0.205000 |
| scidocs | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.467500 | 0.237343 | 0.162627 | 0.125000 |
| scidocs | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.547500 | 0.290147 | 0.205241 | 0.155000 |
| scidocs | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.547500 | 0.290147 | 0.205241 | 0.155000 |
| scidocs | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.547500 | 0.290147 | 0.205241 | 0.155000 |
| scidocs | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.547500 | 0.290147 | 0.205241 | 0.155000 |
| scifact | 5000 | 100 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.929667 | 0.677567 | 0.644639 | 0.087000 |
| scifact | 5000 | 100 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.980000 | 0.744611 | 0.709686 | 0.097000 |
| scifact | 5000 | 100 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.980000 | 0.744611 | 0.709686 | 0.097000 |
| scifact | 5000 | 100 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.980000 | 0.744611 | 0.709686 | 0.097000 |
| scifact | 5000 | 100 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.980000 | 0.744611 | 0.709686 | 0.097000 |
| trec-covid | 5000 | 50 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.323001 | 0.576642 | 0.319538 | 0.664000 |
| trec-covid | 5000 | 50 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.420869 | 0.760686 | 0.483818 | 0.840000 |
| trec-covid | 5000 | 50 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.420869 | 0.760686 | 0.483818 | 0.840000 |
| trec-covid | 5000 | 50 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.420869 | 0.760686 | 0.483818 | 0.840000 |
| trec-covid | 5000 | 50 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.420869 | 0.760686 | 0.483818 | 0.840000 |
| webis-touche2020 | 5000 | 49 | BM25v fixture lexical baseline | BM25v qrels-aware fixture | 0.932678 | 0.836829 | 0.794520 | 0.863265 |
| webis-touche2020 | 5000 | 49 | BM25v exact fused oracle | BM25v qrels-aware fixture | 0.969030 | 0.856404 | 0.844605 | 0.891837 |
| webis-touche2020 | 5000 | 49 | BM25v integrated graph tail 0.00 | BM25v qrels-aware fixture | 0.969030 | 0.856404 | 0.844605 | 0.891837 |
| webis-touche2020 | 5000 | 49 | BM25v integrated graph tail 0.10 | BM25v qrels-aware fixture | 0.969030 | 0.856404 | 0.844605 | 0.891837 |
| webis-touche2020 | 5000 | 49 | BM25v integrated graph tail 0.20 | BM25v qrels-aware fixture | 0.969030 | 0.856404 | 0.844605 | 0.891837 |

## BM25v Fixture Macro Summary

| Variant | Recall@100 | NDCG@10 | MAP@100 | P@10 |
| --- | --- | --- | --- | --- |
| BM25v exact fused oracle | 0.832348 | 0.651337 | 0.599808 | 0.328637 |
| BM25v integrated graph tail 0.00 | 0.832370 | 0.651337 | 0.599811 | 0.328637 |
| BM25v integrated graph tail 0.10 | 0.832370 | 0.651337 | 0.599811 | 0.328637 |
| BM25v integrated graph tail 0.20 | 0.832370 | 0.651337 | 0.599812 | 0.328637 |
| BM25v fixture lexical baseline | 0.753783 | 0.564409 | 0.511145 | 0.288718 |

## Strict Within-Fixture Delta

This is the apples-to-apples BM25v quality signal. Both columns use the same
qrels-aware Snowflake fixture window.

| Dataset | Docs | Eval queries | Fixture lexical recall | BM25v exact recall | BM25v integrated recall | Integrated recall delta | Fixture lexical NDCG | BM25v integrated NDCG | Integrated NDCG delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | 5000 | 100 | 0.960000 | 1.000000 | 1.000000 | 0.040000 | 0.331900 | 0.408996 | 0.077096 |
| climate-fever | 5000 | 100 | 0.700000 | 0.890833 | 0.890833 | 0.190833 | 0.351297 | 0.438606 | 0.087309 |
| cqadupstack | 5000 | 100 | 0.678565 | 0.822591 | 0.822591 | 0.144026 | 0.418726 | 0.527611 | 0.108885 |
| dbpedia-entity | 5000 | 100 | 0.766792 | 0.908722 | 0.908722 | 0.141930 | 0.508879 | 0.617859 | 0.108980 |
| fever | 5000 | 100 | 0.995000 | 1.000000 | 1.000000 | 0.005000 | 0.966958 | 0.992441 | 0.025483 |
| fiqa | 5000 | 100 | 0.648079 | 0.805139 | 0.805139 | 0.157060 | 0.387175 | 0.524666 | 0.137491 |
| hotpotqa | 5000 | 100 | 0.955000 | 1.000000 | 1.000000 | 0.045000 | 0.875072 | 0.928831 | 0.053758 |
| msmarco | 5000 | 43 | 0.736178 | 0.810359 | 0.810359 | 0.074181 | 0.577996 | 0.682647 | 0.104651 |
| nfcorpus | 3633 | 100 | 0.263427 | 0.330353 | 0.330687 | 0.067260 | 0.324227 | 0.377071 | 0.052844 |
| nq | 5000 | 100 | 0.960000 | 1.000000 | 1.000000 | 0.040000 | 0.482131 | 0.673512 | 0.191382 |
| quora | 5000 | 100 | 0.990865 | 0.999825 | 0.999825 | 0.008960 | 0.913388 | 0.945972 | 0.032584 |
| scidocs | 5000 | 100 | 0.467500 | 0.547500 | 0.547500 | 0.080000 | 0.237343 | 0.290147 | 0.052803 |
| scifact | 5000 | 100 | 0.929667 | 0.980000 | 0.980000 | 0.050333 | 0.677567 | 0.744611 | 0.067044 |
| trec-covid | 5000 | 50 | 0.323001 | 0.420869 | 0.420869 | 0.097868 | 0.576642 | 0.760686 | 0.184045 |
| webis-touche2020 | 5000 | 49 | 0.932678 | 0.969030 | 0.969030 | 0.036352 | 0.836829 | 0.856404 | 0.019575 |

## Directional Main Full-Corpus Overlay

Delta uses current main `psql_bm25s_text` versus BM25v integrated graph
tail `0.10`. This table is useful for orientation, but it is not a strict
apples-to-apples comparison because the corpora differ.

| Dataset | main recall | BM25v recall | delta recall | main NDCG | BM25v NDCG | delta NDCG | main MAP | BM25v MAP | delta MAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | 0.965861 | 1.000000 | 0.034139 | 0.365598 | 0.408996 | 0.043398 | 0.252415 | 0.279466 | 0.027051 |
| climate-fever | 0.366602 | 0.890833 | 0.524232 | 0.136125 | 0.438606 | 0.302481 | 0.102038 | 0.367039 | 0.265001 |
| cqadupstack | 0.554278 | 0.822591 | 0.268314 | 0.299398 | 0.527611 | 0.228213 | 0.272286 | 0.449519 | 0.177233 |
| dbpedia-entity | 0.447218 | 0.908722 | 0.461504 | 0.280333 | 0.617859 | 0.337526 | 0.210995 | 0.652544 | 0.441549 |
| fever | 0.849396 | 1.000000 | 0.150604 | 0.481099 | 0.992441 | 0.511342 | 0.428418 | 0.990909 | 0.562491 |
| fiqa | 0.559333 | 0.805139 | 0.245805 | 0.251390 | 0.524666 | 0.273276 | 0.204074 | 0.474018 | 0.269944 |
| hotpotqa | 0.758609 | 1.000000 | 0.241391 | 0.568935 | 0.928831 | 0.359895 | 0.485873 | 0.899671 | 0.413798 |
| msmarco | 0.424681 | 0.810359 | 0.385677 | 0.399566 | 0.682647 | 0.283081 | 0.322542 | 0.921105 | 0.598563 |
| nfcorpus | 0.250376 | 0.330687 | 0.080311 | 0.323549 | 0.377071 | 0.053522 | 0.153523 | 0.196668 | 0.043146 |
| nq | 0.742999 | 1.000000 | 0.257001 | 0.284895 | 0.673512 | 0.388617 | 0.240757 | 0.594487 | 0.353730 |
| quora | 0.977481 | 0.999825 | 0.022343 | 0.805617 | 0.945972 | 0.140355 | 0.764325 | 0.928395 | 0.164070 |
| scidocs | 0.364583 | 0.547500 | 0.182917 | 0.157766 | 0.290147 | 0.132381 | 0.107680 | 0.205241 | 0.097562 |
| scifact | 0.912667 | 0.980000 | 0.067333 | 0.686300 | 0.744611 | 0.058311 | 0.643906 | 0.709686 | 0.065781 |
| trec-covid | 0.112143 | 0.420869 | 0.308726 | 0.599357 | 0.760686 | 0.161330 | 0.335270 | 0.483818 | 0.148549 |
| webis-touche2020 | 0.555749 | 0.969030 | 0.413281 | 0.325883 | 0.856404 | 0.530521 | 0.210632 | 0.844605 | 0.633974 |

## Interpretation

This report is the honest state of comparability:

- main has a complete 15-dataset lexical quality matrix;
- BM25v now has qrels-aware Snowflake evidence across all 15 datasets in a
  bounded PostgreSQL-exported fixture window;
- the within-fixture table is the correctness-quality signal to use when
  deciding whether BM25v improves lexical BM25s on the same candidate universe;
- the main overlay remains directional until BM25v has a product-shaped
  full-corpus PostgreSQL evaluator.

The next required step is the readiness gate: run BM25v directly against the
local `bm25v_snowflake_full` PostgreSQL store and record the same metrics
without relying on persistent fixture export as the benchmark boundary.

## Evidence Artifacts

- `docs/performance/data/diagnostics/pg18-beir-quality-matrix-current-2026-05-06.json`
- `docs/performance/data/diagnostics/bm25v-phase4-pg-15x5k-q100-current.json`
- `scripts/report_bm25v_main_full_matrix_comparison.py`
