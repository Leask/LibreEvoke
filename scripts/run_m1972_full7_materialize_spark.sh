#!/usr/bin/env bash
set -euo pipefail

for dataset in \
    arguana \
    nfcorpus \
    scidocs \
    scifact \
    trec-covid \
    webis-touche2020
do
    printf '[M1972-full7] materializing %s\n' "${dataset}"
    DATASET="${dataset}" \
        bash scripts/run_m1972_compact_dense_materialize_spark.sh
done
