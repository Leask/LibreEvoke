# M1570 Composite Latent Posting

Decision: **stop_composite_latent_posting_source**.

## Source

```json
{
  "dot_parity_max_error": 1.7583370208740234e-06,
  "key_space": 65536,
  "left_kmeans_final": {
    "changed_fraction": 0.2243485152721405,
    "empty_clusters": 0,
    "iteration": 20,
    "mean_squared_error": 0.01901904307305813
  },
  "max_df_ratio": 0.001387973212117006,
  "max_key_load": 80,
  "mean_nonempty_key_load": 2.958222130979265,
  "nonempty_keys": 19484,
  "normalized_load_entropy": 0.9608019272496259,
  "p95_nonempty_key_load": 9.0,
  "postings": 57638,
  "reconstruction_cosine": 0.8261767625808716,
  "reconstruction_mse": 0.0004111960588488728,
  "right_kmeans_final": {
    "changed_fraction": 0.008119642734527588,
    "empty_clusters": 0,
    "iteration": 20,
    "mean_squared_error": 0.29675978422164917
  },
  "rotation": {
    "left_variance": 0.5715724997440361,
    "orthogonality_max_error": 4.76837158203125e-07,
    "right_variance": 0.42842749344708864,
    "variance_ratio": 0.7495593186147842
  }
}
```

## Frontier

```json
{
  "1000": {
    "deterministic": {
      "dense_overlap_at_10": 0.6350308641975309,
      "dense_overlap_at_100": 0.579645061728395,
      "dense_overlap_at_256": 0.5164568865740741,
      "posting_read_ratio_mean": 0.017349665151462575,
      "posting_read_ratio_p95": 0.017349665151462575,
      "quality": {
        "candidate_upper_bound": 0.5673669822975379,
        "map_at_100": 0.23174264976665926,
        "mrr_at_20": 0.37212444411697654,
        "ndcg_at_10": 0.28563314420063085,
        "recall_at_100": 0.489569890843039,
        "touched_upper_bound": 0.5673669822975379
      },
      "raw_union_ratio_mean": 0.017349665151462575,
      "raw_union_ratio_p95": 0.017349665151462575,
      "rerank_ratio_mean": 0.017349665151462575,
      "rerank_ratio_p95": 0.017349665151462575,
      "route_probes_mean": 851.2206790123457,
      "route_probes_p95": 1549.6
    },
    "oracle": {
      "dense_overlap_at_10": 1.0,
      "dense_overlap_at_100": 1.0,
      "dense_overlap_at_256": 0.897020881558642,
      "posting_read_ratio_mean": 0.017349665151462575,
      "posting_read_ratio_p95": 0.017349665151462575,
      "quality": {
        "candidate_upper_bound": 0.8481876234191049,
        "map_at_100": 0.3376376972246307,
        "mrr_at_20": 0.4852440114746974,
        "ndcg_at_10": 0.4003393400420562,
        "recall_at_100": 0.7339841571323052,
        "touched_upper_bound": 0.8481876234191049
      },
      "raw_union_ratio_mean": 0.017349665151462575,
      "raw_union_ratio_p95": 0.017349665151462575,
      "rerank_ratio_mean": 0.017349665151462575,
      "rerank_ratio_p95": 0.017349665151462575,
      "route_probes_mean": 185.00925925925927,
      "route_probes_p95": 252.0
    }
  },
  "1256": {
    "deterministic": {
      "dense_overlap_at_10": 0.6834876543209876,
      "dense_overlap_at_100": 0.6291975308641976,
      "dense_overlap_at_256": 0.5682689525462963,
      "posting_read_ratio_mean": 0.021791179430236996,
      "posting_read_ratio_p95": 0.021791179430236996,
      "quality": {
        "candidate_upper_bound": 0.6018435054314684,
        "map_at_100": 0.2421792472413119,
        "mrr_at_20": 0.38672698258181576,
        "ndcg_at_10": 0.29632573777663157,
        "recall_at_100": 0.5170297081176711,
        "touched_upper_bound": 0.6023579087236495
      },
      "raw_union_ratio_mean": 0.021791179430236996,
      "raw_union_ratio_p95": 0.021791179430236996,
      "rerank_ratio_mean": 0.021791179430236996,
      "rerank_ratio_p95": 0.021791179430236996,
      "route_probes_mean": 1063.6543209876543,
      "route_probes_p95": 1945.6
    },
    "oracle": {
      "dense_overlap_at_10": 1.0,
      "dense_overlap_at_100": 1.0,
      "dense_overlap_at_256": 0.9678457754629629,
      "posting_read_ratio_mean": 0.021791179430236996,
      "posting_read_ratio_p95": 0.021791179430236996,
      "quality": {
        "candidate_upper_bound": 0.8598565229352266,
        "map_at_100": 0.3376376972246307,
        "mrr_at_20": 0.4852440114746974,
        "ndcg_at_10": 0.4003393400420562,
        "recall_at_100": 0.7339841571323052,
        "touched_upper_bound": 0.8603709262274077
      },
      "raw_union_ratio_mean": 0.021791179430236996,
      "raw_union_ratio_p95": 0.021791179430236996,
      "rerank_ratio_mean": 0.021791179430236996,
      "rerank_ratio_p95": 0.021791179430236996,
      "route_probes_mean": 232.49382716049382,
      "route_probes_p95": 314.65
    }
  },
  "2048": {
    "deterministic": {
      "dense_overlap_at_10": 0.7817901234567901,
      "dense_overlap_at_100": 0.7334413580246913,
      "dense_overlap_at_256": 0.6803807388117284,
      "posting_read_ratio_mean": 0.03553211423019536,
      "posting_read_ratio_p95": 0.03553211423019536,
      "quality": {
        "candidate_upper_bound": 0.6953430014772607,
        "map_at_100": 0.26775789390677807,
        "mrr_at_20": 0.41599954544732237,
        "ndcg_at_10": 0.32660708565373625,
        "recall_at_100": 0.582706109905184,
        "touched_upper_bound": 0.7057786520749484
      },
      "raw_union_ratio_mean": 0.03553211423019536,
      "raw_union_ratio_p95": 0.03553211423019536,
      "rerank_ratio_mean": 0.03553211423019536,
      "rerank_ratio_p95": 0.03553211423019536,
      "route_probes_mean": 1699.0817901234568,
      "route_probes_p95": 3013.65
    },
    "oracle": {
      "dense_overlap_at_10": 1.0,
      "dense_overlap_at_100": 1.0,
      "dense_overlap_at_256": 0.9999939718364198,
      "posting_read_ratio_mean": 0.03553211423019536,
      "posting_read_ratio_p95": 0.03553211423019536,
      "quality": {
        "candidate_upper_bound": 0.8863580906404981,
        "map_at_100": 0.3376376972246307,
        "mrr_at_20": 0.4852440114746974,
        "ndcg_at_10": 0.4003393400420562,
        "recall_at_100": 0.7339841571323052,
        "touched_upper_bound": 0.8983583845852363
      },
      "raw_union_ratio_mean": 0.03553211423019536,
      "raw_union_ratio_p95": 0.03553211423019536,
      "rerank_ratio_mean": 0.03553211423019536,
      "rerank_ratio_p95": 0.03553211423019536,
      "route_probes_mean": 383.0817901234568,
      "route_probes_p95": 508.65
    }
  }
}
```

## Gate

```json
{
  "decision": "stop_composite_latent_posting_source",
  "integrity": {
    "candidate_counts": true,
    "dot_parity": true,
    "one_posting_per_document": true,
    "primary_probe_budget": true,
    "primary_read_budget": true
  },
  "primary": {
    "cub": false,
    "o10": false,
    "o100": false,
    "o256": false,
    "recall": false,
    "route1000_o100_gain": false,
    "route1000_o256_gain": false
  },
  "training_bridge": {
    "deterministic_o100": false,
    "deterministic_o256": false,
    "oracle_o100": true,
    "oracle_o256": true
  }
}
```
