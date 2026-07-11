# M1568 Document-Term Admission

Decision: **stop_document_term_admission_capacity**.

## Transductive Ceiling

```json
{
  "teacher_det": {
    "dense_overlap_at_10": 0.9791666666666666,
    "dense_overlap_at_100": 0.9033487654320987,
    "dense_overlap_at_256": 0.8122227044753086,
    "posting_read_ratio_mean": 0.6566569005187335,
    "posting_read_ratio_p95": 1.3410146084180572,
    "quality": {
      "candidate_upper_bound": 0.8878025181265922,
      "map_at_100": 0.33798924426383575,
      "mrr_at_20": 0.4858896399194243,
      "ndcg_at_10": 0.40095254492070653,
      "recall_at_100": 0.7323809335383409,
      "touched_upper_bound": 0.8934866745051929
    },
    "raw_union_ratio_mean": 0.021776533956721796,
    "raw_union_ratio_p95": 0.021791179430236996,
    "rerank_ratio_mean": 0.021776533956721796,
    "rerank_ratio_p95": 0.021791179430236996,
    "route_probes_mean": 40.117283950617285,
    "route_probes_p95": 50.0
  },
  "teacher_oracle": {
    "dense_overlap_at_10": 0.9978395061728396,
    "dense_overlap_at_100": 0.9903703703703703,
    "dense_overlap_at_256": 0.9794741030092593,
    "posting_read_ratio_mean": 0.6566569005187335,
    "posting_read_ratio_p95": 1.3410146084180572,
    "quality": {
      "candidate_upper_bound": 0.8982914462081129,
      "map_at_100": 0.33762804052400197,
      "mrr_at_20": 0.4852109426916287,
      "ndcg_at_10": 0.4006804867050545,
      "recall_at_100": 0.731926543963581,
      "touched_upper_bound": 0.9064618851655889
    },
    "raw_union_ratio_mean": 0.021776533956721796,
    "raw_union_ratio_p95": 0.021791179430236996,
    "rerank_ratio_mean": 0.021776533956721796,
    "rerank_ratio_p95": 0.021791179430236996,
    "route_probes_mean": 40.117283950617285,
    "route_probes_p95": 50.0
  },
  "unsup_det": {
    "dense_overlap_at_10": 0.9493827160493827,
    "dense_overlap_at_100": 0.8432870370370371,
    "dense_overlap_at_256": 0.7409999517746914,
    "posting_read_ratio_mean": 0.044618572966480016,
    "posting_read_ratio_p95": 0.06251604844026509,
    "quality": {
      "candidate_upper_bound": 0.8626929012345679,
      "map_at_100": 0.3335526935233739,
      "mrr_at_20": 0.482149799243775,
      "ndcg_at_10": 0.3958858982921735,
      "recall_at_100": 0.7107594608752016,
      "touched_upper_bound": 0.8654963991769548
    },
    "raw_union_ratio_mean": 0.021776774924293345,
    "raw_union_ratio_p95": 0.021791179430236996,
    "rerank_ratio_mean": 0.021776774924293345,
    "rerank_ratio_p95": 0.021791179430236996,
    "route_probes_mean": 40.117283950617285,
    "route_probes_p95": 50.0
  },
  "unsup_oracle": {
    "dense_overlap_at_10": 0.9584876543209877,
    "dense_overlap_at_100": 0.8596450617283949,
    "dense_overlap_at_256": 0.7638466917438271,
    "posting_read_ratio_mean": 0.044618572966480016,
    "posting_read_ratio_p95": 0.06251604844026509,
    "quality": {
      "candidate_upper_bound": 0.8681088330393886,
      "map_at_100": 0.3342089208010389,
      "mrr_at_20": 0.48319658965692963,
      "ndcg_at_10": 0.39703229567493054,
      "recall_at_100": 0.7143749811573885,
      "touched_upper_bound": 0.8709123309817755
    },
    "raw_union_ratio_mean": 0.021776774924293345,
    "raw_union_ratio_p95": 0.021791179430236996,
    "rerank_ratio_mean": 0.021776774924293345,
    "rerank_ratio_p95": 0.021791179430236996,
    "route_probes_mean": 40.117283950617285,
    "route_probes_p95": 50.0
  }
}
```

## Held-Out Splits

```json
[
  {
    "heldout_queries": 324,
    "seed": 1568,
    "teacher_stats": {
      "dimensions": 64908,
      "max_df_ratio": 0.256133106631042,
      "observed_document_fraction": 0.4945175058121378,
      "observed_documents": 28503,
      "postings": 862374,
      "selected_teacher_edges": 235342,
      "source_queries": 324,
      "teacher_pairs": 82944,
      "teacher_term_edges": 347362
    },
    "train_queries": 324,
    "variants": {
      "teacher_det": {
        "dense_overlap_at_10": 0.9475308641975309,
        "dense_overlap_at_100": 0.8489814814814814,
        "dense_overlap_at_256": 0.7488425925925926,
        "posting_read_ratio_mean": 0.47167158454706015,
        "posting_read_ratio_p95": 0.941129116208057,
        "quality": {
          "candidate_upper_bound": 0.8568905545757398,
          "map_at_100": 0.3310764588235095,
          "mrr_at_20": 0.48160636421658665,
          "ndcg_at_10": 0.39565200170419734,
          "recall_at_100": 0.7080623765808951,
          "touched_upper_bound": 0.8588967274152459
        },
        "raw_union_ratio_mean": 0.021764298158922075,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021764298158922075,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.08024691358025,
        "route_probes_p95": 50.849999999999966
      },
      "teacher_oracle": {
        "dense_overlap_at_10": 0.982716049382716,
        "dense_overlap_at_100": 0.947932098765432,
        "dense_overlap_at_256": 0.910204475308642,
        "posting_read_ratio_mean": 0.47167158454706015,
        "posting_read_ratio_p95": 0.941129116208057,
        "quality": {
          "candidate_upper_bound": 0.896974818734078,
          "map_at_100": 0.3363854429522135,
          "mrr_at_20": 0.4866833091950624,
          "ndcg_at_10": 0.40219222317056064,
          "recall_at_100": 0.7375719787756825,
          "touched_upper_bound": 0.8989809915735841
        },
        "raw_union_ratio_mean": 0.021764298158922075,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021764298158922075,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.08024691358025,
        "route_probes_p95": 50.849999999999966
      },
      "unsup_det": {
        "dense_overlap_at_10": 0.9503086419753086,
        "dense_overlap_at_100": 0.8467592592592593,
        "dense_overlap_at_256": 0.7449363425925926,
        "posting_read_ratio_mean": 0.044570593645567334,
        "posting_read_ratio_p95": 0.06314757625177832,
        "quality": {
          "candidate_upper_bound": 0.8741353125612384,
          "map_at_100": 0.33398584773820633,
          "mrr_at_20": 0.48570060831448575,
          "ndcg_at_10": 0.3998964323543035,
          "recall_at_100": 0.7246090158127195,
          "touched_upper_bound": 0.8761414854007448
        },
        "raw_union_ratio_mean": 0.02176237041834969,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.02176237041834969,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.08024691358025,
        "route_probes_p95": 50.849999999999966
      },
      "unsup_oracle": {
        "dense_overlap_at_10": 0.9574074074074074,
        "dense_overlap_at_100": 0.8620679012345679,
        "dense_overlap_at_256": 0.7664689429012346,
        "posting_read_ratio_mean": 0.044570593645567334,
        "posting_read_ratio_p95": 0.06314757625177832,
        "quality": {
          "candidate_upper_bound": 0.8774054477758182,
          "map_at_100": 0.3344586865368767,
          "mrr_at_20": 0.4857970409204499,
          "ndcg_at_10": 0.4006407655853954,
          "recall_at_100": 0.7278791510272992,
          "touched_upper_bound": 0.8794116206153243
        },
        "raw_union_ratio_mean": 0.02176237041834969,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.02176237041834969,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.08024691358025,
        "route_probes_p95": 50.849999999999966
      }
    }
  },
  {
    "heldout_queries": 324,
    "seed": 2568,
    "teacher_stats": {
      "dimensions": 65104,
      "max_df_ratio": 0.25025157014469623,
      "observed_document_fraction": 0.47298657135917277,
      "observed_documents": 27262,
      "postings": 862374,
      "selected_teacher_edges": 229707,
      "source_queries": 324,
      "teacher_pairs": 82944,
      "teacher_term_edges": 358964
    },
    "train_queries": 324,
    "variants": {
      "teacher_det": {
        "dense_overlap_at_10": 0.9419753086419753,
        "dense_overlap_at_100": 0.8339506172839506,
        "dense_overlap_at_256": 0.7331573109567902,
        "posting_read_ratio_mean": 0.44861628923648195,
        "posting_read_ratio_p95": 0.9423193032374471,
        "quality": {
          "candidate_upper_bound": 0.8572089947089947,
          "map_at_100": 0.33867445642014404,
          "mrr_at_20": 0.4999820575037723,
          "ndcg_at_10": 0.40661491206611283,
          "recall_at_100": 0.7168133563966897,
          "touched_upper_bound": 0.8600382128159906
        },
        "raw_union_ratio_mean": 0.021770777509179256,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021770777509179256,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 39.882716049382715,
        "route_probes_p95": 50.0
      },
      "teacher_oracle": {
        "dense_overlap_at_10": 0.9768518518518519,
        "dense_overlap_at_100": 0.9350617283950616,
        "dense_overlap_at_256": 0.8928071952160493,
        "posting_read_ratio_mean": 0.44861628923648195,
        "posting_read_ratio_p95": 0.9423193032374471,
        "quality": {
          "candidate_upper_bound": 0.89112041936116,
          "map_at_100": 0.3431946511362452,
          "mrr_at_20": 0.5028781641766821,
          "ndcg_at_10": 0.41078239074226663,
          "recall_at_100": 0.7372645615701171,
          "touched_upper_bound": 0.8942925729962766
        },
        "raw_union_ratio_mean": 0.021770777509179256,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021770777509179256,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 39.882716049382715,
        "route_probes_p95": 50.0
      },
      "unsup_det": {
        "dense_overlap_at_10": 0.94320987654321,
        "dense_overlap_at_100": 0.8337654320987654,
        "dense_overlap_at_256": 0.7302035108024691,
        "posting_read_ratio_mean": 0.04380088967369349,
        "posting_read_ratio_p95": 0.061364030674207946,
        "quality": {
          "candidate_upper_bound": 0.8650107779737408,
          "map_at_100": 0.3395817281625671,
          "mrr_at_20": 0.5013034229028668,
          "ndcg_at_10": 0.4079072252224028,
          "recall_at_100": 0.718356566273233,
          "touched_upper_bound": 0.8668111894963747
        },
        "raw_union_ratio_mean": 0.021777363956134905,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021777363956134905,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 39.882716049382715,
        "route_probes_p95": 50.0
      },
      "unsup_oracle": {
        "dense_overlap_at_10": 0.950925925925926,
        "dense_overlap_at_100": 0.8499691358024691,
        "dense_overlap_at_256": 0.7526162229938271,
        "posting_read_ratio_mean": 0.04380088967369349,
        "posting_read_ratio_p95": 0.061364030674207946,
        "quality": {
          "candidate_upper_bound": 0.8710292964922595,
          "map_at_100": 0.3403532416650813,
          "mrr_at_20": 0.501731316878304,
          "ndcg_at_10": 0.40839184854186755,
          "recall_at_100": 0.7238606814995704,
          "touched_upper_bound": 0.8728297080148932
        },
        "raw_union_ratio_mean": 0.021777363956134905,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021777363956134905,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 39.882716049382715,
        "route_probes_p95": 50.0
      }
    }
  },
  {
    "heldout_queries": 324,
    "seed": 3568,
    "teacher_stats": {
      "dimensions": 65051,
      "max_df_ratio": 0.22110413269023907,
      "observed_document_fraction": 0.48301467781671814,
      "observed_documents": 27840,
      "postings": 862374,
      "selected_teacher_edges": 225228,
      "source_queries": 324,
      "teacher_pairs": 82944,
      "teacher_term_edges": 332763
    },
    "train_queries": 324,
    "variants": {
      "teacher_det": {
        "dense_overlap_at_10": 0.94320987654321,
        "dense_overlap_at_100": 0.8477160493827162,
        "dense_overlap_at_256": 0.7513382523148148,
        "posting_read_ratio_mean": 0.4691845314669377,
        "posting_read_ratio_p95": 0.9078975675769456,
        "quality": {
          "candidate_upper_bound": 0.8480085243974133,
          "map_at_100": 0.31575182011011077,
          "mrr_at_20": 0.4628498810960685,
          "ndcg_at_10": 0.3744925654720606,
          "recall_at_100": 0.6958061057598095,
          "touched_upper_bound": 0.8520723104056437
        },
        "raw_union_ratio_mean": 0.021782718791058198,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021782718791058198,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.0679012345679,
        "route_probes_p95": 50.0
      },
      "teacher_oracle": {
        "dense_overlap_at_10": 0.9833333333333334,
        "dense_overlap_at_100": 0.9490740740740741,
        "dense_overlap_at_256": 0.9128930362654321,
        "posting_read_ratio_mean": 0.4691845314669377,
        "posting_read_ratio_p95": 0.9078975675769456,
        "quality": {
          "candidate_upper_bound": 0.8723863413678228,
          "map_at_100": 0.3182225411615611,
          "mrr_at_20": 0.467804909777949,
          "ndcg_at_10": 0.37805357792139177,
          "recall_at_100": 0.7126822080525784,
          "touched_upper_bound": 0.8816970409563001
        },
        "raw_union_ratio_mean": 0.021782718791058198,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021782718791058198,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.0679012345679,
        "route_probes_p95": 50.0
      },
      "unsup_det": {
        "dense_overlap_at_10": 0.9462962962962964,
        "dense_overlap_at_100": 0.8456481481481481,
        "dense_overlap_at_256": 0.747022087191358,
        "posting_read_ratio_mean": 0.0452947815205932,
        "posting_read_ratio_p95": 0.0637296575176099,
        "quality": {
          "candidate_upper_bound": 0.8613695375269449,
          "map_at_100": 0.31686821197530324,
          "mrr_at_20": 0.4683420728287286,
          "ndcg_at_10": 0.3763379474287628,
          "recall_at_100": 0.7007958176939659,
          "touched_upper_bound": 0.8644045169508132
        },
        "raw_union_ratio_mean": 0.021784860725027513,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021784860725027513,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.0679012345679,
        "route_probes_p95": 50.0
      },
      "unsup_oracle": {
        "dense_overlap_at_10": 0.9540123456790124,
        "dense_overlap_at_100": 0.8621604938271604,
        "dense_overlap_at_256": 0.7692177854938271,
        "posting_read_ratio_mean": 0.0452947815205932,
        "posting_read_ratio_p95": 0.0637296575176099,
        "quality": {
          "candidate_upper_bound": 0.8683433764452283,
          "map_at_100": 0.3179615442837748,
          "mrr_at_20": 0.47044467827419895,
          "ndcg_at_10": 0.3789687890116195,
          "recall_at_100": 0.706226446735706,
          "touched_upper_bound": 0.8713783558690967
        },
        "raw_union_ratio_mean": 0.021784860725027513,
        "raw_union_ratio_p95": 0.021791179430236996,
        "rerank_ratio_mean": 0.021784860725027513,
        "rerank_ratio_p95": 0.021791179430236996,
        "route_probes_mean": 40.0679012345679,
        "route_probes_p95": 50.0
      }
    }
  }
]
```

## Gate

```json
{
  "decision": "stop_document_term_admission_capacity",
  "heldout": {
    "all_splits_o100_positive": true,
    "all_splits_o256_positive": true,
    "o100": false,
    "o100_gain": true,
    "o256": true,
    "o256_gain": true,
    "reads": false,
    "union": true
  },
  "heldout_mean": {
    "teacher_oracle": {
      "dense_overlap_at_10": 0.9809670781893004,
      "dense_overlap_at_100": 0.944022633744856,
      "dense_overlap_at_256": 0.9053015689300411,
      "posting_read_ratio_mean": 0.46315746841682665,
      "posting_read_ratio_p95": 0.9304486623408166,
      "quality": {
        "candidate_upper_bound": 0.8868271931543537,
        "map_at_100": 0.33260087841667324,
        "mrr_at_20": 0.48578879438323114,
        "ndcg_at_10": 0.397009397278073,
        "recall_at_100": 0.7291729161327926,
        "touched_upper_bound": 0.8916568685087203
      },
      "raw_union_ratio_mean": 0.021772598153053175,
      "raw_union_ratio_p95": 0.021791179430236996,
      "rerank_ratio_mean": 0.021772598153053175,
      "rerank_ratio_p95": 0.021791179430236996,
      "route_probes_mean": 40.01028806584362,
      "route_probes_p95": 50.283333333333324
    },
    "unsup_oracle": {
      "dense_overlap_at_10": 0.9541152263374486,
      "dense_overlap_at_100": 0.8580658436213991,
      "dense_overlap_at_256": 0.7627676504629629,
      "posting_read_ratio_mean": 0.04455542161328468,
      "posting_read_ratio_p95": 0.06274708814786538,
      "quality": {
        "candidate_upper_bound": 0.8722593735711021,
        "map_at_100": 0.3309244908285776,
        "mrr_at_20": 0.4859910120243176,
        "ndcg_at_10": 0.3960004677129609,
        "recall_at_100": 0.7193220930875253,
        "touched_upper_bound": 0.8745398948331048
      },
      "raw_union_ratio_mean": 0.021774865033170703,
      "raw_union_ratio_p95": 0.021791179430236996,
      "rerank_ratio_mean": 0.021774865033170703,
      "rerank_ratio_p95": 0.021791179430236996,
      "route_probes_mean": 40.01028806584362,
      "route_probes_p95": 50.283333333333324
    }
  },
  "integrity": {
    "route1000_parity": true
  },
  "split_gains": [
    {
      "o100": 0.08586419753086416,
      "o256": 0.14373553240740744,
      "seed": 1568
    },
    {
      "o100": 0.0850925925925925,
      "o256": 0.1401909722222222,
      "seed": 2568
    },
    {
      "o100": 0.08691358024691365,
      "o256": 0.14367525077160492,
      "seed": 3568
    }
  ],
  "transductive": {
    "o100": true,
    "o100_gain": true,
    "o256": true,
    "o256_gain": true,
    "reads": false,
    "union": true
  }
}
```
