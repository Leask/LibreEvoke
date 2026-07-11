# M1569 Exact Impact-Ordered Access

Decision: **stop_impact_ordered_exact_term_source_cost**.

## Scopes

```json
{
  "heldout_1568": {
    "early_stop_fraction": 0.012345679012345678,
    "impact_combined_read_ratio_mean": 0.47101936565340335,
    "impact_combined_read_ratio_p95": 0.9411291162080568,
    "impact_lexical_reads_mean": 25927.91049382716,
    "impact_lexical_reads_p95": 53031.249999999985,
    "lexical_set_max_symmetric_difference": 0,
    "mean_read_reduction": 0.001382781823253465,
    "queries": 324,
    "scan_combined_read_ratio_mean": 0.4716715845470602,
    "scan_combined_read_ratio_p95": 0.9411291162080568,
    "surface_set_max_symmetric_difference": 0
  },
  "heldout_2568": {
    "early_stop_fraction": 0.006172839506172839,
    "impact_combined_read_ratio_mean": 0.4482923217236228,
    "impact_combined_read_ratio_p95": 0.9423193032374472,
    "impact_lexical_reads_mean": 24624.688271604937,
    "impact_lexical_reads_p95": 53136.79999999998,
    "lexical_set_max_symmetric_difference": 0,
    "mean_read_reduction": 0.0007221483495627457,
    "queries": 324,
    "scan_combined_read_ratio_mean": 0.44861628923648195,
    "scan_combined_read_ratio_p95": 0.9423193032374472,
    "surface_set_max_symmetric_difference": 0
  },
  "heldout_3568": {
    "early_stop_fraction": 0.009259259259259259,
    "impact_combined_read_ratio_mean": 0.46848829583021145,
    "impact_combined_read_ratio_p95": 0.9078975675769455,
    "impact_lexical_reads_mean": 25782.197530864196,
    "impact_lexical_reads_p95": 51007.299999999996,
    "lexical_set_max_symmetric_difference": 0,
    "mean_read_reduction": 0.0014839270905830926,
    "queries": 324,
    "scan_combined_read_ratio_mean": 0.4691845314669378,
    "scan_combined_read_ratio_p95": 0.9078975675769455,
    "surface_set_max_symmetric_difference": 0
  },
  "transductive": {
    "early_stop_fraction": 0.020061728395061727,
    "impact_combined_read_ratio_mean": 0.6555111800385462,
    "impact_combined_read_ratio_p95": 1.3410146084180572,
    "impact_lexical_reads_mean": 36562.77160493827,
    "impact_lexical_reads_p95": 76095.69999999998,
    "lexical_set_max_symmetric_difference": 0,
    "mean_read_reduction": 0.0017447779491577275,
    "queries": 648,
    "scan_combined_read_ratio_mean": 0.6566569005187335,
    "scan_combined_read_ratio_p95": 1.3410146084180572,
    "surface_set_max_symmetric_difference": 0
  }
}
```

## Gate

```json
{
  "cost": {
    "heldout_1568": false,
    "heldout_2568": false,
    "heldout_3568": false,
    "transductive": false
  },
  "decision": "stop_impact_ordered_exact_term_source_cost",
  "parity": {
    "heldout_1568": true,
    "heldout_2568": true,
    "heldout_3568": true,
    "transductive": true
  }
}
```
