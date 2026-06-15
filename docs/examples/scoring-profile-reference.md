# Scoring Profile Reference

The scoring profile defines the deployable scoring artifact for model-backed
II-42 BM25+SAE indexes.

The scoring profile is intentionally separate from the trained encoder. The
encoder produces sparse evidence atoms. The scoring profile tells PostgreSQL how
BM25 evidence and SAE evidence are allowed to combine, what diagnostics must be
reported, and whether query-time dense retrieval is part of the runtime path.

Current profile:

```text
bm25sae_v1
```

Current execution status:

- `bm25sae_v1` is a validated product contract boundary.
- II-42 reads deployable weights, normalization, admission, query-scale, and
  fanout policy from the model checkout's `scoring_profile` artifact.
- Query-time dense retrieval is not a scoring input.
- The final promoted model still controls the exact learned constants; changing
  those constants should be an artifact swap, not a SQL code change.

## Artifact Shape

Every deployable model checkout should declare a `scoring_profile` artifact in
`manifest.json`:

```json
{
  "artifacts": {
    "scoring_profile": {
      "path": "calibration/scoring_profile.json",
      "sha256": "..."
    }
  }
}
```

The minimum `calibration/scoring_profile.json` shape is:

```json
{
  "profile": "bm25sae_v1",
  "version": 1,
  "score_inputs": ["bm25", "sae"],
  "dense_runtime_dependency": false,
  "normalization": {
    "bm25": {"method": "max_in_candidate_pool", "epsilon": 0.000001},
    "sae": {"method": "impact_dot", "clamp_min": 0.0}
  },
  "weights": {
    "bm25": 0.35,
    "sae": 0.65
  },
  "query_scale": {
    "default": 1.0,
    "min": 0.0,
    "max": 4.0,
    "source": "model_or_profile"
  },
  "admission_policy": {
    "bm25_candidates": 100,
    "sae_candidates": 100,
    "candidate_union": true
  },
  "fanout_policy": {
    "max_atom_df": 0.05,
    "high_df_action": "downweight"
  },
  "tie_break": ["score desc", "doc id asc"]
}
```

The current SQL compatibility check requires:

- `profile = "bm25sae_v1"`;
- numeric `version`;
- `score_inputs` contains both `bm25` and `sae`;
- `dense_runtime_dependency = false`;
- object-shaped `normalization`, `weights`, `admission_policy`, and
  `fanout_policy`.

## SQL Inspection

Read the declared scoring artifact:

```sql
SELECT ii42_model_artifact_json(
    '/opt/ii42/models/pplx_sae_candidate',
    'scoring_profile'
);
```

Inspect the product contract:

```sql
SELECT ii42_scoring_profile_contract('bm25sae_v1');
```

Inspect an index and its attached model checkout:

```sql
SELECT ii42_model_scoring_status('docs_body_ii42_idx'::regclass);
```

Read only the deployable scoring configuration:

```sql
SELECT ii42_model_scoring_config('docs_body_ii42_idx'::regclass);
```

`ii42_model_scoring_status(...)` returns:

- the index `scoring_profile` option;
- the manifest `index_compatibility.scoring` value;
- the parsed scoring artifact;
- the extracted scoring profile `scoring_config`;
- `is_supported`;
- `is_manifest_compatible`;
- `is_artifact_compatible`;
- `has_query_calibration`;
- `has_fanout_policy`;
- any artifact/status error.

## Build-Plan Enforcement

`ii42_model_generation_build_plan(...)` includes scoring status and only reports
`can_publish = true` when the atom table is valid and the scoring profile is
supported, manifest-compatible, and artifact-compatible.

This prevents a generation from looking deployable when the index only has a
matching scoring-profile name but no validated scoring artifact.
