# A180 Scoring Profile Reference

A180 defines the first deployable scoring-profile artifact for model-backed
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
- Learned weights and normalization constants still come from the promoted model
  artifact.
- Query-time dense retrieval is not a scoring input.
- Real string-query execution still waits on the ONNX runtime path.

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
    "bm25": "profile-defined",
    "sae": "profile-defined"
  }
}
```

The current SQL compatibility check requires:

- `profile = "bm25sae_v1"`;
- numeric `version`;
- `score_inputs` contains both `bm25` and `sae`;
- `dense_runtime_dependency = false`.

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

`ii42_model_scoring_status(...)` returns:

- the index `scoring_profile` option;
- the manifest `index_compatibility.scoring` value;
- the parsed scoring artifact;
- `is_supported`;
- `is_manifest_compatible`;
- `is_artifact_compatible`;
- any artifact/status error.

## Build-Plan Enforcement

`ii42_model_generation_build_plan(...)` includes scoring status and only reports
`can_publish = true` when the atom table is valid and the scoring profile is
supported, manifest-compatible, and artifact-compatible.

This prevents a generation from looking deployable when the index only has a
matching scoring-profile name but no validated scoring artifact.
