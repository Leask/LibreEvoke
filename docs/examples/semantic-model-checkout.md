# Semantic Model Checkout

A checkout is trusted, server-local, digest-validated executable configuration
for `text -> sparse atoms`.

Official packages ship one frozen milestone checkout. Custom checkouts use the
same contract and can be selected per index without replacing package files.

```text
search_model/
  manifest.json
  encoder/model.onnx
  encoder/tokenizer.json
  encoder/normalizer.json
  sae/atom_space.json
  calibration/scoring_profile.json
```

The manifest declares:

- schema, runtime ABI, model identity, and tensor contract;
- tokenizer and input/output limits;
- atom namespace and scoring profile;
- relative artifact paths and SHA-256 digests;
- runtime ABI and tensor input/output compatibility.

Execution provider selection, provider-specific options, and batching limits are
runtime deployment policy. They are not part of model identity and are not
declared by the checkout.

Artifact paths must remain inside the checkout. Keep the directory writable
only by the PostgreSQL deployment administrator. Database application roles
must not choose or modify server-local paths.

## Bind To An Index

Use the deployment default:

```sql
CREATE INDEX docs_search_idx
ON docs USING ii42 (body)
WITH (sae = true);
```

Or set a per-index override:

```sql
CREATE INDEX docs_search_idx
ON docs USING ii42 (body)
WITH (
    sae = true,
    model_path = '/opt/ii42/models/search_model'
);
```

`model`, `atom_space`, and `scoring_profile` reloptions are optional assertions
against the manifest. They do not register independent components.

Resolution order is per-index `model_path`, server-wide
`ii42.sae_model_path`, then the package checkout. Because the path is
server-local, install an identical checkout on every primary and standby.

## Validate

```sql
SELECT ii42_index_options('docs_search_idx'::regclass);
SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT ii42_index_audit('docs_search_idx'::regclass);
SELECT * FROM ii42_query('docs_search_idx'::regclass, 'query text', 20);
```

Status performs bounded readiness and runtime-identity checks after enforcing
the caller's table access boundary. It deliberately reports
`model_artifacts_valid = null` with
`model_artifact_validation = 'explicit_audit_required'`. Run
`ii42_index_audit(...)` explicitly for a complete generation walk and SHA-256
validation of every server-local model artifact; do not put that heavy audit in
readiness polling or request paths.

Changing any contract-bound artifact requires a new digest-valid checkout and
`REINDEX`. Atomic replacement at the same path cannot reuse an incompatible
worker session because session identity includes the checkout signature.

Remove the index with PostgreSQL `DROP INDEX`; the checkout remains deployment
configuration and is not owned by the index relation.
