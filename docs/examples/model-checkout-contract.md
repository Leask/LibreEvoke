# Model Checkout Contract

A checkout is a server-local, digest-validated `text -> sparse postings`
runtime. It is executable index configuration, not a corpus registry.

```text
p2_model/
  manifest.json
  encoder/model.onnx
  encoder/tokenizer.json
  encoder/normalizer.json
  sae/atom_space.json
  calibration/scoring_profile.json
```

The manifest declares:

- schema and API version;
- model identity and encoder type;
- runtime ABI and tensor names;
- tokenizer and output limits;
- atom namespace and scoring profile;
- relative artifact paths and SHA-256 digests.

Artifact paths must remain inside the checkout. Explicit accelerator providers
fail when unavailable; `auto` is allowed only when deployment policy accepts a
fallback.

The checkout and its manifest are trusted server configuration. Keep them
owned and writable only by the PostgreSQL deployment administrator; database
application roles and untrusted operating-system users must not be able to
modify them.

## Attach To An Index

```sql
CREATE INDEX docs_search_idx
ON docs
USING ii42 (body)
WITH (
    sae = true,
    model_path = '/opt/ii42/models/p2_model'
);

SELECT ii42_index_options('docs_search_idx'::regclass);
SELECT ii42_index_status('docs_search_idx'::regclass);
```

The index validates the checkout and encodes the source corpus during build.
There is no registration, attachment, or corpus-publication operation.

Ordinary roles query a superuser-owned model index through `ii42_search(...)`.
They cannot supply arbitrary server-local paths.

```sql
SELECT *
FROM ii42_search('docs_search_idx'::regclass, 'query text', 20);

SELECT ii42_index_drop('docs_search_idx'::regclass);
```
