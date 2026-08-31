# Scoring Profile Reference

The scoring profile is a digest-validated checkout artifact. It defines how the
encoder's sparse atoms are normalized, admitted, and scored. Query-time dense
retrieval is not an input.

```json
{
  "profile": "bm25sae_v1",
  "version": 1,
  "score_inputs": ["bm25", "sae"],
  "dense_runtime_dependency": false,
  "normalization": {},
  "weights": {"bm25": 0.35, "sae": 0.65},
  "admission_policy": {},
  "fanout_policy": {}
}
```

The manifest names the profile and declares the artifact path and SHA-256. The
index validates the manifest, artifact, atom namespace, and profile as one
checkout contract.

```sql
SELECT ii42_index_options('docs_search_idx'::regclass);
SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT * FROM ii42_search('docs_search_idx'::regclass, 'query', 20);
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

Changing a profile requires a model checkout update followed by `REINDEX`; it
is not an independent corpus or scorer publication.
