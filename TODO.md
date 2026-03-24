# Roadmap Status

Date: 2026-03-24

The mutable-maintenance roadmap is merged into `main` and complete for
its intended scope.

Current status:

- no active merge-blocking TODOs remain
- the mainline extension now includes exact automatic maintenance for
  `INSERT`, `UPDATE`, and `DELETE + VACUUM`
- the current bounded overlay design is restart-safe, crash-safe, and
  physical-replication-safe
- benchmark-backed maintenance-policy guidance is available through
  `psql_bm25s_recommend_maintenance_policy(...)`

Future work is tracked in
[README.md](/Users/leask/Documents/II/psql_bm25s/README.md) under
`Future Work`.
