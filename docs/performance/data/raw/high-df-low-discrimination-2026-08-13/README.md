# High-DF experiment inventory

Date: 2026-08-13

This directory contains immutable raw evidence for the high-document-frequency
semantic posting study. None of these files defines a public query policy.

The authoritative scale-closure artifacts are:

- `arxiv-policy3-cap1000-cross-domain150.json`: native cap expansion control;
- `arxiv-seed-bmp-cross-domain150-cap128.json`: seeded-BMP control;
- `arxiv-term-budget-cross-domain150.json`: native pre-open term-budget A/B;
- `touche-seismic-product-45mass-selected30-q49-v3.json`: Touche 30% geometry;
- `touche-seismic-product-45mass-selected45-q49-v3.json`: Touche 45% geometry;
- `hotpot-seismic-product-45mass-selected30-q40-v3.json`: Hotpot 30% geometry;
- `touche-centered-exception-q49.json`: Touche centered-exception oracle;
- `fiqa-centered-exception-q648.json`: FIQA centered-exception oracle;
- `touche-document-block-q49.json`: Touche source-order block control;
- `hotpot-document-block-q40.json`: Hotpot source-order block control; and
- `*-retained-impact-full.json`: fixed-cap retained-impact cross-surface matrix.

Files with earlier schema versions or without the `v3` suffix are retained only
to preserve experiment history. Product decisions must use the reports in
`docs/performance/reports/` and the current bounded-execution design document,
not infer a configuration from a raw filename.
