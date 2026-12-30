# L1.200: separate sources of two-sided supervision, metadata only

The pinned ESCI snapshot includes Spanish and Japanese locale rows.
Use both as permanent development sources only. No model selection
or evaluation claims. Never read any labels, US panel assignments
or hand-picked example strings. Verify both raw SHA values. Smoke
the first 256 queries per locale and reproduce this precursor before
running the full join. Store only the resulting development IDs in
ignored archives. No raw text or judgments in the repository.

Block every US identity and every non-training identity across all
locales. Reject query IDs and normalized keys that cross roles or
locales; keep only one training query per key, choosing lowest ID.
Exclude empty queries. Exclude products whenever the same product
ID appears in multiple locales. Use the L1.22 exact normalized title
or Jaccard >= .8 on nonnumeric color-stripped token sets of at least
five tokens, with union closure over the entire three-locale catalog.
Use only the initial 500 title characters. Reject empty titles, all
families incident to forbidden products, and all families touching
multiple locales. No Japanese segmentation or translation is claimed.
Only metadata may be used to exclude families. This cannot detect all
cross-language aliases, nor establish absence from pretraining.

Within each locale enumerate query pairs sharing at least two distinct
products belonging to different surviving families. Save the shared
products and all family assignments for these endpoints. Count distinct
query pairs and four-cell combinations, then construct a label-blind
greedy packing (prioritize broad overlap up to eight, stable ID ties,
take two different families per pair) without reusing queries or
families. These are exposure bounds, not strict reversals. Require
64 packed dyads per locale before a separate training-only study of
judgment supply. No switch to another source after viewing judgments.
