# L2.22a: extra product evidence for supervision only

[Series](l2-series.md) · [L1.29 field collisions and storage](../l1-29-fields.zh.md) · [L2.2e title teacher](../l2-2e-local.zh.md) · [Exposure](l2-21a-groups.md)

Independent of L2.21 outcomes. Before reading new scores. Reuse only the **398 training lists A+B** (7,055 JP products, 34,828 human strict edges) from w1501. No evaluations of the 1,138 remaining lists here. No ES teacher, no DEV, no holdouts, no new sources. Offline supervision test, not inference, no change to retrieval. There is no reason to spend a new student run if the evidence itself is not useful.

[Privileged features distillation, §3](https://arxiv.org/pdf/1907.05171) includes regular and privileged features in a recommendation teacher. [REAlign, representation ablation](https://arxiv.org/pdf/2608.02500) studies item evidence alongside query requirements in a reranker. Neither establishes improvements to a sparse first stage. [L1.8](../l1-8-signals.zh.md) and L1.29 already tried metadata as features or lexical additions, not this controlled test of missing evidence in an offline cross-encoder.

## Intervention

Grade-blind preparation. Extract the original 500-character title plus at most the first 32/32/128/128 Unicode characters of normalized brand, color, bullet and description, in order. Remove HTML tags, unescape entities, collapse whitespace, remove fields already contained in the title and exact duplicates. No query-dependent selection. Never add new postings or store the extra text. Compare, using the same frozen Qwen3-Reranker-0.6B, original prompt and yes-minus-no logits:

- Title: the exact previously recorded r3 title-only baseline. Verify a 32-list original batch against existing logits before starting. Keep original training IDs, labels and calibrated hybrid reference.
- Own: append extra text to its own title separated by newlines. If empty, reuse the original logit exactly.
- Swap: among nonempty extras in each slate, sort by Unicode length then original position, then rotate extras by one. If fewer than two, preserve Own. Preserves total evidence and its presence mask in the slate, not exact per-item lengths. Use the same title in the same slot. Reuse scores for exact duplicates. This is deliberately a mismatch; Own beating Swap alone is not evidence of a win.
- Blank: repeat Own without query, also reusing the original blank logit for empty extras. Diagnostic against query-independent preferences. A blank score is not a relevance estimate.

No label-dependent examples, truncation of titles, held selections or teacher retuning. Check comparison counts, degenerate logits, query and doc lengths, stage prefixes at 32 and 128 slates before finishing 398. Score in blocks of 32 lists, save immutable nonce-free numeric shards. Do not recompute unchanged pairs. Log model, raw source, roster and program fingerprints. No raw product text in outputs. Do not use any test labels. No contacting external inference services.

## Decision

Evaluate tie-aware per-list nDCG@10, strict human accuracy, coverage of all stronger items vs all lower grades as in L2.21, and gains/losses in equally weighted strict pair accuracy on all lists vs both Title and frozen hybrid. Report changed-title coverage and discordance; neither conditional coverage nor disagreement is a quality result. All 398 lists are denominators. Paired slate bootstrap (4096, seed 22001). For considering privileged distillation require Own nDCG gain >=.002 and positive lower bound vs Title and Swap; positive lower vs Blank and hybrid; strict accuracy no worse than Title, and strictly better than hybrid. If the gate fails, no extra-field KD, length or prompt sweeps. If passed, require a separate test of whether the correction can actually be predicted from titles; never distil an unobservable answer as if present in the student input.
