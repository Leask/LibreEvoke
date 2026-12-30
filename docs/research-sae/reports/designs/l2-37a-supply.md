# L2.37: independent supervision units before another ranking intervention

[L1.131](../l1-131-banks.zh.md) · [L1.244](../l1-244-freshslates.zh.md) · [L1.254](../l1-254-bankclosure.zh.md) · [L2.36](../l2-36a-crossings.zh.md)

The last intervention raised training nDCG by .01147 without transfer. Before changing losses again, establish whether a large **training-only** population can separate unique supervision from repeated visits. No L1 evaluation file, no newly downloaded dataset, no claims of unbiased ground truth. Use only pinned historical ESCI source parquets. Training for a new English-only breadth mechanism, not a new split of JP. Do not fit or evaluate a model during this inventory.

## a. Identity-only before labels

- Pin the L1.22 code and reconstitute its full 27,552-edge pre-panel US graph from metadata. Exclude *all* endpoint queries and products, not only selected dyads. Pin both L1.131 banks and exclude their queries and products as well. Exclude every small-version, non-US and non-training query and product. Block both ID and normalized query (L1.3 NFKC casefolded sorted terms) aliases. Exclude products attached to blocked queries. Never load old evaluation panel assignments.
- Recompute L1.200/254 three-market component closure over 1,814,924 product records in original order, including duplicates, missing titles and color/number variants. Check 1,506,885 components. Exclude every component containing a forbidden item, foreign ID or empty title. Labels and textual scoring are unavailable to this step.
- Seed 23701. Visit remaining US TRAIN queries in SHA-256 order. For each consume at most 32 distinct unused families in hashed product order, one title per family. Reject fewer than eight. No consumption by rejected lists, no repeated query signature or family across accepted lists. Do not refill from a later label pass. Cross-check every (q,p) membership, ban set, signature and family. Pin the first 32 lists and the whole immutable identity roster on Rio. Keep only aggregate statistics and fingerprints in the repository.
- Require at least 4,096 disjoint lists (over ten times 398); otherwise stop here. Inventory estimates sensitivity to these exclusions, not an independence proof or a new benchmark.

## b. TRAIN grades only, after identity receipt

Only if a passes, select retained US TRAIN non-small rows by exact pair identity. Never assign a label to an unjudged product. Verify 32 lists before full extraction, require complete one-to-one identity, no duplicate label, and exact prefix replay. Use I/C/S/E and fixed human gain order as before. Count lists with any strict preference, with both E and lower items, disjoint item comparisons (min(floor(n/2), n−largest grade group)), whole vs filtered lists and Kish effective query count if pooling strict pairs naively. Preserve the complete order and SHA on Rio. No positive-only filtering, reshuffling or replacing flat examples.

Freeze before grades: first 1,024 accepted lists for an **exposed mechanism readout** separate from all training, never for confirmation. The rest are potential training in that order. Check strict support on the first 256, 1,024 and 2,048 training lists and the readout. Require at least 150, 600, 1,200 and 600 respectively and at least 4,096 strict training queries in total to consider a matched-exposure study. A pass unlocks planning a bounded training pilot, not automatic model scaling. No tuning on existing sealed or new confirmation data.
