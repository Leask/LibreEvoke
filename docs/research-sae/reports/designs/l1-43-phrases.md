# L1.43: can short title sketches recover contrast-bearing query words?

After the incident-query removal control, test a low-cost source of
product-specific probes. [Document expansion](https://arxiv.org/abs/1904.08375)
generated likely queries and [GPL](https://aclanthology.org/2022.naacl-main.168/)
combined generation with a scoring teacher. Here use neither generator
nor index expansion: first test whether extraction alone contains a
direction worth encoding. No new evaluation panel or model download.

On old FIT, learn from other blocks' human reversals. For each
product and distinct title token predict its probability of occurring
in the preferred query but not in its competitor. Average labels per
item, regression weight equally per item, use ridge .01 and
standardized features. No IDs, exact test queries or held preferences
in the predictor. Use only title position, term shape, frequency,
training DF and occurrence in its closest sparse sibling. Find the
sibling separately in each fold to avoid varying the feature
distribution between training and test. Select at most four words,
restore text order. No more than one vote per word.

Compare original prefix, query-independent rarity, random words,
nearest-sibling difference first in title order, and the same head
after swapping preference directions by a per-query-pair coin.
Use on the same actual query and product endpoints; count overlaps
without IDF. Compare signed direction of the interaction, side and
joint wins (ties never win), and maximum availability in the full
title. These are diagnostic scores not additive reranking or
retrieval quality. Count difference-bearing hits directly. Verify
held masks before comparing. Do not claim a final improvement.
If a simple or trained sketch has positive net direction on held
pairs, test encoded transfer against the simple alternative.
