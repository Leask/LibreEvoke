# L3.0u: does T²Ranking TRAIN survive mapping into real text?

[TRAIN census](../l3-0-training-supply.zh.md) · [Source pins](l3-0-t2.md)
· [THUIR schema](https://github.com/THUIR/T2Ranking#data-download).
Pre-registered after t3002, before opening the shared collection. Only
the two verified TRAIN files plus pinned data/collection.tsv. No other
files, evaluation topics, test labels, training, or model scores.

Hypothesis: the human supervision remains large after student/teacher
input aliases are accounted for. The 140,058 topics with both 0 and 2/3
and the 56,791 with 0, 2, 3 are upper bounds before these checks. Preserve
exactly the t3002 population. Require its original completion, source
identities, unique normalized queries and grade counts.

1. Require LFS SHA256 and length from L3.0t, exactly 2,303,643 distinct
   passage IDs and resolvable TRAIN judgments. UTF-8 TSV, split once at
   the first tab per record, count embedded additional tabs. Accept only
   explicit pid/text or pid/passage headers or a numeric first PID.
   Record empty and clipped passages. Do not repair documents or infer
   negatives. All IDs stay in retrieval.
2. Primary diagnostics: use the same normalization as training queries.
   Index by normalized full text and separately by normalized text after
   the proposed 768-character teacher prefix (strip surrounding space
   before slicing). Measure multiplicities over the **full** corpus.
   Count direct contradictory grades per topic under each representation,
   conditional 3 vs 2 and 2/3 vs 0 collisions, and any empty judged input.
   Exclude entire affected topics from the conservative available count.
   Do not treat different passages that share a query or article as
   identical answers. No language- or score-based exclusions.
3. Start with all TRAIN judgments for connectivity. Progressively merge
   queries by PID, then normalized full passage, then teacher-prefix key;
   keep non-primary bridges. Report concentration on the same primary
   cohort as t3002, and on remaining 0/2/3 questions separately. Reproduce
   original component and label counts before interpreting the extension.
   A large component is not a license to cut edges or bootstrap rows.
4. Require >=100,000 clean primary, >=40,000 clean triples, and >=5,000
   connected groups containing clean triples to warrant the next audit of
   near duplicates, query variants, source overlap, tokenization and
   precision. Otherwise stop the scale proposal and review the bottleneck.
   Count gates are for preparedness, NOT significance, proof of unseen
   data, split assignments or acceptance. No extrapolation to product search.
5. Rio offline CPU preparation namespace only. One writer, no GPU,
   1 core, <=6 GiB address space, 600 CPU seconds, 1,800 wall seconds
   including transfer. Require >=20 GiB free disk and RAM before starting.
   Stream into a private partial file, publish a local cache entry only
   after verification. Reuse verified inputs, never overwrite. No upload
   or raw record in logs or reports. No automatic retries.
