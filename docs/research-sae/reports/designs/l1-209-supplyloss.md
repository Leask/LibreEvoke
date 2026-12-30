# L1.209: why are repeated reversals scarce?

Do not repack L1.208 or score a model. Use only prior TRAIN ratings.
Count the same query pairs at each increasingly strict filter:

- enough shared products, then six shared families;
- at least one reversal among them;
- three disjoint family edges strict for both queries, with at least
  one of the edges a reversal;
- at least two and then three reversals among those three edges.

Compute exact maximum disjoint query matching on the final graph,
ignoring cross-pair family collisions. This is an optimistic upper
bound, not an alternative roster. Attribute prior exposure by
separately excluding earlier endpoints and families. As a precursor
to a different task, count original L1.201 strict units that could
never support six jointly witnessed families. If the bottleneck is
the demand for repeated joint judgments, investigate a per-query
supervision design with a single joint target, not a relaxed pass
on the failed three-joint design. No inference or sealed data.
