# L1.47: remove shared query evidence, not product bias

Historical FIT, single vector per query, all ordinary judgments.
No evaluation beyond FIT. Do not consult the opposing product at
inference. Use the same member of the peer bank across all judgments
of a query. Select one opposing intent by highest cosine of sparse
query vectors among real opposing questions; this identity is
privileged. Compare the nearest without pair labels (transductive),
nearest excluding real opponents (diagnostic), and nearest strictly
outside the block (no held queries in the bank). No ties by label.

Subtract 75% of the elementwise shared minimum in both semantic and
lexical query channels; round the semantic weights to positive FP16.
No extra posting or changed fusion coefficient, but not equal mass.
For reciprocal peers this leaves the difference vector invariant
before rounding. Do not assume this holds for nonreciprocal pairs.
Compare removing semantic or lexical overlap alone, reversing the
edit, and the diagnostic signed half-difference subtraction
q - 0.5 p (additional slots; not a student). As a mass control,
scale each query channel uniformly to its edited L1 mass. Also
score a uniform 75% attenuation on the shared support regardless of
amplitude. No grid search.

Primary: real-peer minimum vs frozen and mass control; also measure
the change in signed orientation, ordinary degradation and number of
rectangles actually reciprocal. Require positive macro and pooled
wins and orientation and at most 0.50pp ordinary loss before pursuing
this as a student direction. If failures are mainly ordinary, test
the conflict with non-reversing judgments, not another decay rate.
