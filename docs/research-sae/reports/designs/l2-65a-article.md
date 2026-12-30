# L2.65a: explicit cross-article supervision

[Series](l2-series.md) · [Within-thread comparison](l2-64a-judgments.md)

Independent of the outcome on ANTIQUE. Its TRAIN fit comparisons are
within question threads. We still need supervised topic competition.
[Zhang et al.](https://aclanthology.org/2023.tacl-1.63/) provide an
alternative: both positive and negative judgments from native speakers.
Use the [MIRACL](https://huggingface.co/datasets/miracl/miracl) Swahili
**train only** topics and qrels with the entire corresponding
[corpus](https://huggingface.co/datasets/miracl/miracl-corpus).
This is the smallest corpus by published passage count. It uses
space-separated words, which makes the existing lexical procedure
usable without a language-specific segmenter. The [mSlideOn model card](https://huggingface.co/lightonai/mSlideOn)
does not list Swahili among its retrieval training languages. This does
not establish independence of pretraining, source text or evaluation.
Do not call this a blind benchmark or imply linguistic generality.

Use immutable HF revisions, file sizes and Git blob or LFS payload
identities. Only the three allowlisted files, no dataset script or
authentication. Retain local private research inputs and SHA-256; no
redistribution. Check unique query, passage and judgment IDs, resolve
every labeled edge to a passage and verify label vocabulary. Do not
fill omissions from other splits.

Hash normalized topics with '26501/' and SHA-256. Sort unique keys.
First floor(0.60n) groups for fit, through floor(0.80n) for a single
mechanism readout, rest unused. Keep all readout judgments intact. To
train, purge any fit judgment sharing an article (before #), non-empty
normalized title or normalized passage body with **any** labeled passage
of either other split. No document excluded from search. Do not select
results by origin, difficulty or grades. Report fit coverage after purging,
including lost questions, positive-vs-negative strict pair counts, and
number of questions with a negative outside **all** retained positive
articles. Exclude unresolved questions only from the training loss, never
from retrieval evaluation. No models or scores at this stage.

Proceed only with at least 512 fit questions with both labels and at
least 384 with a cross-article negative, plus >=320 readout question
groups. A pass motivates testing a single-pass lexical and semantic
model on native supervised competition. Do not pool results with ANTIQUE
or claim language/annotation causality; base model, subject matter,
candidate generation, language and judgments all change. No dev,
test, product changes, or validation-driven reselection.
