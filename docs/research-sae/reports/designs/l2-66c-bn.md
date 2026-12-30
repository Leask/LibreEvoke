# L2.66c–d: passage contrast, single Bengali TRAIN readout

[Data](l2-66a-bn.md) · [Encoding](l2-66b-bn.md) · [Fixed learner and metrics](l2-65c-siblings.md)

The Swahili supply check stopped before any encoding. Test the *same*
mechanism on the Bengali supply which passed. Require all documents
and all relevant question rows from the L2.66b source. No Swahili scores,
extra features, official dev/test, or selection between languages.
The predeclared L2.65c specification applies in full, with the following
input clarifications for this new population.

- Q64 / D192 over 297,265 passages. Use all 979 fit questions for scale.
  Fit only the retained 5,113 human pairs (531 informative questions),
  3,434 of them facing negatives outside all retained positive articles.
  Freeze Sibling, Mix, DF and Sham before any readout. Store the actual
  seed 26501 explicitly; the inherited runner's outer seed 23901 is not
  used for role partition, shuffling or bootstrap.
- Bengali words contain combining marks. Python's default word class
  splits many of these, so use NFKC plus case folding, a letter, number
  or underscore to start, then also allow marks and join controls.
  No stemming or removal by frequency. Use the same term positions and
  BM25 formula as L2.65c otherwise, once per query key; check the scorer
  against the existing implementation on synthetic ASCII text and
  an independent hand calculation including marks. Do not choose a
  tokenizer by measured retrieval quality. Use this same channel for
  every lexical or hybrid comparison.
- One readout, all 325 reserved questions over all passages. Unjudged
  passages have zero gain but are **not** negatives for fitting. Report
  no-positive count. Same paired cluster bootstrap, promotion rules,
  negative controls, timing and cost limits as L2.65c. Do not promote
  by strict accuracy, known opponents or subsets. No repeat attempts on
  these readout labels after producing a valid result.

An advance would only justify independent replication, not success
against dense or deployment. A failure against DF or Sham closes this
specific relative-impact learner even if it beats the frozen mix.
