# L2.66a: Can denser judgments support the locked article comparison?

[Series](l2-series.md) · [Swahili result](../l2-65a-article.zh.md) · [Frozen rules](l2-65a-article.md)

Swahili TRAIN had only 478 of 1,138 fit topics with both grades *before*
the overlap purge. That is already below 512. Do not resplit, relax
article isolation or mine unlabeled negatives. Instead take the next
smallest [MIRACL collection](https://huggingface.co/datasets/miracl/miracl-corpus),
Bengali: 297,265 passages, 1,631 topics and 16,754
[TRAIN judgments](https://huggingface.co/datasets/miracl/miracl),
about 10.3 per topic instead of 4.9. A higher density does not guarantee
enough topics retain both labels. No pooling or readout on Swahili.

Pin the three public TRAIN/corpus identities at the same repository
revisions as before; verify sizes, Git blob and LFS hashes, passage keys,
topic and judgment coverage. No dataset code, official dev/test or
new model runs here. Use exactly the L2.65a grouping, seed, purge and
thresholds (512 fit opposition, 384 outside-article, 320 readout groups).
Report counts before and after purge, by topic and normalized question.
Require the *group* floors too, and zero missing fit judgments before
purge. On failure, close this supply experiment rather than search
over random seeds. All raw data stays on Rio. No inference about
model capability from eligibility. Passing allows only a separate lock
for Bengali tokenization, mSlideOn and the L2.65c mechanism. The corpus
and pretraining may overlap; nothing here is a blind confirmation.
