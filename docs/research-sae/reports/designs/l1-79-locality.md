# L1.79: boundary locality versus component weighting

Do the held loss/decision differences of L1.78 come from the objective
or concentration of comparisons? Keep the L1.77 document basis and
same ordinary human comparisons. Fix the parameter norm in each fold to
its training-only L1.77 initial step; report actual FP16 mass shifts
separately. No new documents, reranker, teacher or test data.

Cross equal component vs equal comparison and logistic vs negative
smoothed ordinary wins. Primary is local with equal component weight.
Use sigmoid(m / tau) as the smooth win, with tau the component-balanced
RMS change in continuous ordinary training margins caused by the
original L1.77 step. At zero, the descent vector for negative wins
weights rows by sigmoid(m/tau)*sigmoid(-m/tau). The common factor
1/tau cancels in normalization. Keep tau and step identical across
arms. Retrain a within-document permutation control at the same norm.
Verify the ordinary component gradient reproduces L1.77. Report
effective number of comparisons from squared normalized influence,
not as independent labels.

Historical FIT block 1 then all five. Recompute actual held FP16
wins, net and agreement. Require primary reversal component and pooled
wins and net higher than L1.50, frozen, permutation and L1.77; no
linked decline vs L1.50 or loss on component and pooled ordinary or
agreement vs L1.50. Report localization effects within each weighting,
not just a best arm. Secondary arms cannot be promoted, held judgments
never set bandwidth, mass or direction.
