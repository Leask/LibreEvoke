# L1.116: isolate the document mass channel

Historical ESCI US FIT only. No new supervision, search or serving
change. Smoke fold 1, then all five blocks. Reproduce frozen L1.50,
L1.66 collapsed grid and L1.70 within-grid gate. Preserve Q64 and
the D384 support. Report strict FP16 rescoring, not a margin proxy.

For document atom weights d, let m be each unrounded multiplier from
the grid or the within-grid model, and s = sum(d m) / sum(d). The
within-grid adjustment must give the same s as the grid. Fit a single
global scale a from the ratio of totals over unique training documents
only. Compare baseline, a, s, grid, and within-grid. For either m use:

- unit: weighted least-squares projection of m onto [0.5,1.5] with
  weighted mean one. Solve with a common offset and active-set clipping.
- fixed: same projection with mean a, retaining the global channel
  without document-to-document differences in relative mass.
- ratio: m/s, a diagnostic, not a candidate if any multiplier violates
  the original bounds. Check the exact pre-quantization reconstruction.

Record mass error before rounding and max relative FP16 error per arm,
positive finite values, unchanged support, range escapes and per-fold
outcomes. Reproduce historical pooled and component wins. Report W
and net P across reverse dyads, ordinary and agreement wins, by raw
count, component, linked cluster (equal components within cluster),
outside fold 0 and per fold.

Do not call this a document-mass explanation just because one score
increases. At both grid and within-grid levels test whether eliminating
the document scale (fixed vs original) restores agreement at least to
baseline by component and linked cluster, with a concordant component
change for unit; require that scalar alone is worse than global on both
agreement averages. Report changes even if the check fails. For a
bounded candidate require higher W/P vs baseline, global and scalar
pooled, component and linked, higher outside-zero W/P vs baseline,
ordinary and agreement retained at least vs baseline on all three
readings, and no support or bound violation. Compare with the other
strong controls before any escalation. No post-hoc winner promotion.
