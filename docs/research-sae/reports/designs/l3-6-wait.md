# L3.6d: one supervisor, one external wait

2026-12-29 UTC, before the L3.3 terminal. Operational precondition for
[L3.6c](../l3-6-runner.zh.md) and [L3.5c](../l3-5-pilot.zh.md). No change to
the training, scoring, drift or cost criteria. No live execution in this test.

Hypothesis: the operator can produce independent, replayable evidence for each
of tx, ty, tg and th without touching the frozen bundles or using an exit file
as a proxy for wait(2). Neither bundle supplies its own parent. A missing
parent witness is not recoverable from a log, a matching PID or a done file.

- Freeze the two existing manifests and the three parent source pins. Use
  the dedicated L1 environment and explicit supervisor imports before the
  supervisor constructs its own worker environment. No temporary worker
  directory, shell, automatic successor, discovery of approvals or retries.
- Each call requires a fresh name, explicit pins from separate review and
  both locks for admission. Release review locks before the real supervisor
  competes for the same locks; the supervisor's nonblocking acquisition,
  health checks, tracking veto, limits and single-writer controls still apply.
  Refuse stale artifacts, stopped inputs, altered packages and bad lineage.
- tx after a reviewed te3301 terminal; ty after tx's projection and wait;
  tg only after independently verified ty, both waits, chronology and
  approval of its unscored zero-drift audit. th after reviewed tg mapping,
  launch and wait. No th on an occupied GPU. Do not extend beyond the pilot.
- The actual parent must wait on the direct supervisor child and durably
  create canonical, exclusive wait bytes even for nonzero exit or missing
  terminal. A zero outer exit is not acceptance. No post-hoc reconstruction.
- Test real process identity and canonical bytes against existing consumers
  with synthetic fixtures only. Include drift with clean exit, forged or
  missing wait, duplicate admission, busy locks, changed source and a
  failing subprocess. Verify both manifests and the existing regression
  suite. Any acceptance of a negative control blocks use. No real scoring,
  private data, device, independent evaluation or transfer to Rio in this
  rehearsal. Only serial CPU tests in the existing local scratch directory.
