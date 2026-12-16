# XHAND final evaluation protocol • 2026-12-16

Freeze before the first evaluation. The binding machine-readable
protocol is outputs/p3/protocol.json with its SHA256 sidecar and
a copy of this text. It contains all episode assignments, frozen
input and training-statistics checksums, camera matrices, initial
joint vectors, code hashes, model paths and inference overrides.
No checkpoint, normalization, inference, seed or horizon changes after
the first evaluation. No training. The original development cohorts
are separate from both final suites.

| Task | Final weights | RGB | Horizon | A seeds |
|---|---|---|---:|---|
| Handover | P1 step_10000 | 192 × 144 | 800 | 11, 2, 4 |
| LiftTray | P2 step_10000 | 192 × 144 | 300 | 2, 32 |
| CanSortDual | P2.5 anchor16 step_1200 | 192 × 144 | 1800 | 19, 1 |
| LaptopCleanup | P2.5 wide step_2000 | 320 × 240 | 1200 | 10, 2, 35 |

A uses the complete reserved seed list in each P2 test metadata root.
Each source file has one traj_0. Original duration is a proxy for a
possible augmentation family. Parent identity is unknown. A was prepared
and integrity-checked during data conversion, never used for ACT fitting,
selection or development policy trials. No trajectory loading at evaluation.

B uses consecutive previously unused task-scoped integer seeds 10000–10019
inclusive, one native random reset per seed and model. This is the same
list proposed in P2. Evaluate the four final policies and the original
P2 10k 1e-4 CanSortDual and LaptopCleanup baselines. Include P2 CanSortDual
10k 3e-5 to isolate the intermediate learning-rate change. Baselines use
their trained 192 × 144 input and calibration. Compare paired reset
fingerprints, wins, losses, ties and absolute success-rate differences.
Report each suite separately. No pooling with development or repeated
rollouts. The 150 assigned trials include 10 in A, 80 primary B and
60 comparison B. Do not rerun policy failures, select seeds, exclude
difficult scenes or replace failures. Infrastructure errors receive
at most one same-configuration retry with separate artifact directories.
Invalid initial state (nonfinite poses, missing objects or native success
at reset) is recorded without replacement. Preserve exceptions. Primary
denominator is assigned trials, including missing/error trials as zero
success. Also report completed trials and success among those. Timeouts
are horizon terminations without success. Native success on the last
tick counts. Use two-sided Wilson score limits with z=1.95996398454
on assigned trials. Intervals describe binomial uncertainty only and
do not correct for correlated scene families.

Use local SAPIEN XHAND, xarm7_xhand, absolute PD at 20 Hz and 24 physics
steps per control. Native scene generation and its interpolation state
are preserved. Use the frozen training seed 0 measured qpos and qvel
and fixed base pose on every reset. The pinhole camera scales fx and fy
by W/640 with principal point ((W-1)/2,(H-1)/2), near/far 0.05/10 m.
ACT consumes only pre-step RGB and 38 measured joint positions through
the frozen training processors. Reset the official policy at every
episode. Chunk length 50, execute 50, no ensembling, eval mode, CUDA
FP32 inference. This overrides Handover's saved execute value of 25.
Each output is a 38-vector of absolute targets clipped to native bounds.
Record fraction of commands with at least one correction, fraction
of scalar targets corrected and maximum absolute correction in radians.

First native success ends primary measurement. Report successful steps,
simulated seconds (steps/20), loop wall seconds to outcome and separate
end-to-end worker time including setup and encoding. Retain video and
compressed traces for all completed trials. Object and contact evidence
is simulator-side logging only. No scene-specific behavior. Identify
failure by the last missing milestone, as a diagnostic description.

- Handover records hand contacts, a contact lift and whether the can
  center approaches within 10 cm horizontally of the destination.
  Native placement tests the lower-quarter point of the can.
- CanSortDual records hand contact, lift and final matching-bin membership
  per can. Both must simultaneously meet the native condition.
- LaptopCleanup records screen closed and mouse on keyboard separately.
  Surface travel sums horizontal mouse path while touching a hand with
  rise at most 2 cm. A push is at least 2 cm travel, a sweep at least
  10 cm (subset). Report short pushes separately. A contact lift is
  above 2 cm while touching a hand for three consecutive control ticks.
  Pinch additionally requires thumb and another finger without table
  support throughout. Stable pinch requires ten such ticks. These
  proxies may overlap. Placement alone does not establish grasping.
- LiftTray records whether bottom clearance passed 2 cm and the original
  5 cm first-success threshold. On success, continue the same ACT queue
  for 40 additional ticks. Require bottom clearance strictly above 5 cm
  throughout for the supplementary 2-second hold. No reset or target
  override. Report conditional on first success and on assigned trials.
  Exclude these extra frames from all primary metrics.
