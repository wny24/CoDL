# XHAND ACT progress

## Run context

- Base commit `bf77f4f6ae11e24dc438699c709777c645385790` on `act-xhand`.
- [P0 replay contract](docs/xhand-p0.md) and [P1 commands and settings](docs/xhand-p1.md).
- Simulation uses Python 3.11.18, SAPIEN 3.0.3, CPU PhysX and headless Vulkan.
  Training uses a separate Python 3.11.18 environment with LeRobot 0.4.4,
  PyTorch 2.9.1+cu128 and torchvision 0.24.1. See the
  [training environment lock](scripts/xhand/requirements-act.txt).
- Local GPU is an RTX 4060 Laptop with 8 GiB. No remote training or Hub upload.
  Keep datasets and output artifacts out of Git.

## P0

All 80 demonstrations across four tasks reproduced pre-step joint states
and post-step flags. Six ended after losing success. Their HDF5 files
contain no RGB. Only 17 have camera calibration. Privileged trajectories
are unsuitable for time-aligned image reconstruction.

## P1 — Handover

- Replayed all 27 demonstrations to first success. Kept 17,488 of 17,673
  actions. Verified every retained joint position, velocity, reward and
  termination against the source. Captured RGB in the simulator before stepping.
- Reopened all three compressed LeRobot datasets. Every pixel, qpos, action,
  frame index and timestamp passed the conversion checks. Only measured
  positions and RGB enter ACT. Reaggregating the 19 training episodes with
  LeRobot reproduced the normalizer statistics. Direct float64 standard
  deviations differ from LeRobot's float32 moments by up to 0.00021 rad.
- Verified the simulator transport against training seed 0. All 650 frames
  matched the recorded replay. Replaying validation seed 12 with the fixed
  seed 0 pose reached success one step early. This is a diagnostic replay
  and is excluded from policy outcomes.
- The 500-step smoke run saved and strictly reloaded a 38-output policy.
  The seed 12 policy rollout timed out at 800 steps without clipping.
  Optimizer, CUDA RNG and cosine schedule were restored for continued training.

### Local evidence

| Path | Contents |
|---|---|
| `datasets/act-handover/` | Separate train, val and test roots, seed manifest and camera setup |
| `outputs/p1/convert.log` | Three completed round-trip checks |
| `outputs/p1/loss_*.csv` | Step, elapsed time, loss, L1, KL, LR and peak memory |
| `outputs/p1/step_*/` | Weights, model config, train stats, training seeds and camera setup |
| `outputs/p1/smoke_eval/` | 500-step policy video, trace and native outcome |
| `outputs/p1/step_10000/validation/` | Per-seed videos, predictions, summaries and aggregate success |
| `outputs/p1/metrics.json`, `outputs/p1/loss.png` | Consolidated resource usage, results and training curve |

### Results on 2026-12-15

Training used 16,379,174 parameters, batch 16, 50-step chunks and 25-step
execution. See the P1 settings table for architecture and optimization.
The saved config's use_amp field is the LeRobot CLI default. This driver
explicitly enters CUDA BF16 autocast during training. Evaluation uses float32.

| Stage | Training seconds | Updates/s | Last 100 total loss | Last 100 action L1 |
|---|---:|---:|---:|---:|
| 1–500 | 11.90 | 42.02 | 0.31038 | 0.18566 |
| 501–10,000 | 221.66 | 42.86 | 0.09803 | 0.04146 |

Total optimizer-loop time was 233.56 s. The second stage briefly shared
the GPU with validation inference on the smoke checkpoint. Peak allocated
memory was 1,428 MiB, peak reserved memory 1,536 MiB and peak sampled
training process usage 1,676 MiB (nvidia-smi, two-second sampling).
No OOM or nonfinite loss. The compressed dataset occupies 880.82 MiB.
The ACT virtual environment has 7.9 GiB apparent size, with package files
shared with the uv cache where supported. Each model weighs 62.63 MiB.
The mean per-seed first-action validation MAE on recorded inputs fell
from 0.0173 to 0.0056 rad.

**Native validation at step 10,000, 25 actions per query: 1/5 (20%).**

| Seed | Outcome | Steps | Can rise (m) | Closest XY distance (m) | Clipped steps |
|---|---|---:|---:|---:|---:|
| 12 | Success | 635 | 0.249 | 0.106 | 408 |
| 26 | Timeout | 800 | 0.229 | 0.397 | 336 |
| 27 | Timeout | 800 | 0.236 | 0.390 | 547 |
| 3 | Timeout | 800 | 0.234 | 0.394 | 507 |
| 8 | Timeout | 800 | 0.006 | 0.741 | 116 |

All five MP4 files decoded at 20 Hz with the expected number of frames.
Seeds 26, 27 and 3 stalled around the handoff. Seed 8 barely lifted the
can. Only index bend joints needed clipping, at most 0.00361 rad. The
native verifier can fire while the object is still held. No separate
test-set performance or stable-release claim is justified. Test seeds
remain reserved. No other task was trained.

**Single validation comparison at step 10,000, 50 actions per query: 4/5 (80%).**

With identical weights and seeds, the full chunk reached native success on
12, 27, 3 and 8 at steps 624, 664, 658 and 696 respectively. Seed 26 timed
out after 800 steps, with 0.270 m rise and a closest horizontal distance of
0.395 m. Only the two index bend joints clipped, by at most 0.00364 rad.
The five additional videos and metrics are in `outputs/p1/execute50/`.
The saved model still defaults to 25. Reproduce the comparison with
`--execute 50` as documented. This was a validation-driven comparison with
five similar seeds, not an independent test estimate. Freeze the inference
setting before any test evaluation. The 50-step schedule is the leading
candidate. Investigate stalls near contact before scaling training.

The local P1 output directory occupies about 577 MiB including checkpoints,
optimizer states, logs and videos. Temporary NPZ render buffers and duplicate
Arrow caches were removed after verification. Dataset access may regenerate
roughly 881 MiB of Arrow cache.

## P2 — four-task development evaluation

See [experiment settings, commands and failure analysis](docs/xhand-p2.md)
and the [local model and video index](outputs/p2/index.md). The latter is
generated by `scripts/xhand/summary.py` and intentionally ignored by Git.

The same offline scripts now handle all four XHAND tasks through XHAND_TASK.
Handover is the default. P1 model hashes matched for all five checkpoints.
The simulator and G2 remain unchanged. All training ran locally on the
RTX 4060 Laptop. GPU peaks below are PyTorch allocations for training.

| 10k baseline | Validation at 50 | Horizon | Seconds | Peak MiB | Last 100 mean loss |
|---|---:|---:|---:|---:|---:|
| Handover | 4/5 | 800 | 233.56 | 1427.98 | 0.09803 |
| CanSortDual | 0/4 | 1800 | 283.48 | 1990.61 | 0.14807 |
| LaptopCleanup | 0/3 | 1200 | 248.94 | 1233.10 | 0.09139 |
| LiftTray | 3/3 | 300 | 282.20 | 533.35 | 0.05939 |

- Converted and checked 53 more episodes with 44,392 pre-step frames,
  bringing the total to 80 episodes and 61,880 frames. Train-only statistics,
  joint ordering, exact physics replay and first-success cutoffs were checked.
  Duration and command similarity are proxies for missing augmentation IDs.
- The P1 resume control reproduced 100 consecutive updates. All baseline
  runs had 117 optimizer tensor counters and the scheduler at 10,000.
  P2 checks gradient presence and parameter changes in both groups.
- LiftTray succeeded at all three candidate checkpoints. LaptopCleanup
  closed the screen without placing the mouse. CanSortDual failed to
  deposit either can in the baseline. Shorter action queues did not
  rescue either task. LaptopCleanup temporal ensembling also failed.
  Both failed training-scene controls despite exact first-chunk deployment
  agreement. Fixed-start demonstration replay failed on two validation
  seeds across these tasks. These cases stay in the denominator.
- No reserved policy rollouts or test errors. Only development seeds
  1001–1003 were probed for new scene sampling. The proposal for P3
  remains pending. No P3 run has started.
- One additional 10k CanSortDual run at 3e-5 took 235.23 s after a
  separate interrupted attempt (122.83 s logged). First 5200 updates
  matched on restart. At 50 actions per query the red can ended in
  the correct bin on 4/4 seeds, compared with 1/4 at 25. Neither
  schedule sorted the blue can. Both scored 0/4 on the native task.
  See [partial progress](outputs/p2/CanSortDual/lr3e5/val_10000_50/seed_12.mp4).
- All 58 validation videos and traces across 16 configurations passed
  the summary checks. Zero-success selections are reference checkpoints.
  Local checks passed for finite weights, artifact links, hashes,
  training counters, Python compilation and Ruff. No files staged.

## P2.5 — targeted ACT diagnostics and refinement

[Experiment report and commands](docs/xhand-p25.md) ·
[Local model selection and hashes](outputs/p25/selected.json) ·
[Every evaluation](outputs/p25/results.csv) · [Training](outputs/p25/training.csv)

| Policy | P2 fixed validation | P2.5 fixed validation | Candidate | RGB | Query length |
|---|---:|---:|---|---|---:|
| CanSortDual | 0/4 | 4/4 | anchor16/step_1200 | 192 × 144 | 50 |
| LaptopCleanup | 0/3 | 3/3 | wide/step_2000 | 320 × 240 | 50 |

- CanSortDual uses P2 low-rate weights, 2500 deterministic ACT updates
  on chunk boundaries, then 1200 updates emphasizing the last release.
  Both cans reached their matching boxes on every validation scene.
- LaptopCleanup uses 2000 updates from P2 on 10 compact-path episodes.
  Re-rendering at 320 × 240 improved 2/3 to 3/3. All screens closed
  and all mice reached the keyboard by sweeping. None met the strict
  sustained pinch proxy. No task predicate changed.
- Both single-demo controls reached success on training seed 0 with
  200-command chunks. Matched validation starts were diagnostic only.
  Both selected policies reproduced identical states and predictions
  on reload across the seven validation scenes. No repeat is counted
  as an independent success.
- Training used 1432.18 cumulative loop seconds across 16 runs on the
  local GPU. No large schedule was needed. The original P1 and P2
  artifact hashes were preserved. No G2 or native simulator changes.
  The small repeatedly inspected validation sets cannot estimate
  generalization. Reserved and P3 scenes remain unused. Stop at P2.5.

## P3 • Final evaluation closed on 2026-12-16

- Before testing, [the protocol](docs/xhand-p3-protocol.md) bound four
  primary policies and three comparators. The SHA256 of protocol.json is
  `57f128ce87dedad52e6cba1236fa36063bba4a4d2035f44003c8d8f1a9fdc156`.
  The runner completed 10 reserved, 80 new and 60 comparison trials.
  Four interrupted attempts were archived and retried once. No scene
  replacements, invalid resets, unresolved errors or post-test tuning.
- Reserved A and new B success counts respectively were Handover 2/3
  and 15/20, CanSortDual 1/2 and 17/20, LaptopCleanup 1/3 and 6/20,
  LiftTray 2/2 and 14/20. B used seeds 10000 through 10019 per task.
- All paired scenes matched. CanSortDual gained 85 percentage points
  over both P2 controls. LaptopCleanup gained five points (four wins,
  three losses). No sustained mouse pinch or continuous two-second tray
  hold was observed for either A or B with the selected policies.
- See [P0–P3 summary](docs/xhand-p3.md), [paper](docs/xhand-paper.md),
  [trial tables and figures](outputs/p3/results.md), [video examples](outputs/p3/examples.md)
  and [release and repository contents](docs/xhand-delivery.md).
  Rebuild reports with `bash scripts/xhand/pipeline.sh report`.
  Final suites are exhausted. No further experiments are scheduled.

## Final paper analysis · two frozen cohorts

The [paper](docs/xhand-paper.md) uses **77/124 (62.10%)** as its main
result. After observing both batches, we combined the original 20 and
supplemental 11 scenes for each task. Both seed lists had been fixed
before their own rollouts. This reporting change used saved evidence only.

| Task | P3 B | Supplement | Combined | 95% Wilson |
|---|---:|---:|---:|---:|
| Handover | 15/20 | 4/11 | 19/31 (61.29%) | 43.82–76.27% |
| CanSortDual | 17/20 | 10/11 | 27/31 (87.10%) | 71.15–94.87% |
| LaptopCleanup | 6/20 | 4/11 | 10/31 (32.26%) | 18.57–49.86% |
| LiftTray | 14/20 | 7/11 | 21/31 (67.74%) | 50.14–81.43% |

Ten reserved and 60 comparator trials remain separate. The paired
comparison denominator stays at 20. Tray seed 20005 met native clearance
after flying free at step 2. Continuous holds were 0/21. LaptopCleanup
had zero sustained pinches. See [the combined tables](outputs/p3-combined/results.md)
and [release instructions](docs/xhand-delivery.md). Run
`bash scripts/xhand/pipeline.sh combined` to audit the 194 saved outcomes.
