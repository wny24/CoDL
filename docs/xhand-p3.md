# P3 · XHAND final evaluation and handoff

## Final paper analysis

The [paper](xhand-paper.md) reports 77 successes on 124 new-scene
trials (62.10%). The original 150-trial protocol below remains the
historical P3 record. The later [supplement](../outputs/p3-extra11/protocol.json)
assigned seeds 20000–20010 to the four final policies with SHA256
`c6998f658c364edcfc1706783e0502d9c7f921c08ab9c4421199d3f3ff63c88b`.
The decision to pool B and the supplement followed both evaluations.
No results were discarded. The 10 reserved trials and 60 reference
trials remain separate. Paired comparisons use the 20 B seeds only.

Both batches call the same P3 worker and the same native seeded reset
in sim.py. The supplement pins the original protocol hash. Comparing
the full model records after changing only the suite list checks
weight hashes, training statistics, calibration, qpos, qvel, policy
configuration and execution override. The horizon and task mapping
also agree. The two batches use the same sampling procedure. Identical
empirical distributions are neither required nor assumed. Native source
was unchanged relative to the original checkout. The archives do not
independently attest every runtime binary at the time of each rollout.

The [offline analysis](../scripts/xhand/p3_combined.py) checks every
result against native termination, video timing, initial joint state and
trace dimensions. Each task has 31 distinct initial pose fingerprints.
The [combined tables](../outputs/p3-combined/results.md) include both
batches separately. See [delivery instructions](xhand-delivery.md) for
the offline reproduction and archive checks.

## Scope and provenance

The four policies were chosen before P3. The [protocol](xhand-p3-protocol.md)
and the machine-readable [assignment file](../outputs/p3/protocol.json)
were frozen before the first test episode at 2026-12-16 04:22:05 UTC.
The SHA256 of the machine-readable protocol is
`57f128ce87dedad52e6cba1236fa36063bba4a4d2035f44003c8d8f1a9fdc156`.
The evaluation uses checkout `bf77f4f6ae11e24dc438699c709777c645385790`
plus the offline scripts. No G2, agent, simulator or native success logic
changed. The protocol binds hashes of the inference code and setup files.
Reporting, packaging and rebuild commands were added after the freeze. There was
no training or checkpoint selection during P3.

### Phase history

- [P0](xhand-p0.md) established deterministic 20 Hz XHAND replay, the
  pre-step observation contract and absolute joint order. All 80 raw
  episodes are separate seed files. Conversion and integrity checks on
  the reserved trajectories occurred before P3. They did not supply ACT
  fitting examples, normalization, policy selection or validation rewards.
- [P1](xhand-p1.md) used two Python environments, headless SAPIEN and
  official LeRobot ACT. Handover's P1 model was retained with an explicit
  50-command override after comparing 25 versus 50 on development scenes.
- [P2](xhand-p2.md) completed all four conversions (61,880 pre-step frames),
  per-task training and automated evaluation. A separate resume check
  reproduced 100 logged updates. Default CanSortDual and LaptopCleanup
  failed every development rollout. LiftTray used the original P2 10k
  checkpoint. Development metrics are excluded from all final tables'
  denominators.
- [P2.5](xhand-p25.md) isolated contact drift, trajectory variation and
  sparse terminal release supervision. Single-demonstration fits succeeded
  on their training scenes. New candidates reached 4/4 and 3/3 on small
  development groups. P3 tested those fixed configurations without further
  adjustments. The experiments do not compare different sources of data
  collection or establish an advantage of autonomous collection.

### Suite design and leakage limits

Suite A has ten reserved demonstrations. The test-root episode indices
are zero-based and every source is a single traj_0. Handover episodes
0–2 use 11, 2, 4. LiftTray episodes 0–1 use 2, 32. CanSortDual episodes
0–1 use 19, 1. LaptopCleanup episodes 0–2 use 10, 2, 35. Seeds are
task-scoped. Only the scene seed is used at reset. No P3 actor opens
a demonstration file. All setups use training seed 0 qpos, qvel and
camera pose. All other inputs are live pre-step observations.

The source lacks reliable augmentation-parent IDs. CanSortDual's two
1378-frame episodes, LaptopCleanup's three 931-frame episodes and
Handover's two 648-frame episodes may have family relationships.
Handover seed 4 has a unique 652-frame duration. For LiftTray, the two
test durations (210 and 211) also occur during training. Duration alone
cannot establish ancestry. The assignment file and episodes.csv include
every equal-duration peer and its split. Same-duration records, even
within a single test set, should not be assumed independent.

Suite B has 20 generated scenes per task. Integer seeds 10000–10019
were proposed during P2. The union of archived demonstration, policy
and reset-probe seeds had maximum 1003. The simulator created new object
poses on reset without consulting an expert trajectory. No feasibility
screening by task performance was allowed. Scene fingerprints cover
all initial object poses. They support paired comparisons alongside
the identical task, initialization vectors and timing. They do not
establish reachability or exhaustive coverage. The four policies share
only the inference interface. They were trained independently.

## Training audit

### When the VAE changed

The [lineage table](../outputs/p3/lineage.csv) was reconstructed from
checkpoint configs, safetensors keys and archived training arguments.
In P2, CanSortDual used a CVAE with dropout 0.1 for both 1e-4 and 3e-5.
The latter has a smaller main learning rate only. The first P2.5
single-episode diagnostic disabled the VAE. The first multi-episode
stage of the **selected** no-VAE branch was `aligned`. Its warm start
used the P2 low-rate model. All 166 shared state entries were retained
for loading and 32 VAE-specific entries were excluded, including a
positional buffer. The optimizer and cosine schedule were restarted.
Official ACT uses a zero latent at evaluation in either configuration.

| Branch | Parent | Main LR | Updates | VAE / dropout | Sampling and labels |
|---|---|---:|---:|---|---|
| P2 default | ImageNet | 1e-4 | 10000 | on / 0.1 | All starts, masked suffix |
| P2 low | ImageNet | 3e-5 | 10000 | on / 0.1 | Same as default |
| aligned | low | 3e-5 | 2500 | off / 0 | Stride 50, masked suffix |
| release | aligned | 1e-5 | 1200 | off / 0 | Stride 50, artificial hold suffix |
| anchor | aligned | 1e-5 | 1200 | off / 0 | As release plus six copies of each terminal query |
| anchor_fast | aligned | 3e-5 | 1200 | off / 0 | As anchor, rate changed |
| anchor16 | aligned | 1e-5 | 1200 | off / 0 | As release plus 16 copies of each terminal query |
| tail | low | 1e-5 | 1600 | on / 0.1 | All starts, hold and 300 extra starts per episode |
| long | ImageNet | 2e-4 | 3500 | off / 0 | 200-step stride and chunk, FP32, state noise |

The ablations are branches. In particular, anchor16 did not continue
from release, anchor or anchor_fast. The low-to-aligned change combines
architecture, dropout, optimizer restart, extra training and query stride.
P3 contrasts the full configurations. It cannot attribute effects
independently to those changes. LaptopCleanup retained the CVAE in
both P2 and wide. Its wide fine-tune changed the resolution and training
RGB statistics, filtered paths (ten episodes for gradient updates),
restarted optimization at 3e-5 and added 2000 steps. The entire P2
training split supplied the original model and normalization statistics.
See P2.5 for the intermediate all_paths and compact controls.

### What counts as a demonstration

For a truncated episode with n frames, the final observed action at
index n−1 produced the first native success. A query starting at n−30
has 30 real actions available. For anchor16 the remaining 20
positions of that extra query are synthetic copies of the last target.
The same holding rule also applies to incomplete ordinary windows.
It creates neither images nor real post-success samples. This rule
affects training labels only. It never forces an action at evaluation.

The [supervision audit](../outputs/p3/supervision.json) reconstructs
the sampling pool before random draws with replacement.

| Pool component | Windows | Recorded label occurrences | Artificial occurrences |
|---|---:|---:|---:|
| Ordinary stride-50 starts | 398 | 19350 | 550 |
| Extra terminal starts | 256 | 7680 | 5120 |
| Combined | 654 | 27030 | 5670 |

There were 19350 distinct training frames. The 7680 additional recorded
occurrences re-use labels. Artificial labels constitute 17.34% of pool
positions. This fraction describes the pool, not an exact count of random
draws in individual batches.

## Reproduction

Use a Linux checkout with the original native resources, CUDA-compatible
PyTorch, NVIDIA headless Vulkan, FFmpeg with libx264, and Python 3.11.18.
Use the [P2 installation procedure](xhand-p2.md), including the cached
ResNet18 ImageNet weights. The frozen model package includes the simulator
environment lock. Install the ACT and simulator dependencies separately.
Dataset redistribution is outside this handoff.

```bash
uv venv --python 3.11.18 .venv-crosseef
uv venv --python 3.11.18 .venv-act
uv pip install --python .venv-crosseef/bin/python -r outputs/p3/requirements-sim.txt
uv pip install --python .venv-act/bin/python -r scripts/xhand/requirements-act.txt
bash scripts/xhand/pipeline.sh verify
```

For an independent reproduction, unpack the model package on a clean
checkout. The frozen protocol, seven inference directories and preprocessed
training logs are sufficient for evaluation. The evaluation command
verifies the manifest and skips already completed records. It does not
need the training data. To regenerate reports from the delivered results,
also unpack the evidence package. Do not mix a new evaluation and existing
evidence in one output tree.

```bash
bash scripts/xhand/pipeline.sh evaluate
bash scripts/xhand/pipeline.sh report
```

The following separate commands are for a new training reproduction.
Start with the four extracted raw directories in datasets/data-xhand
and empty conversion destinations. The data command includes a separate
320 × 240 LaptopCleanup train root. Training writes to outputs/rebuild,
which must be absent. The combined rebuild command runs both stages.
Newly trained weights never replace the P3 models or authorize retesting
the final scenes. GPU kernels and dependency changes may affect fresh
training results. The current P3 run used the original frozen weights.

```bash
bash scripts/xhand/pipeline.sh data
bash scripts/xhand/pipeline.sh train
# Alternatively, on a fresh checkout with raw inputs
bash scripts/xhand/pipeline.sh rebuild
```

## Outcome interpretation

Use [results.md](../outputs/p3/results.md) for the numeric tables,
confidence intervals, training costs and per-checkpoint hashes. The
[paired file](../outputs/p3/paired.csv) retains every baseline comparison.
The [episode file](../outputs/p3/episodes.csv) includes simulated seconds,
wall time, clipping and video paths. The [paper text](xhand-paper.md)
gives the analysis and [delivery manifest](xhand-delivery.md) lists
packages, checksums and suggested commits.

An external SIGTERM interrupted four concurrent CanSortDual anchor16
workers on B seeds 10014–10017. None had emitted an outcome. The runner
retained their partial videos and error records under attempt_1 and
completed attempt_2 under identical settings. No completed failure was
rerun. The interruption cause beyond exit status 143 is unknown.

The diagnostics describe observable milestones. They cannot isolate the
causal role of sensor resolution, controls, contact physics or individual
model components. A correction at one joint marks the whole command as
clipped. Scalar correction frequencies and peak amplitudes clarify the
size of this effect. Wall times include contention between up to four
workers and cannot serve as single-policy deployment latency estimates.

| Task | Development | A | B | B timeout | Main limitation on B |
|---|---:|---:|---:|---:|---|
| Handover | 4/5 | 2/3 | 15/20 | 25% | Three lifts failed, two transfers missed |
| CanSortDual | 4/4 | 1/2 | 17/20 | 15% | Two blue placements failed, one red placement was lost |
| LaptopCleanup | 3/3 | 1/3 | 6/20 | 70% | Fourteen sweeps missed the keyboard |
| LiftTray | 3/3 | 2/2 | 14/20 | 30% | Zero continuous holds among 14 native successes |

All 150 allocations completed, with no invalid resets or unresolved
exceptions. Each of the 60 paired scene fingerprints matched. Against
both CanSortDual controls, anchor16 gained 17 successes and lost zero.
Red and blue final membership reached 19/20 and 17/20. LaptopCleanup
wide gained four and lost three against P2. The effect is too small to
conclude reliable improvement. All 20 screens closed, nine mice lifted
briefly and none satisfied the pinch proxy. The primary endpoint remains
native success. No model or parameter was changed after seeing the tests.

The training loops along the four selected lineages totaled 1313.36 s
before rounding individual entries. This excludes unsuccessful branches
and comparison runs. The selected models were already trained before P3.
