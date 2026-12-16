# P2.5 — XHAND failure analysis and ACT refinement

Development only. Preserve the [P2 protocol](xhand-p2.md), native
success predicates, P1/P2 artifacts, G2 and simulator code. Training
and evaluation used the local RTX 4060 Laptop. All new artifacts are
under `outputs/p25` and `datasets/act-laptopcleanup-320`. No cloud jobs.

## Design

The only input features are pre-step base RGB and measured 38-joint
positions. Official LeRobot 0.4.4 ACT predicts 38 absolute targets.
The simulator clips to native limits. It runs 24 physics steps per
20 Hz command. No time, seed, object coordinates, target actions or
contact data enter inference. The fixed evaluation starts both arms
from the same task-specific training seed 0 qpos and qvel as P2.
CanSortDual uses seeds 9, 12, 24, 42 with 1800 commands. LaptopCleanup
uses 4, 26, 29 with 1200. No reserved or P3 scene was used.

There are three distinct cohorts in the [results](../outputs/p25/results.csv).

- **fixed** is the only selection cohort. P2 refers to CanSortDual
  3e-5 and LaptopCleanup 1e-4 at 10k, both with 50 actions per query.
- **demo** is an initialization sensitivity check with those same models.
  Only frame-zero robot positions and velocities are substituted at
  reset, uniformly across validation scenes. No future observations are read
  by the executing policy.
- **train** measures single-episode fitting. Only seed 0 contributes
  training batches, with the original train-split normalization reused.
  Its demonstrated start matches the fixed evaluation start. The
  single-episode models start from ImageNet or their own earlier weights.

We replay saved raw predictions offline under identical clipping.
`stages.py` checks all 38 pre-step positions for bitwise equality
at every tick and checks the native terminal result. It stores object
positions, hand contacts and stage flags in per-seed NPZ files.
These observations are exclusively for retrospective measurement.
A contact lift requires the object's center to rise over 2 cm from
reset while touching a hand for at least three consecutive commands.
For the mouse we also require simultaneous thumb and other finger
contact without table support over that interval to call it a grasp.
This conservative proxy can miss brief grasps. A moving object can
be struck or pushed without being held. The demonstration can push
the mouse onto the laptop without any sustained grasp. Red/blue,
keyboard and closed refer to final native subconditions. A brief
crossing or isolated stage never counts as a task success.

## What failed

With exact recorded starts and actions, all 20 development demonstrations
for CanSortDual and all 15 for LaptopCleanup reached first success.
P2 fixed-start action replay reached 3/4 and 2/3 validation successes.
In the policy comparison, matched starts changed CanSortDual from
0/4 to 0/4, with red retained in only 2/4 instead of 4/4. LaptopCleanup
changed from 0/3 to 1/3. Seed 26 succeeded in 805 steps when its
0.05294 rad right-arm start difference was removed. The other two
initializations already matched. This result is reported separately.

### CanSortDual

The baseline lifted red 4/4 and blue 3/4. On seed 42 blue never rose
more than 3 mm. On the other three seeds blue ended above its box,
still held. At aligned query training (run `aligned`) all four blue
cans were lifted. Their final world heights were 1.150–1.152 m.
The last left-hand target at zero-based index 13 stayed near 0.95 rad.
Across training demonstrations the release occurs in roughly the
last eight actions. For example, training seed 11 goes from 0.964
to 0.615 rad. Only three of its final 60 targets fall within a mean
0.03 rad of the final left-side command. At a stationary query in
each aligned rollout, the nearest measured state in demonstration 11
by train-normalized L1 occurred at frames 1184–1188 of 1220.
These observations motivated terminal-window supervision.

The 16 training trajectories span 1115–1221 steps to first success.
All validation trajectories take 1442. Blue hand contact typically
starts around frame 620 in training versus 845 in validation.
Synchronous differences include timing shifts. In the P2 baseline,
the mean action error in frames 650–949 was 0.0251 rad from recorded
query observations versus 0.1117 rad during rollout. In the final ten
frames even the recorded-observation prediction had 0.0252 rad error.

### LaptopCleanup

Raw mouse center x ranged from about −38 to +22 mm in training.
Validation started at +21.5, +28.9 and +26.3 mm on seeds 4, 26 and
29 respectively. Two scenes exceed that training range. A pinhole
projection of all development starting centers spans just 2.9 by
5.8 pixels at 192 × 144 or 4.8 by 9.6 pixels at 320 × 240. The
[base view](../outputs/p25/camera.jpg) shows the hand occluding part
of the mouse during interaction. The raw HDF5 contains wrist intrinsics
without wrist frames or camera poses. No calibrated wrist view was
available for direct reuse. The 320 experiment rerendered the same
12 training episodes (9827 frames) using the original camera pose,
scaled focal length and exact physics checks. Every frame passed
LeRobot round-trip verification. The 320 run uses its own train RGB
statistics. State/action statistics match the 192 training root.

Training right joint 4 peaks near 3.927 rad on two trajectories,
versus 2.878–3.021 rad on the rest. The compact-path experiment
excludes entire trajectories with peak command above 3.7 rad during
fine-tuning. The threshold lies in the training distribution gap.
Both groups contributed to the original P2 weights and train statistics.
The P2 policy often closed the screen and then missed the final sweep.
For frames 350–599 the mean absolute error from recorded observations
was 0.0196 rad versus 0.1273 rad in the rollout. For 600–719 this
grew to 0.0267 versus 0.2273. With compact-path fine-tuning these
became 0.0184 versus 0.0599 and 0.0251 versus 0.1339 respectively.
See `analysis/<run>/errors.json` for each scene. These errors use the
same time indices and do not remove timing drift.

### Single-episode controls

The first deterministic 50-command runs failed on both training
scenes despite small recorded-observation errors. For example,
LaptopCleanup at frames 720–786 had 0.0026 rad recorded versus
0.2352 rad deployed error. Switching to 200-command queries,
FP32, and normalized qpos noise of 0.05 during fitting enabled
CanSortDual to finish in 1205 steps. Its red and blue lift events
began at steps 211 and 748. LaptopCleanup still failed. At frame
600 its mouse was about 1 cm away from the demonstration position
and the subsequent sweep missed. Continuing the same 200-command
model without noise succeeded at update 500 in 792 steps. The final
1600-update checkpoint struck the mouse off the table. Both are
retained. Multiple settings changed in the long-query controls, so
their effect cannot be attributed exclusively to chunk length.

## Reproduction and audit

Use the two local environments and verified P2 data from the
[P2 installation instructions](xhand-p2.md). This is an offline
experiment extension in `scripts/xhand`. No robot services, planner
tools, native assets, task definitions or controller gains changed.
The only simulator extensions are in the offline evaluation process.
Set XHAND_WIDTH=320 on both training and inference for the wide model.
The default remains 192. Evaluation rejects mismatched camera settings
and non-development scenes for these two tasks. Use a fresh output
location for a new run. P2.5 outputs include an executable command list
[reproduce.sh](../outputs/p25/reproduce.sh) for a fresh P2.5 run after
P2. Keep that list outside the output root when recreating experiments.

Use the following commands to prepare the separate higher-resolution
training root and reproduce the LaptopCleanup comparison on a fresh P2
checkout. The first block only needs to run once. Never rerender over
a populated dataset. Unset XHAND_WIDTH when using the P2 data.

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
unset DISPLAY WAYLAND_DISPLAY CROSS_EEF_SIM_NO_RENDER XHAND_WIDTH
T=.venv-act/bin/python
P=.venv-crosseef/bin/python
F=scripts/xhand
D=outputs/p25
export XHAND_TASK=LaptopCleanup
XHAND_WIDTH=320 "$P" "$F/sim.py" --workers 3
XHAND_WIDTH=320 "$T" "$F/convert.py" --splits train --clean
for name in all_paths compact wide; do
    export XHAND_WIDTH=192
    flags=()
    if [ "$name" != all_paths ]; then flags+=(--compact-path); fi
    if [ "$name" = wide ]; then export XHAND_WIDTH=320; fi
    dir="$D/$XHAND_TASK/$name"
    "$T" "$F/train.py" --warm outputs/p2/LaptopCleanup/step_10000 \
        --lr 3e-5 --steps 2000 --schedule 2000 --out "$dir" "${flags[@]}"
    "$T" "$F/evaluate.py" "$dir/step_2000" --out "$dir/fixed" --workers 4
    XHAND_WIDTH=192 "$P" "$F/stages.py" "$name" "$dir/fixed"
done
unset XHAND_WIDTH
```

Training uses official LeRobot 0.4.4 ACT, the P2 feature order and
architecture, seed 42, fused AdamW, weight decay 1e-4, gradient clipping
at norm 10, a cosine schedule to 1e-6 and a 1e-5 backbone rate.
Each warm start loads model parameters then starts a fresh optimizer.
All new schedules end at the last listed update. Batch size is 16
except single-episode runs, which use every query boundary per update.
`--deterministic-act` disables the official VAE and dropout. When warm
starting from a VAE model this retains all shared tensors and discards
only unused VAE weights. The latent input is zero in this mode.
`--stride` chooses starts relative to the beginning of each episode.
`--noise` adds Gaussian noise to normalized measured positions in training
only. FP32 runs disable autocast. Others use BF16 autocast. All runs
keep the P2 train-only statistics for the selected resolution, including
single-episode diagnostics. No future image or commanded state enters
the policy. `--hold` extends supervision inside an incomplete action
chunk with the last successful command, without adding observations or
using any post-success frames. Default behavior still masks padding.

### Training runs

| Task | Run | Parent | Updates | Main LR | Chunk / stride | Additional settings |
|---|---|---|---:|---:|---|---|
| Both | single | ImageNet | 2000 | 1e-4 | 50 / 50 | Deterministic, training seed 0 |
| Both | single_long | ImageNet | 2500 | 2e-4 | 200 / 200 | Deterministic FP32, noise 0.05, training seed 0 |
| Laptop | single_refine | single | 1200 | 1e-5 | 50 / 50 | Deterministic FP32, training seed 0 |
| Laptop | single_polish | single_long | 1600 | 1e-5 | 200 / 200 | Deterministic FP32, training seed 0, also evaluate step 500 |
| Laptop | all_paths | P2 | 2000 | 3e-5 | 50 / 1 | All train episodes |
| Laptop | compact | P2 | 2000 | 3e-5 | 50 / 1 | Compact paths |
| Laptop | wide | P2 | 2000 | 3e-5 | 50 / 1 | Compact paths, 320 × 240 |
| Can | aligned | P2 low rate | 2500 | 3e-5 | 50 / 50 | Deterministic |
| Can | tail | P2 low rate | 1600 | 1e-5 | 50 / 1 | Hold, six additional copies of last 50 queries |
| Can | release | aligned | 1200 | 1e-5 | 50 / 50 | Deterministic, hold |
| Can | anchor | aligned | 1200 | 1e-5 | 50 / 50 | As release, six extra starts per episode 30 steps before completion |
| Can | long | ImageNet | 3500 | 2e-4 | 200 / 200 | Deterministic FP32, noise 0.05 |
| Can | anchor16 | aligned | 1200 | 1e-5 | 50 / 50 | As anchor with 16 extra starts |
| Can | anchor_fast | aligned | 1200 | 3e-5 | 50 / 50 | As anchor with a higher main LR |

Each evaluation consumes a whole prediction chunk unless explicitly
overridden. The selected configuration and checksum can be recovered
from [results.csv](../outputs/p25/results.csv). The
[training table](../outputs/p25/training.csv) links to full options
and reports actual batch size, training time and peak allocated MiB.
[All saved tensor hashes](../outputs/p25/hashes.json) include intermediate
checkpoints. Training seconds exclude cache loads, final serialization,
rendering and evaluation. Overlapping processes can slow each other down.
Summing all synchronized loop times conservatively double-counts overlaps.
Loss values across different VAE and padding settings are not comparable.
Use [the loss plot](../outputs/p25/loss.png) for within-run trends.
## Validation findings

### LaptopCleanup

| Model | Mouse contact | Contact lift | Grasp proxy | Keyboard | Screen closed | Full success | Clipped commands | Max correction (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2 | 3/3 | 1/3 | 0/3 | 0/3 | 3/3 | 0/3 | 382/3600 | 0.32636 |
| all_paths | 3/3 | 1/3 | 0/3 | 1/3 | 3/3 | 1/3 | 270/3253 | 0.20132 |
| compact | 3/3 | 2/3 | 0/3 | 2/3 | 3/3 | 2/3 | 109/2843 | 0.02617 |
| wide | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 | **3/3** | 112/2595 | 0.03640 |

The 320 × 240 model completed seeds 4, 26, 29 in 879, 939, 777
steps, respectively. A second evaluation after reloading returned
bitwise-identical raw predictions and measured joint states for all
three trials. These repetitions count only once. The mechanism was
a sweep onto the keyboard. Only one of 15 successful train/validation
demonstrations met the sustained grasp proxy, so the 0/3 grasp result
is consistent with a task that does not require a pinch grasp.
The resolution comparison shares the same P2 parent, compact-path
filter, schedule and seed. Input resolution and its training RGB
statistics changed together. The result supports retaining 320 for
this candidate. There is no need to try 640 on the same three scenes.

[Successful sweep](../outputs/p25/LaptopCleanup/wide/fixed/seed_26.mp4) ·
[Failure at lower resolution](../outputs/p25/LaptopCleanup/compact/fixed/seed_26.mp4) ·
[Single-episode success](../outputs/p25/LaptopCleanup/single_polish/single_polish_500/seed_0.mp4)

### CanSortDual

| Model | Red in bin | Blue lift | Blue in bin | Full success | Clipped commands | Max correction (rad) |
|---|---:|---:|---:|---:|---:|---:|
| P2 low rate | 4/4 | 3/4 | 0/4 | 0/4 | 5608/7200 | 0.00527 |
| aligned | 4/4 | 4/4 | 0/4 | 0/4 | 3801/7200 | 0.00087 |
| tail | 2/4 | 1/4 | 0/4 | 0/4 | 5302/7200 | 0.00737 |
| release | 4/4 | 3/4 | 0/4 | 0/4 | 1592/7200 | 0.00111 |
| long | 3/4 | 4/4 | 0/4 | 0/4 | 2400/7200 | 0.00368 |
| anchor | 4/4 | 3/4 | 1/4 | 1/4 | 1658/6953 | 0.00266 |
| anchor_fast | 4/4 | 3/4 | 3/4 | 3/4 | 1507/5556 | 0.00227 |
| anchor16 | 4/4 | 4/4 | 4/4 | **4/4** | 2349/5175 | 0.00159 |

The preferred 192 × 144 policy starts from the P2 low-rate weights.
First train on every 50th frame from each episode start. Then train
on the same query starts plus 16 additional copies of the observation
30 actions before each training demonstration's first success. At that
start the final 20 labels repeat the last valid target. This puts
approach and release in one prediction window. The oversampling rule
requires only training data. At evaluation the ACT query queue resets
per episode and consumes all 50 outputs at each query. There is no
clock, hand-coded release or object-state trigger during inference.

Comparing release, anchor and anchor16 varies only the sampling of
this query. Changing the main rate alone in anchor_fast also helped.
The long 200-command setting transferred poorly from single-seed
fitting. Uniform extra sampling of the last 50 frames in tail hurt red
pickup. No further training or larger search was needed. The best
run completed seeds 9, 12, 24, 42 in 1231, 1283, 1128, 1533 steps.
The frequency of small bound clips is still high. Simulation applies
clipping before stepping, just as in P2. This is a simulation result.

[Both cans sorted](../outputs/p25/CanSortDual/anchor16/fixed/seed_42.mp4) ·
[Held blue can](../outputs/p25/CanSortDual/aligned/fixed/seed_12.mp4) ·
[Missed blue pickup](../outputs/p25/CanSortDual/anchor_fast/fixed/seed_42.mp4) ·
[Single-episode success](../outputs/p25/CanSortDual/single_long/fixed/seed_0.mp4)

### Selected policies and scope

The [selection manifest](../outputs/p25/selected.json) records the model
paths and SHA256 digests. The report ranks fixed-start validation runs by
native successes, then smaller peak correction on ties. Both winners
were unique. Repeating both winners gave identical trajectories across
all seven scenes. The report labels those rows repeat and excludes them
from selection. The 23 result rows contain 65 rollout records including
the seven existing P2 baselines, seven initialization controls, seven
repeat trials and the single-episode controls. They are not 65 independent
validation scenes. Across 16 training runs, cumulative loop time was
1432.18 seconds (0.398 GPU hours) and the largest training allocation
was 2911 MiB. The 4-hour budget was a ceiling. No 30k–100k schedule
was needed once both validation sets were saturated.

The following reload commands require existing local artifacts. Use
a fresh destination outside the indexed results.

```bash
XHAND_TASK=CanSortDual XHAND_WIDTH=192 "$T" "$F/evaluate.py" \
    "$D/CanSortDual/anchor16/step_1200" --workers 4 --execute 50 \
    --out outputs/recheck-p25/CanSortDual
XHAND_TASK=LaptopCleanup XHAND_WIDTH=320 "$T" "$F/evaluate.py" \
    "$D/LaptopCleanup/wide/step_2000" --workers 3 --execute 50 \
    --out outputs/recheck-p25/LaptopCleanup
"$T" "$F/p25_report.py"
```

These validation sets are tiny and were repeatedly used for development.
The repeated outcomes measure deterministic reproducibility only.
The native predicate stops at first success and says nothing about
long-term stability. The fixed scene families and limited coverage of
starting poses remain important constraints. No P3 evaluation took place.
