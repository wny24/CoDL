# P2 — Four independent XHAND ACT policies

Run on the local RTX 4060 Laptop (8 GiB), checkout
`bf77f4f6ae11e24dc438699c709777c645385790` plus the offline XHAND scripts.
The native simulator and G2 workflow are unchanged. See [P0](xhand-p0.md)
for action order, success predicates and installation, and [P1](xhand-p1.md)
for the original Handover run. The four policies share code and an ImageNet
initialization. No learned ACT weights are transferred between tasks.

## Frozen data and rollout conventions

| Task | Train episodes / frames | Validation seeds / frames | Reserved seeds / frames | Horizon |
|---|---:|---|---|---:|
| Handover | 19 / 12,296 | 3, 8, 12, 26, 27 / 3,247 | 2, 4, 11 / 1,945 | 800 |
| CanSortDual | 16 / 19,350 | 9, 12, 24, 42 / 5,768 | 1, 19 / 2,710 | 1,800 |
| LaptopCleanup | 12 / 9,827 | 4, 26, 29 / 2,330 | 2, 10, 35 / 2,579 | 1,200 |
| LiftTray | 8 / 1,049 | 3, 16, 28 / 463 | 2, 32 / 316 | 300 |

Seeds are scoped to a task. The remaining delivered seeds form the training
split. Each seed is one complete episode. The dedicated test roots have only
undergone dataset preparation and integrity checks. No policy was run against
reserved seeds and no test error was computed. P2 evaluation rejects them.

The original JSON identifies a per-seed source file, without reliable
augmentation parent IDs. We inspected lengths and pairwise mean absolute
differences in command space on the overlapping time interval before training.
Duration is a grouping proxy. For CanSortDual the entire 1,465-step family
is validation and the 1,378-step family is reserved. LaptopCleanup holds
out the 869-step and 931-step families respectively. LiftTray has almost
no duration variation. Keep the close triplets (11, 22, 33) and (5, 12, 17)
together in training. Its seed 13 reaches success after just 26 frames,
so short overlapping prefixes can look similar even when full sequences
differ. Handover retains its P1 groups. The audit reports the smallest
train-to-validation command MAE on common prefixes after truncation.
The split prevents exact episode reuse, but does not certify independent
augmentation ancestry. Small validation sets support development only.

Replay uses the recorded initial state once, subsequent states come from
physics. The loader's PD interpolation state is retained. Capture the
192 × 144 virtual base image before each 38-dimensional physical command.
The measured pre-step positions and velocities must match the source
exactly. Keep the action producing the first successful post-step state.
After PNG-in-Parquet conversion verify every pixel, timestamp, frame,
action and joint state using the official LeRobot reader. Only RGB and
measured qpos enter ACT. Compute normalization separately per training
root. The audit reaggregates state and action statistics from raw train
episodes and compares the checkpoint's stats file byte-for-byte.

During rollout the seed selects only the scene. Every trial uses fixed
camera calibration, qpos and qvel from training seed 0 of that task. The
policy reads no demonstration actions, privileged state or per-seed start
pose. The same controller advances 24 physics ticks per action at 20 Hz.
The limits are fixed per task before validation and leave room beyond
the original demonstration durations. Stop immediately on native success
or timeout. Report clipped control frames (any joint) and maximum single
joint correction in radians. Additional task diagnostics remain inside
the simulator and result files. Videos include the terminal image.

## Reproduce on a fresh checkout

Use Linux, Python 3.11.18, NVIDIA Vulkan, FFmpeg with libx264, and the
four archives from P0. The local training lock is for Linux CUDA 12.8.
The first initialization requires torchvision's official ResNet18
IMAGENET1K_V1 weights. The observed SHA256 is
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
Keep this file in the torch hub checkpoints cache for offline reloads.

Place the ZIP files in `datasets/archives/` or set `XHAND_ARCHIVE_DIR` to their directory.

```bash
set -e
uv venv --python 3.11.18 .venv-crosseef
uv venv --python 3.11.18 .venv-act
P=.venv-crosseef/bin/python
T=.venv-act/bin/python
F=scripts/xhand
D=outputs/p2
uv pip install --python "$P" -r uni_robot_agent/integrations/crosseef/native/requirements.txt pillow==13.0.0
uv pip install --python "$T" -r "$F/requirements-act.txt"
XHAND_ARCHIVE_DIR="${XHAND_ARCHIVE_DIR:-datasets/archives}"
mkdir -p datasets/data-xhand "$D"
for task in Handover CanSortDual LaptopCleanup LiftTray; do
    unzip -n "$XHAND_ARCHIVE_DIR/${task}_xhand.zip" -d datasets/data-xhand
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
unset DISPLAY WAYLAND_DISPLAY CROSS_EEF_SIM_NO_RENDER XHAND_TASK
```

On the existing machine reuse both environments and the P1 results.
Recreating Handover on a fresh checkout follows the [P1 commands](xhand-p1.md)
including both execution settings. Do not rerun conversion on populated roots.
The trainer protects the completed Handover directory. Save new experiments
to fresh output directories. On a fresh run after P1, use the following
commands from the root. Independent stages may overlap. The sequence below
is serial for easier reproduction and more isolated timing.

```bash
P=.venv-crosseef/bin/python
T=.venv-act/bin/python
F=scripts/xhand
D=outputs/p2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
unset DISPLAY WAYLAND_DISPLAY CROSS_EEF_SIM_NO_RENDER
for task in LiftTray LaptopCleanup CanSortDual; do
    export XHAND_TASK="$task"
    dir="$D/$task"
    mkdir -p "$dir"
    "$P" "$F/sim.py" --workers 4
    "$T" "$F/convert.py" --clean
    "$P" "$F/diagnose.py"
    "$T" "$F/train.py" --steps 10000
    "$T" "$F/audit.py" --training
    for step in 5000 7500 10000; do
        "$T" "$F/evaluate.py" "$dir/step_$step" --workers 4 --out "$dir/val_${step}_50"
    done
    if "$P" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["rate"] == 1)' "$dir/val_10000_50/summary.json"; then
        "$T" "$F/evaluate.py" "$dir/step_10000" --execute 25 --workers 4 --out "$dir/val_10000_25"
    fi
done
unset XHAND_TASK
"$P" "$F/diagnose.py"
"$T" "$F/audit.py" --training
"$T" "$F/summary.py"
```

Use an explicit XHAND_TASK for every non-Handover command. Set it to
Handover or unset it for P1. Each evaluation worker has separate policy
state and a separate simulator process. Native arena builders share temporary
OBJ filenames, so the script locks scene reset across processes. The first
parallel LiftTray attempt encountered a partial floor mesh. All its episodes
were rerendered after adding the lock. The change is local to the scripts.

## Training and selection

Use LeRobot 0.4.4 ACTPolicy, a trainable pretrained ResNet18, model width 256,
feed-forward width 1,024, eight heads, three encoder layers and one decoder
layer. The CVAE has two encoder layers, latent width 32 and KL coefficient
10. Use dropout 0.1, seed 42, uniform sampling with replacement, batch 16,
50 future targets, endpoint padding and an episode-local loss mask.
Use explicit BF16 autocast, float32 parameters and fused AdamW. Learning
rates start at 1e-4 (main) and 1e-5 (vision), cosine decay to 1e-6, weight
decay 1e-4 and gradient norm limit 10. Each update includes forward, loss,
backpropagation, clipping, optimizer and scheduler. GPU initialization,
dataset cache fill, final serialization and validation are outside the
timer. Intermediate saves and resource contention during concurrent
rendering or evaluation are included. P2 synchronizes CUDA at reporting
boundaries. The peak counts PyTorch allocations for the training process.

Save 500, 2,500, 5,000, 7,500 and 10,000-step checkpoints. Compare 5k,
7.5k and 10k at 50 actions per query. If 10k misses any case, also try
25 actions per query at 10k. Preserve P1's 10k comparison. Rank by native
validation successes, then prefer 50 actions per query, then later updates.
The selected execution count is an inference override. Read selected.json
alongside the stored model config, especially for Handover.

## Timing audit and fixed-start controls

For P1, the original CSV timestamps were read just after the AdamW and
scheduler calls. The final CUDA work could still have been queued at the
last timestamp. Both saved optimizer states have 117 tensor step counters
at exactly 500 and 10,000, with matching scheduler epochs. A separate
100-update replay from step 500 reproduced all 100 logged total losses
exactly on this machine. The synchronized replay took 3.34 seconds including
warm-up and concurrent rendering. This is a control, not an isolated
benchmark. The first replay update had pre-clipping gradient norm 11.166,
maximum absolute conv1 weight change 7.15e-6 and action-head change 1.51e-4.
The model has 16,379,174 trainable parameters. P2 checks optimizer coverage,
all gradients at the first and last updates, actual parameter changes in
both groups, finite gradient norms, and update counters.

```bash
unset XHAND_TASK
.venv-act/bin/python scripts/xhand/train.py --resume outputs/p1/step_500 \
    --steps 600 --out outputs/p2/audit
```

The fixed-start control replays original validation commands with the same
initialization as policy evaluation, stopping at native success or the end
of the available commands. It never substitutes held-out states into the
policy. With exact demonstration starts, replay through first success was
verified during rendering for all episodes. With the fixed seed 0 training
start, the numbers were Handover 5/5, LiftTray 3/3, LaptopCleanup 2/3 and
CanSortDual 3/4. LaptopCleanup seed 26 uses a different right arm start
(maximum 0.05294 rad difference). CanSortDual seed 9 differs by only
8.58e-6 rad yet no longer succeeds with the same action sequence. Contact
dynamics can be sensitive to initialization. These failures remain in
validation. The control does not establish an upper bound on policy success.

## Low-success investigations

After checking replay, bounds, timing, training-only statistics and the fixed
initialization, run the following additional controls. The training-seed
controls are diagnostic only, excluded from selection and success tables.
The first command block tests one extra inference policy for LaptopCleanup
using LeRobot's ACTTemporalEnsembler, coefficient 0.01, querying every frame.

```bash
export XHAND_TASK=LaptopCleanup
dir=outputs/p2/$XHAND_TASK
"$T" "$F/evaluate.py" "$dir/step_10000" --ensemble --workers 3 --out "$dir/val_10000_ensemble"
for task in LaptopCleanup CanSortDual; do
    export XHAND_TASK="$task"
    dir="outputs/p2/$task"
    seeds=(0)
    if [ "$task" = LaptopCleanup ]; then seeds+=(7); fi
    "$T" "$F/evaluate.py" "$dir/step_10000" --seeds "${seeds[@]}" --workers 2 --out "$dir/train_control"
    "$T" "$F/trace_check.py" "$dir/step_10000" "$dir/train_control/seed_0.npz"
done
for task in LiftTray LaptopCleanup CanSortDual; do
    XHAND_TASK="$task" "$T" "$F/heldout.py" "outputs/p2/$task/step_10000"
done
unset XHAND_TASK
"$T" "$F/summary.py"
```

The trace check independently reopens frame zero of the training split,
round-trips its target chunk through the LeRobot processors and compares
the official chunk prediction with the 50 raw predictions received by the
simulation before bounds clipping. This checks the entire first query and
queue, without substituting demonstrations during execution.

LaptopCleanup training seeds 0 and 7 also timed out. The first seed 0
chunk matched the deployed predictions exactly, but its mean absolute
difference from the demonstration was 0.03447 rad. The 10k/50 validation
runs reached a closed screen and never put the mouse on the keyboard.
At times the hand pushed the mouse away. The largest correction (0.32636
rad) occurred at right arm joint4. The 25-action schedule increased the
number of clipped frames. Temporal ensembling reduced maximum correction
to 0.13369 rad but also scored 0/3. Validation initial mouse x coordinates
were approximately 0.021–0.029 m. The training sample range was roughly
−0.038 to 0.022 m. This is a coverage limitation, not proof of causality.
Given failures even on seen scenes, a useful follow-up is to isolate the
mouse-contact segment and inspect control error under closed-loop drift.

CanSortDual failed on training seed 0 as well. The first chunk matched
the deployed output exactly with a demonstration MAE of 0.01439 rad.
In the 10k/50 baseline, neither can ever entered its matching bin.
On seed 12 the robot tipped the red can over. Other scenes showed a
stalled red-can grasp before sorting the blue one. Nearly all corrections
were small finger limit violations. The 10k validation first-action MAE
under recorded observations was about 0.011–0.012 rad. LiftTray succeeded
with higher errors on the same diagnostic (0.029–0.039 rad). Small errors
averaged across joints can hide contact failures.

The baseline CanSortDual loss rose during training and the final
pre-clipping gradient norm was 5027.89. After checking the input and
output interface, we varied only the initial main learning rate in one
additional training run. Keep the backbone at 1e-5. Prefer the original
run on an exact tie. No longer schedules were tried. In the commands
below, lr3e5 names the 3e-5 run.

```bash
export XHAND_TASK=CanSortDual
dir=outputs/p2/CanSortDual/lr3e5
mkdir -p "$dir"
"$T" "$F/train.py" --steps 10000 --lr 3e-5 --out "$dir"
"$T" "$F/evaluate.py" "$dir/step_10000" --workers 4 --out "$dir/val_10000_50"
"$T" "$F/heldout.py" "$dir/step_10000"
"$T" "$F/audit.py" --run "$dir"
"$T" "$F/evaluate.py" "$dir/step_10000" --execute 25 --workers 4 --out "$dir/val_10000_25"
unset XHAND_TASK
"$T" "$F/summary.py"
```

The first low-rate process stopped after logging step 5200 (122.83 s).
Intermediate checkpoints store inference weights and setup only. Only
the last checkpoint of a completed training invocation has resume.pt,
which contains optimizer, scheduler and CUDA RNG state. The low-rate
comparison restarted from scratch with the original seed. All 5,200 logged losses and
learning rates matched on replay. All three intermediate weight files
were byte-identical and redundant copies were removed. The timing
table excludes the interrupted attempt. The trainer now rejects missing
resume state before allocating GPU memory. BF16 training is controlled
by the training loop's autocast context even though the generic LeRobot
config field use_amp is false.

## Baseline results

Each row represents 10,000 optimizer updates. Loss is the mean of the
last 100 training updates. Clip counts use the 50-action schedule.

| Task | Success at 5k / 7.5k / 10k | 10k with 25 actions | Clipped / frames | Max rad | Seconds | Updates/s | Peak MiB | Loss |
|---|---|---|---|---:|---:|---:|---:|---:|
| Handover | — / — / 4 of 5 | 1 of 5 | 2146 / 3442 | 0.00363 | 233.56 | 42.82 | 1427.98 | 0.09803 |
| CanSortDual | 0 / 0 / 0 of 4 | 0 of 4 | 6532 / 7200 | 0.00524 | 283.48 | 35.28 | 1990.61 | 0.14807 |
| LaptopCleanup | 0 / 0 / 0 of 3 | 0 of 3 | 382 / 3600 | 0.32636 | 248.94 | 40.17 | 1233.10 | 0.09139 |
| LiftTray | 3 / 3 / 3 of 3 | — | 10 / 456 | 0.01247 | 282.20 | 35.44 | 533.35 | 0.05939 |

Handover reached success on seeds 12, 27, 3 and 8 in 624, 664, 658
and 696 steps. Seed 26 lifted the can but timed out away from the goal.
LiftTray seeds 16, 28 and 3 succeeded after 153, 150 and 153 steps.
The bottom cleared 5 cm in each case. These trials end at first success,
so sustained holding was never measured. A missing success or failure
video for a task means that outcome did not occur in its validation runs.

### CanSortDual learning rate comparison

The 3e-5 run took 235.23 s at 42.51 updates/s with 1990.61 MiB peak
allocated. Mean loss over the last 100 steps dropped to 0.12754 and
the final pre-clipping gradient norm was 19.99. This single gradient
snapshot cannot establish training stability. At 50 actions per query,
all four seeds ended with the red can inside its matching bin. None
ever placed the blue can correctly. The complete task therefore scored
0/4 with 5608 clipped frames out of 7200 and a peak correction of
0.00527 rad. This partial progress motivated one more inference-only
comparison at 25 actions per query with the same weights. This also
scored 0/4. Only seed 42 ended with red in the correct bin. Seed 9
briefly reached that condition. No blue can was sorted. Clipping dropped
to 1484/7200 frames (0.00472 rad maximum). On the full-task metric all
CanSortDual candidates tied, so the index keeps the original baseline
as a reference. The low-rate 50-action model is the more useful
diagnostic example for examining the transition to the second grasp.

[Low-rate checkpoint](../outputs/p2/CanSortDual/lr3e5/step_10000/) ·
[Red-can example](../outputs/p2/CanSortDual/lr3e5/val_10000_50/seed_12.mp4)

## Local deliverables

Open [the artifact index](../outputs/p2/index.md) on the training host.
It links to each model, configuration, normalization file, starting state,
validation summary and selected videos. All artifacts remain local.
The four compressed datasets total about 2760.50 MiB excluding external
Arrow caches. The largest is CanSortDual at 1175.39 MiB.

- `outputs/p2/selected.json` records inference overrides, SHA256 hashes and paths.
- `outputs/p2/candidates.csv` and `episodes.csv` cover validation runs only.
- `training.csv` and `loss.png` summarize complete runs, with raw loss CSVs
  in each training directory.
- Each rollout directory has a summary and per-seed JSON, MP4 and NPZ
  files. The last contains pre-step qpos and predictions before clipping.
- Each task directory in P2 has audit.json and diagnostics.json. New
  policies also have step_10000/teacher_forced.json for the validation
  action error diagnostic. No test data enters that calculation.

Regenerate the tables from existing results with the summary command.
It checks all validation seed sets and horizons, episode counts, 20 Hz
video frame counts, decoded terminal frames, finite state/action traces
and complete training logs. To repeat just a selected rollout after
setting the environment variables above, use a fresh destination.

```bash
for task in Handover CanSortDual LaptopCleanup LiftTray; do
    export XHAND_TASK="$task"
    root="outputs/p2/$task"
    if [ "$task" = Handover ]; then root=outputs/p1; fi
    "$T" "$F/evaluate.py" "$root/step_10000" --execute 50 --workers 4 \
        --out "outputs/p2/repeat/$task"
done
unset XHAND_TASK
```

## Proposed P3 protocol, pending team decision

The bundled factory supports new integer seeds. In each task the development
probes 1001, 1002 and 1003 produced three distinct sets of object poses.
A second reset of 1001 matched exactly. Each probe had finite state, an
initial false success flag and a finite first step. This verifies sampling,
not reachability or the presence of a successful demonstration.

Before testing, agree on one checkpoint hash, action count, environment
commit, camera and fixed initialization per task. Keep the horizons above.
A proposed primary suite is **20 consecutive unseen seeds 10000–10019 per
task**, one rollout per seed, no reselection, retries for infrastructure
failures only with the exact same configuration and a retained failure log.
Do not silently replace difficult scenes. Report completed trials, missing
trials, native successes and Wilson intervals per task. Report the macro
average separately. As a secondary comparison, evaluate the reserved
demonstration seeds separately under the same initialization. Do not pool
these with the unseen suite. Keep the recorded first-success metric distinct
from stable placement or sustained lifting. Neither suite was evaluated in P2.
