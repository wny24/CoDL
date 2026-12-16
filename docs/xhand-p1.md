# Handover ACT experiment

This offline pipeline is scoped to the 27 CrossEEF v5.9 Handover demonstrations
described in [P0](xhand-p0.md). It uses the native BimanualTransport environment,
two xArm7 XHAND assemblies and LeRobot's ACTPolicy. No G2 service, planner,
credentials, Hub upload or physical robot is involved.

## Reproduce

Run from the repository root on Linux. Keep the P0 Python 3.11 environment
and the extracted Handover folder. FFmpeg with libx264 must be on PATH.
The ACT environment also uses Python 3.11. The first model construction
uses torchvision's official ResNet18 IMAGENET1K_V1 weights. Pre-cache
`resnet18-f37072fd.pth` under the torch hub checkpoints directory for offline use.

```bash
uv venv --python 3.11 .venv-act
uv pip install --python .venv-act/bin/python -r scripts/xhand/requirements-act.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
T=.venv-act/bin/python
F=scripts/xhand
D=outputs/p1
mkdir -p "$D"
env -u DISPLAY -u WAYLAND_DISPLAY .venv-crosseef/bin/python "$F/sim.py" --workers 3
"$T" "$F/convert.py" --clean
"$T" "$F/train.py" --steps 500
"$T" "$F/evaluate.py" "$D/step_500" --seeds 12 --out "$D/smoke_eval"
```

Check finite loss, a successful strict reload and an end-to-end simulator
episode before continuing. The step limit is cumulative.

```bash
"$T" "$F/train.py" --resume "$D/step_500" --steps 10000
"$T" "$F/evaluate.py" "$D/step_10000"
"$T" "$F/report.py"
```

The default evaluation uses validation seeds only. Use `--seeds 12 26`
for a subset or explicitly pass new seeds. Use `--out` for a fresh evaluation
directory. Training and evaluation reuse filenames, so preserve existing
runs before repeating. Dataset creation expects new split directories.
Skip rendering and conversion when reusing verified datasets. The local
P0 files, intermediate arrays, generated datasets and run outputs are ignored
by Git. The script option `--clean` removes only the generated per-seed NPZ
files after successful verification of the selected splits.

## Data contract

1. `sim.py` reads HDF5 and JSON through the P0 reader. Reset with the episode
   seed, restore the two measured initial joint states and preserve controller
   interpolation. At every index compare real qpos and qvel exactly with the
   recording. Capture RGB **before** applying that frame's command. Check
   reward, termination and native success after stepping. Keep the first
   successful action and discard later samples.
2. The virtual camera uses seed 0 training calibration for every scene.
   Render directly at 192 × 144, scaling the focal lengths by 0.3 and centering
   the principal point. Evaluation uses the same camera. Images are synthetic.
3. `convert.py` creates independent LeRobotDataset roots in
   `datasets/act-handover/{train,val,test}`. Each Parquet file embeds lossless
   PNG frames. The converter reopens the datasets and verifies every RGB
   pixel, state, action, episode index, frame index and 20 Hz timestamp.
   `episodes.json` maps original seed to split and length. Each
   `meta/seeds.json` is ordered by local episode index.
4. The only policy inputs are `observation.images.base` and
   `observation.state` (38 measured positions in radians, left then right).
   The label is `action` (38 absolute PD targets). No command copies,
   object states, seed, success, frame index or velocity enter the network.
   Joint names follow [P0](xhand-p0.md). Each dataset has its own standard
   metadata. Only train statistics are supplied to ACT and copied into
   checkpoints.

### Split rationale

| Split | Original lengths | Seeds | Retained frames |
|---|---|---|---:|
| Train | 653, 659 | 0, 1, 7, 13, 14, 16, 17, 18, 19, 21, 24, 25, 29, 30, 31, 32, 33, 34, 36 | 12,296 |
| Validation | 654 | 3, 8, 12, 26, 27 | 3,247 |
| Test | 648, 652 | 2, 4, 11 | 1,945 |

The grouping uses original duration as a proxy for related trajectories.
Episode and seed sets are disjoint. Original augmentation lineage is unknown.
The minimum mean absolute difference to a training command sequence over
the first 640 frames is only about 0.0018 rad for validation. Even a perfect
score here would have limited external validity. Reserve test episodes for
a frozen experiment. Never choose an evaluation pose from held-out actions.

## Training and evaluation

The small local driver in `train.py` uses the installed ACTConfig, ACTPolicy,
ACT forward loss, optimizer parameter groups and LeRobot ACT processors.
The training split is decoded once into GPU uint8 RGB plus float32 joint
arrays. Gather uniformly sampled frames with replacement, clamp future
indices to the episode's final index, and mask padded actions. Reconstruct
the official normalization and inverse normalization from train statistics
on reload. Save model parameters and configuration with save_pretrained.
End-of-stage checkpoints also contain optimizer, scheduler and CUDA RNG
state. Intermediate checkpoints are inference only.

| Parameter | Setting |
|---|---|
| Seed, batch, precision | 42, 16, CUDA BF16 autocast with float32 parameters |
| Vision | pretrained ResNet18, trainable |
| ACT | width 256, feed-forward 1024, 8 heads, 3 encoder and 1 decoder layers |
| CVAE | 2 encoder layers, latent 32, KL weight 10, dropout 0.1 |
| Optimizer | fused AdamW, 1e-4 main, 1e-5 backbone, weight decay 1e-4 |
| Schedule | cosine to 1e-6 at 10,000 updates, gradient norm limit 10 |
| Chunk | predict 50 actions, execute 25 before replanning |
| Simulation | 20 Hz PD, 480 Hz physics, 800-step evaluation horizon |

`evaluate.py` loads a local checkpoint once and resets its action queue for
each seed. `rollout.py` runs in a fresh P0 subprocess, exchanging only RGB,
qpos and the next command over a local socket. The initial state is fixed
from train seed 0. Native bounds clip predictions before stepping, with
counts and maximum adjustment recorded. Each episode stops on termination
or truncation. The native check tests a point on the can inside the target
bin. It does not require an explicit handoff or stable release.

The summary includes the actual denominator, native success, step counts,
wall time including startup and video writing, and clipping diagnostics.
MP4 files show the policy camera scaled to 576 × 432 at 20 fps with one
extra terminal frame. NPZ traces hold measured qpos and pre-clipping predictions.
Training time excludes data preparation, cache fill, final serialization,
reload and evaluation. It includes intermediate saves. Peak PyTorch allocation
and reservation exclude desktop and other processes.

### Diagnostics

```bash
"$T" "$F/heldout.py" "$D/step_500"
"$T" "$F/heldout.py" "$D/step_10000"
```

These commands compare predictions against recorded validation actions
given the recorded pre-step observation. Report first action and full
execution-window mean absolute errors in radians. The latter excludes
windows that extend beyond the episode. Evaluation also logs maximum
rise of the can center and minimum horizontal distance to the goal center.
These are simulator-only diagnostics and never enter the ACT process.
Use the native success flag as the outcome. A low offline error alone
cannot establish closed-loop success.

To isolate the effect of executing a full chunk with the same model,
run a single validation comparison. Keep this separate from the primary
25-step result. This option changes only the queue length at inference.

```bash
"$T" "$F/evaluate.py" "$D/step_10000" --execute 50 --out "$D/execute50"
```
