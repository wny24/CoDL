# XHAND delivery manifest

All large files stay in ignored directories. Archive paths are relative
to the repository root. A recipient can use the paper archive on its own
or extract both experiment archives onto a clean checkout of
`bf77f4f6ae11e24dc438699c709777c645385790`. Keep the native meshes and
source licenses. No private dataset or credentials are bundled.

| Deliverable under outputs/xhand-release | Contents |
|---|---|
| xhand-models.zip | Four selected models and three B comparators, native and training dependency locks, evaluation protocol, source, phased notes, training cost and loss inputs |
| xhand-evaluation.zip | Final summaries, plots, recorded episodes, complete 20 Hz videos, traces, interruption evidence, training logs and protocol |
| xhand-paper.zip | Standalone methods and results, figures in raster and vector formats, representative videos and tables |
| SHA256SUMS | SHA256 of each archive |
| archives.csv | Archive byte counts and hashes |
| files.csv | Every member, byte length and SHA256 by archive |
| models.csv | Per-model file inventory with SHA256 |

Use `sha256sum -c SHA256SUMS` inside the release directory. The script
`scripts/xhand/p3_delivery.py` builds the three archives from audited
local results and checks each ZIP CRC. The archived inference files are
config.json, model.safetensors, setup.json, stats.json and seeds.json.
Training optimizer snapshots and raw datasets stay on the original host.
The installed environments, Hugging Face caches and original demonstration
trajectories are excluded. Rebuilding training requires access to those
demonstrations. No package upload is part of this release.

## Model lookup

All paths are under `outputs/p3/models`. Use the entire directory with
the correct XHAND_TASK, XHAND_WIDTH and 50-action execution override.
The inference driver reads only RGB and measured joint state. The
saved Handover config carries its training-time default of 25, which
the frozen evaluator overrides. All other primary policies already
store 50. The [locked plan](../outputs/p3/protocol.json) contains the
exact per-file digests and initialization arrays.

| Path | Lineage | Width | Use |
|---|---|---:|---|
| Handover/final | P1 10k | 192 | Primary |
| LiftTray/final | P2 10k | 192 | Primary |
| CanSortDual/final | P2.5 anchor16 | 192 | Primary |
| LaptopCleanup/final | P2.5 wide | 320 | Primary |
| CanSortDual/p2 | P2 1e-4 | 192 | B comparison |
| CanSortDual/low | P2 3e-5 | 192 | B comparison |
| LaptopCleanup/p2 | P2 1e-4 | 192 | B comparison |

## Reading the evidence

Start at [results.md](../outputs/p3/results.md). The primary denominator
is the assigned scenes. The episode records retain seed, cohort, reserve
index, possible duration peers, worker times, terminal reason and model
hash. The sidecar NPZ files store measurements before action clipping and
simulator-only diagnostics. Read the successful control count from
`steps`. For LiftTray, `recorded_steps` also counts the supplemental
40 actions. The last MP4 image is the state after the last recorded
command. Standalone [examples](../outputs/p3/examples.md) are selected
by the lowest B seed per outcome, with the [full video index](../outputs/p3/videos.md)
available for every run. Failure examples are retained even for comparisons
with zero successes. Interrupted partial recordings are separate from the
completed video index.

## Repository contents

The Git checkout contains the offline scripts, ACT dependency lock,
phase reports and reproduction instructions. Links into `outputs/p3/`
resolve locally after extracting the model and evaluation archives at
the repository root. Raw datasets, weights, videos, archives and Python
environments stay outside version control.

From the project root, run `bash scripts/xhand/pipeline.sh verify` to
check the frozen inputs after installing the dependencies and extracting
the models. See [P3](xhand-p3.md) for the setup and separate commands
for training, evaluation and rebuilding reports from saved records.
