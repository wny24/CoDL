# XHAND delivery manifest

All large files stay in ignored directories. Archive paths are relative
to the repository root. A recipient can use the paper archive on its own
or extract both experiment archives onto a clean checkout of
`bf77f4f6ae11e24dc438699c709777c645385790`. Keep the native meshes and
source licenses. No private dataset or credentials are bundled.

| Deliverable under outputs/xhand-release | Contents |
|---|---|
| xhand-models.zip | Four selected models and three B comparators, native and training dependency locks, both protocols, source, phased notes, training cost and loss inputs |
| xhand-evaluation.zip | 150 original and 44 supplemental outcomes, both protocols, traces, 194 full videos, four partial attempts and combined analysis |
| xhand-paper.zip | Combined 31-scene results, methods, PNG and SVG figures, paired B controls and 17 videos |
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

The primary [combined results](../outputs/p3-combined/results.md)
cover 124 trials. The [video index](../outputs/p3-combined/videos.md)
covers all 194 completed assignments. The original [P3 report](../outputs/p3/results.md)
and [supplement](../outputs/p3-extra11/results.md) remain intact.
The [paper](xhand-paper.md) discusses successes, failure modes and limits.
Use the 20 paired B seeds for each baseline comparison. The 10 A trials
and 60 baseline trials contribute no observations to the primary table.

Episode records include native termination, clipping, wall times and
initial object poses. The NPZ traces contain joint state and predictions
before clipping. LiftTray videos continue for 40 ticks after success.
The paper index selects the lowest seed for each outcome, task and
batch, plus the anomalous native success on LiftTray seed 20005.

## Reproduce without simulation

Use a fresh directory for extraction to avoid overwriting local evidence.
Install Python 3.11 and the ACT lock as described in [P3](xhand-p3.md).
The full models and evaluation packages share identical protocol files.
The paper ZIP is standalone and should be extracted separately.

```bash
# From the repository root, with both archives in RELEASE
RELEASE=outputs/xhand-release
(cd "$RELEASE" && sha256sum -c SHA256SUMS)
unzip -n "$RELEASE/xhand-models.zip"
unzip -n "$RELEASE/xhand-evaluation.zip"
bash scripts/xhand/pipeline.sh combined
.venv-act/bin/python scripts/xhand/p3_verify_release.py --out "$RELEASE"
```

Keep the four external checksum and CSV files with the three archives.
The verifier checks member names, sizes, hashes, CRCs and duplicate paths,
extracts to a temporary directory, removes six derived files in that copy,
then reconstructs them from the 194 result records and traces. This runs
without policy inference or access to raw demonstrations. The combined
command writes only under `outputs/p3-combined/`. The original report
and evaluate commands are unnecessary for this analysis.

The supplement's historical driver and protocol are included in the
model archive under `outputs/p3-extra11/`. The shared final weights
are stored once under `outputs/p3/models/`. The combined command uses
that copy directly. For the historical driver only, copy the four
`<task>/final` folders to the matching supplemental models directory
in an isolated checkout as explained in its README. The main branch of
the offline pipeline still provides data conversion, training and P3
commands documented in [P3](xhand-p3.md).

To assemble another release after rebuilding the combined tables, use
a new empty destination. Keep earlier ZIPs and manifests outside it.

```bash
.venv-act/bin/python scripts/xhand/p3_delivery.py --out outputs/release-copy
.venv-act/bin/python scripts/xhand/p3_verify_release.py --out outputs/release-copy
```

The original local release is backed up under
`outputs/xhand-release-backup-p3/`. All archives, model files, cached
data, videos and environments remain outside version control.
