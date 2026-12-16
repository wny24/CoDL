# Cross-end-effector imitation learning with XHAND

## Methods

We trained independent Action Chunking Transformer (ACT) policies
for four simulated bimanual tasks using the official LeRobot 0.4.4
implementation. The input at each query was an RGB view from a fixed
base camera and 38 measured joint positions from two xArm7 robots
equipped with XHAND hands. The output was a sequence of 50 absolute
joint-position targets. All 50 were executed at 20 Hz before the next
query. The native PD controllers advanced 24 simulation ticks per
command. Targets were clipped to native joint limits. No commanded
positions, privileged object state, future demonstration frames or
seed identifiers entered the policy.

We reconstructed missing RGB observations by deterministic physics
replay, checking pre-action joint positions and velocities against the
recorded trajectories. Each demonstration retained the action causing
first native success. Complete episodes were assigned by task and seed.
We grouped plausible augmentation families using duration and trajectory
similarity when possible. Parent identifiers were unavailable. The
80 demonstrations contained 61,880 retained frames. The four tasks
used 19, 16, 12 and 8 training demonstrations respectively in the order
shown below. Normalization used training data exclusively.

The policies used an ImageNet-initialized ResNet18 and a transformer
of width 256. Initial training used AdamW, batch size 16 and 10,000
updates with BF16 autocast on a single RTX 4060 Laptop GPU. Handover
and LiftTray retained their initial weights. CanSortDual started from
a 3e-5 main learning-rate run, followed by 2500 updates on aligned
query starts with the variational encoder and dropout disabled. Its
final 1200 updates increased the sampling weight of a query 30 steps
before each training episode's end. Incomplete windows were supervised
by repeating the last target. These artificial labels comprised 5670
of 32700 positions in the sampling pool. They were not additional
demonstrations. LaptopCleanup used 2000 refinement updates at 320 × 240
on ten trajectories after excluding two with extreme right-arm motion.
The other policies used 192 × 144 RGB. Their settings were fixed before
evaluation.

## Evaluation design

We measured first native success within 800, 1800, 1200 and 300 control
steps for Handover, CanSortDual, LaptopCleanup and LiftTray, respectively.
Each episode reset the policy and initialized both arms using the measured
joint positions and velocities from training seed 0 for that task. We
randomized scenes with the native simulator's seeded reset. Two separate
batches used seeds 10000–10019 (B) and 20000–20010 (supplement) for each
task. Both lists were fixed before their respective rollouts. We chose to
combine the two batches after both had been evaluated. We retained every
assigned scene, including atypical interactions.

Both batches used identical policy weights, training-only statistics,
camera parameters, joint limits, reset code and native success criteria.
The supplement called the same frozen worker. We verified the initial
joint vector in each trace and 31 distinct object-pose fingerprints per
task. No new training or policy selection occurred between batches.
Four interrupted B workers were retried once before any outcome was
available. We retained the partial recordings and counted one outcome per
assignment. There were no invalid scenes or unresolved errors.

## Primary result

The four policies completed **77 of 124 trials (62.10%)**. Each task
contributes equally. We summed successes and trials across batches before
division. All 47 unsuccessful trials reached their respective horizons.

| Task | B (20) | Supplement (11) | Combined | 95% Wilson interval |
|---|---:|---:|---:|---:|
| Handover | 15/20 (75.00%) | 4/11 (36.36%) | 19/31 (61.29%) | 43.82–76.27% |
| CanSortDual | 17/20 (85.00%) | 10/11 (90.91%) | 27/31 (87.10%) | 71.15–94.87% |
| LaptopCleanup | 6/20 (30.00%) | 4/11 (36.36%) | 10/31 (32.26%) | 18.57–49.86% |
| LiftTray | 14/20 (70.00%) | 7/11 (63.64%) | 21/31 (67.74%) | 50.14–81.43% |
| Overall | 52/80 (65.00%) | 25/44 (56.82%) | 77/124 (62.10%) | 53.32–70.15% |

The two-sided Wilson intervals use the assigned trial counts. The pooled
interval is descriptive because the tasks differ in difficulty and share
seed numbers. The reported mean is specific to this equal task weighting.

## What the policies achieved

**Handover.** In 26 trials the can rose during sustained contact. Nineteen
ended in native placement. Of the 12 failures, five lacked sustained lift
and seven lifted the can without approaching the bin center within 10 cm
horizontally. This diagnostic uses the can center, while native placement
uses a lower-quarter point. Success varied from 75.00% to 36.36% across
the two batches, the largest observed difference for a fixed policy.

**CanSortDual.** Both cans were lifted in every trial. At termination
30 red cans and 27 blue cans occupied the correct bins. Both were in
place simultaneously in 27 trials. Three failures followed blue lift
without final placement. In one trial the red can left its bin.

**LaptopCleanup.** All screens closed. Under hand contact within 2 cm
of initial mouse height, all mice traveled at least 2 cm horizontally
and 30 traveled at least 10 cm (sweep). Thirteen mice rose more than
2 cm during three successive contact ticks. None met the pinch criterion
of simultaneous thumb and other finger contact without table support
for three elevated ticks, or the ten-tick stable pinch criterion. Ten
placements succeeded. Twenty sweeps missed the keyboard and one short
push failed. The successful trials demonstrate placement via surface
motion without evidence of a stable pinch.

**LiftTray.** Nine failures never exceeded 2 cm clearance and one exceeded
2 cm without reaching the native threshold. Of the 21 trials exceeding
5 cm, zero maintained that clearance for all 40 subsequent ticks (2 s).
On seed 20005 the right hand contacted the tray at tick 1. The tray
cleared 23.7 cm at tick 2 without hand contact, flew out of view and
fell back. The native rule counts this event. First clearance alone
cannot establish controlled lifting or stable support.

## Secondary comparisons

Only B has matched controls. All 60 pairs had identical initial scene
fingerprints. The counts below compare the final policy to each
reference on its original 20 scenes. There were no supplemental baseline
trials.

| Task | Reference | Reference successes | Final successes | Final wins / losses / ties | Change |
|---|---|---:|---:|---:|---:|
| CanSortDual | P2 | 0/20 | 17/20 | 17 / 0 / 3 | +85 pp |
| CanSortDual | P2 low LR | 0/20 | 17/20 | 17 / 0 / 3 | +85 pp |
| LaptopCleanup | P2 | 5/20 | 6/20 | 4 / 3 / 13 | +5 pp |

CanSortDual's low-rate control retained 11 red cans and no blue cans.
Its aligned refinement disabled the variational encoder and dropout,
changed sampling and restarted optimization before terminal refinement.
The paired results measure the whole configuration change. They cannot
isolate any one component. LaptopCleanup gained only one net success
despite reduced maximum clipping (0.28410 to 0.04873 rad on B).

Ten reserved demonstration scenes (A) yielded 2/3, 1/2, 1/3 and 2/2
in table order. Development scores were 4/5, 4/4, 3/3 and 3/3. These
cohorts and all reference policies are excluded from the primary result.

## Cost and limitations

| Task | Mean successful steps | Simulated s | Loop wall s | Training updates | Training s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Handover | 666.42 | 33.32 | 8.26 | 10000 | 233.56 | 1427.98 |
| CanSortDual | 1278.11 | 63.91 | 16.45 | 13700 | 382.34 | 1990.61 |
| LaptopCleanup | 831.20 | 41.56 | 14.95 | 12000 | 415.27 | 2911.15 |
| LiftTray | 147.00 | 7.35 | 1.79 | 10000 | 282.20 | 533.35 |

Timing means use native successes across both batches and exclude the
tray extension. Concurrent workers share resources. Training costs cover
each selected lineage's update loops. Memory reports the largest PyTorch
allocation peak across its stages.

The batches share a scene generator. Their finite samples may differ in
difficulty. Distinct initial poses do not establish statistical independence
or coverage of other simulators and physical robots. Intervals omit
training-run variation and possible augmentation-family correlations.
No experiment compared autonomous collection with another data source.

The paper archive includes success31.png and its SVG counterpart for the
primary result, comparison.png for B alone, loss.png for training histories
and examples.png for the first successful B seed per task. The examples.md
index links successful and failed trials from both batches and the
transient tray event. The whiskers are marginal intervals for individual
policies. Paired changes are reported as observed differences.
