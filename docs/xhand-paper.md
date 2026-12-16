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

## Evaluation

The primary endpoint was the first native success before or on the
horizon of 800, 1800, 1200 and 300 control steps respectively. We
evaluated two separate suites. A comprised ten reserved demonstration
seeds. B comprised twenty previously unused simulator seeds per task.
All trials used the same training-derived robot start per task. Only
the scene was randomized. We used matched initial object poses for
baseline comparisons. The parenthetical intervals below are two-sided
95% Wilson score intervals on assigned trials. Four interrupted workers
were retried once with identical configurations. Incomplete attempts
were archived and contributed no additional trials.

## Results

| Task | A success (95% CI) | B success (95% CI) | B timeouts |
|---|---|---|---:|
| Handover | 2/3, 66.7% (20.8–93.9) | 15/20, 75% (53.1–88.8) | 25% |
| CanSortDual | 1/2, 50% (9.5–90.5) | 17/20, 85% (64.0–94.8) | 15% |
| LaptopCleanup | 1/3, 33.3% (6.1–79.2) | 6/20, 30% (14.5–51.9) | 70% |
| LiftTray | 2/2, 100% (34.2–100) | 14/20, 70% (48.1–85.5) | 30% |

CanSortDual showed the largest observed improvement. Neither the
original P2 model nor its lower learning-rate counterpart completed
any B trial (each 0/20, 95% CI 0–16.1%). The latter retained the red
can in its bin in 11 trials and lifted the blue can in 14, without a
final blue placement. With anchor16 the corresponding figures were
19 and 20, with 17 final blue placements. Against each reference
there were 17 new successes, zero reversals and three shared failures.
Disabling the variational encoder began in the earlier aligned training
stage of this branch. Changes in sampling, dropout, optimization and
terminal labels prevent attributing the 85 percentage point improvement
to any individual component.

LaptopCleanup increased from 5/20 (25%, 95% CI 11.2–46.9%) to 6/20.
Both models succeeded on two scenes. Four favored wide, three favored
P2 and eleven defeated both. This net gain of one trial gives weak
evidence for a reproducible advantage. The maximum joint correction
fell from 0.28410 to 0.04873 rad, and the fraction of commands requiring
any correction fell from 6.2% to 3.3%. Better adherence to limits did
not reliably produce accurate placement.

With wide, all 20 screens closed and all mice moved at least 10 cm
along a near-surface path during hand contact. Thus all met the push
criterion of 2 cm and its sweep subset. None were short pushes only.
Nine mice rose more than 2 cm during at least three consecutive contact
ticks. None met the simultaneous thumb and finger contact criterion
without table support for three ticks, or for ten ticks (stable pinch).
Six reached the keyboard. Sweeping and brief lifts can co-occur.
Successful placement gives no evidence of stable pinch grasping.

Handover showed simultaneous hand contact in 17 B trials. Three failures
lacked a sustained lift and two lacked a close approach after lifting.
The horizontal center-distance diagnostic differs geometrically from
the simulator's lower-quarter placement point. LiftTray crossed the
native 5 cm bottom-clearance threshold in 14 B trials. Five failures
never exceeded 2 cm and one exceeded only the lower threshold. Continuing
the policy for 40 ticks after success yielded zero uninterrupted two-second
holds above 5 cm in either suite (A 0/2 and B 0/14 among successes).
These results demonstrate transient lifting only.

| Task | Mean B steps to success | Simulated s | Loop wall s | Training updates | Training s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Handover | 676.80 | 33.84 | 8.30 | 10000 | 233.56 | 1427.98 |
| CanSortDual | 1276.29 | 63.81 | 16.29 | 13700 | 382.34 | 1990.61 |
| LaptopCleanup | 810.33 | 40.52 | 14.58 | 12000 | 415.27 | 2911.15 |
| LiftTray | 154.07 | 7.70 | 1.85 | 10000 | 282.20 | 533.35 |

Means condition on success and exclude post-success observations.
Concurrent workers share compute resources. Training cost covers update
loops along each selected lineage. Peak allocation is the largest
PyTorch allocation peak among its stages. All 150 assignments completed
with no invalid scenes or unresolved exceptions. All 60 comparisons
matched initial scene fingerprints. All unsuccessful trials timed out.

## Limits and figures

Development scores in table order were 4/5, 4/4, 3/3 and 3/3 after
model selection. These small development groups overstate the observed
new-scene performance. Reserved episodes may share augmentation sources.
Wilson intervals omit possible family correlations and variation across
training runs. Results describe this simulator, camera, robot start and
seed list. We have no comparison between collection methods and cannot
claim that autonomous agent collection outperforms another source.

Use success.png for the separate suites, comparison.png for paired
cohorts, lift_hold.png for clearance after native success, loss.png
for optimization histories and examples.png for execution frames.
Whiskers denote marginal intervals for each policy. They do not estimate
uncertainty on paired differences. Loss scales vary with the objective.
The examples.md index links the first success and failure in seed order
for each task.
