# Native source and assets

The default runtime uses the bundled `native/` snapshot of Cross-EEF
(`cross_eef_sim`), based on upstream revision
`8b0c1ca7303d1ec6c7bc4f19abe1368fe01993a0` plus the source checkout's local
research changes. `native/SHA256SUMS.json` identifies the exact imported files.
The four task implementations, supporting simulation modules, object assets,
textures and xArm7/G2 robot assets are included. Other robots and training,
teleoperation, datasets and experiment outputs are excluded. Task registration
is restricted to the four supported tasks; their implementations are unchanged.

`native/UPSTREAM_README.md` preserves the source project's documentation and
attribution. Asset origins include BiXEmbodiment and PartNet-Mobility, as noted
in the native source. Existing upstream notices are preserved. The supplied
checkout had no top-level LICENSE file; this snapshot does not assign the
harness's MIT license to third-party source or assets.

An explicit `--native-root` remains available for external development checkouts.
Default setup records no machine-specific source path, and resolves the bundle
from the installed integration at launch.

Both arms load `assets/robots/xarm7_g2_gripper/xarm7_with_gripper.urdf` through
the native assembly registry. The native loader retains its joint exclusions,
G2 mimic mapping, flipped opening convention, PD gains and collision setup.

The four public names map to these native environment classes:

- `CanSortDual`: `BimanualCanSortDual`
- `LaptopCleanup`: `BimanualLaptopCleanup`
- `LiftTray`: `BimanualLiftTray`
- `Handover`: `BimanualTransport`

The last mapping follows the native DCD simulation experiment scripts. Its
success predicate checks that the payload reaches the target bin, not that
an inter-arm handover contact occurred. The adapter does not strengthen it.

The native checkout may contain local research changes. The service records
source and robot URDF hashes rather than requiring a clean Git revision.
See [the integration guide](../../../docs/crosseef.md) for the control and
observation profile and validation scope.
