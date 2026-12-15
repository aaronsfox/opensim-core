# OpenSim/Comak (`osimComak`)

COMAK tools from OpenSim-JAM, ported into this OpenSim 4.6 fork:

| Class | Purpose |
|---|---|
| `COMAKInverseKinematicsTool` | Passive settle + knee-flexion sweep of the secondary knee/PF coordinates, spline coupler constraints vs `knee_flex_r`, then constrained marker IK |
| `COMAKTool` | Per-frame muscle redundancy solve with the secondary coordinates in quasi-static equilibrium (cost: volume-weighted activation², non-muscle actuators ×`non_muscle_actuator_weight`, optional contact energy) |
| `COMAKSecondaryCoordinate(Set)`, `COMAKCostFunctionParameter(Set)` | COMAK settings |
| `ForsimTool` | Forward simulation with prescribed coordinates / actuator controls |
| `JointMechanicsTool`, `JointMechanicsFrameTransform(Set)` | Post-processing of simulated states: ligament, contact (total and regional), muscle and coordinate outputs, optional `.vtp` files for ParaView |

Python: `opensim.COMAKInverseKinematicsTool`, `opensim.COMAKTool`, ... (module
`opensim.comak`).

## Source and licence

Ported from <https://github.com/opensim-jam-org/opensim-core>, `OpenSim/JAM/`
(commit `a3c872a2b7befce1ec158a34fed63afdc149e34c`, OpenSim 4.5 based),
author Colin Smith, Apache License 2.0.

Changes from upstream:

- Built as a separate library (`osimComak`) on top of `osimTools` and our
  `osimJam` (which provides `Smith2018ArticularContactForce` /
  `Smith2018ContactMesh`; `Blankevoort1991Ligament` comes from OpenSim core).
  It cannot live in `osimJam` because `osimTools` already links `osimJam`.
- Export macro `OSIMJAM_API` renamed `OSIMCOMAK_API`; includes point at
  `OpenSim/Jam` for the Smith2018 classes.
- `COMAKInverseKinematicsTool.h`: include `Model.h` (upstream relied on
  include order).
- `COMAKInverseKinematicsTool::performSecondaryConstraintSim()`:
  - the sweep recorded the t = 0 state twice, so writing the sweep results
    failed on a duplicate timestamp;
  - the constraint-function knots were filled one past the end of their
    vector (out-of-bounds write) and only `npts` of the `npts + 1` knots were
    fitted; now `npts + 1` knots span the whole sweep.
- `JointMechanicsTool` without HDF5: the `.h5` output (`H5FileAdapter`,
  upstream's static HDF5 libraries) is not built; `write_h5_file` is kept
  for settings compatibility (default now false; it only logs a warning).
  New `write_sto_files` (default true) writes the same data as `.sto`
  tables: `<basename>_ligaments.sto`, `_contacts.sto`, `_muscles.sto`,
  `_coordinates.sto` (columns `<component>.<output>`; Vec3 outputs as
  `_x/_y/_z`; regional contact outputs as `_r0`..`_r5` = -x/+x, -y/+y,
  -z/+z halves of the mesh frame; per-triangle outputs only in `.vtp`).
  Contact moments follow our `Smith2018ArticularContactForce` sign
  convention (r x F), opposite to upstream.
- Not ported: `H5FileAdapter`, `About`.

## Test

`Test/testComakWalking.cpp` reproduces the OpenSim-JAM walking example
(`jam-resources/matlab/example/Walking/Walking/exampleWalking.m`). The data are
in <https://github.com/opensim-jam-org/jam-resources> (Apache-2.0), fetched by
`scripts/comak/fetch_jam_resources.sh` (into `projects/comak_walking/data/jam-resources`) and passed with `JAM_RESOURCES_DIR`.
It also runs `JointMechanicsTool` on the COMAK states and checks the
ligament and contact tables. Without it only the settings round-trip part runs. The same run through the
Python bindings is `scripts/comak/run_comak_walking.py`.
