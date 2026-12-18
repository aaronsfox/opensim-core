# projects/

Working area for datasets, subject models, trained surrogates, results and
logs. Everything here except this README is git-ignored: it lives on the HPC
(or your machine) only. Code, configs that should be shared and the C++ tools
stay in `scripts/` and `OpenSim/`.

One folder per project (a dataset + the question asked of it):

```
projects/
  <project>/
    README.md          what the project is, data source + licence, how it was set up
    data/
      raw/             original files as downloaded (never edited)
      processed/       TRC/MOT/ExternalLoads made by the prep scripts
    models/            generic + scaled models, constrained (COMAK-IK) models
    surrogates/        contact surrogates trained for this project's models
    results/           COMAK / Moco outputs, one subfolder per run
    logs/              optional: Slurm logs for this project
```

Run scripts from the repository root and pass project paths explicitly, e.g.
`--output-dir projects/<project>/results/<run>`. Slurm writes its own logs to
`logs/` at the root unless you submit with `--output`/`--error`.

## Current projects

| Project | Data | Licence | Purpose |
|---|---|---|---|
| `comak_walking` | [jam-resources](https://github.com/opensim-jam-org/jam-resources) Lenhart 2015 model, `overground_17` walking (`bash scripts/comak/fetch_jam_resources.sh`) | Apache-2.0 | COMAK reference run of the OpenSim-JAM walking example (`scripts/comak/run_comak_walking.py`) |
| `calisti2025_landing` | Calisti et al. 2025, *Sci Data* 12:1645, [figshare 10.6084/m9.figshare.28890545](https://doi.org/10.6084/m9.figshare.28890545) | CC BY 4.0 (cite the paper) | Single-leg landings (SLH etc.) with the full-body Lenhart model: COMAK reference, then Moco |
| `moco_walking` | Same model and trial as `comak_walking` | Apache-2.0 | Moco replica of the COMAK walking run, compared with `comak_walking/results` |

### calisti2025_landing notes

- 43 participants (21 ACL, 22 control), six jump-landing tasks, non-fatigued
  and fatigued. Vicon 250 Hz, two force plates at 1000 Hz (plate 1 AMTI,
  plate 2 Kistler), 59 markers: Plug-in Gait full body plus medial knee and
  ankle, greater trochanter, iliac crest and 4-marker thigh/shank clusters.
- C3D: Z up, mm; Vicon force channels `Force.Fx1..Mz2` (vertical force
  negative). Rotate to OpenSim Y-up in prep.
- File names: `sNN_<task>[_f]_<r|l>_t<k>.c3d` (`f` = fatigued); static trial
  per participant. Participant details in `participant_log.xlsx` (mass,
  height, leg length, dominance, group).
- Start with controls (healthy knee, matching the Lenhart model) landing on
  the right leg (Lenhart's muscled leg), e.g. `sub14` (female, 1.58 m, 51 kg,
  right dominant): `s14_SLH_r_t1` (non-fatigued) / `s14_SLH_f_r_t1`.
- Suggested raw layout: `data/raw/<sub>/` with the static and selected trials,
  plus `data/raw/participant_log.xlsx`.

#### Data prep (`scripts/prep/prep_calisti_landing.py`)

Needs the jam-resources Lenhart model
(`bash scripts/comak/fetch_jam_resources.sh`). From the repository root:

```
python3 -u scripts/prep/prep_calisti_landing.py --subject sub14 --trials s14_SLH_f_r_t1
python3 -u scripts/prep/prep_calisti_landing.py --subject sub14 --skip-scale --run-comak-sweep   # once per subject, slow
python3 -u scripts/prep/prep_calisti_landing.py --subject sub14 --skip-scale --trials s14_SLH_f_r_t1 --run-comak-ik
```

- Scaling: Calisti marker set on the full-body Lenhart model plus virtual
  joint centres (Harrington HJC, epicondyle/malleolus midpoints). Femur and
  tibia scale by joint-centre lengths, and the articulating knee bodies share
  their mean factor so the cartilage stays congruent. Cartilage meshes scale
  with their bones.
- Landing window: IC = first sustained plate-1 vertical force > 20 N.
  Analysis window [IC - 50 ms, IC + 100 ms] (peak vGRF about 45 ms, peak ACL
  load in the first 30-70 ms). TRC, GRF and IK cover the analysis window
  padded by 100 ms each side. Markers and GRF use the same 15 Hz low-pass
  filter.
- Outputs: `data/processed/<sub>/` (TRC, GRF .mot, ExternalLoads,
  `<trial>_landing.json` with the windows and GRF summary);
  `models/<sub>_lenhart2015_scaled*.osim`, `models/<sub>_comak_ik/` (sweep
  settings and functions); `results/<sub>/<trial>/{ik, comak_ik, comak}`
  (standard IK result, COMAK-IK and COMAKTool settings).

### moco_walking notes

Moco version of the COMAK walking run, built in steps and checked against
`comak_walking/results` at each one. Uses the jam-resources `lenhart2015.osim`,
the model the walking trial was collected and COMAK-solved with (no extra
scaling), so its surrogates must be trained on that model.

```
projects/moco_walking/
  surrogates/              first surrogates: bounds-only sampling, targets to 10 kN
  surrogates_traj/         surrogates sampled around the COMAK walking solution
  step1_smooth_vs_comak/   smooth model vs COMAK along the COMAK frames
```

Step 1 (smooth model equivalence), from the repository root on the HPC.
Surrogates are trained around the COMAK walking solution (80% of poses within
jitter of its frames, 20% Latin hypercube in the bounds), with contact force
targets up to walking-level loads:

```
M=/work/projects/comak_walking/data/jam-resources/models/knee_healthy/lenhart2015/lenhart2015.osim
T=/work/projects/comak_walking/results/comak/walking_values.sto
JOINT=tfj MODEL_FILE=$M TRAJECTORY=$T TRAJECTORY_FRACTION=0.8 NUM_SAMPLES=20000 \
  BOUNDS_JSON=/work/scripts/jam_moco/configs/lenhart2015_walking_tfj_bounds.json \
  TARGET_FORCE_MAX=4000 MAX_FORCE=8000 HIDDEN_DIMS="64 64" EPOCHS=3000 \
  OUT_DIR=/work/projects/moco_walking/surrogates_traj SIF_IMAGE=$PWD/opensim_jam_comak.sif \
  sbatch --time=06:00:00 scripts/jam_moco/run_surrogate_pipeline_slurm.sh
JOINT=pfj MODEL_FILE=$M TRAJECTORY=$T TRAJECTORY_FRACTION=0.8 NUM_SAMPLES=20000 \
  TARGET_FORCE_MAX=2500 MAX_FORCE=6000 HIDDEN_DIMS="64 64" EPOCHS=3000 \
  OUT_DIR=/work/projects/moco_walking/surrogates_traj SIF_IMAGE=$PWD/opensim_jam_comak.sif \
  sbatch --time=06:00:00 scripts/jam_moco/run_surrogate_pipeline_slurm.sh
sbatch scripts/jam_moco/run_moco_walking_step1_slurm.sh      # after both finish
```

The first (bounds-only, targets to 10 kN) surrogates are in `surrogates/`;
run step 1 on them with `SURR=/work/projects/moco_walking/surrogates
OUT=/work/projects/moco_walking/step1_smooth_vs_comak_lhs sbatch ...`.

Step 1 outputs: the original model against three smooth variants
(`surrogate`, `smooth_mesh_normal`, `smooth_mesh_gradient`; the last two are
Smith2018SmoothArticularContactForce). `comparison.json` (per ligament group,
and per contact and variant: force magnitude and vector error, pressures,
area, time per frame), `ligaments_{original,smooth}.sto`, `contacts.sto`,
`<variant>_model.osim`, and `walking_residuals_<model>.sto/.json` (COMAK's
solution checked for equilibrium in each model).

~~Step 2~~ (abandoned 2026-12-17, kept as a record: the replica's pinned kinematics,
quasi-static secondaries and stiff contact made one coupled collocation problem that
would not converge in reasonable time, full or condensed; phase 3 already shows the
smooth models reproduce COMAK, so the work moved to step 3, relaxed-dynamics tracking.)
Step 2 (Moco COMAK replica, `scripts/jam_moco/moco_comak_replica.py`,
`run_moco_walking_replica_slurm.sh`): the COMAK walking solve rebuilt in Moco
from the same comak_settings.xml (path actuators with F = a Fmax, volume-weighted
a^2, reserves, pelvis/subt_r/mtp_r tracked with near-free actuators, primary
q/u/udot tracked, secondary udot^2 penalised, smooth ligaments and smooth mesh
contact in normal mode), started from the COMAK solution. The full 52-coordinate
replica with COMAK's 1000*tau^2 reserves did not converge (objective ~1e6 at the
start, infeasibility oscillating), so the default is condensed: left leg,
lumbar, neck and arms welded (24 coordinates), reserves cost (tau/10 N)^2, 60
mesh intervals. `--no-weld`, `--reserve-optimal-force 1 --reserve-weight comak`
and `--mesh-intervals 0` restore each COMAK setting.
`MODE=check` writes `step2_replica_condensed_check/` (inertia_check.json: the
inertia force COMAK's quasi-static assumption drops; guess evaluation).
`MODE=solve` writes `step2_replica_condensed/` (replica_solution.sto,
replica_outputs.sto, replica_summary.json).
Plot locally with `scripts/jam_moco/plot_replica_vs_comak.py`.

Step 3 (plan phase 5a, relaxed-dynamics tracking, `scripts/jam_moco/moco_walking_tracking.py`,
`run_moco_walking_tracking_slurm.sh`): one Moco trajectory over the COMAK window
(60 intervals) with COMAK's muscle model and cost (path actuators, F = a Fmax,
volume-weighted a^2), the 24-coordinate model (left leg, lumbar, neck, arms
welded), primary coordinates tracked (weight 1000) and pelvis/subt_r/mtp_r
tracked (100) with near-free residuals, reserves on the 5 primary coordinates
only ((tau/10)^2), and the 11 secondary knee/patella coordinates free (full
implicit dynamics, no tracking or reserves) with a light udot^2 penalty on
them alone (MocoCasADiSolver per-coordinate implicit acceleration weights,
added on this branch: needs a container rebuild). Writes
`step3_tracking_5a/` (tracking_solution.sto, tracking_outputs.sto,
tracking_summary.json, which flags secondaries on their bounds). Plot with
`plot_replica_vs_comak.py <dir> --solution tracking_solution.sto --outputs tracking_outputs.sto`.

The single-stage run stalled (inf_pr 50-230 for 257 iterations, job 171026):
COMAK's secondary kinematics imply tens of N (~20 N*m in knee adduction) of
inertia its quasi-static condition ignores, and IPOPT's default bound_push
(0.01) lifted every muscle at the 0.01 activation floor by ~0.01 * Fmax
(~50 N). Per-frame equilibrium settling of the guess was tried and dropped
(quasi-static error was small; dynamic passes diverged). Now two stages, in
`step3_tracking_5a/stage1` and `/stage2`: stage 1 adds temporary reserves on
the secondaries ((tau/10)^2 x 0.1), filled by inverse dynamics with the other
actuators, so with bound_push 1e-8 it starts with every equation of motion
balanced (iteration-0 inf_pr 4.1, from the linear control-interpolation
constraint); stage 2 removes them and starts from stage 1.

Stage 1 (job 171104) also stalled: inf_pr 45-65, then restoration from
iteration ~170 (objective ~2000 by 502). Three different starts plateau the
same way, so the suspect is contact stiffness against mesh spacing: knee_ty
(~3e6 N/m, ~4 kg) and pf_tx (~3e5 N/m, ~0.1 kg) have natural periods of
~4-7 ms against 20 ms mesh intervals. Diagnostic (`MODE=diag` in the Slurm
script): stage 1 on 1.36-1.56 s (first loading peak) with 40 intervals (5 ms)
against 10 (20 ms) as the control, in `step3_tracking_5a_diag/mesh40` and
`/mesh10`. If mesh40 converges and mesh10 stalls, resolution is the cause.
