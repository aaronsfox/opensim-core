#!/usr/bin/env python3
"""
Whole-Body Moco Pilot Study 1: Minimizing ACL Ligament Force During Single-Leg Landing.

Unconfounded 3-stage design on a scaled Lenhart/Smith 6-DOF knee model with
`SmoothBlankevoort1991Ligament` and `SmoothSurrogateArticularContactForce`:

  1. Tracking calibration (`--stage calibration`, w_acl = 0):
       Tight kinematics (+ GRF contact) tracking. Used only as a warm start;
       saves `calibration/landing_tracking_calibration.sto`.
  2A. Predictive baseline (w_acl = 0) and
  2B. Predictive ACL-minimized sweep (w_acl > 0) (`--stage predictive`):
       Identical light tracking + contact tracking + mediolateral guard, warm-
       started from Stage 1, differing ONLY in the ACL `MocoOutputGoal` weight.
       Each run writes `predictive_w<w>/metrics.json`.
  3. Summary (`--stage summarize`): every 2B run vs. 2A, plus a sweep table
       (ACL load vs. effort / GRF) in `sweep_summary.json`.

`--stage all` (default) runs 1 -> 2A/2B -> summary in one process. On Slurm,
see scripts/jam_moco/submit_landing_sweep.sh (calibration once, array over
weights, then summary).

Example (inside opensim_jam_moco.sif on HPC):
  python3 scripts/jam_moco/studies/study_landing_acl.py \\
      --model data/scherpereel_ab05/lenhart2015_AB05_scaled.osim \\
      --actuation torque --lock-upper-limb --ground-contact \\
      --external-loads data/scherpereel_ab05/jump_1_external_loads.xml \\
      --surrogate tf_contact=surrogates/tfj_surrogate.json \\
      --states-ref data/scherpereel_ab05/jump_1_ik.sto \\
      --t0 23.78 --t1 24.175 --acl-weights 0 0.25 1 4 \\
      --threads 16 --output-dir results/landing_acl
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from moco_jam_utils import (
    PASSIVE_KNEE_COORDS,
    configure_moco_casadi_solver,
    convert_jam_model_to_smooth_moco,
    extract_scalar_outputs,
    get_foot_contact_force_paths,
    objective_breakdown,
    summarize_ab_comparison,
)


def _load_passive_bounds(paths: list[Path] | None) -> dict[str, tuple[float, float]]:
    """Load physiological 6-DOF knee/PFJ bounds from one or more JSON files."""
    bounds: dict[str, tuple[float, float]] = {}
    for p in paths or []:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        for k, v in data.items():
            if k in PASSIVE_KNEE_COORDS and isinstance(v, (list, tuple)) and len(v) == 2:
                bounds[k] = (float(v[0]), float(v[1]))
    return bounds


def _parse_external_force_names(external_loads_xml: Path) -> tuple[str | None, str | None]:
    """Read (right_ext_force_name, left_ext_force_name) from an OpenSim ExternalLoads XML."""
    tree = ET.parse(str(external_loads_xml))
    root = tree.getroot()
    right_name: str | None = None
    left_name: str | None = None
    for ef in root.iter("ExternalForce"):
        name = ef.attrib.get("name", "")
        body_el = ef.find("applied_to_body")
        body = body_el.text.strip() if body_el is not None and body_el.text else ""
        if body == "calcn_r":
            right_name = name
        elif body == "calcn_l":
            left_name = name
    return right_name, left_name


def _parse_surrogates(items: list[str] | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--surrogate must be 'force_name=path.json', got: {item}")
        k, v = item.split("=", 1)
        mapping[k.strip()] = Path(v.strip())
    return mapping


def _build_landing_study(
    model,
    states_ref_path: Path,
    t0: float,
    t1: float,
    tracking_weight: float,
    effort_weight: float,
    acl_force_paths: list[str],
    acl_weight: float,
    acl_metric: str,
    acl_scale: float,
    study_name: str,
    num_mesh_intervals: int,
    threads: int,
    max_iterations: int,
    dynamics_mode: str = "explicit",
    accel_weight: float = 1e-6,
    passive_bounds: dict[str, tuple[float, float]] | None = None,
    ground_contact: bool = False,
    external_loads_xml: Path | None = None,
    contact_tracking_weight: float = 0.0,
    mediolateral_guard: bool = False,
    warm_start_guess_path: Path | None = None,
    secondary_tracking_weight: float = 0.0,
):
    import opensim as osim

    study = osim.MocoStudy()
    study.setName(study_name)

    problem = study.updProblem()
    problem.setModel(model)
    problem.setTimeBounds(t0, t1)

    # 0. Clamp passive 6-DOF knee/PFJ secondary coordinates to physiological surrogate bounds
    if passive_bounds:
        coord_set = model.getCoordinateSet()
        clamped_list = []
        for i in range(coord_set.getSize()):
            c = coord_set.get(i)
            cname = c.getName()
            if cname in passive_bounds:
                lo, hi = passive_bounds[cname]
                problem.setStateInfo(f"{c.getAbsolutePathString()}/value", osim.MocoBounds(lo, hi))
                clamped_list.append(f"{cname}=[{lo:.3f},{hi:.3f}]")
        if clamped_list:
            print(f"Clamped passive 6-DOF knee bounds: {', '.join(clamped_list)}", flush=True)

    # 1. Kinematics tracking goal (tight for baseline, very light for predictive Stage 2)
    # Zero out weights on passive 6-DOF knee/PFJ secondary coordinates (which IK held at 0)
    # so cartilage contact and ligaments govern their natural equilibrium freely.
    # When --ground-contact is enabled, also zero pelvis_ty/value weight and track
    # pelvis_ty/speed instead (plus constrain initial pelvis_ty/speed at t0) so vertical
    # contact sphere / ground plane offsets never fight kinematics tracking.
    if tracking_weight > 0.0:
        tracking = osim.MocoStateTrackingGoal("kinematics_tracking", tracking_weight)
        pelvis_ty_path = None
        coord_set = model.getCoordinateSet()
        for i in range(coord_set.getSize()):
            c = coord_set.get(i)
            if c.getName() == "pelvis_ty":
                pelvis_ty_path = c.getAbsolutePathString()
                break

        if ground_contact and pelvis_ty_path is not None:
            ref_model = osim.Model(model)
            ref_model.initSystem()
            ref_proc = osim.TableProcessor(str(states_ref_path))
            ref_proc.append(osim.TabOpUseAbsoluteStateNames())
            ref_table = ref_proc.processAndConvertToRadians(ref_model)
            del ref_model

            val_col_name = f"{pelvis_ty_path}/value"
            spd_col_name = f"{pelvis_ty_path}/speed"
            if ref_table.hasColumn(val_col_name) and not ref_table.hasColumn(spd_col_name):
                r_times = np.array(list(ref_table.getIndependentColumn()), dtype=np.float64)
                col_view = ref_table.getDependentColumn(val_col_name)
                ty_vals = np.array([float(col_view[r]) for r in range(col_view.size())], dtype=np.float64)
                ty_spds = np.gradient(ty_vals, r_times)
                spd_vec = osim.Vector(len(ty_spds), 0.0)
                for idx, sv in enumerate(ty_spds):
                    spd_vec.set(idx, float(sv))
                ref_table.appendColumn(spd_col_name, spd_vec)

                # Constrain initial vertical landing speed at t0 around experimental IK speed
                # while leaving pelvis_ty/value completely free to align with the ground plane.
                v_y0 = float(np.interp(t0, r_times, ty_spds))
                problem.setStateInfo(
                    spd_col_name,
                    osim.MocoBounds(),
                    osim.MocoInitialBounds(v_y0 - 0.25, v_y0 + 0.25),
                )
                print(
                    f"Ground-contact vertical alignment: zeroed pelvis_ty/value weight, "
                    f"tracking pelvis_ty/speed (t0 initial bounds=[{v_y0 - 0.25:.2f}, {v_y0 + 0.25:.2f}] m/s).",
                    flush=True,
                )
            tracking.setReference(osim.TableProcessor(ref_table))
        else:
            ref_proc = osim.TableProcessor(str(states_ref_path))
            ref_proc.append(osim.TabOpUseAbsoluteStateNames())
            tracking.setReference(ref_proc)

        tracking.setAllowUnusedReferences(True)
        # Weak tracking of the passive knee secondary DOFs toward the reference (use the
        # settled IK from settle_knee_guess.py). Without it nothing anchors them, so the
        # optimizer trades tibial rotation against hip rotation freely (e.g. +18 deg of
        # knee_rot at touchdown). Translations are scaled so 1 mm costs the same as 1 deg.
        # Only the tibiofemoral secondaries: the PFJ coordinates sit at non-zero defaults in IK.
        knee_secondary = {n for n in PASSIVE_KNEE_COORDS if n.startswith("knee_")}
        secondary_ref_ok = False
        if secondary_tracking_weight > 0.0:
            ref_tab = osim.TimeSeriesTable(str(states_ref_path))
            ref_labels = list(ref_tab.getColumnLabels())
            peak = 0.0
            for cname in knee_secondary:
                if cname in ref_labels:
                    col = ref_tab.getDependentColumn(cname)
                    peak = max(peak, max(abs(float(col[r])) for r in range(col.size())))
            secondary_ref_ok = peak > 1e-5
            if not secondary_ref_ok:
                print(
                    "WARNING: --secondary-tracking-weight is set but the reference holds the knee "
                    "secondary DOFs at 0 (unsettled IK); leaving them untracked. Pass the settled IK "
                    "as --states-ref.",
                    flush=True,
                )
        secondary_tracked = []
        translational = getattr(osim.Coordinate, "Translational", 2)
        for i in range(coord_set.getSize()):
            c = coord_set.get(i)
            cname = c.getName()
            c_path = c.getAbsolutePathString()
            if cname in PASSIVE_KNEE_COORDS:
                w_sec = 0.0
                if secondary_ref_ok and cname in knee_secondary:
                    w_sec = secondary_tracking_weight * (
                        (math.pi / 180.0 / 1e-3) ** 2 if c.getMotionType() == translational else 1.0
                    )
                    secondary_tracked.append(cname)
                tracking.setWeightForState(f"{c_path}/value", w_sec)
                tracking.setWeightForState(f"{c_path}/speed", 0.0)
            elif ground_contact and cname == "pelvis_ty":
                tracking.setWeightForState(f"{c_path}/value", 0.0)
                tracking.setWeightForState(f"{c_path}/speed", 2.0)
            elif mediolateral_guard and cname == "pelvis_tz":
                # Mediolateral guard: track the experimental mediolateral pelvis position
                # (pelvis_tz; pelvis_tx is anterior-posterior) more tightly so the
                # predictive solution cannot shift its weight sideways between the feet.
                # This tracks the measured trajectory; it does not enforce symmetry.
                tracking.setWeightForState(f"{c_path}/value", 40.0)
            elif mediolateral_guard and cname in (
                "pelvis_list",
                "pelvis_rot",
                "lumbar_latbend",
                "lumbar_rot",
            ):
                tracking.setWeightForState(f"{c_path}/value", 15.0)
            elif cname in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
                # Upweight translations (meters^2 vs radians^2) so pelvis trajectory tracks tightly
                tracking.setWeightForState(f"{c_path}/value", 10.0)
        if secondary_tracked:
            print(
                f"Weak secondary-DOF tracking (weight {secondary_tracking_weight:g}/rad^2, "
                f"translations x{(math.pi / 180.0 / 1e-3) ** 2:.0f}): {', '.join(secondary_tracked)}",
                flush=True,
            )
        problem.addGoal(tracking)

    # 1b. Compliant foot-ground contact GRF tracking goal (Stage 1 firm, Stage 2 very light)
    if ground_contact and external_loads_xml is not None and contact_tracking_weight > 0.0:
        right_paths, left_paths = get_foot_contact_force_paths(model)
        right_ef, left_ef = _parse_external_force_names(external_loads_xml)
        if right_paths and left_paths and right_ef and left_ef:
            ct = osim.MocoContactTrackingGoal("grf_tracking", contact_tracking_weight)
            ct.setExternalLoadsFile(str(external_loads_xml.resolve()))
            r_vec = osim.StdVectorString()
            for p in right_paths:
                r_vec.append(p)
            l_vec = osim.StdVectorString()
            for p in left_paths:
                l_vec.append(p)
            ct.addContactGroup(osim.MocoContactTrackingGoalGroup(r_vec, right_ef))
            ct.addContactGroup(osim.MocoContactTrackingGoalGroup(l_vec, left_ef))
            problem.addGoal(ct)
            print(
                f"Added MocoContactTrackingGoal (weight={contact_tracking_weight:g}): "
                f"{right_ef} ({len(right_paths)} spheres), {left_ef} ({len(left_paths)} spheres).",
                flush=True,
            )

    # 2. Actuator / muscle effort goal (sum of squared controls)
    effort = osim.MocoControlGoal("control_effort", effort_weight)
    effort.setExponent(2)
    effort.setDivideByDisplacement(False)
    problem.addGoal(effort)

    # 3. ACL ligament force / strain minimization goal (MocoOutputGoal)
    # MocoOutputGoal has no output scaling, so normalize through the weight:
    #   w * (x / scale)^2 == (w / scale^2) * x^2   (exponent = 2),
    # split evenly across bundles so acl_weight is O(1) for any bundle count.
    if acl_weight > 0.0:
        scale_sq = acl_scale**2 if acl_scale > 0.0 else 1.0
        per_bundle_weight = acl_weight / (max(1, len(acl_force_paths)) * scale_sq)
        for idx, force_path in enumerate(acl_force_paths):
            goal = osim.MocoOutputGoal(f"acl_{idx}_{acl_metric}", per_bundle_weight)
            goal.setOutputPath(f"{force_path}|{acl_metric}")
            goal.setExponent(2)
            goal.setDivideByDuration(True)
            problem.addGoal(goal)

    solver = configure_moco_casadi_solver(
        study,
        num_mesh_intervals=num_mesh_intervals,
        threads=threads,
        convergence_tol=1e-2,
        constraint_tol=1e-3,
        max_iterations=max_iterations,
        dynamics_mode=dynamics_mode,
        accel_weight=accel_weight,
    )

    if warm_start_guess_path is not None and warm_start_guess_path.exists():
        print(f"Warm-starting '{study_name}' from {warm_start_guess_path}", flush=True)
        solver.setGuessFile(str(warm_start_guess_path))
    else:
        # Seed Stage 1 initial guess directly from the experimental IK trajectory (values + speeds)
        try:
            guess = solver.createGuess("bounds")
            ik_model = osim.Model(model)
            ik_model.initSystem()
            ik_proc = osim.TableProcessor(str(states_ref_path))
            ik_proc.append(osim.TabOpUseAbsoluteStateNames())
            ik_table = ik_proc.processAndConvertToRadians(ik_model)
            del ik_model

            # Drop columns not present in the model (e.g., welded pf_* coordinates)
            valid_states = set(list(guess.getStateNames()))
            for lbl in list(ik_table.getColumnLabels()):
                if lbl not in valid_states:
                    ik_table.removeColumn(lbl)
            guess.insertStatesTrajectory(ik_table, True)

            # Populate coordinate speeds via finite differences of the seeded values
            g_times = np.array([float(guess.getTime()[i]) for i in range(guess.getNumTimes())])
            for sname in list(guess.getStateNames()):
                if sname.endswith("/value"):
                    spd_name = sname[:-6] + "/speed"
                    if spd_name in valid_states:
                        v = guess.getState(sname)
                        vals = np.array([float(v[i]) for i in range(v.size())])
                        spds = np.gradient(vals, g_times)
                        spd_vec = osim.Vector(len(spds), 0.0)
                        for idx, sv in enumerate(spds):
                            spd_vec.set(idx, float(sv))
                        guess.setState(spd_name, spd_vec)

            solver.setGuess(guess)
            print(
                f"Initialized '{study_name}' guess (values + speeds) from IK reference ({states_ref_path.name}).",
                flush=True,
            )
        except Exception as exc:
            print(f"Note: could not seed guess from IK ({exc}); using default bounds guess.", flush=True)

    return study


def _collect_acl_metrics(
    model, solution, acl_force_paths: list[str], knee_flex_coord: str
) -> dict[str, float]:
    outputs: list[str] = []
    for p in acl_force_paths:
        outputs.append(f"{p}|total_force")
        outputs.append(f"{p}|strain")

    _, data = extract_scalar_outputs(model, solution, outputs)

    metrics: dict[str, float] = {}
    total_acl_force = None
    for p in acl_force_paths:
        bname = p.split("/")[-1]
        f_key = f"{p}|total_force"
        e_key = f"{p}|strain"
        if f_key in data:
            arr = data[f_key]
            metrics[f"{bname} peak force (N)"] = float(np.max(arr))
            total_acl_force = arr.copy() if total_acl_force is None else total_acl_force + arr
        if e_key in data:
            metrics[f"{bname} peak strain (-)"] = float(np.max(data[e_key]))

    if total_acl_force is not None:
        metrics["Combined ACL peak force (N)"] = float(np.max(total_acl_force))
        metrics["Combined ACL mean force (N)"] = float(np.mean(total_acl_force))

    # Peak knee flexion from solution states if present
    state_names = list(solution.getStateNames())
    for sname in state_names:
        if sname.endswith(f"/{knee_flex_coord}/value"):
            v = solution.getState(sname)
            vals = np.array([float(v[i]) for i in range(v.size())], dtype=np.float64)
            metrics[f"Peak {knee_flex_coord} (deg)"] = float(np.rad2deg(np.max(np.abs(vals))))
            break

    # Peak vertical GRF from compliant foot-ground contact spheres if present
    right_paths, left_paths = get_foot_contact_force_paths(model)
    if right_paths or left_paths:
        import opensim as osim

        eval_model = osim.Model(model)
        state = eval_model.initSystem()
        st_table = solution.exportToStatesTable()
        st_labels = list(st_table.getColumnLabels())
        st_times = list(st_table.getIndependentColumn())
        r_forces = [
            osim.SmoothSphereHalfSpaceForce.safeDownCast(eval_model.getComponent(p))
            for p in right_paths
        ]
        l_forces = [
            osim.SmoothSphereHalfSpaceForce.safeDownCast(eval_model.getComponent(p))
            for p in left_paths
        ]
        peak_fy_r = 0.0
        peak_fy_l = 0.0
        for r_idx in range(st_table.getNumRows()):
            state.setTime(float(st_times[r_idx]))
            row = st_table.getRowAtIndex(r_idx)
            for c_idx, lbl in enumerate(st_labels):
                eval_model.setStateVariableValue(state, lbl, float(row[c_idx]))
            eval_model.realizeDynamics(state)
            fy_r = sum(float(cf.getRecordValues(state).get(1)) for cf in r_forces if cf is not None)
            fy_l = sum(float(cf.getRecordValues(state).get(1)) for cf in l_forces if cf is not None)
            peak_fy_r = max(peak_fy_r, abs(fy_r))
            peak_fy_l = max(peak_fy_l, abs(fy_l))
        metrics["Peak Right vertical GRF (N)"] = float(peak_fy_r)
        metrics["Peak Left vertical GRF (N)"] = float(peak_fy_l)

    if hasattr(solution, "getObjective"):
        metrics["Objective value"] = float(solution.getObjective())
    return metrics


LENHART_ACL_FORCES = [
    "/forceset/ACLpl1",
    "/forceset/ACLpl2",
    "/forceset/ACLpl3",
    "/forceset/ACLpl4",
    "/forceset/ACLpl5",
    "/forceset/ACLpl6",
    "/forceset/ACLam1",
    "/forceset/ACLam2",
    "/forceset/ACLam3",
    "/forceset/ACLam4",
    "/forceset/ACLam5",
    "/forceset/ACLam6",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Jump landing Moco study (torque or muscle driven), 3-stage design: "
            "(1) tracking calibration, (2A) predictive baseline w_acl=0, "
            "(2B) predictive ACL-minimized sweep, each 2B run compared against 2A."
        )
    )
    parser.add_argument(
        "--stage",
        choices=["all", "calibration", "predictive", "summarize"],
        default="all",
        help=(
            "'calibration': solve Stage 1 only. 'predictive': solve Stage 2 for each "
            "--acl-weights value, warm-started from --calibration-solution. 'summarize': "
            "compare every predictive_w*/metrics.json in --output-dir against w=0. "
            "'all' (default): run the three in sequence."
        ),
    )
    parser.add_argument("--model", type=Path, help="Reference JAM .osim model (not needed for --stage summarize).")
    parser.add_argument(
        "--actuation",
        choices=["torque", "muscle"],
        default="muscle",
        help="Actuation mode: 'torque' (locks PFJ + removes pf_contact/PT by default) or 'muscle' (DGF muscles + unlocked PFJ).",
    )
    parser.add_argument(
        "--lock-pfj",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override PFJ locking (default: True for torque mode, False for muscle mode).",
    )
    parser.add_argument(
        "--lock-upper-limb",
        "--simplify-upper-limb",
        dest="lock_upper_limb",
        action="store_true",
        help="Weld torso_neckhead and lump arm mass/inertia into torso, removing arm bodies & joints (recommended for Scherpereel 2023).",
    )
    parser.add_argument(
        "--external-loads",
        type=Path,
        default=None,
        help=(
            "OpenSim ExternalLoads XML file (applied directly unless --ground-contact is set, in which "
            "case it is used by MocoContactTrackingGoal and for the experimental GRF comparison)."
        ),
    )
    parser.add_argument(
        "--ground-contact",
        action="store_true",
        help="Use 6-sphere-per-foot SmoothSphereHalfSpaceForce ground contact with ZERO pelvis residuals and MocoContactTrackingGoal.",
    )
    parser.add_argument(
        "--secondary-tracking-weight",
        type=float,
        default=0.05,
        help=(
            "Per-state tracking weight (per rad^2; translations scaled so 1 mm = 1 deg) pulling the "
            "passive knee secondary DOFs toward --states-ref. Only applied when the reference holds "
            "non-zero (settled) secondary values; 0 disables (default: 0.05)."
        ),
    )
    parser.add_argument(
        "--ground-y",
        type=float,
        default=0.0,
        help="Ground plane Y height in meters when --ground-contact is enabled (default: 0.0).",
    )
    parser.add_argument(
        "--contact-tracking-weight",
        type=float,
        default=5e-3,
        help="Stage 1 MocoContactTrackingGoal weight when --ground-contact is enabled (default: 5e-3).",
    )
    parser.add_argument(
        "--minimized-contact-scale",
        type=float,
        default=0.05,
        help="Multiplier on contact-tracking-weight in every Stage 2 (predictive) solve (default: 0.05).",
    )
    parser.add_argument(
        "--passive-bounds-json",
        action="append",
        type=Path,
        default=[],
        help="JSON file(s) of physiological 6-DOF knee/PFJ bounds to clamp passive coordinates inside the surrogate domain.",
    )
    parser.add_argument(
        "--surrogate",
        action="append",
        default=[],
        help="Contact force surrogate mapping 'force_name=path/to/surrogate.json' (repeatable).",
    )
    parser.add_argument("--states-ref", type=Path, help="Experimental landing kinematics .sto/.mot.")
    parser.add_argument("--t0", type=float, help="Landing start time (s).")
    parser.add_argument("--t1", type=float, help="Landing end time (s).")
    parser.add_argument(
        "--acl-forces",
        nargs="+",
        default=LENHART_ACL_FORCES,
        help="Component paths of ACL SmoothBlankevoort1991Ligament bundles (defaults to lenhart2015's 12 ACL bundles).",
    )
    parser.add_argument(
        "--acl-metric",
        choices=["total_force", "strain"],
        default="total_force",
        help="Ligament Output to minimize in MocoOutputGoal.",
    )
    parser.add_argument(
        "--acl-scale",
        type=float,
        default=1000.0,
        help=(
            "Characteristic scale for the ACL metric (e.g., 1000 N for total_force, 0.05 for strain); "
            "each bundle's goal weight is acl_weight / (n_bundles * acl_scale^2)."
        ),
    )
    parser.add_argument(
        "--acl-weights",
        "--acl-weight",
        dest="acl_weights",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 1.0, 4.0],
        help="ACL goal weight(s) for the predictive stage; 0 is the Stage 2A predictive baseline (default: 0 0.25 1 4).",
    )
    parser.add_argument("--tracking-weight", type=float, default=25.0, help="Stage 1 kinematics tracking weight.")
    parser.add_argument(
        "--minimized-tracking-scale",
        type=float,
        default=None,
        help="Multiplier on tracking-weight in every Stage 2 solve (default: 0.05 with --ground-contact, 0.15 otherwise).",
    )
    parser.add_argument("--effort-weight", type=float, default=0.1, help="Control effort goal weight.")
    parser.add_argument(
        "--dynamics-mode",
        choices=["explicit", "implicit"],
        default="explicit",
        help="Multibody dynamics mode for MocoCasADiSolver (default: explicit).",
    )
    parser.add_argument(
        "--accel-weight",
        type=float,
        default=1e-6,
        help="Implicit multibody acceleration regularization weight (only used when --dynamics-mode implicit).",
    )
    parser.add_argument("--knee-flex-coord", default="knee_flex_r", help="Knee flexion coordinate name for reporting.")
    parser.add_argument("--mesh-intervals", type=int, default=25, help="Number of collocation mesh intervals.")
    parser.add_argument("--threads", type=int, default=8, help="Parallel threads for MocoCasADiSolver.")
    parser.add_argument("--max-iterations", type=int, default=2000, help="IPOPT max iterations.")
    parser.add_argument(
        "--calibration-solution",
        "--baseline-guess",
        dest="calibration_solution",
        type=Path,
        default=None,
        help=(
            "Existing Stage 1 calibration .sto. Required for --stage predictive; with --stage all it "
            "skips Stage 1 when the file exists. Default: <output-dir>/calibration/"
            f"{CALIBRATION_STO_NAME}."
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for solutions & reports.")
    args = parser.parse_args()

    if args.stage != "summarize":
        missing = [
            name
            for name, val in (("--model", args.model), ("--states-ref", args.states_ref), ("--t0", args.t0), ("--t1", args.t1))
            if val is None
        ]
        if missing:
            parser.error(f"--stage {args.stage} requires {', '.join(missing)}")
    return args


CALIBRATION_STO_NAME = "landing_tracking_calibration.sto"


def _weight_tag(w: float) -> str:
    return f"w{w:g}"


def _experimental_grf_peaks(external_loads_xml: Path, t0: float, t1: float) -> dict[str, float]:
    """Peak measured vertical GRF per side within [t0, t1] from the ExternalLoads data file."""
    import opensim as osim

    root = ET.parse(str(external_loads_xml)).getroot()
    datafile_el = root.find(".//datafile")
    if datafile_el is None or not (datafile_el.text or "").strip():
        return {}
    data_path = Path(datafile_el.text.strip())
    if not data_path.is_absolute():
        data_path = external_loads_xml.resolve().parent / data_path
    if not data_path.exists():
        return {}
    table = osim.TimeSeriesTable(str(data_path))
    times = np.array(list(table.getIndependentColumn()), dtype=np.float64)
    in_window = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
    peaks: dict[str, float] = {}
    for ef in root.iter("ExternalForce"):
        body_el = ef.find("applied_to_body")
        fid_el = ef.find("force_identifier")
        if body_el is None or fid_el is None:
            continue
        side = {"calcn_r": "Right", "calcn_l": "Left"}.get((body_el.text or "").strip())
        col = f"{(fid_el.text or '').strip()}y"
        if side is None or not table.hasColumn(col):
            continue
        view = table.getDependentColumn(col)
        vals = np.array([float(view[i]) for i in range(view.size())], dtype=np.float64)
        if np.any(in_window):
            key = f"Experimental peak {side} vertical GRF (N)"
            peaks[key] = max(peaks.get(key, 0.0), float(np.max(np.abs(vals[in_window]))))
    return peaks


def _solution_metrics(args, model, solution) -> dict[str, float]:
    """ACL / kinematic / GRF metrics, experimental GRF comparison, and objective terms."""
    metrics = _collect_acl_metrics(model, solution, args.acl_forces, args.knee_flex_coord)
    if args.external_loads is not None and args.external_loads.exists():
        exp = _experimental_grf_peaks(args.external_loads, args.t0, args.t1)
        metrics.update(exp)
        for side in ("Right", "Left"):
            sim_key = f"Peak {side} vertical GRF (N)"
            exp_key = f"Experimental peak {side} vertical GRF (N)"
            if sim_key in metrics and exp.get(exp_key, 0.0) > 0.0:
                metrics[f"{side} vertical GRF peak ratio (sim/exp)"] = metrics[sim_key] / exp[exp_key]
    for name, val in objective_breakdown(solution).items():
        metrics[f"Objective term: {name}"] = val
    return metrics


def _unseal_if_failed(solution, label: str) -> bool:
    """Return whether IPOPT converged. An unconverged MocoSolution is sealed and every
    accessor (including write()) throws, so unseal it to keep the last iterate for
    inspection and warm starts; metrics.json then records converged = false."""
    if solution.success():
        return True
    print(
        f"WARNING: {label} solve did not converge (status: {solution.getStatus()}, "
        f"{solution.getNumIterations()} iterations). Saving the last iterate anyway; "
        "treat its metrics with caution.",
        flush=True,
    )
    solution.unseal()
    return False


def _write_metrics(
    path: Path,
    stage: str,
    acl_weight: float | None,
    metrics: dict[str, float],
    *,
    converged: bool = True,
    solution=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "acl_weight": acl_weight, "converged": bool(converged), "metrics": metrics}
    if solution is not None:
        payload["ipopt_status"] = str(solution.getStatus())
        payload["ipopt_iterations"] = int(solution.getNumIterations())
        payload["solver_duration_s"] = float(solution.getSolverDuration())
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to {path}", flush=True)
    for key, val in metrics.items():
        if key.startswith("Objective term") or "GRF" in key or key.startswith("Combined"):
            print(f"  {key:<52s} {val:12.4g}", flush=True)


def _make_model(args, stage_dir: Path, surrogate_map, *, suffix: str):
    return convert_jam_model_to_smooth_moco(
        base_model_path=args.model,
        surrogate_map=surrogate_map,
        actuation_mode=args.actuation,
        lock_pfj=args.lock_pfj,
        lock_upper_limb=args.lock_upper_limb,
        external_loads_xml=args.external_loads,
        ground_contact=args.ground_contact,
        ground_y=args.ground_y,
        output_model_path=stage_dir / f"landing_{args.actuation}_smooth_moco_{suffix}.osim",
    )


def _common_study_kwargs(args, passive_bounds) -> dict:
    return dict(
        states_ref_path=args.states_ref,
        t0=args.t0,
        t1=args.t1,
        effort_weight=args.effort_weight,
        acl_force_paths=args.acl_forces,
        acl_metric=args.acl_metric,
        acl_scale=args.acl_scale,
        num_mesh_intervals=args.mesh_intervals,
        threads=args.threads,
        max_iterations=args.max_iterations,
        dynamics_mode=args.dynamics_mode,
        accel_weight=args.accel_weight,
        passive_bounds=passive_bounds,
        ground_contact=args.ground_contact,
        external_loads_xml=args.external_loads,
        secondary_tracking_weight=args.secondary_tracking_weight,
    )


def run_calibration(args, surrogate_map, passive_bounds) -> Path:
    """Stage 1: tight kinematics + GRF tracking, w_acl = 0. Warm start only."""
    stage_dir = args.output_dir / "calibration"
    stage_dir.mkdir(parents=True, exist_ok=True)
    model = _make_model(args, stage_dir, surrogate_map, suffix="calibration")

    print("\n=== Stage 1: Tracking calibration (w_acl = 0) ===", flush=True)
    study = _build_landing_study(
        model=model,
        tracking_weight=args.tracking_weight,
        acl_weight=0.0,
        study_name="landing_tracking_calibration",
        contact_tracking_weight=args.contact_tracking_weight,
        mediolateral_guard=False,
        **_common_study_kwargs(args, passive_bounds),
    )
    solution = study.solve()
    converged = _unseal_if_failed(solution, "calibration")
    sto = stage_dir / CALIBRATION_STO_NAME
    solution.write(str(sto))
    print(f"Saved calibration solution to {sto}", flush=True)
    _write_metrics(
        stage_dir / "metrics.json", "calibration", 0.0,
        _solution_metrics(args, model, solution), converged=converged, solution=solution,
    )
    return sto


def run_predictive(args, surrogate_map, passive_bounds, acl_weight: float, calibration_sto: Path) -> None:
    """Stage 2A (acl_weight = 0) or 2B (> 0): identical light predictive weights + guard."""
    min_track_scale = (
        args.minimized_tracking_scale
        if args.minimized_tracking_scale is not None
        else (0.05 if args.ground_contact else 0.15)
    )
    tag = _weight_tag(acl_weight)
    stage_dir = args.output_dir / f"predictive_{tag}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    model = _make_model(args, stage_dir, surrogate_map, suffix=f"predictive_{tag}")

    label = "2A predictive baseline" if acl_weight <= 0.0 else "2B predictive ACL-minimized"
    print(f"\n=== Stage {label} (w_acl = {acl_weight:g}) ===", flush=True)
    study = _build_landing_study(
        model=model,
        tracking_weight=args.tracking_weight * min_track_scale,
        acl_weight=acl_weight,
        study_name=f"landing_predictive_{tag}",
        contact_tracking_weight=args.contact_tracking_weight * args.minimized_contact_scale,
        mediolateral_guard=args.ground_contact,
        warm_start_guess_path=calibration_sto,
        **_common_study_kwargs(args, passive_bounds),
    )
    solution = study.solve()
    converged = _unseal_if_failed(solution, f"predictive {tag}")
    sto = stage_dir / f"landing_predictive_{tag}_solution.sto"
    solution.write(str(sto))
    print(f"Saved predictive solution to {sto}", flush=True)
    _write_metrics(
        stage_dir / "metrics.json", "predictive", acl_weight,
        _solution_metrics(args, model, solution), converged=converged, solution=solution,
    )


def summarize_sweep(output_dir: Path) -> None:
    """Compare every predictive_w*/metrics.json against the w_acl = 0 predictive baseline."""
    runs: dict[float, dict[str, float]] = {}
    for metrics_path in sorted(output_dir.glob("predictive_w*/metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        runs[float(payload["acl_weight"])] = payload["metrics"]
        if not payload.get("converged", True):
            print(f"WARNING: {metrics_path.parent.name} did not converge; its comparisons are unreliable.")
    if not runs:
        print(f"No predictive_w*/metrics.json found under {output_dir}; nothing to summarize.")
        return

    calib_path = output_dir / "calibration" / "metrics.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8"))["metrics"] if calib_path.exists() else {}

    pareto_keys = [
        "Combined ACL peak force (N)",
        "Combined ACL mean force (N)",
        "Objective term: control_effort",
        "Peak Right vertical GRF (N)",
        "Peak Left vertical GRF (N)",
        "Peak knee_flex_r (deg)",
    ]
    sweep = {
        "calibration": {k: calib.get(k) for k in pareto_keys} if calib else None,
        "runs": [
            {"acl_weight": w, **{k: runs[w].get(k) for k in pareto_keys}} for w in sorted(runs)
        ],
    }
    sweep_path = output_dir / "sweep_summary.json"
    sweep_path.write_text(json.dumps(sweep, indent=2), encoding="utf-8")
    print(f"Saved sweep summary (ACL load vs effort/GRF) to {sweep_path}")

    if 0.0 not in runs:
        print("No w_acl = 0 predictive baseline (Stage 2A) found; skipping A/B comparisons.")
        return
    for w in sorted(runs):
        if w <= 0.0:
            continue
        summarize_ab_comparison(
            runs[0.0],
            runs[w],
            title=f"Predictive landing: w_acl = {w:g} vs. predictive baseline w_acl = 0",
            save_json=output_dir / f"ab_comparison_{_weight_tag(w)}_vs_w0.json",
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "summarize":
        summarize_sweep(args.output_dir)
        return

    surrogate_map = _parse_surrogates(args.surrogate)
    passive_bounds = _load_passive_bounds(args.passive_bounds_json)
    calibration_sto = args.calibration_solution or (args.output_dir / "calibration" / CALIBRATION_STO_NAME)

    if args.stage == "calibration":
        run_calibration(args, surrogate_map, passive_bounds)
        return

    if args.stage == "all" and not calibration_sto.exists():
        calibration_sto = run_calibration(args, surrogate_map, passive_bounds)
    elif args.stage == "all":
        print(f"Using existing calibration solution: {calibration_sto}", flush=True)

    if not calibration_sto.exists():
        raise FileNotFoundError(
            f"Calibration solution not found: {calibration_sto}. Run --stage calibration first "
            "or pass --calibration-solution."
        )

    for w in args.acl_weights:
        run_predictive(args, surrogate_map, passive_bounds, w, calibration_sto)

    if args.stage == "all":
        summarize_sweep(args.output_dir)


if __name__ == "__main__":
    main()
