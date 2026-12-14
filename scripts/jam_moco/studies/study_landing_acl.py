#!/usr/bin/env python3
"""
Whole-Body Moco Pilot Study 1: Minimizing ACL Ligament Force During Single-Leg Landing.

Runs a paired A/B comparison (and optional weight sweep) on a scaled Lenhart/Smith
6-DOF knee model with `SmoothBlankevoort1991Ligament` and
`SmoothSurrogateArticularContactForce`:

  1. Baseline (`w_acl = 0.0`):
       Tracks the experimental single-leg landing kinematics (+ muscle effort)
       to establish natural landing mechanics and baseline ACL force/strain.
  2. Minimized (`w_acl > 0.0`, warm-started from Baseline):
       Relaxes kinematics tracking so the body is free to adapt its landing
       strategy (e.g., deeper knee/hip flexion, trunk lean, hamstring
       co-activation) while penalizing ACL ligament tension via
       `MocoOutputGoal` (exponent = 2) on `/forceset/<acl>|total_force`.

Example (inside opensim_jam_moco.sif on HPC):
  python3 scripts/jam_moco/studies/study_landing_acl.py \\
      --model models/lenhart_landing_scaled.osim \\
      --surrogate tf_contact=surrogates/tfj_surrogate.json \\
      --surrogate pf_contact=surrogates/pfj_surrogate.json \\
      --states-ref data/landing_ik.sto \\
      --acl-forces /forceset/ACLpl /forceset/ACLa \\
      --acl-weight 1.0 \\
      --t0 0.0 --t1 0.35 \\
      --threads 16 \\
      --output-dir results/landing_acl
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from moco_jam_utils import (
    PASSIVE_KNEE_COORDS,
    configure_moco_casadi_solver,
    convert_jam_model_to_smooth_moco,
    extract_scalar_outputs,
    get_foot_contact_force_paths,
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
    enforce_bilateral_symmetry: bool = False,
    warm_start_guess_path: Path | None = None,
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
        for i in range(coord_set.getSize()):
            c = coord_set.get(i)
            cname = c.getName()
            c_path = c.getAbsolutePathString()
            if cname in PASSIVE_KNEE_COORDS:
                tracking.setWeightForState(f"{c_path}/value", 0.0)
                tracking.setWeightForState(f"{c_path}/speed", 0.0)
            elif ground_contact and cname == "pelvis_ty":
                tracking.setWeightForState(f"{c_path}/value", 0.0)
                tracking.setWeightForState(f"{c_path}/speed", 2.0)
            elif enforce_bilateral_symmetry and cname == "pelvis_tx":
                # Keep mediolateral COM centered between both feet so zero-residual dynamics
                # prevent shifting weight onto the unmodeled left leg.
                tracking.setWeightForState(f"{c_path}/value", 40.0)
            elif enforce_bilateral_symmetry and cname in (
                "pelvis_list",
                "pelvis_rot",
                "lumbar_latbend",
                "lumbar_rot",
            ):
                tracking.setWeightForState(f"{c_path}/value", 15.0)
            elif cname in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
                # Upweight translations (meters^2 vs radians^2) so pelvis trajectory tracks tightly
                tracking.setWeightForState(f"{c_path}/value", 10.0)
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
    if acl_weight > 0.0:
        per_bundle_weight = acl_weight / max(1, len(acl_force_paths))
        for idx, force_path in enumerate(acl_force_paths):
            goal = osim.MocoOutputGoal(f"acl_{idx}_{acl_metric}", per_bundle_weight)
            goal.setOutputPath(f"{force_path}|{acl_metric}")
            goal.setExponent(2)
            goal.setDivideByDuration(True)
            # Normalize output scale so weight is O(1) (e.g., 1000 N for force)
            if acl_scale > 0.0 and hasattr(goal, "setScaleFactor"):
                goal.setScaleFactor(1.0 / acl_scale)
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
        description="Jump landing Moco study: Baseline vs. ACL force minimization (torque or muscle driven)."
    )
    parser.add_argument("--model", required=True, type=Path, help="Reference JAM .osim model.")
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
        help="OpenSim ExternalLoads XML file (applied directly unless --ground-contact is set, in which case it is used by MocoContactTrackingGoal).",
    )
    parser.add_argument(
        "--ground-contact",
        action="store_true",
        help="Use 6-sphere-per-foot SmoothSphereHalfSpaceForce ground contact with ZERO pelvis residuals and MocoContactTrackingGoal.",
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
        help="Baseline MocoContactTrackingGoal weight when --ground-contact is enabled (default: 5e-3).",
    )
    parser.add_argument(
        "--minimized-contact-scale",
        type=float,
        default=0.05,
        help="Multiplier on contact-tracking-weight in Stage 2 predictive ACL solve (default: 0.05).",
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
    parser.add_argument("--states-ref", required=True, type=Path, help="Experimental landing kinematics .sto/.mot.")
    parser.add_argument("--t0", type=float, required=True, help="Landing start time (s).")
    parser.add_argument("--t1", type=float, required=True, help="Landing end time (s).")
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
        help="Characteristic scale for ACL metric (e.g., 1000 N for total_force, 0.05 for strain).",
    )
    parser.add_argument(
        "--acl-weight",
        type=float,
        default=1.0,
        help="Weight on the ACL minimization goal for the Minimized condition (if 0, runs baseline only).",
    )
    parser.add_argument("--tracking-weight", type=float, default=25.0, help="Baseline kinematics tracking weight.")
    parser.add_argument(
        "--minimized-tracking-scale",
        type=float,
        default=None,
        help="Multiplier on tracking-weight in Stage 2 (default: 0.05 with --ground-contact, 0.15 otherwise).",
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
        "--baseline-guess",
        type=Path,
        default=None,
        help="Optional pre-solved baseline .sto to skip Stage 1 during Slurm Pareto sweeps.",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for solutions & reports.")
    return parser.parse_args()


def main() -> None:
    import opensim as osim

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    surrogate_map = _parse_surrogates(args.surrogate)
    passive_bounds = _load_passive_bounds(args.passive_bounds_json)
    min_track_scale = (
        args.minimized_tracking_scale
        if args.minimized_tracking_scale is not None
        else (0.05 if args.ground_contact else 0.15)
    )

    smooth_model_path = args.output_dir / f"landing_{args.actuation}_smooth_moco.osim"
    model = convert_jam_model_to_smooth_moco(
        base_model_path=args.model,
        surrogate_map=surrogate_map,
        actuation_mode=args.actuation,
        lock_pfj=args.lock_pfj,
        lock_upper_limb=args.lock_upper_limb,
        external_loads_xml=args.external_loads,
        ground_contact=args.ground_contact,
        ground_y=args.ground_y,
        output_model_path=smooth_model_path,
    )

    # --- Stage 1: Baseline (w_acl = 0.0) ---
    baseline_sto = args.output_dir / "landing_baseline_solution.sto"
    if args.baseline_guess is not None and args.baseline_guess.exists():
        print(f"Using existing baseline trajectory: {args.baseline_guess}")
        baseline_sol = osim.MocoTrajectory(str(args.baseline_guess))
        baseline_sto = args.baseline_guess
    else:
        print("\n=== Stage 1: Solving Baseline Landing (w_acl = 0.0) ===", flush=True)
        base_study = _build_landing_study(
            model=model,
            states_ref_path=args.states_ref,
            t0=args.t0,
            t1=args.t1,
            tracking_weight=args.tracking_weight,
            effort_weight=args.effort_weight,
            acl_force_paths=args.acl_forces,
            acl_weight=0.0,
            acl_metric=args.acl_metric,
            acl_scale=args.acl_scale,
            study_name="landing_acl_baseline",
            num_mesh_intervals=args.mesh_intervals,
            threads=args.threads,
            max_iterations=args.max_iterations,
            dynamics_mode=args.dynamics_mode,
            accel_weight=args.accel_weight,
            passive_bounds=passive_bounds,
            ground_contact=args.ground_contact,
            external_loads_xml=args.external_loads,
            contact_tracking_weight=args.contact_tracking_weight,
            enforce_bilateral_symmetry=False,
        )
        baseline_sol = base_study.solve()
        baseline_sol.write(str(baseline_sto))
        print(f"Saved baseline solution to {baseline_sto}", flush=True)

    if args.acl_weight <= 0.0:
        print("acl_weight <= 0: finished baseline-only run.")
        return

    # --- Stage 2: ACL-Minimized (warm-started from Baseline) ---
    print(f"\n=== Stage 2: Solving Predictive ACL-Minimized Landing (w_acl = {args.acl_weight}) ===", flush=True)
    min_study = _build_landing_study(
        model=model,
        states_ref_path=args.states_ref,
        t0=args.t0,
        t1=args.t1,
        tracking_weight=args.tracking_weight * min_track_scale,
        effort_weight=args.effort_weight,
        acl_force_paths=args.acl_forces,
        acl_weight=args.acl_weight,
        acl_metric=args.acl_metric,
        acl_scale=args.acl_scale,
        study_name=f"landing_acl_min_w{args.acl_weight:g}",
        num_mesh_intervals=args.mesh_intervals,
        threads=args.threads,
        max_iterations=args.max_iterations,
        dynamics_mode=args.dynamics_mode,
        accel_weight=args.accel_weight,
        passive_bounds=passive_bounds,
        ground_contact=args.ground_contact,
        external_loads_xml=args.external_loads,
        contact_tracking_weight=args.contact_tracking_weight * args.minimized_contact_scale,
        enforce_bilateral_symmetry=args.ground_contact,
        warm_start_guess_path=baseline_sto,
    )
    min_sol = min_study.solve()
    min_sto = args.output_dir / f"landing_acl_min_w{args.acl_weight:g}_solution.sto"
    min_sol.write(str(min_sto))
    print(f"Saved ACL-minimized solution to {min_sto}")

    # --- A/B Comparison Summary ---
    base_metrics = _collect_acl_metrics(model, baseline_sol, args.acl_forces, args.knee_flex_coord)
    min_metrics = _collect_acl_metrics(model, min_sol, args.acl_forces, args.knee_flex_coord)
    summarize_ab_comparison(
        base_metrics,
        min_metrics,
        title=f"Single-Leg Landing A/B Comparison (w_acl = {args.acl_weight:g})",
        save_json=args.output_dir / f"ab_comparison_w{args.acl_weight:g}.json",
    )


if __name__ == "__main__":
    main()
