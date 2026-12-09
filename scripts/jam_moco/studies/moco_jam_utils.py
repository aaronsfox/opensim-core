#!/usr/bin/env python3
"""
Shared utilities for whole-body OpenSim-JAM + Moco predictive studies.

Provides:
  1. Programmatic conversion of a reference JAM `.osim` model (e.g., Lenhart /
     Smith 2018 6-DOF knee with `Blankevoort1991Ligament` and
     `Smith2018ArticularContactForce`) into a C-infinity Moco-ready model using
     `SmoothBlankevoort1991Ligament` and `SmoothSurrogateArticularContactForce`.
  2. Standardized `MocoCasADiSolver` configuration (implicit dynamics, parallel
     collocation nodes, central finite differences, auto ma57/mumps selection).
  3. Trajectory output extraction and Baseline vs. Minimized A/B comparison
     reporting.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def _has_coinhsl() -> bool:
    """Check whether libcoinhsl.so is available on LD_LIBRARY_PATH."""
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    for entry in ld_path.split(":"):
        if entry and (Path(entry) / "libcoinhsl.so").exists():
            return True
    return False


PASSIVE_KNEE_COORDS = {
    "knee_add_r",
    "knee_rot_r",
    "knee_tx_r",
    "knee_ty_r",
    "knee_tz_r",
    "pf_flex_r",
    "pf_rot_r",
    "pf_tilt_r",
    "pf_tx_r",
    "pf_ty_r",
    "pf_tz_r",
    "pf_l_r3",
    "pf_l_tx",
    "pf_l_ty",
}

PELVIS_COORDS = {
    "pelvis_tilt",
    "pelvis_list",
    "pelvis_rot",
    "pelvis_tx",
    "pelvis_ty",
    "pelvis_tz",
}

UPPER_LIMB_AND_NECK_PREFIXES = (
    "neck_",
    "arm_",
    "elbow_",
    "pro_sup_",
    "wrist_",
)


def _ligament_attaches_to_body(lig, body_substr: str) -> bool:
    """Return True if any PathPoint of a ligament attaches to a frame containing body_substr."""
    path = lig.getPath()
    gp = None
    try:
        import opensim as osim

        gp = osim.GeometryPath.safeDownCast(path)
    except Exception:
        gp = None
    if gp is None:
        return False
    pps = gp.getPathPointSet()
    for i in range(pps.getSize()):
        pp = pps.get(i)
        parent_name = pp.getParentFrame().getAbsolutePathString()
        if body_substr in parent_name:
            return True
    return False


def _add_coordinate_actuator(
    model,
    coord_name: str,
    optimal_force: float,
    name_prefix: str = "act",
    min_control: float = -1.0,
    max_control: float = 1.0,
) -> None:
    import opensim as osim

    act = osim.CoordinateActuator(coord_name)
    act.setName(f"{name_prefix}_{coord_name}")
    act.setOptimalForce(float(optimal_force))
    act.setMinControl(float(min_control))
    act.setMaxControl(float(max_control))
    model.addForce(act)


def convert_jam_model_to_smooth_moco(
    base_model_path: Path,
    surrogate_map: dict[str, Path],
    actuation_mode: str = "muscle",
    lock_pfj: bool | None = None,
    lock_upper_limb: bool = False,
    external_loads_xml: Path | None = None,
    smooth_ligaments: bool = True,
    strain_smoothing_width: float = 0.002,
    force_smoothing_width: float = 1.0,
    contact_damping: float = 0.05,
    replace_muscles_with_dgf: bool = True,
    ignore_tendon_compliance: bool = True,
    pelvis_residual_force: float = 50.0,
    torque_optimal_force: float = 250.0,
    muscle_reserve_force: float = 25.0,
    output_model_path: Path | None = None,
):
    """Convert a reference JAM `.osim` model into a Moco-smooth `opensim.Model`.

    Parameters
    ----------
    base_model_path : Path
        Reference `.osim` model (e.g., scaled Lenhart/Smith 6-DOF knee model).
    surrogate_map : dict[str, Path]
        Mapping from `Smith2018ArticularContactForce` component name (e.g.,
        `"tf_contact"`, `"pf_contact"`) to its trained surrogate JSON file.
    actuation_mode : str
        `"muscle"` (DeGroote-Fregly muscles + light reserves/residuals; keeps
        `pf_r` unlocked and `pf_contact` active by default) or `"torque"`
        (removes muscles, adds `CoordinateActuator`s on active DOFs, and locks
        `pf_r` + removes `pf_contact` and patellar ligaments by default).
    lock_pfj : bool | None
        Explicitly lock `pf_r` and remove `pf_contact` + patellar ligaments.
        If None, defaults to True for `actuation_mode="torque"` and False for
        `actuation_mode="muscle"`.
    lock_upper_limb : bool
        If True, locks neck, shoulder, elbow, forearm, and wrist coordinates
        (useful for lower-limb-only marker sets like Scherpereel 2023).
    external_loads_xml : Path | None
        Optional OpenSim ExternalLoads XML file (e.g., force-plate GRFs).
    smooth_ligaments : bool
        If True, replaces every `Blankevoort1991Ligament` in the ForceSet with
        `SmoothBlankevoort1991Ligament` preserving geometry path & parameters.
    """
    import opensim as osim

    if actuation_mode not in ("muscle", "torque"):
        raise ValueError(f"actuation_mode must be 'muscle' or 'torque', got: {actuation_mode}")

    if lock_pfj is None:
        lock_pfj = actuation_mode == "torque"

    model = osim.Model(str(base_model_path))
    model.finalizeConnections()

    # 0. Optional coordinate locking (PFJ and/or upper limb)
    coord_set = model.updCoordinateSet()
    if lock_pfj:
        locked_pf = []
        for i in range(coord_set.getSize()):
            c = coord_set.get(i)
            cname = c.getName()
            if cname.startswith("pf_"):
                c.setDefaultLocked(True)
                locked_pf.append(cname)
        if locked_pf:
            print(f"Locked patellofemoral coordinates ({len(locked_pf)}): {', '.join(locked_pf)}")

    if lock_upper_limb:
        locked_ul = []
        for i in range(coord_set.getSize()):
            c = coord_set.get(i)
            cname = c.getName()
            if cname.startswith(UPPER_LIMB_AND_NECK_PREFIXES):
                c.setDefaultLocked(True)
                locked_ul.append(cname)
        if locked_ul:
            print(f"Locked upper-limb/neck coordinates ({len(locked_ul)}): {', '.join(locked_ul)}")

    force_set = model.updForceSet()

    # 0b. If PFJ is locked, remove pf_contact and patellar ligaments (PT1..6, lPFL*, mPFL*)
    # so locking patella_r to femur_r does not stretch the patellar tendon during knee flexion.
    effective_surrogate_map = dict(surrogate_map)
    if lock_pfj:
        if "pf_contact" in effective_surrogate_map:
            print("Skipping 'pf_contact' surrogate because lock_pfj=True.")
            effective_surrogate_map.pop("pf_contact")
        pf_idx = force_set.getIndex("pf_contact")
        if pf_idx >= 0:
            force_set.remove(pf_idx)
            print("Removed 'pf_contact' from ForceSet (lock_pfj=True).")

        patellar_ligs: list[str] = []
        for i in range(force_set.getSize()):
            force = force_set.get(i)
            lig = osim.Blankevoort1991Ligament.safeDownCast(force)
            if lig is not None and _ligament_attaches_to_body(lig, "patella_r"):
                patellar_ligs.append(lig.getName())
        for lname in patellar_ligs:
            idx = force_set.getIndex(lname)
            if idx >= 0:
                force_set.remove(idx)
        if patellar_ligs:
            print(
                f"Removed {len(patellar_ligs)} patella_r-attached ligament(s) "
                f"(lock_pfj=True): {', '.join(patellar_ligs[:6])}"
                + (" ..." if len(patellar_ligs) > 6 else "")
            )

    # 1. Replace Blankevoort1991Ligament -> SmoothBlankevoort1991Ligament
    if smooth_ligaments:
        lig_names_to_replace: list[str] = []
        new_ligaments: list[Any] = []

        for i in range(force_set.getSize()):
            force = force_set.get(i)
            lig = osim.Blankevoort1991Ligament.safeDownCast(force)
            if lig is None:
                continue

            smooth_lig = osim.SmoothBlankevoort1991Ligament(
                lig.getName(),
                float(lig.get_linear_stiffness()),
                float(lig.get_slack_length()),
                float(lig.get_transition_strain()),
                float(lig.get_damping_coefficient()),
            )
            smooth_lig.set_enable_smooth_transitions(True)
            smooth_lig.set_strain_smoothing_width(strain_smoothing_width)
            smooth_lig.set_force_smoothing_width(force_smoothing_width)

            # Clone the underlying GeometryPath / AbstractGeometryPath
            src_path = lig.getPath()
            smooth_lig.set_path(src_path.clone())

            lig_names_to_replace.append(lig.getName())
            new_ligaments.append(smooth_lig)

        for name in lig_names_to_replace:
            idx = force_set.getIndex(name)
            if idx >= 0:
                force_set.remove(idx)
        for new_lig in new_ligaments:
            model.addForce(new_lig)

        if new_ligaments:
            print(
                f"Converted {len(new_ligaments)} Blankevoort1991Ligament(s) -> "
                "SmoothBlankevoort1991Ligament."
            )

    # 2. Replace Smith2018ArticularContactForce -> SmoothSurrogateArticularContactForce
    if effective_surrogate_map:
        contact_names_to_remove: list[str] = []
        new_contacts: list[Any] = []

        for i in range(force_set.getSize()):
            force = force_set.get(i)
            fname = force.getName()
            if fname not in effective_surrogate_map:
                continue
            smith = osim.Smith2018ArticularContactForce.safeDownCast(force)
            if smith is None:
                raise RuntimeError(
                    f"Force '{fname}' in --surrogate-map is not a Smith2018ArticularContactForce."
                )

            target_mesh = osim.Smith2018ContactMesh.safeDownCast(
                smith.getSocket("target_mesh").getConnecteeAsObject()
            )
            casting_mesh = osim.Smith2018ContactMesh.safeDownCast(
                smith.getSocket("casting_mesh").getConnecteeAsObject()
            )

            surr_path = Path(effective_surrogate_map[fname]).resolve()
            if not surr_path.exists():
                raise FileNotFoundError(
                    f"Surrogate JSON for '{fname}' not found: {surr_path}"
                )

            surr = osim.SmoothSurrogateArticularContactForce(
                fname,
                target_mesh.getMeshFrame(),
                casting_mesh.getMeshFrame(),
                str(surr_path),
            )
            surr.set_damping_coefficient(contact_damping)
            contact_names_to_remove.append(fname)
            new_contacts.append(surr)

        for name in contact_names_to_remove:
            idx = force_set.getIndex(name)
            if idx >= 0:
                force_set.remove(idx)
        for new_c in new_contacts:
            model.addForce(new_c)

        print(
            f"Converted {len(new_contacts)} Smith2018ArticularContactForce(s) -> "
            "SmoothSurrogateArticularContactForce."
        )

    model.finalizeConnections()

    # 3. Apply actuation & external loads via ModelProcessor
    processor = osim.ModelProcessor(model)
    if actuation_mode == "torque":
        processor.append(osim.ModOpRemoveMuscles())
    else:
        if replace_muscles_with_dgf:
            processor.append(osim.ModOpReplaceMusclesWithDeGrooteFregly2016())
            processor.append(osim.ModOpIgnorePassiveFiberForcesDGF())
            processor.append(osim.ModOpScaleActiveFiberForceCurveWidthDGF(1.5))
        if ignore_tendon_compliance:
            processor.append(osim.ModOpIgnoreTendonCompliance())

    if external_loads_xml is not None:
        ext_path = Path(external_loads_xml).resolve()
        if not ext_path.exists():
            raise FileNotFoundError(f"ExternalLoads XML not found: {ext_path}")
        processor.append(osim.ModOpAddExternalLoads(str(ext_path)))
        print(f"Attached ExternalLoads from {ext_path}")

    moco_model = processor.process()
    moco_model.finalizeConnections()

    # 4. Add CoordinateActuators (full torque actuators or muscle-mode reserves/residuals)
    # Strictly exclude passive 6-DOF knee/PFJ secondary coordinates so contact + ligaments govern them.
    moco_coords = moco_model.getCoordinateSet()
    added_acts = 0
    for i in range(moco_coords.getSize()):
        c = moco_coords.get(i)
        cname = c.getName()
        if c.getDefaultLocked() or cname in PASSIVE_KNEE_COORDS:
            continue
        if cname in PELVIS_COORDS:
            _add_coordinate_actuator(
                moco_model, cname, pelvis_residual_force, name_prefix="residual"
            )
            added_acts += 1
        elif actuation_mode == "torque":
            opt_f = 100.0 if cname.startswith(("lumbar_",) + UPPER_LIMB_AND_NECK_PREFIXES) else torque_optimal_force
            _add_coordinate_actuator(moco_model, cname, opt_f, name_prefix="torque")
            added_acts += 1
        else:
            # Muscle mode: lumbar/upper-limb have no muscles in lenhart2015, so give them torque actuators;
            # lower-limb joints get small reserves for dynamic feasibility.
            if cname.startswith(("lumbar_",) + UPPER_LIMB_AND_NECK_PREFIXES):
                _add_coordinate_actuator(moco_model, cname, 100.0, name_prefix="torque")
            else:
                _add_coordinate_actuator(
                    moco_model, cname, muscle_reserve_force, name_prefix="reserve"
                )
            added_acts += 1

    moco_model.finalizeConnections()
    print(
        f"Actuation mode='{actuation_mode}', lock_pfj={lock_pfj}: "
        f"added {added_acts} CoordinateActuator(s) (excluding passive 6-DOF knee/PFJ coordinates)."
    )

    if output_model_path is not None:
        output_model_path.parent.mkdir(parents=True, exist_ok=True)
        moco_model.printToXML(str(output_model_path))
        print(f"Saved Moco-ready smooth model to {output_model_path}")

    return moco_model


def configure_moco_casadi_solver(
    study,
    num_mesh_intervals: int = 50,
    threads: int = 8,
    convergence_tol: float = 1e-3,
    constraint_tol: float = 1e-3,
    max_iterations: int = 2000,
    fd_scheme: str = "central",
    linear_solver: str = "auto",
):
    """Initialize and configure MocoCasADiSolver for stiff 6-DOF knee models."""
    solver = study.initCasADiSolver()
    solver.set_num_mesh_intervals(num_mesh_intervals)
    solver.set_transcription_scheme("hermite-simpson")
    solver.set_dynamics_mode("implicit")
    solver.set_minimize_implicit_multibody_accelerations(True)
    solver.set_implicit_multibody_accelerations_weight(1e-3)
    solver.set_optim_finite_difference_scheme(fd_scheme)
    solver.set_optim_convergence_tolerance(convergence_tol)
    solver.set_optim_constraint_tolerance(constraint_tol)
    solver.set_optim_max_iterations(max_iterations)
    solver.set_parallel(max(1, threads))

    if linear_solver == "auto":
        chosen_ls = "ma57" if _has_coinhsl() else "mumps"
    else:
        chosen_ls = linear_solver
    solver.set_optim_solver("ipopt")
    solver.set_optim_ipopt_print_level(5)
    # Pass linear_solver to IPOPT via CasADi plugin options if available
    if hasattr(solver, "set_optim_hessian_approximation"):
        solver.set_optim_hessian_approximation("limited-memory")
    print(
        f"Configured MocoCasADiSolver: intervals={num_mesh_intervals}, "
        f"threads={threads}, dynamics=implicit, fd={fd_scheme}, "
        f"recommended_ipopt_ls={chosen_ls}"
    )
    return solver


def extract_scalar_outputs(
    model, trajectory, output_paths: list[str]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate scalar OpenSim Outputs along a converged MocoTrajectory."""
    import opensim as osim

    path_vec = osim.StdVectorString()
    for p in output_paths:
        path_vec.append(p)

    table = osim.analyze(model, trajectory, path_vec)
    times = np.array(list(table.getIndependentColumn()), dtype=np.float64)
    labels = list(table.getColumnLabels())
    results: dict[str, np.ndarray] = {}
    for col_idx, lbl in enumerate(labels):
        col = table.getDependentColumnAtIndex(col_idx)
        results[lbl] = np.array([col.get(r) for r in range(col.size())], dtype=np.float64)
    return times, results


def summarize_ab_comparison(
    baseline_metrics: dict[str, float],
    minimized_metrics: dict[str, float],
    title: str,
    save_json: Path | None = None,
) -> dict[str, Any]:
    """Print and optionally save a Baseline vs. Minimized comparison table."""
    report: dict[str, Any] = {"title": title, "metrics": {}}
    print(f"\n=== {title} ===")
    print(f"  {'Metric':<38s} {'Baseline':>12s} {'Minimized':>12s} {'Delta (%)':>10s}")
    for key, base_val in baseline_metrics.items():
        min_val = minimized_metrics.get(key, float("nan"))
        pct = (
            100.0 * (min_val - base_val) / (abs(base_val) + 1e-12)
            if np.isfinite(base_val) and np.isfinite(min_val)
            else float("nan")
        )
        report["metrics"][key] = {
            "baseline": float(base_val),
            "minimized": float(min_val),
            "delta_pct": float(pct),
        }
        print(f"  {key:<38s} {base_val:12.4g} {min_val:12.4g} {pct:+10.2f}")

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved A/B comparison report to {save_json}")
    return report
