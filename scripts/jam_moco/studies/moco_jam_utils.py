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


def convert_jam_model_to_smooth_moco(
    base_model_path: Path,
    surrogate_map: dict[str, Path],
    smooth_ligaments: bool = True,
    strain_smoothing_width: float = 0.002,
    force_smoothing_width: float = 1.0,
    contact_damping: float = 0.05,
    replace_muscles_with_dgf: bool = True,
    ignore_tendon_compliance: bool = True,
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
    smooth_ligaments : bool
        If True, replaces every `Blankevoort1991Ligament` in the ForceSet with
        `SmoothBlankevoort1991Ligament` preserving geometry path & parameters.
    """
    import opensim as osim

    model = osim.Model(str(base_model_path))
    model.finalizeConnections()

    force_set = model.updForceSet()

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
    if surrogate_map:
        contact_names_to_remove: list[str] = []
        new_contacts: list[Any] = []

        for i in range(force_set.getSize()):
            force = force_set.get(i)
            fname = force.getName()
            if fname not in surrogate_map:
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

            surr_path = Path(surrogate_map[fname]).resolve()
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

    # 3. Apply standard Moco muscle operators via ModelProcessor
    processor = osim.ModelProcessor(model)
    if replace_muscles_with_dgf:
        processor.append(osim.ModOpReplaceMusclesWithDeGrooteFregly2016())
        processor.append(osim.ModOpIgnorePassiveFiberForcesDGF())
        processor.append(osim.ModOpScaleActiveFiberForceCurveWidthDGF(1.5))
    if ignore_tendon_compliance:
        processor.append(osim.ModOpIgnoreTendonCompliance())

    moco_model = processor.process()
    moco_model.finalizeConnections()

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
