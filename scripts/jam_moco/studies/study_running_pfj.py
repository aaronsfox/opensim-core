#!/usr/bin/env python3
"""
Whole-Body Moco Pilot Study 2: Minimizing PFJ Contact Stress During Running Stance.

Runs a paired A/B comparison (and optional weight sweep) on a scaled Lenhart/Smith
6-DOF knee model (TFJ + PFJ) with `SmoothBlankevoort1991Ligament` and
`SmoothSurrogateArticularContactForce`:

  1. Baseline (`w_pfj = 0.0`):
       Tracks the experimental running stance kinematics (+ muscle effort and
       optional target running speed) to establish natural running mechanics
       and baseline patellofemoral joint (PFJ) contact force & stress.
  2. Minimized (`w_pfj > 0.0`, warm-started from Baseline):
       Relaxes kinematics tracking while preserving target running speed so the
       model can adapt its running form (e.g., trunk lean, knee flexion, ankle/hip
       work redistribution) to minimize PFJ `smooth_max_pressure` (or
       `mean_pressure` / `contact_force_magnitude`) via `MocoOutputGoal`.

Example (inside opensim_jam_moco.sif on HPC):
  python3 scripts/jam_moco/studies/study_running_pfj.py \\
      --model models/lenhart_running_scaled.osim \\
      --surrogate tf_contact=surrogates/tfj_surrogate.json \\
      --surrogate pf_contact=surrogates/pfj_surrogate.json \\
      --states-ref data/running_stance_ik.sto \\
      --pfj-force /forceset/pf_contact \\
      --pfj-metric smooth_max_pressure \\
      --pfj-weight 1.0 \\
      --target-speed 3.5 \\
      --t0 0.0 --t1 0.25 \\
      --threads 16 \\
      --output-dir results/running_pfj
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from moco_jam_utils import (
    configure_moco_casadi_solver,
    convert_jam_model_to_smooth_moco,
    extract_scalar_outputs,
    summarize_ab_comparison,
)


def _parse_surrogates(items: list[str] | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--surrogate must be 'force_name=path.json', got: {item}")
        k, v = item.split("=", 1)
        mapping[k.strip()] = Path(v.strip())
    return mapping


def _build_running_study(
    model,
    states_ref_path: Path,
    t0: float,
    t1: float,
    tracking_weight: float,
    effort_weight: float,
    pfj_force_path: str,
    pfj_weight: float,
    pfj_metric: str,
    pfj_scale: float,
    target_speed: float | None,
    study_name: str,
    num_mesh_intervals: int,
    threads: int,
    max_iterations: int,
    warm_start_guess_path: Path | None = None,
):
    import opensim as osim

    study = osim.MocoStudy()
    study.setName(study_name)

    problem = study.updProblem()
    problem.setModel(model)
    problem.setTimeBounds(t0, t1)

    # 1. Kinematics tracking goal (tight for baseline, relaxed for minimized)
    if tracking_weight > 0.0:
        tracking = osim.MocoStateTrackingGoal("kinematics_tracking", tracking_weight)
        ref_proc = osim.TableProcessor(str(states_ref_path))
        ref_proc.append(osim.TabOpUseAbsoluteStateNames())
        tracking.setReference(ref_proc)
        tracking.setAllowUnusedReferences(True)
        problem.addGoal(tracking)

    # 2. Optional target running speed constraint (prevents slowing down to cheat PFJ load)
    if target_speed is not None and target_speed > 0.0:
        speed_goal = osim.MocoAverageSpeedGoal("target_speed")
        speed_goal.set_desired_average_speed(target_speed)
        problem.addGoal(speed_goal)

    # 3. Muscle effort goal
    effort = osim.MocoControlGoal("muscle_effort", effort_weight)
    effort.setExponent(2)
    effort.setDivideByDisplacement(False)
    problem.addGoal(effort)

    # 4. PFJ contact stress / force minimization goal (MocoOutputGoal)
    if pfj_weight > 0.0:
        # MocoOutputGoal has no output scaling, so normalize via the weight:
        # w * (x / scale)^2 == (w / scale^2) * x^2 (exponent = 2).
        goal_weight = pfj_weight / (pfj_scale**2) if pfj_scale > 0.0 else pfj_weight
        pfj_goal = osim.MocoOutputGoal(f"pfj_{pfj_metric}", goal_weight)
        pfj_goal.setOutputPath(f"{pfj_force_path}|{pfj_metric}")
        pfj_goal.setExponent(2)
        pfj_goal.setDivideByDuration(True)
        problem.addGoal(pfj_goal)

    solver = configure_moco_casadi_solver(
        study,
        num_mesh_intervals=num_mesh_intervals,
        threads=threads,
        max_iterations=max_iterations,
    )

    if warm_start_guess_path is not None and warm_start_guess_path.exists():
        print(f"Warm-starting '{study_name}' from {warm_start_guess_path}")
        solver.setGuessFile(str(warm_start_guess_path))

    return study


def _collect_pfj_metrics(
    model, solution, pfj_force_path: str, knee_flex_coord: str
) -> dict[str, float]:
    outputs = [
        f"{pfj_force_path}|smooth_max_pressure",
        f"{pfj_force_path}|mean_pressure",
        f"{pfj_force_path}|contact_force_magnitude",
        f"{pfj_force_path}|contact_area",
    ]
    _, data = extract_scalar_outputs(model, solution, outputs)

    metrics: dict[str, float] = {}
    sm_key = f"{pfj_force_path}|smooth_max_pressure"
    mp_key = f"{pfj_force_path}|mean_pressure"
    cf_key = f"{pfj_force_path}|contact_force_magnitude"
    ca_key = f"{pfj_force_path}|contact_area"

    if sm_key in data:
        metrics["PFJ peak smooth_max_pressure (MPa)"] = float(np.max(data[sm_key]) / 1e6)
        metrics["PFJ mean smooth_max_pressure (MPa)"] = float(np.mean(data[sm_key]) / 1e6)
    if mp_key in data:
        metrics["PFJ peak mean_pressure (MPa)"] = float(np.max(data[mp_key]) / 1e6)
    if cf_key in data:
        metrics["PFJ peak contact force (N)"] = float(np.max(data[cf_key]))
        metrics["PFJ mean contact force (N)"] = float(np.mean(data[cf_key]))
    if ca_key in data:
        metrics["PFJ peak contact area (mm^2)"] = float(np.max(data[ca_key]) * 1e6)

    state_names = list(solution.getStateNames())
    for sname in state_names:
        if sname.endswith(f"/{knee_flex_coord}/value"):
            vals = solution.getState(sname).to_numpy()
            metrics[f"Peak {knee_flex_coord} (deg)"] = float(np.rad2deg(np.max(np.abs(vals))))
            break

    metrics["Objective value"] = float(solution.getObjective())
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Running stance Moco study: Baseline vs. PFJ contact stress minimization."
    )
    parser.add_argument("--model", required=True, type=Path, help="Reference JAM .osim model.")
    parser.add_argument(
        "--surrogate",
        action="append",
        default=[],
        help="Contact force surrogate mapping 'force_name=path/to/surrogate.json' (repeatable).",
    )
    parser.add_argument("--states-ref", required=True, type=Path, help="Experimental running stance kinematics .sto/.mot.")
    parser.add_argument("--t0", type=float, required=True, help="Stance start time (s).")
    parser.add_argument("--t1", type=float, required=True, help="Stance end time (s).")
    parser.add_argument(
        "--pfj-force",
        default="/forceset/pf_contact",
        help="Component path of PFJ SmoothSurrogateArticularContactForce.",
    )
    parser.add_argument(
        "--pfj-metric",
        choices=["smooth_max_pressure", "mean_pressure", "contact_force_magnitude"],
        default="smooth_max_pressure",
        help="PFJ Output to minimize in MocoOutputGoal.",
    )
    parser.add_argument(
        "--pfj-scale",
        type=float,
        default=1.0e7,
        help="Characteristic scale for PFJ metric (e.g., 1e7 Pa = 10 MPa for pressure, 3000 N for force).",
    )
    parser.add_argument(
        "--pfj-weight",
        type=float,
        default=1.0,
        help="Weight on the PFJ minimization goal for the Minimized condition (if 0, runs baseline only).",
    )
    parser.add_argument(
        "--target-speed",
        type=float,
        default=None,
        help="Optional target running speed (m/s) enforced via MocoAverageSpeedGoal.",
    )
    parser.add_argument("--tracking-weight", type=float, default=1.0, help="Baseline kinematics tracking weight.")
    parser.add_argument(
        "--minimized-tracking-scale",
        type=float,
        default=0.15,
        help="Multiplier on tracking-weight during the PFJ-minimized solve so running kinematics can adapt.",
    )
    parser.add_argument("--effort-weight", type=float, default=0.1, help="Muscle effort goal weight.")
    parser.add_argument("--knee-flex-coord", default="knee_flex_r", help="Knee flexion coordinate name for reporting.")
    parser.add_argument("--mesh-intervals", type=int, default=50, help="Number of collocation mesh intervals.")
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

    smooth_model_path = args.output_dir / "running_smooth_moco.osim"
    model = convert_jam_model_to_smooth_moco(
        base_model_path=args.model,
        surrogate_map=surrogate_map,
        output_model_path=smooth_model_path,
    )

    # --- Stage 1: Baseline (w_pfj = 0.0) ---
    baseline_sto = args.output_dir / "running_baseline_solution.sto"
    if args.baseline_guess is not None and args.baseline_guess.exists():
        print(f"Using existing baseline trajectory: {args.baseline_guess}")
        baseline_sol = osim.MocoTrajectory(str(args.baseline_guess))
        baseline_sto = args.baseline_guess
    else:
        print("\n=== Stage 1: Solving Baseline Running Stance (w_pfj = 0.0) ===")
        base_study = _build_running_study(
            model=model,
            states_ref_path=args.states_ref,
            t0=args.t0,
            t1=args.t1,
            tracking_weight=args.tracking_weight,
            effort_weight=args.effort_weight,
            pfj_force_path=args.pfj_force,
            pfj_weight=0.0,
            pfj_metric=args.pfj_metric,
            pfj_scale=args.pfj_scale,
            target_speed=args.target_speed,
            study_name="running_pfj_baseline",
            num_mesh_intervals=args.mesh_intervals,
            threads=args.threads,
            max_iterations=args.max_iterations,
        )
        baseline_sol = base_study.solve()
        baseline_sol.write(str(baseline_sto))
        print(f"Saved baseline solution to {baseline_sto}")

    if args.pfj_weight <= 0.0:
        print("pfj_weight <= 0: finished baseline-only run.")
        return

    # --- Stage 2: PFJ-Minimized (warm-started from Baseline) ---
    print(f"\n=== Stage 2: Solving PFJ-Minimized Running Stance (w_pfj = {args.pfj_weight}) ===")
    min_study = _build_running_study(
        model=model,
        states_ref_path=args.states_ref,
        t0=args.t0,
        t1=args.t1,
        tracking_weight=args.tracking_weight * args.minimized_tracking_scale,
        effort_weight=args.effort_weight,
        pfj_force_path=args.pfj_force,
        pfj_weight=args.pfj_weight,
        pfj_metric=args.pfj_metric,
        pfj_scale=args.pfj_scale,
        target_speed=args.target_speed,
        study_name=f"running_pfj_min_w{args.pfj_weight:g}",
        num_mesh_intervals=args.mesh_intervals,
        threads=args.threads,
        max_iterations=args.max_iterations,
        warm_start_guess_path=baseline_sto,
    )
    min_sol = min_study.solve()
    min_sto = args.output_dir / f"running_pfj_min_w{args.pfj_weight:g}_solution.sto"
    min_sol.write(str(min_sto))
    print(f"Saved PFJ-minimized solution to {min_sto}")

    # --- A/B Comparison Summary ---
    base_metrics = _collect_pfj_metrics(model, baseline_sol, args.pfj_force, args.knee_flex_coord)
    min_metrics = _collect_pfj_metrics(model, min_sol, args.pfj_force, args.knee_flex_coord)
    summarize_ab_comparison(
        base_metrics,
        min_metrics,
        title=f"Running Stance A/B Comparison (w_pfj = {args.pfj_weight:g})",
        save_json=args.output_dir / f"ab_comparison_w{args.pfj_weight:g}.json",
    )


if __name__ == "__main__":
    main()
