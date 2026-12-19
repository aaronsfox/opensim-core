"""Moco walking step 3 (plan phase 5a): relaxed-dynamics tracking of the
COMAK walking trial, compared against the COMAK solution.

Step 2 (an exact Moco replica of COMAK) was abandoned: pinned kinematics,
quasi-static secondaries and stiff contact made one coupled collocation
problem that would not converge. Phase 5a keeps COMAK's muscle model and cost
but frames the problem the way Moco solves well:

  COMAK                                   Phase 5a (this script)
  121 independent frames                  one trajectory, 60 mesh intervals (0.02 s)
  full skeleton                           24 coordinates: right leg + 6-DOF pelvis;
                                          left leg, lumbar, neck, arms welded
  primary coordinates prescribed (IK)     tracked (MocoStateTrackingGoal, moderate weight)
  pelvis, subt_r, mtp_r prescribed;       tracked; pelvis equations balanced by
  their equations ignored                 near-free residual actuators
  secondary knee/patella quasi-static     full dynamics (implicit), no tracking, no
  (udot = 0, per frame)                   reserves; light penalty on their udot^2
                                          (per-coordinate implicit-acceleration weights
                                          in MocoCasADiSolver: no model evaluation)
  muscle force = a * Fmax                 PathActuators, optimal force = Fmax (same)
  sum V_norm * a^2                        MocoControlGoal, weight V_norm (same)
  reserves on all 16 COMAK coords x1000   reserves on the 5 primary coordinates only,
                                          cost (tau / 10)^2
  Smith2018 contact, Blankevoort ligs     smooth mesh contact (normal), smooth ligaments
  external loads applied                  same (phase 6 replaces them with foot contact)

Two stages. COMAK's secondary kinematics are not dynamically consistent: their
accelerations imply tens of N (and ~20 N*m in knee adduction) of inertia that
COMAK's quasi-static condition ignores, so starting the full problem from them
stalls (inf_pr ~100 for 250 iterations). Stage 1 (--secondary-reserves) adds
temporary reserves on the secondary coordinates; with them, and the pelvis and
primary actuators, filled by inverse dynamics the guess starts balanced. Stage
2 drops them and starts from stage 1's solution (--guess). Writes tracking_solution.sto, tracking_outputs.sto and
tracking_summary.json; compare with COMAK using
  python scripts/jam_moco/plot_replica_vs_comak.py <out> \\
      --solution tracking_solution.sto --outputs tracking_outputs.sto

Needs a Moco build with MocoCasADiSolver::setImplicitMultibodyAccelerationWeight
(this branch; rebuild the container).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "studies"))

from moco_comak_replica import (  # noqa: E402
    ComakReference, comak_guess, fill_actuators_from_inverse_dynamics, is_free,
    is_translation, joints_to_weld, muscle_volumes, parse_settings, weld_joints,
    write_outputs)


def build_model(cfg: dict, args, out: Path):
    import opensim as osim
    from moco_jam_utils import convert_jam_model_to_smooth_moco

    model = convert_jam_model_to_smooth_moco(
        cfg["model"], {},
        smooth_mesh_contacts={c: args.force_direction for c in args.contacts},
        external_loads_xml=None,
        replace_muscles_with_dgf=False,
        ignore_tendon_compliance=False,
        include_pelvis_residuals=False,
        add_coordinate_actuators=False,
    )
    if args.contact_modulus_scale != 1.0:
        # Homotopy on contact stiffness: scale every cartilage mesh's elastic
        # modulus (Smith2018ContactMesh), read per triangle by the smooth force.
        cg = model.updContactGeometrySet()
        for i in range(cg.getSize()):
            mesh = osim.Smith2018ContactMesh.safeDownCast(cg.get(i))
            if mesh is not None:
                mesh.set_elastic_modulus(mesh.get_elastic_modulus() * args.contact_modulus_scale)
                print(f"  {mesh.getName()}: elastic modulus x{args.contact_modulus_scale:g} "
                      f"-> {mesh.get_elastic_modulus():.4g} Pa", flush=True)
        # Builds before the Smith2018ContactMesh fix keep the per-triangle
        # modulus cached across copies; a reload from XML rebuilds it.
        tmp = out / "_softened_model.osim"
        model.printToXML(str(tmp))
        model = osim.Model(str(tmp))
    welded = joints_to_weld(model, cfg, args.keep_joints)
    weld_joints(model, welded)
    proc = osim.ModelProcessor(model)
    proc.append(osim.ModOpReplaceMusclesWithPathActuators())
    proc.append(osim.ModOpAddExternalLoads(str(cfg["external_loads"])))
    m = proc.process()
    m.finalizeConnections()

    n_musc = 0
    for i in range(m.getForceSet().getSize()):
        pa = osim.PathActuator.safeDownCast(m.getForceSet().get(i))
        if pa is not None:
            pa.setMinControl(args.activation_lower_bound)
            pa.setMaxControl(1.0)
            n_musc += 1

    reserves, residuals, secondary = [], [], []
    cs = m.getCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        name = c.getName()
        if c.getDefaultLocked():
            continue
        act = osim.CoordinateActuator(name)
        if name in cfg["secondary"]:
            secondary.append(name)  # driven by contact, ligaments, muscles only
            if not args.secondary_reserves:
                continue
            # Stage 1 only: temporary reserves, filled by inverse dynamics so
            # the guess starts with every equation of motion balanced.
            act.setName(f"{name}_reserve")
            act.setOptimalForce(args.secondary_reserve_optimal_force)
            act.setMinControl(-args.secondary_reserve_bound)
            act.setMaxControl(args.secondary_reserve_bound)
        elif name in cfg["primary"]:
            act.setName(f"{name}_reserve")
            act.setOptimalForce(args.reserve_optimal_force)
            act.setMinControl(-args.reserve_bound)
            act.setMaxControl(args.reserve_bound)
            reserves.append(name)
        else:
            # Pelvis, subt_r, mtp_r: near-free residuals (COMAK ignores these
            # equations). Named like the replica's so the plots can be shared.
            act.setName(f"{name}_prescribed")
            act.setOptimalForce(args.residual_optimal_force)
            act.setMinControl(-args.residual_bound)
            act.setMaxControl(args.residual_bound)
            residuals.append(name)
        m.addForce(act)
    m.finalizeConnections()
    m.initSystem()
    print(f"Tracking model: {len(reserves) + len(residuals) + len(secondary)} coordinates "
          f"({len(welded)} joints welded)\n  {n_musc} PathActuators; reserves on "
          f"{reserves}\n  residuals on {residuals}\n  secondaries {secondary} "
          f"({'with temporary reserves' if args.secondary_reserves else 'free'})",
          flush=True)
    m.printToXML(str(out / "tracking_model.osim"))
    return m, residuals, secondary


def build_study(m, residuals: list[str], secondary: list[str], cfg: dict,
                ref: ComakReference, args):
    import opensim as osim
    from moco_jam_utils import configure_moco_casadi_solver

    study = osim.MocoStudy()
    study.setName("walking_tracking_5a")
    problem = study.updProblem()
    problem.setModelAsCopy(m)
    problem.setTimeBounds(float(ref.t[0]), float(ref.t[-1]))

    # Bounds: tracked coordinates within generous margins of the reference;
    # secondaries within COMAK's range +/- 5 mm / 5 deg (a safety net: check
    # the solution does not sit on them).
    for c, path in ref.path.items():
        if c not in ref.q or not is_free(m, c):
            continue
        q, tr = ref.q[c], is_translation(c)
        if c in secondary:
            pad = args.secondary_pad_mm / 1000 if tr else np.radians(args.secondary_pad_deg)
        else:
            pad = 0.05 if tr else np.radians(15.0)
        problem.setStateInfo(f"{path}/value", [float(q.min() - pad), float(q.max() + pad)])
        u = ref.u[c]
        upad = max(float(np.ptp(u)), 0.2 if tr else 3.0)
        problem.setStateInfo(f"{path}/speed", [max(float(u.min()) - upad, -args.max_speed),
                                                min(float(u.max()) + upad, args.max_speed)])

    # Effort: COMAK's volume-weighted a^2, plus reserves and residuals.
    vols = muscle_volumes(cfg["model"])
    effort = osim.MocoControlGoal("effort", 1.0)
    effort.setExponent(int(round(cfg["activation_exponent"])))
    for i in range(m.getForceSet().getSize()):
        f = m.getForceSet().get(i)
        if osim.PathActuator.safeDownCast(f) is not None:
            effort.setWeightForControl(f.getAbsolutePathString(), vols[f.getName()])
        elif f.getName().endswith("_reserve"):
            coord = f.getName()[:-len("_reserve")]
            w = args.secondary_reserve_weight if coord in secondary else args.reserve_weight
            effort.setWeightForControl(f.getAbsolutePathString(), w)
        elif f.getName().endswith("_prescribed"):
            effort.setWeightForControl(f.getAbsolutePathString(), args.residual_weight)
    problem.addGoal(effort)

    # Coordinate tracking (values only). A translation of
    # 1 / sqrt(translation_scale) m counts like 1 rad (default: 1 cm ~ 1 deg).
    def tracking_goal(name, coords, weight):
        cols = {}
        g = osim.MocoStateTrackingGoal(name, weight)
        for c in coords:
            p = ref.path[c]
            cols[f"{p}/value"] = ref.q[c]
            g.setWeightForState(f"{p}/value", args.translation_scale if is_translation(c) else 1.0)
        g.setReference(osim.TableProcessor(ref.table(cols)))
        g.setAllowUnusedReferences(True)
        problem.addGoal(g)

    tracking_goal("primary_tracking", [c for c in cfg["primary"] if is_free(m, c)],
                  args.primary_weight)
    tracking_goal("pelvis_foot_tracking", [c for c in residuals if c in ref.q],
                  args.other_weight)

    solver = configure_moco_casadi_solver(
        study, num_mesh_intervals=args.mesh_intervals, threads=args.threads,
        convergence_tol=args.convergence_tol, constraint_tol=args.constraint_tol,
        max_iterations=args.max_iterations, dynamics_mode="implicit",
        linear_solver=args.linear_solver,
        # IPOPT moves the start at least bound_push (default 0.01) inside the
        # bounds: muscles at COMAK's 0.01 floor would gain ~0.01 * Fmax (~50 N
        # for the vasti), unbalancing a guess filled by inverse dynamics.
        ipopt_options={"bound_push": args.bound_push, "bound_frac": args.bound_push})

    # Light udot^2 penalty on the secondary knee/patella coordinates only,
    # computed on the implicit acceleration variables (no model evaluation).
    if args.secondary_accel_weight > 0:
        if not hasattr(solver, "setImplicitMultibodyAccelerationWeight"):
            raise RuntimeError(
                "This OpenSim build lacks MocoCasADiSolver.setImplicitMultibodyAccelerationWeight: "
                "rebuild the container from jam-comak-rebuild, or pass --secondary-accel-weight 0.")
        solver.set_implicit_multibody_accelerations_weight(1.0)
        for c in secondary:
            w = args.secondary_accel_weight * (args.accel_translation_scale if is_translation(c) else 1.0)
            solver.setImplicitMultibodyAccelerationWeight(ref.path[c], w)
    else:
        solver.set_minimize_implicit_multibody_accelerations(False)
    solver.set_optim_sparsity_detection(args.sparsity_detection)
    solver.set_scale_variables_using_bounds(True)
    return study, solver


def guess_from_trajectory(solver, path: Path, mesh_intervals: int):
    """Initial guess from an earlier solution (e.g. stage 1), keeping only the
    states, controls and accelerations this problem has: stage 1's secondary
    reserves are dropped. Their forces become stage 2's starting residuals."""
    import opensim as osim
    from scipy.interpolate import CubicSpline
    src = osim.MocoTrajectory(str(path))
    guess = solver.createGuess("bounds")
    gt = np.array(guess.getTimeMat()).ravel()
    st = np.array(src.getTimeMat()).ravel()
    states = src.exportToStatesTable()
    keep = set(guess.getStateNames())
    for lab in list(states.getColumnLabels()):
        if lab not in keep:
            states.removeColumn(lab)
    guess.insertStatesTrajectory(states, True)
    controls = src.exportToControlsTable()
    keep = set(guess.getControlNames())
    dropped = [l for l in controls.getColumnLabels() if l not in keep]
    for lab in dropped:
        controls.removeColumn(lab)
    guess.insertControlsTrajectory(controls, True)
    have = set(src.getDerivativeNames())
    for n in guess.getDerivativeNames():
        if n in have:
            v = np.array(src.getDerivativeMat(n)).ravel()
            guess.setDerivative(n, osim.Vector([float(x) for x in CubicSpline(st, v)(gt)]))
    print(f"Guess from {path}: dropped controls {[l.split('/')[-1] for l in dropped]}",
          flush=True)
    return guess


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--settings", type=Path,
                    default=REPO / "projects/comak_walking/results/inputs/comak_settings.xml")
    ap.add_argument("--out", type=Path, default=REPO / "projects/moco_walking/step3_tracking_5a")
    ap.add_argument("--start", type=float, default=None, help="default: COMAK start_time")
    ap.add_argument("--stop", type=float, default=None, help="default: COMAK stop_time")
    ap.add_argument("--contacts", nargs="+", default=["tf_contact", "pf_contact"])
    ap.add_argument("--force-direction", choices=["normal", "gradient"], default="normal")
    ap.add_argument("--keep-joints", nargs="*", default=["subtalar_r", "mtp_r"],
                    help="joints without COMAK coordinates that are not welded")
    ap.add_argument("--mesh-intervals", type=int, default=60)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-iterations", type=int, default=3000)
    ap.add_argument("--convergence-tol", type=float, default=1e-3)
    ap.add_argument("--constraint-tol", type=float, default=1e-4)
    ap.add_argument("--linear-solver", default="auto")
    ap.add_argument("--sparsity-detection", choices=["random", "initial-guess", "none"],
                    default="random")
    ap.add_argument("--activation-lower-bound", type=float, default=0.01, help="COMAK default")
    ap.add_argument("--reserve-optimal-force", type=float, default=10.0)
    ap.add_argument("--reserve-bound", type=float, default=20.0,
                    help="reserve control bound (x optimal force: +/-200 N*m by default)")
    ap.add_argument("--reserve-weight", type=float, default=1.0,
                    help="reserve cost = weight * (tau / optimal force)^2")
    ap.add_argument("--residual-optimal-force", type=float, default=100.0)
    ap.add_argument("--residual-bound", type=float, default=30.0)
    ap.add_argument("--residual-weight", type=float, default=1e-3)
    ap.add_argument("--primary-weight", type=float, default=1000.0,
                    help="primary tracking weight (1 deg error ~ 0.3 per second)")
    ap.add_argument("--other-weight", type=float, default=100.0,
                    help="pelvis, subt_r, mtp_r tracking weight")
    ap.add_argument("--translation-scale", type=float, default=3.0,
                    help="tracking weight multiplier for translations (3: 1 cm ~ 1 deg)")
    ap.add_argument("--secondary-accel-weight", type=float, default=1e-6,
                    help="weight on secondary udot^2 (rad/s^2); 0 = off. At COMAK's "
                         "accelerations 1e-6 costs ~0.017, ~10%% of the effort")
    ap.add_argument("--accel-translation-scale", type=float, default=300.0,
                    help="multiplier for translational udot^2 (300: 1 mm ~ 1 deg)")
    ap.add_argument("--bound-push", type=float, default=1e-8,
                    help="IPOPT bound_push and bound_frac (IPOPT default 0.01)")
    ap.add_argument("--secondary-reserves", action="store_true",
                    help="stage 1: temporary reserves on the secondary coordinates, "
                         "filled by inverse dynamics so the guess starts balanced")
    ap.add_argument("--secondary-reserve-optimal-force", type=float, default=10.0)
    ap.add_argument("--secondary-reserve-bound", type=float, default=50.0,
                    help="control bound (x optimal force: +/-500 N or N*m by default)")
    ap.add_argument("--secondary-reserve-weight", type=float, default=0.1,
                    help="cost = weight * (tau / optimal force)^2")
    ap.add_argument("--contact-modulus-scale", type=float, default=1.0,
                    help="scale the cartilage elastic modulus (softer contact for "
                         "a stiffness homotopy; 1 = model value)")
    ap.add_argument("--secondary-pad-mm", type=float, default=5.0)
    ap.add_argument("--secondary-pad-deg", type=float, default=5.0)
    ap.add_argument("--max-speed", type=float, default=50.0)
    ap.add_argument("--guess", type=Path, default=None,
                    help="start from this MocoTrajectory instead of the COMAK solution")
    ap.add_argument("--check-only", action="store_true",
                    help="evaluate the guess only (IPOPT iteration 0)")
    return ap.parse_args()


def main():
    import opensim as osim
    args = parse_args()
    cfg = parse_settings(args.settings)
    start = cfg["start"] if args.start is None else args.start
    stop = cfg["stop"] if args.stop is None else args.stop
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"COMAK settings: {args.settings}\n  window {start}-{stop} s", flush=True)

    ref = ComakReference(cfg, start, stop)
    m, residuals, secondary = build_model(cfg, args, out)
    summary = dict(settings=str(args.settings), start=start, stop=stop,
                   args={k: str(v) for k, v in vars(args).items()})

    study, solver = build_study(m, residuals, secondary, cfg, ref, args)
    if args.guess is None:
        guess = comak_guess(solver, m, residuals, cfg, ref)
    else:
        guess = guess_from_trajectory(solver, args.guess, args.mesh_intervals)
    # Residuals and primary reserves from inverse dynamics of the guess, so it
    # starts balanced except along the (unactuated) secondary coordinates.
    summary["guess_residuals"] = fill_actuators_from_inverse_dynamics(m, guess, True, out)
    guess.write(str(out / "tracking_guess.sto"))
    solver.setGuess(guess)
    study.printToXML(str(out / "tracking_study.omoco"))

    if args.check_only:
        solver.set_optim_max_iterations(0)
        print("\nEvaluating the guess (IPOPT iteration 0):", flush=True)
    t0 = time.time()
    solution = study.solve()
    elapsed = time.time() - t0
    ok = solution.success()
    if not ok:
        solution.unseal()
    name = "guess_evaluation" if args.check_only else "tracking_solution"
    solution.write(str(out / f"{name}.sto"))
    summary.update(
        mode="check" if args.check_only else "solve", success=bool(ok),
        status=solution.getStatus(), iterations=int(solution.getNumIterations()),
        objective=float(solution.getObjective()), solve_time_s=elapsed)
    try:
        summary["objective_terms"] = {n: float(solution.getObjectiveTerm(n))
                                      for n in solution.getObjectiveTermNames()}
    except Exception:
        pass
    if not args.check_only:
        summary["outputs"] = write_outputs(m, solution, args, out)
        (out / "replica_outputs.sto").replace(out / "tracking_outputs.sto")
        # Secondary coordinates sitting on a bound = the safety net was hit.
        on_bound = {}
        for c in secondary:
            p = f"{ref.path[c]}/value"
            q = np.array(solution.getStateMat(p)).ravel()
            b = study.getProblem().getPhase(0).getStateInfo(p).getBounds()
            lo, hi = b.getLower(), b.getUpper()
            tol = 1e-3 * (hi - lo)
            if (q <= lo + tol).any() or (q >= hi - tol).any():
                on_bound[c] = [float(q.min()), float(q.max()), lo, hi]
        summary["secondary_on_bounds"] = on_bound
        if on_bound:
            print(f"WARNING: secondary coordinates on their bounds: {list(on_bound)}")
    (out / f"tracking_summary{'_check' if args.check_only else ''}.json").write_text(
        json.dumps(summary, indent=2))
    print(f"\n{'Check' if args.check_only else 'Solve'} finished: success={ok} "
          f"status={summary['status']} iterations={summary['iterations']} "
          f"objective={summary['objective']:.6g} time={elapsed:.0f} s -> {out}", flush=True)
    for k, v in summary.get("objective_terms", {}).items():
        print(f"  {k:28s} {v:.6g}")


if __name__ == "__main__":
    main()
