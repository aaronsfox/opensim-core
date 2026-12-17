"""Moco replica of a COMAK solve (Moco walking step 2).

Builds a MocoStudy that mirrors COMAKTool as closely as Moco allows, from the
same comak_settings.xml, and solves it starting from the COMAK solution:

  COMAK                                     Moco
  muscle force = a * Fmax (a in [0.01, 1])  PathActuators (optimal force = Fmax)
  sum V_norm * a^2                          MocoControlGoal, per-muscle weight V_norm
  reserves (1 N) x 1000                     CoordinateActuators on the COMAK coords, rescaled
                                            (optimal force 10 N, weight 1: see below)
  prescribed coords: equations ignored      pelvis (6), subt_r, mtp_r: near-free
                                            CoordinateActuators + tight tracking;
                                            left leg, lumbar, neck, arms: welded
  primary udot = IK udot                    q/u tracking + MocoOutputTrackingGoal on acceleration
  secondary udot = 0 (quasi-static)         implicit dynamics + MocoOutputGoal on acceleration^2
  contact_energy_weight = 0                 no contact energy term
  Smith2018 contact, Blankevoort ligaments  Smith2018SmoothArticularContactForce (normal),
                                            SmoothBlankevoort1991Ligament

Condensed model (default): every joint that carries no COMAK coordinate and
is not the pelvis, subtalar_r or mtp_r is welded at its default pose (52 -> 24
coordinates). All muscles, ligaments and contacts are on the right leg, so the
right-leg equations are unchanged: the pelvis still moves as in COMAK, and the
welded segments' mass and the left-foot loads (applied at their ground points)
only change the pelvis residuals, whose equations COMAK ignores too. --no-weld
keeps the full skeleton.

Reserves: COMAK charges 1000 * tau^2 (tau in N or N*m). In one coupled
collocation problem that makes the start (reserves up to ~50 N) cost ~1e6 and
IPOPT trades infeasibility against it without converging, so by default the
reserves cost (tau / 10)^2: still far above the muscles per newton, but 1e5
lower than COMAK. --reserve-optimal-force 1 --reserve-weight 1000 restores
COMAK's penalty (e.g. as a second stage with --guess).

Every reference (q, u, udot of the primary and prescribed coordinates) comes
from COMAK's own <prefix>_states.sto, so the replica tracks exactly what COMAK
used (already filtered).

Modes:
  --check-only   build the model, then report (1) the inertia force the
                 secondary accelerations would add along the COMAK solution
                 (what COMAK's quasi-static assumption drops) and (2) the
                 COMAK solution evaluated as a Moco guess (IPOPT iteration 0).
  default        solve and write replica_solution.sto, replica_outputs.sto
                 (contact, ligament and reserve outputs) and replica_summary.json.

Paths in comak_settings.xml that start with /work are mapped to this checkout
when run outside the container.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE / "studies"))

TRANSLATIONAL = re.compile(r"(_tx|_ty|_tz)(_r|_l)?$|^pelvis_t[xyz]$|^pf_l_t[xy]$")


def is_free(m, coord: str) -> bool:
    """True if the coordinate exists in the model (not welded) and is unlocked."""
    cs = m.getCoordinateSet()
    return cs.contains(coord) and not cs.get(coord).getDefaultLocked()


def is_translation(coord: str) -> bool:
    return bool(TRANSLATIONAL.search(coord))


def resolve(p: str) -> Path:
    path = Path(p)
    if path.exists() or not p.startswith("/work/"):
        return path
    return REPO / p[len("/work/"):]


def read_sto(path: Path) -> tuple[list[str], np.ndarray, bool]:
    lines = path.read_text().splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    deg = any(l.replace(" ", "").lower() == "indegrees=yes" for l in lines[:end])
    return lines[end + 1].split("\t"), np.loadtxt(lines[end + 2:], ndmin=2), deg


def parse_settings(path: Path) -> dict:
    root = ET.parse(path).getroot()
    tool = root.find(".//COMAKTool")

    def txt(tag):
        return (tool.findtext(tag) or "").strip()

    def names(text):
        return [p.split("/")[-1] for p in text.split()]

    secondary = [e.findtext("coordinate").split("/")[-1]
                 for e in tool.iter("COMAKSecondaryCoordinate")]
    return dict(
        model=resolve(txt("model_file")),
        external_loads=resolve(txt("external_loads_file")),
        results_dir=resolve(txt("results_directory")),
        prefix=txt("results_prefix"),
        start=float(txt("start_time")),
        stop=float(txt("stop_time")),
        primary=names(txt("primary_coordinates")),
        prescribed=names(txt("prescribed_coordinates")),
        secondary=secondary,
        reserve_weight=float(txt("non_muscle_actuator_weight") or 1000.0),
        activation_exponent=float(txt("activation_exponent") or 2.0),
        contact_energy_weight=float(txt("contact_energy_weight") or 0.0),
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def muscle_volumes(base_model_path: Path) -> dict[str, float]:
    """COMAK's normalised muscle volumes: l0 * Fmax / max (stress cancels)."""
    import opensim as osim
    m = osim.Model(str(base_model_path))
    vols = {}
    for i in range(m.getMuscles().getSize()):
        msl = m.getMuscles().get(i)
        vols[msl.getName()] = msl.get_optimal_fiber_length() * msl.getMaxIsometricForce()
    vmax = max(vols.values())
    return {k: v / vmax for k, v in vols.items()}


def joints_to_weld(model, cfg: dict, keep_joints: list[str]) -> list[str]:
    """Joints with unlocked coordinates, none of them a COMAK primary or
    secondary coordinate, that are not attached to ground or listed in
    keep_joints: the left leg, lumbar, neck and arms."""
    comak = set(cfg["primary"]) | set(cfg["secondary"])
    model.finalizeConnections()
    weld = []
    js = model.getJointSet()
    for i in range(js.getSize()):
        j = js.get(i)
        coords = [j.get_coordinates(k) for k in range(j.numCoordinates())]
        names = {c.getName() for c in coords if not c.getDefaultLocked()}
        if not names or names & comak or j.getName() in keep_joints:
            continue
        if j.getParentFrame().findBaseFrame().getName() == "ground":
            continue
        weld.append(j.getName())
    return weld


def weld_joints(model, names: list[str]) -> None:
    """Replace each named joint by a WeldJoint at the joint's default pose
    (coordinates = 0), keeping the same parent and child bodies and frame
    offsets. (ModelFactory::replaceJointWithWeldJoint assumes both joint
    frames are PhysicalOffsetFrames and crashes on joints attached directly
    to bodies, as in the Lenhart model.)"""
    import opensim as osim
    for name in names:
        model.finalizeConnections()
        js = model.updJointSet()
        j = js.get(name)
        ends = []
        for frame in (j.getParentFrame(), j.getChildFrame()):
            base = frame.findBaseFrame()
            X = frame.findTransformInBaseFrame()
            path = base.getAbsolutePathString()
            ends.append((path, osim.Vec3(X.p()), X.R().convertRotationToBodyFixedXYZ()))
        del j, frame, base
        js.remove(js.getIndex(name))
        def body(path):
            return model.getGround() if path == "/ground" else \
                model.getBodySet().get(path.split("/")[-1])
        (pp, pl, po), (cp, cl, co) = ends
        model.addJoint(osim.WeldJoint(name, body(pp), pl, po, body(cp), cl, co))
    model.finalizeConnections()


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
    welded = [] if args.no_weld else joints_to_weld(model, cfg, args.keep_joints)
    weld_joints(model, welded)
    proc = osim.ModelProcessor(model)
    proc.append(osim.ModOpReplaceMusclesWithPathActuators())
    proc.append(osim.ModOpAddExternalLoads(str(cfg["external_loads"])))
    m = proc.process()
    m.finalizeConnections()

    act_min = args.activation_lower_bound
    n_musc = 0
    for i in range(m.getForceSet().getSize()):
        pa = osim.PathActuator.safeDownCast(m.getForceSet().get(i))
        if pa is not None:
            pa.setMinControl(act_min)
            pa.setMaxControl(1.0)
            n_musc += 1

    comak_coords = set(cfg["primary"]) | set(cfg["secondary"])
    free = []
    cs = m.getCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        name = c.getName()
        if c.getDefaultLocked():
            continue
        act = osim.CoordinateActuator(name)
        if name in comak_coords:
            act.setName(f"{name}_reserve")
            act.setOptimalForce(args.reserve_optimal_force)
            act.setMinControl(-args.reserve_bound)
            act.setMaxControl(args.reserve_bound)
        else:
            free.append(name)
            act.setName(f"{name}_prescribed")
            act.setOptimalForce(args.prescribed_force)
            act.setMinControl(-50.0)
            act.setMaxControl(50.0)
        m.addForce(act)
    m.finalizeConnections()
    m.initSystem()
    missing = [c for c in cfg["primary"] + cfg["secondary"] if c not in
               [cs.get(i).getName() for i in range(cs.getSize())]]
    if missing:
        raise RuntimeError(f"COMAK coordinates missing from the model: {missing}")
    n_coord = sum(not cs.get(i).getDefaultLocked() for i in range(cs.getSize()))
    print(f"Replica model: {n_coord} coordinates ({len(welded)} joints welded: "
          f"{', '.join(welded) or 'none'})\n  {n_musc} PathActuators, {len(comak_coords)} "
          f"reserves, {len(free)} near-free actuators on prescribed coordinates "
          f"({', '.join(free)})", flush=True)
    m.printToXML(str(out / "replica_model.osim"))
    return m, free


# ---------------------------------------------------------------------------
# References from the COMAK solution
# ---------------------------------------------------------------------------
class ComakReference:
    def __init__(self, cfg: dict, start: float, stop: float):
        d, pre = cfg["results_dir"], cfg["prefix"]
        lab, v, deg = read_sto(d / f"{pre}_states.sto")
        if deg:
            raise RuntimeError("Expected COMAK states in radians")
        keep = (v[:, 0] >= start - 1e-9) & (v[:, 0] <= stop + 1e-9)
        self.t = v[keep, 0]
        self.q, self.u, self.path = {}, {}, {}
        for k, name in enumerate(lab):
            mm = re.match(r"(/jointset/[^/]+/([^/]+))/(value|speed)$", name)
            if mm:
                coord = mm.group(2)
                self.path[coord] = mm.group(1)
                (self.q if mm.group(3) == "value" else self.u)[coord] = v[keep, k]
        # COMAK's udot target for the primary coordinates is the second
        # derivative of its (filtered, splined) kinematics.
        self.udot = {c: CubicSpline(self.t, q)(self.t, 2) for c, q in self.q.items()}
        al, av, _ = read_sto(d / f"{pre}_activations.sto")
        ka = (av[:, 0] >= start - 1e-9) & (av[:, 0] <= stop + 1e-9)
        self.act = {n.split("/")[-1]: av[ka, i] for i, n in enumerate(al) if n != "time"}
        fl, fv, _ = read_sto(d / f"{pre}_force.sto")
        kf = (fv[:, 0] >= start - 1e-9) & (fv[:, 0] <= stop + 1e-9)
        self.force = {n.split("/")[-1]: fv[kf, i] for i, n in enumerate(fl) if n != "time"}

    def table(self, columns: dict[str, np.ndarray]):
        import opensim as osim
        tab = osim.TimeSeriesTable()
        tab.addTableMetaDataString("inDegrees", "no")
        labels = list(columns)
        tab.setColumnLabels(labels)
        for r, t in enumerate(self.t):
            row = osim.RowVector(len(labels))
            for j, l in enumerate(labels):
                row[j] = float(columns[l][r])
            tab.appendRow(float(t), row)
        return tab

    def spline(self, values: np.ndarray):
        import opensim as osim
        f = osim.SimmSpline()
        for t, y in zip(self.t, values):
            f.addPoint(float(t), float(y))
        return f


# ---------------------------------------------------------------------------
# Inertia check: what COMAK's quasi-static secondary assumption drops
# ---------------------------------------------------------------------------
def inertia_check(m, cfg, ref: ComakReference, out: Path) -> dict:
    import opensim as osim
    s = m.initSystem()
    matter = m.getMatterSubsystem()
    cs = m.getCoordinateSet()
    nu = s.getNU()
    uidx = {}
    for i in range(cs.getSize()):
        c = cs.get(i)
        s.updU().setToZero()
        if c.getDefaultLocked():
            continue
        c.setSpeedValue(s, 1.0)
        u = s.getU()
        hits = [k for k in range(nu) if abs(u.get(k) - 1.0) < 1e-12]
        if len(hits) == 1:
            uidx[c.getName()] = hits[0]
    sec, prim = cfg["secondary"], cfg["primary"]
    rows = {c: [] for c in sec + prim}
    qdd_abs = {c: [] for c in sec}
    for r, t in enumerate(ref.t):
        for c, q in ref.q.items():
            if is_free(m, c):
                co = cs.get(c)
                co.setValue(s, float(q[r]), False)
                co.setSpeedValue(s, float(ref.u[c][r]))
        m.realizeVelocity(s)
        a = osim.Vector(nu, 0.0)
        for c in sec:
            a.set(uidx[c], float(ref.udot[c][r]))
            qdd_abs[c].append(abs(ref.udot[c][r]))
        Ma = osim.Vector(nu, 0.0)
        matter.multiplyByM(s, a, Ma)
        for c in rows:
            rows[c].append(Ma.get(uidx[c]))
    rep = {}
    print("\nInertia force from the secondary accelerations along the COMAK solution "
          "(dropped by COMAK's quasi-static assumption):")
    print(f"  {'coordinate':12s} {'median |qdd|':>14s} {'max |qdd|':>11s} "
          f"{'median |M qdd|':>15s} {'max |M qdd|':>12s}")
    for c in sec + prim:
        f = np.abs(np.array(rows[c]))
        unit = "N" if is_translation(c) else "N*m"
        qd = (f"{np.median(qdd_abs[c]):14.3g} {np.max(qdd_abs[c]):11.3g}" if c in qdd_abs
              else f"{'(primary)':>14s} {'':>11s}")
        print(f"  {c:12s} {qd} {np.median(f):11.3g} {unit:3s} {f.max():9.3g} {unit}")
        rep[c] = dict(median_abs=float(np.median(f)), max_abs=float(f.max()),
                      max_time=float(ref.t[int(np.argmax(f))]), unit=unit,
                      median_abs_qdd=float(np.median(qdd_abs[c])) if c in qdd_abs else None)
    (out / "inertia_check.json").write_text(json.dumps(rep, indent=2))
    return rep


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------
def build_study(m, free: list[str], cfg: dict, ref: ComakReference, args):
    import opensim as osim
    from moco_jam_utils import configure_moco_casadi_solver

    study = osim.MocoStudy()
    study.setName("comak_replica")
    problem = study.updProblem()
    problem.setModelAsCopy(m)
    problem.setTimeBounds(float(ref.t[0]), float(ref.t[-1]))

    # Bounds: references +/- margins, COMAK secondary range +/- margins.
    for c, path in ref.path.items():
        if c not in ref.q or not is_free(m, c):
            continue
        q = ref.q[c]
        tr = is_translation(c)
        pad = (0.01 if tr else 0.2) if c not in cfg["secondary"] else (0.005 if tr else 0.1)
        problem.setStateInfo(f"{path}/value", [float(q.min() - pad), float(q.max() + pad)])
        # Speed bounds from the COMAK speeds (they also set the variable
        # scaling): twice the observed range, at least 2 rad/s or 0.1 m/s.
        u = ref.u[c]
        upad = max(float(np.ptp(u)), 0.1 if tr else 2.0)
        problem.setStateInfo(f"{path}/speed", [max(float(u.min()) - upad, -args.max_speed),
                                                min(float(u.max()) + upad, args.max_speed)])

    # Effort: volume-weighted activation^2, reserves x1000, near-free prescribed.
    vols = muscle_volumes(cfg["model"])
    effort = osim.MocoControlGoal("effort", 1.0)
    effort.setExponent(int(round(cfg["activation_exponent"])))
    for i in range(m.getForceSet().getSize()):
        f = m.getForceSet().get(i)
        if osim.PathActuator.safeDownCast(f) is not None:
            effort.setWeightForControl(f.getAbsolutePathString(), vols[f.getName()])
        elif f.getName().endswith("_reserve"):
            effort.setWeightForControl(
                f.getAbsolutePathString(),
                cfg["reserve_weight"] if args.reserve_weight == "comak" else float(args.reserve_weight))
        elif f.getName().endswith("_prescribed"):
            effort.setWeightForControl(f.getAbsolutePathString(), args.prescribed_effort_weight)
    problem.addGoal(effort)

    # q/u tracking of the primary and of the prescribed coordinates.
    def tracking_goal(name, coords, weight):
        cols = {}
        g = osim.MocoStateTrackingGoal(name, weight)
        for c in coords:
            p = ref.path[c]
            cols[f"{p}/value"] = ref.q[c]
            cols[f"{p}/speed"] = ref.u[c]
            sw = args.translation_scale if is_translation(c) else 1.0
            g.setWeightForState(f"{p}/value", sw)
            g.setWeightForState(f"{p}/speed", sw * args.speed_scale)
        g.setReference(osim.TableProcessor(ref.table(cols)))
        problem.addGoal(g)

    prescribed = [c for c in free if c in ref.q]
    tracking_goal("primary_tracking", cfg["primary"], args.primary_weight)
    tracking_goal("prescribed_tracking", prescribed, args.prescribed_weight)

    # Accelerations: primary (and pelvis/right-foot prescribed) track COMAK's udot.
    accel_coords = list(cfg["primary"]) + [c for c in prescribed if c.startswith("pelvis_")
                                           or c in ("subt_angle_r", "mtp_angle_r")]
    for c in accel_coords:
        w = args.primary_accel_weight if c in cfg["primary"] else args.prescribed_accel_weight
        if is_translation(c):
            w *= args.translation_scale
        g = osim.MocoOutputTrackingGoal(f"accel_{c}", w)
        g.setOutputPath(f"{ref.path[c]}|acceleration")
        g.setTrackingFunction(ref.spline(ref.udot[c]))
        g.setExponent(2)
        problem.addGoal(g)

    # Secondary accelerations -> 0 (COMAK's quasi-static assumption).
    if args.secondary_accel_weight > 0:
        for c in cfg["secondary"]:
            w = args.secondary_accel_weight * (args.translation_scale if is_translation(c) else 1.0)
            g = osim.MocoOutputGoal(f"sec_accel_{c}", w)
            g.setOutputPath(f"{ref.path[c]}|acceleration")
            g.setExponent(2)
            problem.addGoal(g)

    solver = configure_moco_casadi_solver(
        study, num_mesh_intervals=args.mesh_intervals, threads=args.threads,
        convergence_tol=args.convergence_tol, constraint_tol=args.constraint_tol,
        max_iterations=args.max_iterations, dynamics_mode="implicit",
        linear_solver=args.linear_solver)
    solver.set_minimize_implicit_multibody_accelerations(False)
    # Without sparsity detection every goal (each realizes accelerations, so
    # evaluates contact) is finite-differenced against every variable.
    solver.set_optim_sparsity_detection(args.sparsity_detection)
    # Knee/patella positions (mm bounds, in m) and actuator controls (tens to
    # hundreds) differ by ~1e5 in scale; scale every variable to its bounds.
    solver.set_scale_variables_using_bounds(args.scale_variables)
    # Optionally write the current iterate every N iterations (off by default).
    solver.set_output_interval(args.output_interval)
    return study, solver


def comak_guess(solver, m, free: list[str], cfg: dict, ref: ComakReference):
    """Initial guess = the COMAK solution (states, activations, reserves, udot)."""
    import opensim as osim
    guess = solver.createGuess("bounds")
    cols = {}
    for c, path in ref.path.items():
        if c in ref.q and is_free(m, c):
            cols[f"{path}/value"] = ref.q[c]
            cols[f"{path}/speed"] = ref.u[c]
    guess.insertStatesTrajectory(ref.table(cols), True)
    ctrl = {}
    for i in range(m.getForceSet().getSize()):
        f = m.getForceSet().get(i)
        name, path = f.getName(), f.getAbsolutePathString()
        if osim.PathActuator.safeDownCast(f) is not None and name in ref.act:
            ctrl[path] = np.clip(ref.act[name], 0.0, 1.0)
        elif name.endswith("_reserve") and name in ref.force:
            ctrl[path] = ref.force[name] / osim.CoordinateActuator.safeDownCast(f).getOptimalForce()
        elif name.endswith("_prescribed"):
            ctrl[path] = np.zeros_like(ref.t)
    guess.insertControlsTrajectory(ref.table(ctrl), True)
    # Implicit-mode derivatives (udot): spline of COMAK speeds onto the mesh.
    gt = np.array(guess.getTimeMat()).ravel()
    for name in list(guess.getDerivativeNames()):
        mm = re.match(r"(/jointset/[^/]+/([^/]+))/accel(eration)?$", name)
        if mm and mm.group(2) in ref.u:
            vals = CubicSpline(ref.t, ref.u[mm.group(2)])(gt, 1)
            guess.setDerivative(name, osim.Vector([float(x) for x in vals]))
    return guess


def speed_indices(m, s) -> dict[str, int]:
    """Index of each unlocked coordinate's speed in the state's U vector."""
    cs = m.getCoordinateSet()
    nu = s.getNU()
    idx = {}
    for i in range(cs.getSize()):
        c = cs.get(i)
        if c.getDefaultLocked():
            continue
        s.updU().setToZero()
        c.setSpeedValue(s, 1.0)
        hits = [k for k in range(nu) if abs(s.getU().get(k) - 1.0) < 1e-12]
        if len(hits) == 1:
            idx[c.getName()] = hits[0]
    s.updU().setToZero()
    return idx


def guess_residuals(m, guess) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generalized forces missing from the guess's equations of motion
    (inverse dynamics with every actuator at its guess control): the implicit
    multibody residual Moco starts from, per coordinate and mesh time."""
    import opensim as osim
    s = m.initSystem()
    uidx = speed_indices(m, s)
    coord_of_u = {v: k for k, v in uidx.items()}
    times = np.array(guess.getTimeMat()).ravel()
    states = {n: np.array(guess.getStateMat(n)).ravel() for n in guess.getStateNames()}
    ctrls = {n: np.array(guess.getControlMat(n)).ravel() for n in guess.getControlNames()}
    accel = {}
    for n in guess.getDerivativeNames():
        mm = re.match(r"(/jointset/[^/]+/([^/]+))/accel(eration)?$", n)
        if mm:
            accel[mm.group(2)] = np.array(guess.getDerivativeMat(n)).ravel()
    acts = []
    fs = m.getForceSet()
    for i in range(fs.getSize()):
        a = osim.ScalarActuator.safeDownCast(fs.get(i))
        if a is not None and a.getAbsolutePathString() in ctrls:
            acts.append((a, ctrls[a.getAbsolutePathString()]))
    ids = osim.InverseDynamicsSolver(m)
    res = {c: np.zeros(len(times)) for c in uidx}
    for r, t in enumerate(times):
        s.setTime(float(t))
        for n, v in states.items():
            m.setStateVariableValue(s, n, float(v[r]))
        for a, v in acts:
            a.overrideActuation(s, True)
            a.setOverrideActuation(s, float(v[r]) * a.getOptimalForce())
        udot = osim.Vector(s.getNU(), 0.0)
        for c, k in uidx.items():
            if c in accel:
                udot.set(k, float(accel[c][r]))
        tau = ids.solve(s, udot)
        for k, c in coord_of_u.items():
            res[c][r] = tau.get(k)
    for a, _ in acts:
        a.overrideActuation(s, False)
    return times, res


def fill_actuators_from_inverse_dynamics(m, guess, fill_reserves: bool, out: Path) -> dict:
    """Put the guess's missing generalized forces into the near-free actuators
    on the prescribed coordinates (and, if fill_reserves, the reserves), so the
    solver starts dynamically consistent instead of ~300 N off."""
    import opensim as osim
    times, res = guess_residuals(m, guess)
    before = {c: float(np.abs(v).max()) for c, v in res.items()}
    fs = m.getForceSet()
    for c, tau in res.items():
        for suffix, fill in (("_prescribed", True), ("_reserve", fill_reserves)):
            if not fill or fs.getIndex(f"{c}{suffix}") < 0:
                continue
            act = osim.CoordinateActuator.safeDownCast(fs.get(f"{c}{suffix}"))
            path = act.getAbsolutePathString()
            cur = np.array(guess.getControlMat(path)).ravel()
            new = cur + tau / act.getOptimalForce()
            lo, hi = act.getMinControl(), act.getMaxControl()
            guess.setControl(path, osim.Vector([float(x) for x in np.clip(new, lo, hi)]))
    _, res2 = guess_residuals(m, guess)
    after = {c: float(np.abs(v).max()) for c, v in res2.items()}
    worst = sorted(before, key=lambda c: -before[c])[:12]
    print("\nGuess equation-of-motion residual (max |N or N*m|), before -> after filling "
          f"actuators from inverse dynamics (reserves {'filled' if fill_reserves else 'not filled'}):")
    for c in worst:
        print(f"  {c:16s} {before[c]:10.3g} -> {after[c]:10.3g}")
    rep = dict(before=before, after=after, reserves_filled=fill_reserves)
    (out / "guess_residuals.json").write_text(json.dumps(rep, indent=2))
    return rep


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def write_outputs(m, traj, args, out: Path) -> dict:
    from moco_jam_utils import extract_scalar_outputs
    paths = []
    for c in args.contacts:
        for o in ("contact_force_magnitude", "contact_area", "mean_pressure",
                  "max_pressure", "contact_energy"):
            paths.append(f"/forceset/{c}|{o}")
    paths.append(r"/forceset/.*\|total_force")
    paths.append(r"/forceset/.*_reserve\|actuation")
    paths.append(r"/forceset/.*_prescribed\|actuation")
    t, res = extract_scalar_outputs(m, traj, paths)
    labels = list(res)
    with open(out / "replica_outputs.sto", "w") as fh:
        fh.write(f"replica outputs\nnColumns={len(labels) + 1}\nnRows={len(t)}\n"
                 "DataType=double\nversion=3\ninDegrees=no\nendheader\n")
        fh.write("\t".join(["time"] + labels) + "\n")
        for r in range(len(t)):
            fh.write("\t".join([f"{t[r]:.6f}"] + [f"{res[l][r]:.8g}" for l in labels]) + "\n")
    return {"times": len(t), "columns": len(labels)}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--settings", type=Path,
                    default=REPO / "projects/comak_walking/results/inputs/comak_settings.xml")
    ap.add_argument("--out", type=Path, default=REPO / "projects/moco_walking/step2_replica_condensed")
    ap.add_argument("--start", type=float, default=None, help="default: COMAK start_time")
    ap.add_argument("--stop", type=float, default=None, help="default: COMAK stop_time")
    ap.add_argument("--contacts", nargs="+", default=["tf_contact", "pf_contact"])
    ap.add_argument("--force-direction", choices=["normal", "gradient"], default="normal")
    ap.add_argument("--mesh-intervals", type=int, default=60,
                    help="0 = one interval per COMAK frame (120 for walking); default 60")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-iterations", type=int, default=3000)
    ap.add_argument("--convergence-tol", type=float, default=1e-3)
    ap.add_argument("--constraint-tol", type=float, default=1e-4)
    ap.add_argument("--linear-solver", default="auto")
    ap.add_argument("--activation-lower-bound", type=float, default=0.01, help="COMAK default")
    ap.add_argument("--reserve-bound", type=float, default=250.0)
    ap.add_argument("--reserve-optimal-force", type=float, default=10.0,
                    help="reserve optimal force (COMAK: 1)")
    ap.add_argument("--reserve-weight", default="1",
                    help="reserve effort weight; 'comak' = COMAK's non_muscle_actuator_weight "
                         "(1000). Cost = weight * (tau / optimal force)^2")
    ap.add_argument("--no-weld", action="store_true",
                    help="keep the full skeleton (no joints welded)")
    ap.add_argument("--keep-joints", nargs="*", default=["subtalar_r", "mtp_r"],
                    help="joints without COMAK coordinates that are not welded")
    ap.add_argument("--prescribed-force", type=float, default=1000.0)
    ap.add_argument("--prescribed-effort-weight", type=float, default=1e-3)
    ap.add_argument("--primary-weight", type=float, default=1e4)
    ap.add_argument("--prescribed-weight", type=float, default=1e4)
    ap.add_argument("--primary-accel-weight", type=float, default=1.0)
    ap.add_argument("--prescribed-accel-weight", type=float, default=1.0)
    ap.add_argument("--secondary-accel-weight", type=float, default=1e-6,
                    help="weight on secondary udot^2 (0 = true dynamics, no penalty)")
    ap.add_argument("--translation-scale", type=float, default=300.0,
                    help="weight multiplier for translations: ~1 mm counts like ~1 deg")
    ap.add_argument("--speed-scale", type=float, default=0.01)
    ap.add_argument("--max-speed", type=float, default=50.0)
    ap.add_argument("--sparsity-detection", choices=["random", "initial-guess", "none"],
                    default="random")
    ap.add_argument("--guess", type=Path, default=None,
                    help="start from this MocoTrajectory (e.g. a coarser replica solution) "
                         "instead of the COMAK solution")
    ap.add_argument("--no-fill-actuators", dest="fill_actuators", action="store_false",
                    help="do not fill the prescribed-coordinate actuators (and reserves) "
                         "from inverse dynamics of the guess")
    ap.add_argument("--no-fill-reserves", action="store_true",
                    help="fill only the prescribed-coordinate actuators, leave reserves at COMAK's")
    ap.add_argument("--no-scale-variables", dest="scale_variables", action="store_false",
                    help="do not scale the NLP variables by their bounds")
    ap.add_argument("--output-interval", type=int, default=0,
                    help="write the current iterate every N iterations (default 0 = off)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-inertia-check", action="store_true")
    return ap.parse_args()


def main():
    import opensim as osim
    args = parse_args()
    cfg = parse_settings(args.settings)
    if cfg["contact_energy_weight"] != 0:
        print(f"WARNING: COMAK contact_energy_weight={cfg['contact_energy_weight']}: "
              "the replica has no contact energy term.")
    start = cfg["start"] if args.start is None else args.start
    stop = cfg["stop"] if args.stop is None else args.stop
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"COMAK settings: {args.settings}\n  window {start}-{stop} s, "
          f"primary {cfg['primary']}\n  secondary {cfg['secondary']}", flush=True)

    ref = ComakReference(cfg, start, stop)
    if not args.mesh_intervals:
        args.mesh_intervals = len(ref.t) - 1
    m, free = build_model(cfg, args, out)
    summary = dict(settings=str(args.settings), start=start, stop=stop,
                   args={k: str(v) for k, v in vars(args).items()})
    if not args.skip_inertia_check:
        summary["inertia_check"] = inertia_check(m, cfg, ref, out)

    study, solver = build_study(m, free, cfg, ref, args)
    guess = comak_guess(solver, m, free, cfg, ref) if args.guess is None \
        else osim.MocoTrajectory(str(args.guess))
    if args.guess is not None:
        guess.resampleWithNumTimes(2 * args.mesh_intervals + 1)
    if args.fill_actuators:
        summary["guess_residuals"] = fill_actuators_from_inverse_dynamics(
            m, guess, not args.no_fill_reserves, out)
    guess.write(str(out / "comak_guess.sto"))
    solver.setGuess(guess)
    study.printToXML(str(out / "replica_study.omoco"))

    if args.check_only:
        solver.set_optim_max_iterations(0)
        print("\nEvaluating the COMAK solution as the Moco guess (IPOPT iteration 0):", flush=True)

    t0 = time.time()
    solution = study.solve()
    elapsed = time.time() - t0
    ok = solution.success()
    if not ok:
        solution.unseal()
    name = "guess_evaluation" if args.check_only else "replica_solution"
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
    (out / f"replica_summary{'_check' if args.check_only else ''}.json").write_text(
        json.dumps(summary, indent=2))
    print(f"\n{'Check' if args.check_only else 'Solve'} finished: success={ok} "
          f"status={summary['status']} iterations={summary['iterations']} "
          f"objective={summary['objective']:.6g} time={elapsed:.0f} s -> {out}", flush=True)
    for k, v in summary.get("objective_terms", {}).items():
        print(f"  {k:28s} {v:.6g}")


if __name__ == "__main__":
    main()
