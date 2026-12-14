#!/usr/bin/env python3
"""
Python port of OpenSim-JAM's COMAKInverseKinematicsTool (secondary constraint part).

Reference: opensim-jam-org/opensim-core, OpenSim/JAM/COMAKInverseKinematicsTool.cpp
(Colin Smith). The marker-tracking loop of that tool is the standard
InverseKinematicsSolver.track() per frame, so only the steps that differ from plain
IK are ported here; the prep script then runs the ordinary InverseKinematicsTool on
the constrained model this module writes.

performIKSecondaryConstraintSimulation():
  1. Settle. Every coordinate is locked except the secondary coordinates (free) and
     the secondary_coupled_coordinate (prescribed constant at start_value). Muscle
     actuation is overridden to 1% of max isometric force (Millard muscles with
     activation dynamics and tendon compliance ignored). Forward-integrate (CPodes
     BDF) in 0.01 s steps until the largest change of any secondary coordinate over a
     step is below settle_threshold.
  2. Sweep. The coupled coordinate is prescribed quadratically,
     q(t) = start + (stop - start) * (t / sweep_time)^2, starting from the settled
     secondary values, and the secondary coordinates are recorded every 0.01 s.
  3. Splines. Each secondary coordinate is fitted as a function of the coupled
     coordinate and resampled at constraint_function_num_interpolation_points
     equally spaced points (SimmSpline), written as a FunctionSet XML.
performIK():
  4. One CoordinateCouplerConstraint per secondary coordinate (independent = the
     coupled coordinate, function = its spline) is added to the model, the secondary
     coordinates are unlocked/unclamped/unprescribed and their defaults set from the
     splines. IK then solves only the marker-determined coordinates; the secondary
     coordinates follow knee flexion through the constraints.

Defaults follow the C++ constructProperties() defaults (settle_threshold 1e-5,
sweep_time 1.0, integrator accuracy 1e-6, no step limit, 20 interpolation points);
start/stop default to 0 and 100 deg here (C++ default 0/0 must be set by the user;
the JAM tests use 0-90 deg).
"""

from __future__ import annotations

import math
import time as _time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

COMAK_SECONDARY_COORDS = [
    "knee_add_r", "knee_rot_r", "knee_tx_r", "knee_ty_r", "knee_tz_r",
    "pf_flex_r", "pf_rot_r", "pf_tilt_r", "pf_tx_r", "pf_ty_r", "pf_tz_r",
]
COMAK_COUPLED_COORD = "knee_flex_r"
_DT = 0.01  # COMAK steps both simulations at 0.01 s


def _set_integrator(osim, manager, accuracy: float, step_limit: int) -> str:
    method = getattr(osim.Manager, "IntegratorMethod_CPodes", None)
    name = "CPodes (BDF)"
    if method is None:
        method = osim.Manager.IntegratorMethod_RungeKuttaMerson
        name = "RungeKuttaMerson (CPodes not exposed in this build)"
    manager.setIntegratorMethod(method)
    manager.setIntegratorAccuracy(float(accuracy))
    if step_limit is not None and step_limit > 0:
        manager.setIntegratorInternalStepLimit(int(step_limit))
    return name


def _prepare_model(osim, model_path: Path, secondary: list[str], coupled: str):
    """Lock everything except the secondary (free) and coupled (prescribed) coordinates."""
    model = osim.Model(str(model_path))
    model.initSystem()
    cs = model.updCoordinateSet()
    missing = [n for n in secondary + [coupled] if not cs.contains(n)]
    if missing:
        raise RuntimeError(f"COMAK-IK: coordinate(s) not in model: {missing}")
    for i in range(cs.getSize()):
        c = cs.get(i)
        n = c.getName()
        if n in secondary:
            c.set_locked(False)
            c.set_clamped(False)
            c.set_prescribed(False)
        elif n == coupled:
            c.set_locked(False)
            c.set_clamped(False)
            c.set_prescribed(True)
        else:
            c.set_locked(True)
    # As in COMAK: dependent coordinates of existing coupler constraints stay free.
    cons = model.getConstraintSet()
    for k in range(cons.getSize()):
        ccc = osim.CoordinateCouplerConstraint.safeDownCast(cons.get(k))
        if ccc is not None and cs.contains(ccc.getDependentCoordinateName()):
            d = cs.get(ccc.getDependentCoordinateName())
            d.set_locked(False)
            d.set_clamped(False)
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        if m.getConcreteClassName() == "Millard2012EquilibriumMuscle":
            m.set_ignore_activation_dynamics(True)
            m.set_ignore_tendon_compliance(True)
    return model


def _init_state(model, osim):
    """initSystem + override every muscle to 1% of its max isometric force."""
    state = model.initSystem()
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        m.overrideActuation(state, True)
        m.setOverrideActuation(state, 0.01 * m.getMaxIsometricForce())
    try:
        model.equilibrateMuscles(state)
    except Exception as exc:  # overridden muscles need no equilibrium; keep going
        print(f"  (equilibrateMuscles skipped: {exc})")
    return state


def _coord_values(cs, names, state) -> np.ndarray:
    return np.array([cs.get(n).getValue(state) for n in names], dtype=np.float64)


def _write_states_sto(path: Path, times, names, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{path.stem}\nversion=1\nnRows={len(times)}\nnColumns={len(names) + 1}\n")
        fh.write("inDegrees=no\nendheader\n")
        fh.write("time\t" + "\t".join(names) + "\n")
        for t, r in zip(times, rows):
            fh.write(f"{t:.6f}\t" + "\t".join(f"{v:.10g}" for v in r) + "\n")


def run_secondary_constraint_sim(
    model_path: Path,
    results_dir: Path,
    secondary: list[str] | None = None,
    coupled: str = COMAK_COUPLED_COORD,
    start_deg: float = 0.0,
    stop_deg: float = 100.0,
    sweep_time: float = 1.0,
    settle_threshold: float = 1e-5,
    accuracy: float = 1e-6,
    step_limit: int = -1,
    max_settle_time: float = 10.0,
    num_points: int = 20,
    prefix: str = "comak_ik",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Settle + sweep forward simulations; returns {coord: (x_knots, y_knots)} splines."""
    import opensim as osim

    secondary = list(secondary or COMAK_SECONDARY_COORDS)
    results_dir.mkdir(parents=True, exist_ok=True)
    model = _prepare_model(osim, model_path, secondary, coupled)
    cs = model.updCoordinateSet()
    coupled_c = cs.get(coupled)
    rot = coupled_c.getMotionType() == getattr(osim.Coordinate, "Rotational", 1)
    start = math.radians(start_deg) if rot else start_deg
    stop = math.radians(stop_deg) if rot else stop_deg
    all_names = [cs.get(i).getName() for i in range(cs.getSize())]

    # 1. Settle with the coupled coordinate held at start_value.
    coupled_c.set_prescribed_function(osim.Constant(start))
    state = _init_state(model, osim)
    manager = osim.Manager(model)
    integ = _set_integrator(osim, manager, accuracy, step_limit)
    manager.initialize(state)
    print(f"COMAK-IK settle: {coupled}={start_deg:g}, integrator {integ}, accuracy {accuracy:g}, "
          f"threshold {settle_threshold:g}", flush=True)
    prev = _coord_values(cs, secondary, state)
    settle_t, settle_rows = [0.0], [_coord_values(cs, all_names, state)]
    wall = _time.time()
    k, max_delta = 1, math.inf
    while max_delta > settle_threshold:
        state = manager.integrate(k * _DT)
        cur = _coord_values(cs, secondary, state)
        max_delta = float(np.max(np.abs(cur - prev)))
        prev = cur
        settle_t.append(state.getTime())
        settle_rows.append(_coord_values(cs, all_names, state))
        if k % 10 == 0:
            print(f"  t={state.getTime():.2f} s  max secondary change/step={max_delta:.2e}", flush=True)
        if state.getTime() >= max_settle_time - 1e-9:
            print(f"WARNING: settle did not reach {settle_threshold:g} within {max_settle_time:g} s "
                  f"(last change {max_delta:.2e}); continuing from the last state.", flush=True)
            break
        k += 1
    settled_q = {n: cs.get(n).getValue(state) for n in secondary}
    settled_u = {n: cs.get(n).getSpeedValue(state) for n in secondary}
    print(f"COMAK-IK settle finished at t={state.getTime():.2f} s ({_time.time() - wall:.0f} s wall).",
          flush=True)

    # 2. Sweep: quadratic prescription from start to stop over sweep_time.
    a = (stop - start) / sweep_time**2
    coef = osim.Vector(3, 0.0)
    coef.set(0, a)
    coef.set(1, 0.0)
    coef.set(2, start)
    coupled_c.set_prescribed_function(osim.PolynomialFunction(coef))
    state = _init_state(model, osim)
    for n in secondary:
        cs.get(n).setValue(state, settled_q[n], False)
        cs.get(n).setSpeedValue(state, settled_u[n])
    model.assemble(state)
    manager = osim.Manager(model)
    _set_integrator(osim, manager, accuracy, step_limit)
    manager.initialize(state)
    n_steps = int(round(sweep_time / _DT))
    sweep_t, sweep_rows = [0.0], [_coord_values(cs, all_names, state)]
    wall = _time.time()
    for i in range(1, n_steps + 1):
        state = manager.integrate(i * _DT)
        sweep_t.append(state.getTime())
        sweep_rows.append(_coord_values(cs, all_names, state))
        if i % 10 == 0:
            print(f"  sweep t={state.getTime():.2f} s  {coupled}="
                  f"{math.degrees(coupled_c.getValue(state)) if rot else coupled_c.getValue(state):.1f}",
                  flush=True)
    print(f"COMAK-IK sweep finished ({_time.time() - wall:.0f} s wall).", flush=True)

    _write_states_sto(results_dir / f"{prefix}_secondary_constraint_settle_states.sto",
                      settle_t, all_names, settle_rows)
    _write_states_sto(results_dir / f"{prefix}_secondary_constraint_sweep_states.sto",
                      sweep_t, all_names, sweep_rows)

    # 3. Splines of each secondary coordinate vs the coupled coordinate.
    sweep = np.array(sweep_rows)
    x = sweep[:, all_names.index(coupled)]
    order = np.argsort(x, kind="stable")
    x_sorted = x[order]
    keep = np.concatenate([[True], np.diff(x_sorted) > 1e-12])
    x_sorted = x_sorted[keep]
    knots = np.linspace(x_sorted[0], x_sorted[-1], num_points + 1)
    functions = {}
    for n in secondary:
        y = sweep[:, all_names.index(n)][order][keep]
        functions[n] = (knots, np.interp(knots, x_sorted, y))
    return functions


def write_function_set(path: Path, functions: dict, coord_paths: dict[str, str]) -> None:
    """Write the splines as an OpenSim FunctionSet of SimmSplines named by coordinate path."""
    doc = ET.Element("OpenSimDocument", Version="40000")
    fset = ET.SubElement(doc, "FunctionSet", name="secondary_coordinate_constraint_functions")
    objs = ET.SubElement(fset, "objects")
    for n, (xk, yk) in functions.items():
        sp = ET.SubElement(objs, "SimmSpline", name=coord_paths.get(n, n))
        ET.SubElement(sp, "x").text = " ".join(f"{v:.12g}" for v in xk)
        ET.SubElement(sp, "y").text = " ".join(f"{v:.12g}" for v in yk)
    ET.indent(doc)
    ET.ElementTree(doc).write(path, encoding="UTF-8", xml_declaration=True)


def write_constrained_model(
    model_path: Path, out_path: Path, functions: dict, coupled: str = COMAK_COUPLED_COORD
) -> None:
    """Add one CoordinateCouplerConstraint per secondary coordinate (COMAK performIK())."""
    tree = ET.parse(model_path)
    model_el = tree.getroot().find("Model")
    if model_el is None:
        raise RuntimeError(f"No <Model> element in {model_path}")
    coords = {c.get("name"): c for c in model_el.iter("Coordinate")}
    if coupled not in coords:
        raise RuntimeError(f"Coupled coordinate {coupled} not in {model_path}")
    dv = coords[coupled].find("default_value")
    coupled_default = float(dv.text) if dv is not None and dv.text else 0.0

    cset = model_el.find("ConstraintSet")
    if cset is None:
        cset = ET.SubElement(model_el, "ConstraintSet", name="constraintset")
    objs = cset.find("objects")
    if objs is None:
        objs = ET.SubElement(cset, "objects")
    for n, (xk, yk) in functions.items():
        for old in [o for o in objs if o.get("name") == f"{n}_function"]:
            objs.remove(old)
        ccc = ET.SubElement(objs, "CoordinateCouplerConstraint", name=f"{n}_function")
        ET.SubElement(ccc, "isEnforced").text = "true"
        fn = ET.SubElement(ccc, "coupled_coordinates_function")
        sp = ET.SubElement(fn, "SimmSpline", name=f"{n}_function")
        ET.SubElement(sp, "x").text = " ".join(f"{v:.12g}" for v in xk)
        ET.SubElement(sp, "y").text = " ".join(f"{v:.12g}" for v in yk)
        ET.SubElement(ccc, "independent_coordinate_names").text = coupled
        ET.SubElement(ccc, "dependent_coordinate_name").text = n
        ET.SubElement(ccc, "scale_factor").text = "1"
        c = coords.get(n)
        if c is None:
            raise RuntimeError(f"Secondary coordinate {n} not in {model_path}")
        for tag, val in (("locked", "false"), ("clamped", "false"), ("prescribed", "false")):
            el = c.find(tag)
            if el is None:
                el = ET.SubElement(c, tag)
            el.text = val
        el = c.find("default_value")
        if el is None:
            el = ET.SubElement(c, "default_value")
        el.text = f"{float(np.interp(coupled_default, xk, yk)):.12g}"
    tree.write(out_path, encoding="UTF-8", xml_declaration=True)


def summarize_functions(functions: dict, coupled_rot: bool = True) -> None:
    print("COMAK-IK secondary constraint functions (value at 0/30/60/90 deg flexion):")
    probe = np.radians([0.0, 30.0, 60.0, 90.0]) if coupled_rot else np.array([0.0])
    for n, (xk, yk) in functions.items():
        vals = np.interp(probe, xk, yk)
        is_rot = not (n.endswith(("_tx_r", "_ty_r", "_tz_r")))
        shown = [f"{(math.degrees(v) if is_rot else 1000 * v):+8.2f}" for v in vals]
        print(f"  {n:12s} {' '.join(shown)}  {'deg' if is_rot else 'mm'}")
