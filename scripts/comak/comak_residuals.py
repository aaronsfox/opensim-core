"""Per-frame force residuals for a COMAKTool run.

COMAK reports how far each frame is from equilibrium as an acceleration
error (max udot error, rad/s^2 or m/s^2). This script expresses it as the
force left unbalanced, so it can be compared with the loads in the joint:

  1. Rebuild each frame's model state from <prefix>_states.sto (positions and
     speeds), apply COMAK's actuator forces from <prefix>_force.sto (muscles
     and reserves, as overridden actuation) and the external loads.
  2. Inverse dynamics with every force in the model enabled (ligaments,
     articular contact, muscles, reserves, ground reaction) at COMAK's target
     accelerations: zero for the secondary coordinates, the processed IK
     accelerations (<prefix>_kinematics.sto) for the others.
     The result is the residual generalized force per coordinate: zero if the
     frame were exactly in equilibrium.
  3. The same with ligaments and articular contact switched off; the
     difference is the generalized force those joint structures apply to each
     coordinate (the "structure load"), the scale to judge the residual
     against.

Writes <prefix>_residuals.sto (per coordinate: <coord>_residual and
<coord>_structure_load; N for translations, N*m for rotations) and
<prefix>_residuals.json (per frame: worst secondary residual as % of its
structure load, frames above --flag-pct) into the COMAK results directory.

Needs OpenSim with the jam/comak bindings (the container, or a local build).

Example:
    python scripts/comak/comak_residuals.py \
        projects/calisti2025_landing/results/sub14/s14_SLH_f_r_t1/comak
"""
from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Structure loads below these are treated as "unloaded" when forming the
# percentage (avoids huge percentages on coordinates carrying almost nothing).
FLOOR_N = 50.0      # translations
FLOOR_NM = 5.0      # rotations


def read_table(path: Path):
    lines = path.read_text().splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    in_deg = any(l.strip().lower() == "indegrees=yes" for l in lines[:end])
    cols = [c.strip() for c in lines[end + 1].split("\t")]
    return cols, np.loadtxt(lines[end + 2:], ndmin=2), in_deg


def resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (base / q).resolve()


def add_external_loads(osim, model, xml_path: Path, keep: list):
    root = ET.parse(xml_path).getroot()
    datafile = resolve(xml_path.parent, root.findtext(".//datafile").strip())
    store = osim.Storage(str(datafile))
    keep.append(store)
    for ef in root.iter("ExternalForce"):
        f = osim.ExternalForce(store, ef.findtext("force_identifier").strip(),
                               ef.findtext("point_identifier").strip(),
                               ef.findtext("torque_identifier").strip(),
                               ef.findtext("applied_to_body").strip(),
                               ef.findtext("force_expressed_in_body").strip(),
                               ef.findtext("point_expressed_in_body").strip())
        f.setName(ef.get("name"))
        model.addForce(f)


def compute_residuals(results_dir, prefix=None, flag_pct=5.0, settings=None, model=None,
                      out_suffix="residuals", out_dir=None):
    import opensim as osim

    results = Path(results_dir).resolve()
    if prefix is None:
        prefix = sorted(results.glob("*_convergence.sto"))[0].name[: -len("_convergence.sto")]
    settings = Path(settings).resolve() if settings else results / "comak_settings.xml"
    base = settings.parent  # settings paths are relative to the settings file
    root = ET.parse(settings).getroot()
    text = lambda tag: (root.findtext(f".//{tag}") or "").strip()  # noqa: E731
    model_file = Path(model).resolve() if model else resolve(base, text("model_file"))
    secondary = [c.text.strip() for c in root.iter("coordinate")]
    primary = text("primary_coordinates").split()

    cwd = os.getcwd()
    keep = []
    try:
        os.chdir(model_file.parent)  # contact meshes resolve relative to the model
        model = osim.Model(str(model_file))
        if text("force_set_file"):
            fs = osim.ForceSet(str(resolve(base, text("force_set_file"))))
            cset0 = model.getCoordinateSet()
            for i in range(fs.getSize()):
                ca = osim.CoordinateActuator.safeDownCast(fs.get(i))
                if ca is not None and not cset0.contains(ca.get_coordinate()):
                    continue  # e.g. a coordinate welded in a converted model
                model.addForce(fs.get(i).clone())
        if text("external_loads_file"):
            add_external_loads(osim, model, resolve(base, text("external_loads_file")), keep)
        s = model.initSystem()
    finally:
        os.chdir(cwd)

    # Coordinates in mobility (u) order: find each coordinate's u index by
    # setting its speed alone to 1 (no quaternion joints in these models).
    cset = model.getCoordinateSet()
    nq = s.getNU()
    by_u = [None] * nq
    for i in range(cset.getSize()):
        c = cset.get(i)
        s.updU().setToZero()
        c.setSpeedValue(s, 1.0)
        u = s.getU()
        hit = [j for j in range(nq) if abs(u.get(j)) > 0.5]
        if len(hit) != 1:
            raise RuntimeError(f"cannot map {c.getName()} to a mobility")
        by_u[hit[0]] = c
    coords = by_u
    paths = [c.getAbsolutePathString() for c in coords]
    is_rot = [c.getMotionType() == 1 for c in coords]

    # Actuator forces from COMAK, applied as overridden actuation.
    fcols, fdata, _ = read_table(results / f"{prefix}_force.sto")
    actuators = []
    for k, col in enumerate(fcols[1:], start=1):
        path = col if col.startswith("/") else f"/forceset/{col}"
        if model.hasComponent(path):
            a = osim.ScalarActuator.safeDownCast(model.updComponent(path))
            if a is not None:
                a.overrideActuation(s, True)
                actuators.append((a, k))

    fset = model.getForceSet()
    structures = [f for f in (fset.get(i) for i in range(fset.getSize()))
                  if f.getConcreteClassName() in ("Blankevoort1991Ligament",
                                                  "Smith2018ArticularContactForce",
                                                  "SmoothBlankevoort1991Ligament",
                                                  "SmoothSurrogateArticularContactForce",
                                                  "Smith2018SmoothArticularContactForce")]

    # States and target accelerations.
    scols, sdata, _ = read_table(results / f"{prefix}_states.sto")
    sv = model.getStateVariableNames()
    names = [sv.get(i) for i in range(sv.getSize())]
    sidx = {c: k for k, c in enumerate(scols)}
    kcols, kdata, kdeg = read_table(results / f"{prefix}_kinematics.sto")
    kidx = {c: k for k, c in enumerate(kcols)}
    solver = osim.InverseDynamicsSolver(model)

    times = sdata[:, 0]
    resid = np.zeros((len(times), nq))
    load = np.zeros((len(times), nq))
    for i, t in enumerate(times):
        vals = model.getStateVariableValues(s)
        for j, n in enumerate(names):
            if n in sidx:
                vals.set(j, sdata[i, sidx[n]])
        model.setStateVariableValues(s, vals)
        s.setTime(t)
        fi = int(np.argmin(np.abs(fdata[:, 0] - t)))
        for a, k in actuators:
            a.setOverrideActuation(s, fdata[fi, k])
        ki = int(np.argmin(np.abs(kdata[:, 0] - t)))
        udot = osim.Vector(nq, 0.0)
        for j, p in enumerate(paths):
            if p in secondary:
                continue
            col = kidx.get(f"{p}/acc")
            if col is not None:
                a = kdata[ki, col]
                udot.set(j, np.deg2rad(a) if (kdeg and is_rot[j]) else a)
        for f in structures:
            f.setAppliesForce(s, True)
        model.realizeVelocity(s)
        tau = solver.solve(s, udot)
        for f in structures:
            f.setAppliesForce(s, False)
        model.realizeVelocity(s)
        tau0 = solver.solve(s, udot)
        for f in structures:
            f.setAppliesForce(s, True)
        resid[i] = [tau.get(j) for j in range(nq)]
        load[i] = [tau0.get(j) - tau.get(j) for j in range(nq)]

    report = [j for j, p in enumerate(paths) if p in secondary or p in primary]
    short = [paths[j].split("/")[-1] for j in report]
    labels, cols = [], []
    for j, n in zip(report, short):
        labels += [f"{n}_residual", f"{n}_structure_load"]
        cols += [resid[:, j], load[:, j]]
    table = osim.TimeSeriesTable(list(map(float, times)),
                                 osim.Matrix.createFromMat(np.column_stack(cols)), labels)
    table.addTableMetaDataString("units", "N for translations, N*m for rotations")
    out = Path(out_dir).resolve() if out_dir else results
    out.mkdir(parents=True, exist_ok=True)
    out_sto = out / f"{prefix}_{out_suffix}.sto"
    osim.STOFileAdapter.write(table, str(out_sto))

    # Percent of structure load, secondaries only.
    sec = [(j, n) for j, n in zip(report, short) if paths[j] in secondary]
    pct = np.zeros((len(times), len(sec)))
    for c, (j, _) in enumerate(sec):
        floor = FLOOR_NM if is_rot[j] else FLOOR_N
        pct[:, c] = 100 * np.abs(resid[:, j]) / np.maximum(np.abs(load[:, j]), floor)
    worst = pct.argmax(axis=1)
    frames = [{"time": round(float(t), 4),
               "worst_coordinate": sec[w][1],
               "residual": round(float(resid[i, sec[w][0]]), 3),
               "structure_load": round(float(load[i, sec[w][0]]), 3),
               "pct": round(float(pct[i, w]), 2)}
              for i, (t, w) in enumerate(zip(times, worst))]
    conv_path = results / f"{prefix}_convergence.sto"
    if conv_path.exists():
        ccols, cdata, _ = read_table(conv_path)
        for fr in frames:
            k = int(np.argmin(np.abs(cdata[:, 0] - fr["time"])))
            fr["converged"] = bool(cdata[k, ccols.index("converged")] > 0.5)
            fr["max_udot_error"] = round(float(cdata[k, ccols.index("max_udot_error")]), 3)
    summary = {
        "units": "residual and structure_load in N (translations) or N*m (rotations); "
                 "pct = |residual| / max(|structure_load|, floor) for secondary coordinates",
        "floor": {"N": FLOOR_N, "N*m": FLOOR_NM},
        "flag_pct": flag_pct,
        "flagged_times": [f["time"] for f in frames if f["pct"] > flag_pct],
        "frames": frames,
    }
    (out / f"{prefix}_{out_suffix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return out_sto, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", help="COMAKTool results directory (with comak_settings.xml)")
    p.add_argument("--prefix")
    p.add_argument("--settings", help="COMAK settings XML (default: <results_dir>/comak_settings.xml)")
    p.add_argument("--model", help="evaluate in this model instead of the settings' model_file "
                                   "(e.g. the smooth Moco model)")
    p.add_argument("--out-dir", help="write the results here instead of results_dir")
    p.add_argument("--out-suffix", default="residuals", help="output file suffix (default residuals)")
    p.add_argument("--flag-pct", type=float, default=5.0,
                   help="flag frames whose worst secondary residual exceeds this %% of its structure load")
    a = p.parse_args(argv)
    out, summ = compute_residuals(a.results_dir, a.prefix, a.flag_pct, a.settings, a.model, a.out_suffix, a.out_dir)
    print(f"Wrote {out}")
    print(f"{'time':>7} {'conv':>4} {'udot err':>8}  {'worst coord':<11} {'resid':>9} {'load':>9} {'%':>7}")
    for f in summ["frames"]:
        print(f"{f['time']:7.3f} {('yes' if f.get('converged') else 'no'):>4} {f.get('max_udot_error', float('nan')):8.2f}  "
              f"{f['worst_coordinate']:<11} {f['residual']:9.2f} {f['structure_load']:9.1f} {f['pct']:7.2f}")
    print(f"Frames above {a.flag_pct}%: {len(summ['flagged_times'])} {summ['flagged_times']}")


if __name__ == "__main__":
    main()
