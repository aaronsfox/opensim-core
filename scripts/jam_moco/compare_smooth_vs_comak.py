#!/usr/bin/env python3
"""Moco walking step 1: do the smooth models reproduce the COMAK reference?

Replays every frame of a COMAK solution (<prefix>_states.sto) through the
original model and one or more smooth variants, and compares the knee loads
frame by frame:

  original              the COMAK model (Blankevoort1991Ligament,
                        Smith2018ArticularContactForce)
  surrogate             SmoothSurrogateArticularContactForce with the trained
                        surrogate JSONs (--surrogate)
  smooth_mesh_normal    Smith2018SmoothArticularContactForce, force along the
                        casting triangle normals (--smooth-mesh normal)
  smooth_mesh_gradient  Smith2018SmoothArticularContactForce, force along the
                        distance-field gradient, conservative (--smooth-mesh gradient)

Every variant is made by moco_jam_utils.convert_jam_model_to_smooth_moco with
SmoothBlankevoort1991Ligament and the muscles and tendons left as they are, so
only the ligaments and the contact model change.

Outputs (in --out):
  <variant>_model.osim         each converted model
  ligaments_original.sto       total force per ligament bundle, original model
  ligaments_smooth.sto         the same with SmoothBlankevoort1991Ligament
                               (identical in every variant)
  contacts.sto                 per contact and model: |F|, vector error vs the
                               original, mean/max pressure, contact area
  comparison.json              per ligament group and per contact and variant:
                               RMSE, peaks, worst error and when

Contact forces are the wrench applied to the target (femur) mesh, in its mesh
frame (Smith2018ArticularContactForce::calcTargetAppliedContactForce; the
smooth classes' contact_force output), so the vector error includes direction.

Example (container, repository bound at /work):
  python3 scripts/jam_moco/compare_smooth_vs_comak.py \\
      --model projects/comak_walking/data/jam-resources/models/knee_healthy/lenhart2015/lenhart2015.osim \\
      --states projects/comak_walking/results/comak/walking_states.sto \\
      --surrogate tf_contact=projects/moco_walking/surrogates_traj/tfj_surrogate.json \\
      --surrogate pf_contact=projects/moco_walking/surrogates_traj/pfj_surrogate.json \\
      --smooth-mesh normal --smooth-mesh gradient \\
      --out projects/moco_walking/step1_smooth_vs_comak
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "studies"))

# Ligament bundles grouped by name prefix (Lenhart 2015).
LIGAMENT_GROUPS = ["ACLam", "ACLpl", "PCLal", "PCLpm", "MCLs", "MCLd", "MCLp", "LCL",
                   "PT", "mPFL", "lPFL", "PFL", "pCAP", "ITB"]
CONTACT_CLASSES = ("Smith2018ArticularContactForce", "SmoothSurrogateArticularContactForce",
                   "Smith2018SmoothArticularContactForce")


def read_table(path: Path):
    lines = path.read_text().splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    cols = [c.strip() for c in lines[end + 1].split("\t")]
    return cols, np.loadtxt(lines[end + 2:], ndmin=2)


def write_sto(path: Path, times, labels, data):
    with open(path, "w") as f:
        f.write(f"{path.stem}\nversion=1\nnRows={len(times)}\nnColumns={len(labels) + 1}\n"
                "inDegrees=no\nendheader\n")
        f.write("time\t" + "\t".join(labels) + "\n")
        for t, row in zip(times, data):
            f.write(f"{t:.6f}\t" + "\t".join(f"{x:.8g}" for x in row) + "\n")


def vec3(v):
    return np.array([v.get(0), v.get(1), v.get(2)], dtype=float)


def replay(osim, model, cols, data):
    """Per frame: ligament total forces; per contact: F (3), M (3), mean p, max p, area."""
    s = model.initSystem()
    sv = model.getStateVariableNames()
    names = [sv.get(i) for i in range(sv.getSize())]
    sidx = {c: k for k, c in enumerate(cols)}
    fset = model.getForceSet()
    ligs, contacts = [], []
    for i in range(fset.getSize()):
        f = fset.get(i)
        cls = f.getConcreteClassName()
        if cls in ("Blankevoort1991Ligament", "SmoothBlankevoort1991Ligament"):
            ligs.append(getattr(osim, cls).safeDownCast(f))
        elif cls in CONTACT_CLASSES:
            contacts.append((cls, getattr(osim, cls).safeDownCast(f)))
    lig_out = np.zeros((len(data), len(ligs)))
    cnt_out = {c.getName(): np.zeros((len(data), 9)) for _, c in contacts}
    t0 = time.time()
    for r, row in enumerate(data):
        vals = model.getStateVariableValues(s)
        for j, n in enumerate(names):
            k = sidx.get(n)
            if k is not None:
                vals.set(j, row[k])
        model.setStateVariableValues(s, vals)
        s.setTime(row[0])
        model.realizeDynamics(s)
        for j, lig in enumerate(ligs):
            lig_out[r, j] = lig.getTotalForce(s)
        for cls, c in contacts:
            if cls == "Smith2018ArticularContactForce":
                F, M = vec3(c.calcTargetAppliedContactForce(s)), vec3(c.calcTargetAppliedContactMoment(s))
                extra = [c.getCastingTotalMeanPressure(s), c.getCastingTotalMaxPressure(s),
                         c.getCastingTotalContactArea(s)]
            elif cls == "Smith2018SmoothArticularContactForce":
                F = np.array([c.getContactForceComponent(s, k) for k in range(3)])
                M = np.array([c.getContactMomentComponent(s, k) for k in range(3)])
                extra = [c.getMeanPressure(s), c.getMaxPressure(s), c.getContactArea(s)]
            else:  # surrogate: no true max, report its smooth max
                F, M = vec3(c.getContactForce(s)), vec3(c.getContactMoment(s))
                extra = [c.getMeanPressure(s), c.getSmoothMaxPressure(s), c.getContactArea(s)]
            cnt_out[c.getName()][r] = [*F, *M, *extra]
    per_frame_ms = 1000 * (time.time() - t0) / max(1, len(data))
    return [l.getName() for l in ligs], lig_out, cnt_out, per_frame_ms


def stats(t, orig, smooth):
    err = smooth - orig
    k = int(np.argmax(np.abs(err)))
    return {"rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "peak_original": round(float(np.max(np.abs(orig))), 3),
            "peak_smooth": round(float(np.max(np.abs(smooth))), 3),
            "max_abs_error": round(float(abs(err[k])), 3),
            "max_error_time": round(float(t[k]), 4)}


def vector_stats(t, Fo, Fs):
    """|F_smooth - F_original| over frames; relative to |F_original| where it is > 100 N."""
    e = np.linalg.norm(Fs - Fo, axis=1)
    mag = np.linalg.norm(Fo, axis=1)
    k = int(np.argmax(e))
    m = mag > 100.0
    return {"rms_vector_error": round(float(np.sqrt(np.mean(e ** 2))), 3),
            "max_vector_error": round(float(e[k]), 3), "max_error_time": round(float(t[k]), 4),
            "median_relative_error_pct_above_100N": round(float(np.median(e[m] / mag[m]) * 100), 2)
            if m.any() else None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path, help="COMAK (original) model")
    p.add_argument("--states", required=True, type=Path, help="COMAK <prefix>_states.sto")
    p.add_argument("--surrogate", action="append", default=[], metavar="CONTACT=JSON",
                   help="contact force name and its surrogate JSON, e.g. tf_contact=tfj_surrogate.json")
    p.add_argument("--smooth-mesh", action="append", default=[], choices=["normal", "gradient"],
                   help="also evaluate Smith2018SmoothArticularContactForce with this force direction "
                        "(repeatable)")
    p.add_argument("--contacts", nargs="+", default=["tf_contact", "pf_contact"],
                   help="contacts replaced in the smooth-mesh variants")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    if not a.surrogate and not a.smooth_mesh:
        p.error("give --surrogate and/or --smooth-mesh")

    import opensim as osim
    from moco_jam_utils import convert_jam_model_to_smooth_moco

    osim.Logger.setLevelString("warn")
    a.out.mkdir(parents=True, exist_ok=True)
    cols, data = read_table(a.states)
    t = data[:, 0]
    model_path = a.model.resolve()

    variants = {}
    if a.surrogate:
        surrogates = {}
        for item in a.surrogate:
            name, _, path = item.partition("=")
            surrogates[name] = Path(path).resolve()
        variants["surrogate"] = dict(surrogate_map=surrogates)
    for direction in a.smooth_mesh:
        variants[f"smooth_mesh_{direction}"] = dict(
            surrogate_map={}, smooth_mesh_contacts={c: direction for c in a.contacts})

    print(f"Replaying {len(t)} COMAK frames ({t[0]:.3f}-{t[-1]:.3f} s) through the original model...",
          flush=True)
    lnames, lig_o, cnt_o, ms_o = replay(osim, osim.Model(str(model_path)), cols, data)
    write_sto(a.out / "ligaments_original.sto", t, lnames, lig_o)
    report = {"states": str(a.states), "frames": len(t),
              "time_per_frame_ms": {"original": round(ms_o, 1)},
              "ligament_groups_N": {}, "contacts": {}}
    labels, columns = [], []
    for name, o in cnt_o.items():
        labels += [f"{name}.force_magnitude_original", f"{name}.mean_pressure_original",
                   f"{name}.max_pressure_original", f"{name}.contact_area_original"]
        columns += [np.linalg.norm(o[:, 0:3], axis=1), o[:, 6], o[:, 7], o[:, 8]]

    group_of = lambda n: re.sub(r"\d+$", "", n)  # noqa: E731
    for vname, kwargs in variants.items():
        print(f"Variant {vname}...", flush=True)
        vpath = a.out / f"{vname}_model.osim"
        convert_jam_model_to_smooth_moco(
            model_path, replace_muscles_with_dgf=False, ignore_tendon_compliance=False,
            include_pelvis_residuals=False, output_model_path=vpath, **kwargs)
        lnames_s, lig_s, cnt_s, ms = replay(osim, osim.Model(str(vpath)), cols, data)
        report["time_per_frame_ms"][vname] = round(ms, 1)
        lig_s = lig_s[:, [lnames_s.index(n) for n in lnames]]
        if not report["ligament_groups_N"]:  # smooth ligaments are the same in every variant
            write_sto(a.out / "ligaments_smooth.sto", t, lnames, lig_s)
            for g in LIGAMENT_GROUPS:
                idx = [k for k, n in enumerate(lnames) if group_of(n) == g]
                if idx:
                    report["ligament_groups_N"][g] = stats(t, lig_o[:, idx].sum(1), lig_s[:, idx].sum(1))
        for name, o in cnt_o.items():
            if name not in cnt_s:
                continue
            s_ = cnt_s[name]
            Fo, Fs = o[:, 0:3], s_[:, 0:3]
            labels += [f"{name}.force_magnitude_{vname}", f"{name}.force_vector_error_{vname}",
                       f"{name}.mean_pressure_{vname}", f"{name}.max_pressure_{vname}",
                       f"{name}.contact_area_{vname}"]
            columns += [np.linalg.norm(Fs, axis=1), np.linalg.norm(Fs - Fo, axis=1),
                        s_[:, 6], s_[:, 7], s_[:, 8]]
            report["contacts"].setdefault(name, {})[vname] = {
                "force_magnitude_N": stats(t, np.linalg.norm(Fo, axis=1), np.linalg.norm(Fs, axis=1)),
                "force_vector_N": vector_stats(t, Fo, Fs),
                "moment_vector_Nm": vector_stats(t, o[:, 3:6], s_[:, 3:6]),
                "mean_pressure_MPa": stats(t, o[:, 6] / 1e6, s_[:, 6] / 1e6),
                "max_pressure_MPa": stats(t, o[:, 7] / 1e6, s_[:, 7] / 1e6),
                "contact_area_cm2": stats(t, o[:, 8] * 1e4, s_[:, 8] * 1e4),
            }

    write_sto(a.out / "contacts.sto", t, labels, np.column_stack(columns))
    (a.out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nTime per frame (ms): {report['time_per_frame_ms']}")
    print(f"\n{'ligament group (N)':<26}{'RMSE':>9}{'peak orig':>11}{'peak smooth':>13}{'max err':>9}  at")
    for g, st in report["ligament_groups_N"].items():
        print(f"  {g:<24}{st['rmse']:9.1f}{st['peak_original']:11.1f}{st['peak_smooth']:13.1f}"
              f"{st['max_abs_error']:9.1f}  {st['max_error_time']:.3f}")
    for name, by_variant in report["contacts"].items():
        print(f"\n{name}: {'variant':<22}{'|F| RMSE':>10}{'peak orig':>11}{'peak var':>10}"
              f"{'vec err rms':>12}{'med rel %':>10}{'area RMSE':>10}{'meanP RMSE':>11}")
        for vname, d in by_variant.items():
            f, v = d["force_magnitude_N"], d["force_vector_N"]
            print(f"  {'':<10}{vname:<22}{f['rmse']:10.1f}{f['peak_original']:11.1f}{f['peak_smooth']:10.1f}"
                  f"{v['rms_vector_error']:12.1f}{str(v['median_relative_error_pct_above_100N']):>10}"
                  f"{d['contact_area_cm2']['rmse']:10.2f}{d['mean_pressure_MPa']['rmse']:11.3f}")
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
