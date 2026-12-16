#!/usr/bin/env python3
"""Moco walking step 1: does the smooth model reproduce the COMAK reference?

Replays every frame of a COMAK solution (<prefix>_states.sto) through two
models and compares the knee loads frame by frame:

  original  the COMAK model (Blankevoort1991Ligament, Smith2018ArticularContactForce)
  smooth    the same model converted for Moco (SmoothBlankevoort1991Ligament,
            SmoothSurrogateArticularContactForce with the trained surrogate JSONs)
            by moco_jam_utils.convert_jam_model_to_smooth_moco, with the muscles
            and tendons left as they are so only ligaments and contact change.

Outputs (in --out):
  smooth_model.osim            the converted model (surrogates by relative path)
  ligaments_original.sto       total force per ligament bundle, original model
  ligaments_smooth.sto         total force per ligament bundle, smooth model
  contacts.sto                 per contact: |F| original (mesh), |F| smooth
                               (surrogate), mean/max pressure and contact area
  comparison.json              per ligament group and contact: RMSE, peak
                               original, peak smooth, peak error and when

The surrogate is judged on the contact force magnitude (frame independent);
the original mesh wrench is the one Smith2018ArticularContactForce applies to
the target body (sample_articular_contact.target_applied_wrench).

Example (container, repository bound at /work):
  python3 scripts/jam_moco/compare_smooth_vs_comak.py \\
      --model projects/comak_walking/data/jam-resources/models/knee_healthy/lenhart2015/lenhart2015.osim \\
      --states projects/comak_walking/results/comak/walking_states.sto \\
      --surrogate tf_contact=projects/moco_walking/surrogates/tfj_surrogate.json \\
      --surrogate pf_contact=projects/moco_walking/surrogates/pfj_surrogate.json \\
      --out projects/moco_walking/step1_smooth_vs_comak
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "studies"))

# Ligament bundles grouped by name prefix (Lenhart 2015).
LIGAMENT_GROUPS = ["ACLam", "ACLpl", "PCLal", "PCLpm", "MCLs", "MCLd", "MCLp", "LCL",
                   "PT", "mPFL", "lPFL", "PFL", "pCAP", "ITB"]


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


def replay(osim, model, cols, data, kind):
    """Per frame: ligament total forces and contact outputs."""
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
        elif cls in ("Smith2018ArticularContactForce", "SmoothSurrogateArticularContactForce"):
            contacts.append(getattr(osim, cls).safeDownCast(f))
    if kind == "original":
        from sample_articular_contact import target_applied_wrench
    lig_out = np.zeros((len(data), len(ligs)))
    cnt_out = {c.getName(): np.zeros((len(data), 4)) for c in contacts}  # |F|, mean p, max p, area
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
        for c in contacts:
            if kind == "original":
                F, _ = target_applied_wrench(c, s)
                cnt_out[c.getName()][r] = [np.linalg.norm(F), c.getCastingTotalMeanPressure(s),
                                           c.getCastingTotalMaxPressure(s), c.getCastingTotalContactArea(s)]
            else:
                cnt_out[c.getName()][r] = [c.getContactForceMagnitude(s), c.getMeanPressure(s),
                                           c.getSmoothMaxPressure(s), c.getContactArea(s)]
    return [l.getName() for l in ligs], lig_out, cnt_out


def stats(t, orig, smooth):
    err = smooth - orig
    k = int(np.argmax(np.abs(err)))
    return {"rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "peak_original": round(float(np.max(np.abs(orig))), 2),
            "peak_smooth": round(float(np.max(np.abs(smooth))), 2),
            "max_abs_error": round(float(abs(err[k])), 2),
            "max_error_time": round(float(t[k]), 4)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path, help="COMAK (original) model")
    p.add_argument("--states", required=True, type=Path, help="COMAK <prefix>_states.sto")
    p.add_argument("--surrogate", action="append", required=True, metavar="CONTACT=JSON",
                   help="contact force name and its surrogate JSON, e.g. tf_contact=tfj_surrogate.json")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)

    import opensim as osim
    from moco_jam_utils import convert_jam_model_to_smooth_moco

    osim.Logger.setLevelString("warn")
    a.out.mkdir(parents=True, exist_ok=True)
    surrogates = {}
    for item in a.surrogate:
        name, _, path = item.partition("=")
        surrogates[name] = Path(path).resolve()
    cols, data = read_table(a.states)
    t = data[:, 0]

    original = osim.Model(str(a.model.resolve()))
    smooth_path = a.out / "smooth_model.osim"
    convert_jam_model_to_smooth_moco(
        a.model.resolve(), surrogates, replace_muscles_with_dgf=False,
        ignore_tendon_compliance=False, include_pelvis_residuals=False,
        output_model_path=smooth_path)
    smooth = osim.Model(str(smooth_path))

    lnames, lig_o, cnt_o = replay(osim, original, cols, data, "original")
    lnames_s, lig_s, cnt_s = replay(osim, smooth, cols, data, "smooth")
    order = [lnames_s.index(n) for n in lnames]
    lig_s = lig_s[:, order]
    write_sto(a.out / "ligaments_original.sto", t, lnames, lig_o)
    write_sto(a.out / "ligaments_smooth.sto", t, lnames, lig_s)

    report = {"states": str(a.states), "frames": len(t), "ligament_groups_N": {}, "contacts": {}}
    group_of = lambda n: re.sub(r"\d+$", "", n)  # noqa: E731
    for g in LIGAMENT_GROUPS:
        idx = [k for k, n in enumerate(lnames) if group_of(n) == g]
        if idx:
            report["ligament_groups_N"][g] = stats(t, lig_o[:, idx].sum(1), lig_s[:, idx].sum(1))

    labels, columns = [], []
    for name in cnt_o:
        if name not in cnt_s:
            continue
        o, s_ = cnt_o[name], cnt_s[name]
        for k, q in enumerate(("force_magnitude", "mean_pressure", "max_pressure", "contact_area")):
            labels += [f"{name}.{q}_original", f"{name}.{q}_smooth"]
            columns += [o[:, k], s_[:, k]]
        report["contacts"][name] = {
            "force_magnitude_N": stats(t, o[:, 0], s_[:, 0]),
            "mean_pressure_MPa": stats(t, o[:, 1] / 1e6, s_[:, 1] / 1e6),
            "max_pressure_MPa (original true max, smooth KS max)": stats(t, o[:, 2] / 1e6, s_[:, 2] / 1e6),
            "contact_area_cm2": stats(t, o[:, 3] * 1e4, s_[:, 3] * 1e4),
        }
    write_sto(a.out / "contacts.sto", t, labels, np.column_stack(columns))
    (a.out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Smooth vs original over {len(t)} COMAK frames ({t[0]:.3f}-{t[-1]:.3f} s)")
    print(f"{'':<34}{'RMSE':>9}{'peak orig':>11}{'peak smooth':>13}{'max err':>9}  at")
    for g, st in report["ligament_groups_N"].items():
        print(f"  ligament {g:<24}{st['rmse']:9.1f}{st['peak_original']:11.1f}{st['peak_smooth']:13.1f}"
              f"{st['max_abs_error']:9.1f}  {st['max_error_time']:.3f}")
    for name, d in report["contacts"].items():
        for q, st in d.items():
            print(f"  {name} {q[:22]:<22}{st['rmse']:9.2f}{st['peak_original']:11.2f}"
                  f"{st['peak_smooth']:13.2f}{st['max_abs_error']:9.2f}  {st['max_error_time']:.3f}")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
