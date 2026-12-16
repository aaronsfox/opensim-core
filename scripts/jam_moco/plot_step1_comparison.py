"""Plot Moco walking step 1: original COMAK model vs the smooth models.

Reads the outputs of compare_smooth_vs_comak.py and comak_residuals.py
(run_moco_walking_step1_slurm.sh) and writes PNGs to <step1 dir>/plots:

  contact_forces.png       contact force magnitude and force vector error
  contact_pressure_area.png mean pressure, max pressure and contact area
  residuals.png            COMAK equilibrium residual in each model
  residual_coordinates.png residual force in the knee/patella translations
  ligaments.png            original vs smooth ligament forces

Needs matplotlib (not in the container: run locally).

Usage:
  python plot_step1_comparison.py projects/moco_walking/step1_smooth_vs_comak
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reference in neutral ink; variants in fixed categorical order.
MODELS = {
    "original": ("Original (Smith2018)", "#191919"),
    "surrogate": ("Surrogate", "#257de0"),
    "smooth_mesh_normal": ("Smooth mesh, normal", "#f47230"),
    "smooth_mesh_gradient": ("Smooth mesh, gradient", "#00b894"),
}
VARIANTS = [m for m in MODELS if m != "original"]
CONTACTS = {"tf_contact": "Tibiofemoral", "pf_contact": "Patellofemoral"}
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#b3b3b3", "axes.labelcolor": "#191919",
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 160,
})


def read_sto(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().lower() == "endheader")
    return lines[i + 1].split("\t"), np.loadtxt(lines[i + 2:], ndmin=2)


def col(labels, data, name):
    return data[:, labels.index(name)]


def style(m, ref_width=2.2):
    label, color = MODELS[m]
    if m == "original":
        return dict(color=color, lw=ref_width, label=label, zorder=1)
    return dict(color=color, lw=1.4, label=label, zorder=2)


def legend_row(fig, models):
    handles = [plt.Line2D([], [], **style(m)) for m in models]
    fig.legend(handles=handles, loc="upper center", ncol=len(models),
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2)


def plot_contact_forces(d: Path, out: Path, comp: dict):
    lab, v = read_sto(d / "contacts.sto")
    t = v[:, 0]
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    for r, (c, name) in enumerate(CONTACTS.items()):
        a = ax[r, 0]
        for m in MODELS:
            a.plot(t, col(lab, v, f"{c}.force_magnitude_{m}"), **style(m))
        a.set_title(f"{name} contact force")
        a.set_ylabel("|F| (N)")
        a = ax[r, 1]
        for m in VARIANTS:
            a.plot(t, col(lab, v, f"{c}.force_vector_error_{m}"), **style(m))
        a.set_title(f"{name} force vector error vs original")
        a.set_ylabel("|F - F_orig| (N)")
    for a in ax[1]:
        a.set_xlabel("Time (s)")
    legend_row(fig, MODELS)
    for r, c in enumerate(CONTACTS):
        txt = "\n".join(f"{MODELS[m][0]}: RMS {comp['contacts'][c][m]['force_vector_N']['rms_vector_error']:.0f} N, "
                        f"max {comp['contacts'][c][m]['force_vector_N']['max_vector_error']:.0f} N"
                        for m in VARIANTS)
        ax[r, 1].text(0.02, 0.97, txt, transform=ax[r, 1].transAxes, va="top",
                      fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "contact_forces.png")
    plt.close(fig)


def plot_pressure_area(d: Path, out: Path):
    lab, v = read_sto(d / "contacts.sto")
    t = v[:, 0]
    rows = [("mean_pressure", "Mean pressure (MPa)", 1e-6),
            ("max_pressure", "Max pressure (MPa)", 1e-6),
            ("contact_area", "Contact area (cm²)", 1e4)]
    fig, ax = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True)
    for cidx, (c, name) in enumerate(CONTACTS.items()):
        for r, (q, ylabel, k) in enumerate(rows):
            a = ax[r, cidx]
            for m in MODELS:
                a.plot(t, k * col(lab, v, f"{c}.{q}_{m}"), **style(m))
            if r == 0:
                a.set_title(name)
            if cidx == 0:
                a.set_ylabel(ylabel)
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    ax[0, 0].text(0.02, 0.97, "Smooth mesh normal and gradient have identical pressures\n"
                  "and area (only the force direction differs): lines overlap",
                  transform=ax[0, 0].transAxes, va="top", fontsize=7.5, color=TEXT2)
    ax[1, 0].text(0.02, 0.97, "Surrogate: smooth max pressure", transform=ax[1, 0].transAxes,
                  va="top", fontsize=7.5, color=TEXT2)
    legend_row(fig, MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "contact_pressure_area.png")
    plt.close(fig)


def load_residuals(d: Path):
    res = {}
    for m in MODELS:
        js = json.loads((d / f"walking_residuals_{m}.json").read_text())
        lab, v = read_sto(d / f"walking_residuals_{m}.sto")
        res[m] = (js, lab, v)
    return res


def plot_residuals(d: Path, out: Path, res):
    fig, ax = plt.subplots(1, 1, figsize=(10, 3.8))
    flag = None
    for m, (js, _, _) in res.items():
        fr = js["frames"]
        t = np.array([f["time"] for f in fr])
        p = np.array([f["pct"] for f in fr])
        flag = js["flag_pct"]
        ax.plot(t, np.maximum(p, 1e-2),  # json rounds to 0.01%
                **style(m, ref_width=1.8),
                marker="o", ms=2.5)
    ax.axhline(flag, color=TEXT2, lw=1, ls="--")
    ax.text(ax.get_xlim()[0], flag * 1.15, f" {flag:g}% flag", color=TEXT2, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(bottom=8e-3)
    ax.set_ylabel("Worst residual (% of structure load)")
    ax.set_xlabel("Time (s)")
    ax.set_title("COMAK solution replayed in each model: equilibrium residual of the knee/patella coordinates")
    legend_row(fig, MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "residuals.png")
    plt.close(fig)

    coords = [("knee_tx_r", "Knee anterior (knee_tx)"), ("knee_ty_r", "Knee superior (knee_ty)"),
              ("knee_tz_r", "Knee lateral (knee_tz)"), ("pf_tx_r", "Patella anterior (pf_tx)"),
              ("pf_ty_r", "Patella superior (pf_ty)"), ("pf_tz_r", "Patella lateral (pf_tz)")]
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.8), sharex=True)
    for a, (q, name) in zip(ax.flat, coords):
        for m, (_, lab, v) in res.items():
            a.plot(v[:, 0], col(lab, v, f"{q}_residual"), **style(m, ref_width=1.8))
        a.set_title(name)
        a.axhline(0, color="#b3b3b3", lw=0.8)
    for a in ax[:, 0]:
        a.set_ylabel("Residual force (N)")
    for a in ax[1]:
        a.set_xlabel("Time (s)")
    legend_row(fig, MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "residual_coordinates.png")
    plt.close(fig)


def plot_ligaments(d: Path, out: Path, comp: dict):
    lo, vo = read_sto(d / "ligaments_original.sto")
    ls_, vs = read_sto(d / "ligaments_smooth.sto")
    groups = ["ACLam", "ACLpl", "PCLal", "MCLs", "LCL", "PT", "lPFL", "pCAP", "ITB"]
    fig, ax = plt.subplots(3, 3, figsize=(10, 7.2), sharex=True)
    for a, g in zip(ax.flat, groups):
        pat = re.compile(rf"^{g}\d*$")
        io = [i for i, n in enumerate(lo) if pat.match(n)]
        is_ = [i for i, n in enumerate(ls_) if pat.match(n)]
        a.plot(vo[:, 0], vo[:, io].sum(1), color="#191919", lw=2.2, label="Blankevoort1991Ligament")
        a.plot(vs[:, 0], vs[:, is_].sum(1), color="#f47230", lw=1.2, ls=(0, (4, 2)),
               label="SmoothBlankevoort1991Ligament")
        s = comp["ligament_groups_N"][g]
        a.set_title(f"{g}  (max diff {s['max_abs_error']:.2f} N)")
    for a in ax[:, 0]:
        a.set_ylabel("Force (N)")
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "ligaments.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step1_dir", type=Path)
    a = ap.parse_args()
    d = a.step1_dir
    out = d / "plots"
    out.mkdir(exist_ok=True)
    comp = json.loads((d / "comparison.json").read_text())
    plot_contact_forces(d, out, comp)
    plot_pressure_area(d, out)
    plot_residuals(d, out, load_residuals(d))
    plot_ligaments(d, out, comp)
    print(f"Wrote plots to {out}")


if __name__ == "__main__":
    main()
