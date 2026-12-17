"""Compare the Moco COMAK replica with the COMAK solution it replicates.

Reads moco_comak_replica.py's outputs (replica_solution.sto, replica_outputs.sto)
and the COMAK reference: <prefix>_states/_activations/_force.sto from the COMAK
results, and the original-model contact and ligament replay from Moco walking
step 1 (contacts.sto, ligaments_original.sto). Writes plots and a comparison.json
to <replica dir>/plots. Needs matplotlib (run locally).

Usage:
  python plot_replica_vs_comak.py projects/moco_walking/step2_replica \
      [--comak projects/comak_walking/results/comak --prefix walking \
       --step1 projects/moco_walking/step1_smooth_vs_comak]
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

REPO = Path(__file__).resolve().parents[2]
COMAK_C, MOCO_C, TEXT2 = "#191919", "#257de0", "#666666"
SECONDARY = ["knee_add_r", "knee_rot_r", "knee_tx_r", "knee_ty_r", "knee_tz_r",
             "pf_flex_r", "pf_rot_r", "pf_tilt_r", "pf_tx_r", "pf_ty_r", "pf_tz_r"]
PRIMARY = ["hip_flex_r", "hip_add_r", "hip_rot_r", "knee_flex_r", "ankle_flex_r"]
PELVIS = ["pelvis_tilt", "pelvis_list", "pelvis_rot", "pelvis_tx", "pelvis_ty", "pelvis_tz"]
LIG_GROUPS = ["ACLam", "ACLpl", "PCLal", "PCLpm", "MCLs", "MCLd", "LCL", "PT", "pCAP", "ITB"]

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.edgecolor": "#b3b3b3",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 160,
})


def read_sto(path: Path):
    lines = path.read_text().splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    return lines[end + 1].split("\t"), np.loadtxt(lines[end + 2:], ndmin=2)


def is_trans(c):
    return bool(re.search(r"_t[xyz](_r|_l)?$", c))


def unit(c):
    return ("mm", 1000.0) if is_trans(c) else ("deg", 180.0 / np.pi)


def coord_col(labels, coord, kind="value"):
    for i, l in enumerate(labels):
        if l.endswith(f"/{coord}/{kind}"):
            return i
    return None


def interp(t_src, y, t):
    return np.interp(t, t_src, y)


def legend(fig, labels=("COMAK", "Moco replica"), colors=(COMAK_C, MOCO_C)):
    h = [plt.Line2D([], [], color=c, lw=2.0 if i == 0 else 1.4) for i, c in enumerate(colors)]
    fig.legend(h, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0))


def two_lines(a, tc, yc, tm, ym):
    a.plot(tc, yc, color=COMAK_C, lw=2.0)
    a.plot(tm, ym, color=MOCO_C, lw=1.4)


def stats(tc, yc, tm, ym):
    ymi = interp(tm, ym, tc)
    e = ymi - yc
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), max_abs_error=float(np.max(np.abs(e))),
                max_error_time=float(tc[int(np.argmax(np.abs(e)))]),
                peak_comak=float(np.max(yc)), peak_moco=float(np.max(ym)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replica_dir", type=Path)
    ap.add_argument("--comak", type=Path, default=REPO / "projects/comak_walking/results/comak")
    ap.add_argument("--prefix", default="walking")
    ap.add_argument("--step1", type=Path, default=REPO / "projects/moco_walking/step1_smooth_vs_comak")
    ap.add_argument("--solution", default="replica_solution.sto")
    ap.add_argument("--outputs", default="replica_outputs.sto",
                    help="outputs file (tracking_outputs.sto for moco_walking_tracking.py)")
    a = ap.parse_args()
    d = a.replica_dir
    out = d / "plots"
    out.mkdir(exist_ok=True)
    comp: dict = {}

    ml, mv = read_sto(d / a.solution)
    tm = mv[:, 0]
    cl, cv = read_sto(a.comak / f"{a.prefix}_states.sto")
    tc = cv[:, 0]
    keep = (tc >= tm[0] - 1e-9) & (tc <= tm[-1] + 1e-9)
    tc, cv = tc[keep], cv[keep]

    # 1. Secondary kinematics
    fig, ax = plt.subplots(3, 4, figsize=(12, 7.6), sharex=True)
    comp["secondary"] = {}
    for k, c in enumerate(SECONDARY):
        aa = ax.flat[k]
        u, s = unit(c)
        yc, ym = cv[:, coord_col(cl, c)] * s, mv[:, coord_col(ml, c)] * s
        two_lines(aa, tc, yc, tm, ym)
        st = stats(tc, yc, tm, ym)
        comp["secondary"][c] = {**st, "unit": u}
        aa.set_title(f"{c} ({u})  RMSE {st['rmse']:.2f}")
    ax.flat[-1].axis("off")
    for aa in ax[-1]:
        aa.set_xlabel("Time (s)")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "secondary_kinematics.png")
    plt.close(fig)

    # 2. Tracking error of the primary and pelvis coordinates
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    comp["tracking"] = {}
    for c in PRIMARY + PELVIS:
        u, s = unit(c)
        yc, ym = cv[:, coord_col(cl, c)] * s, mv[:, coord_col(ml, c)] * s
        e = interp(tm, ym, tc) - yc
        comp["tracking"][c] = dict(max_abs_error=float(np.abs(e).max()), unit=u)
        aa = ax[0] if u == "deg" else ax[1]
        aa.plot(tc, e, lw=1.2, label=c)
    ax[0].set_title("Rotation tracking error (Moco - COMAK)")
    ax[0].set_ylabel("deg")
    ax[1].set_title("Pelvis translation tracking error")
    ax[1].set_ylabel("mm")
    for aa in ax:
        aa.set_xlabel("Time (s)")
        aa.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "tracking_error.png")
    plt.close(fig)

    # 3. Muscle activations (largest COMAK peaks)
    al, av = read_sto(a.comak / f"{a.prefix}_activations.sto")
    ka = (av[:, 0] >= tm[0] - 1e-9) & (av[:, 0] <= tm[-1] + 1e-9)
    av = av[ka]
    names = [n.split("/")[-1] for n in al[1:]]
    ctrl = {l.split("/")[-1]: i for i, l in enumerate(ml) if l.startswith("/forceset/")
            and not l.endswith(("_reserve", "_prescribed")) and "/" not in l[len("/forceset/"):]}
    comp["activations"] = {}
    for i, n in enumerate(names):
        if n in ctrl:
            comp["activations"][n] = stats(av[:, 0], av[:, i + 1], tm, mv[:, ctrl[n]])
    top = sorted(comp["activations"], key=lambda n: -comp["activations"][n]["peak_comak"])[:16]
    fig, ax = plt.subplots(4, 4, figsize=(12, 9), sharex=True, sharey=True)
    for aa, n in zip(ax.flat, top):
        two_lines(aa, av[:, 0], av[:, names.index(n) + 1], tm, mv[:, ctrl[n]])
        aa.set_title(f"{n}  RMSE {comp['activations'][n]['rmse']:.3f}")
        aa.set_ylim(0, 1)
    for aa in ax[-1]:
        aa.set_xlabel("Time (s)")
    for aa in ax[:, 0]:
        aa.set_ylabel("Activation")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "activations.png")
    plt.close(fig)

    # 4. Contact and ligament outputs vs the original model on the COMAK frames
    ol, ov = read_sto(d / a.outputs)
    to = ov[:, 0]
    col = {l: ov[:, i] for i, l in enumerate(ol)}

    def out_col(pattern):
        for l in ol:
            if re.fullmatch(pattern, l):
                return col[l]
        return None

    sl, sv = read_sto(a.step1 / "contacts.sto")
    ks = (sv[:, 0] >= tm[0] - 1e-9) & (sv[:, 0] <= tm[-1] + 1e-9)
    sv = sv[ks]
    rows = [("force_magnitude", "contact_force_magnitude", "Contact force (N)", 1.0),
            ("mean_pressure", "mean_pressure", "Mean pressure (MPa)", 1e-6),
            ("max_pressure", "max_pressure", "Max pressure (MPa)", 1e-6),
            ("contact_area", "contact_area", "Contact area (cm²)", 1e4)]
    fig, ax = plt.subplots(4, 2, figsize=(11, 9.5), sharex=True)
    comp["contacts"] = {}
    for j, (c, cname) in enumerate((("tf_contact", "Tibiofemoral"), ("pf_contact", "Patellofemoral"))):
        comp["contacts"][c] = {}
        for r, (sq, oq, ylabel, k) in enumerate(rows):
            aa = ax[r, j]
            yc = sv[:, sl.index(f"{c}.{sq}_original")] * k
            ym = out_col(rf".*{c}\|{oq}")
            if ym is None:
                continue
            ym = ym * k
            two_lines(aa, sv[:, 0], yc, to, ym)
            comp["contacts"][c][sq] = stats(sv[:, 0], yc, to, ym)
            if r == 0:
                aa.set_title(cname)
            if j == 0:
                aa.set_ylabel(ylabel)
    for aa in ax[-1]:
        aa.set_xlabel("Time (s)")
    legend(fig, ("COMAK (Smith2018 contact)", "Moco replica (smooth mesh contact)"))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "contacts.png")
    plt.close(fig)

    ll, lv = read_sto(a.step1 / "ligaments_original.sto")
    kl = (lv[:, 0] >= tm[0] - 1e-9) & (lv[:, 0] <= tm[-1] + 1e-9)
    lv = lv[kl]
    fig, ax = plt.subplots(2, 5, figsize=(13, 5.4), sharex=True)
    comp["ligaments"] = {}
    for aa, g in zip(ax.flat, LIG_GROUPS):
        pat = re.compile(rf"^{g}\d*$")
        yc = lv[:, [i for i, n in enumerate(ll) if pat.match(n)]].sum(1)
        cols = [l for l in ol if re.fullmatch(rf".*/{g}\d*\|total_force", l)]
        if not cols:
            continue
        ym = np.sum([col[l] for l in cols], axis=0)
        two_lines(aa, lv[:, 0], yc, to, ym)
        comp["ligaments"][g] = stats(lv[:, 0], yc, to, ym)
        aa.set_title(f"{g}  RMSE {comp['ligaments'][g]['rmse']:.0f} N")
    for aa in ax[:, 0]:
        aa.set_ylabel("Force (N)")
    for aa in ax[-1]:
        aa.set_xlabel("Time (s)")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "ligaments.png")
    plt.close(fig)

    # 5. Reserves (N or N*m, optimal force 1)
    res = {l.split("/")[-2] if "|" not in l else l.split("|")[0].split("/")[-1]: col[l]
           for l in ol if l.endswith("_reserve|actuation")}
    fig, ax = plt.subplots(1, 1, figsize=(10, 3.6))
    for n, y in res.items():
        ax.plot(to, y, lw=1.0, label=n.replace("_reserve", ""))
    ax.set_title("Reserve actuators (COMAK: |reserve| < 1e-4 throughout)")
    ax.set_ylabel("N or N·m")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=7, ncol=6)
    fig.tight_layout()
    fig.savefig(out / "reserves.png")
    plt.close(fig)
    comp["reserves_max_abs"] = {n: float(np.abs(y).max()) for n, y in res.items()}

    (out / "comparison.json").write_text(json.dumps(comp, indent=2))
    print(f"Wrote plots and comparison.json to {out}")
    print("\nSecondary kinematics RMSE:")
    for c, s in comp["secondary"].items():
        print(f"  {c:12s} {s['rmse']:6.2f} {s['unit']}  (max {s['max_abs_error']:.2f} at {s['max_error_time']:.2f})")
    for c, q in comp["contacts"].items():
        if "force_magnitude" in q:
            s = q["force_magnitude"]
            print(f"{c}: |F| RMSE {s['rmse']:.0f} N, peak COMAK {s['peak_comak']:.0f} vs Moco {s['peak_moco']:.0f}")
    for g, s in comp["ligaments"].items():
        print(f"  {g:6s} RMSE {s['rmse']:6.1f} N  peak COMAK {s['peak_comak']:6.0f}  Moco {s['peak_moco']:6.0f}")


if __name__ == "__main__":
    main()
