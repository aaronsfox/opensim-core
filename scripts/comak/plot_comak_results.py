"""Review plots for a COMAKTool run.

Reads only the files COMAKTool writes into its results directory
(``<prefix>_convergence.sto``, ``_values.sto``, ``_activations.sto``,
``_force.sto``) plus, when it can find it, the COMAK-IK motion the run was
driven by, and writes one PNG per figure and a combined PDF into
``<results_dir>/plots``:

  convergence          iterations and max udot error per frame
  kinematics_primary   prescribed/primary coordinates (COMAK vs COMAK-IK)
  kinematics_tf        tibiofemoral secondaries (COMAK vs COMAK-IK passive path)
  kinematics_pf        patellofemoral secondaries (COMAK vs COMAK-IK passive path)
  activations          muscle activations by functional group
  muscle_forces        muscle forces by functional group (body weights)
  reserves             reserve actuator forces
  residuals            force residuals per frame (if comak_residuals.py has
                       written <prefix>_residuals.json/.sto)

Ligament and contact outputs are left to JointMechanicsTool.

Needs numpy and matplotlib only (no OpenSim), so it can run on a laptop on
results copied back from the HPC.

Example (Calisti landing, initial contact marked):
    python scripts/comak/plot_comak_results.py \
        projects/calisti2025_landing/results/sub14/s14_SLH_f_r_t1/comak --event IC=2.255
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Categorical order (fixed, never cycled); max 4 lines per panel.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK = "#2b2b2b"
INK_2 = "#6b6b6b"
GRID = "#e6e6e6"

TF = ["knee_flex", "knee_add", "knee_rot", "knee_tx", "knee_ty", "knee_tz"]
PF = ["pf_flex", "pf_rot", "pf_tilt", "pf_tx", "pf_ty", "pf_tz"]
PRIMARY = ["hip_flex", "hip_add", "hip_rot", "knee_flex", "ankle_flex"]
LABELS = {
    "knee_flex": "Knee flexion", "knee_add": "Knee adduction", "knee_rot": "Knee internal rotation",
    "knee_tx": "Tibial anterior translation", "knee_ty": "Tibial superior translation",
    "knee_tz": "Tibial lateral translation",
    "pf_flex": "Patellar flexion", "pf_rot": "Patellar rotation", "pf_tilt": "Patellar tilt",
    "pf_tx": "Patellar anterior translation", "pf_ty": "Patellar superior translation",
    "pf_tz": "Patellar lateral translation",
    "hip_flex": "Hip flexion", "hip_add": "Hip adduction", "hip_rot": "Hip internal rotation",
    "ankle_flex": "Ankle dorsiflexion",
}
# Muscle groups (base names, side suffix added). Panels show the 4 with the
# highest peak; the panel title says how many were hidden.
GROUPS = {
    "Quadriceps": ["vasmed", "vaslat", "vasint", "recfem"],
    "Hamstrings": ["semimem", "semiten", "bflh", "bfsh"],
    "Triceps surae": ["soleus", "gasmed", "gaslat"],
    "Gluteus maximus": ["glmax1", "glmax2", "glmax3"],
    "Hip abductors": ["glmed1", "glmed2", "glmed3", "glmin1", "glmin2", "glmin3", "tfl"],
    "Hip flexors": ["iliacus", "psoas", "sart", "pect"],
    "Adductors": ["addbrev", "addlong", "addmagProx", "addmagMid", "addmagDist", "addmagIsch", "grac"],
    "Hip rotators": ["piri", "gem", "quadfem"],
    "Ankle dorsiflexors": ["tibant", "edl", "ehl", "pertert"],
    "Ankle evertors/invertors": ["perbrev", "perlong", "tibpost", "fdl", "fhl"],
}


# --------------------------------------------------------------------------- I/O
def read_table(path: Path):
    """Read an OpenSim .sto/.mot: (columns, data, in_degrees)."""
    lines = path.read_text().splitlines()
    end = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader")
    in_deg = any(l.strip().lower() == "indegrees=yes" for l in lines[:end])
    cols = lines[end + 1].split("\t")
    data = np.loadtxt(lines[end + 2:], ndmin=2)
    return [c.strip() for c in cols], data, in_deg


def short(col: str) -> str:
    """'/jointset/knee_r/knee_flex_r/value' -> 'knee_flex_r', '/forceset/x' -> 'x'."""
    parts = [p for p in col.split("/") if p]
    if parts and parts[-1] in ("value", "speed", "acc", "activation"):
        parts = parts[:-1]
    return parts[-1] if parts else col


class Table:
    def __init__(self, path: Path):
        cols, data, self.in_degrees = read_table(path)
        self.t = data[:, 0]
        self.cols = {short(c): data[:, k] for k, c in enumerate(cols) if k}

    def get(self, name):
        return self.cols.get(name)


def model_mass(settings: Path) -> float | None:
    """Total body mass from the model named in comak_settings.xml (no OpenSim)."""
    try:
        model_file = ET.parse(settings).getroot().find(".//model_file").text.strip()
        model = (settings.parent / model_file).resolve()
        root = ET.parse(model).getroot()
        return sum(float(b.findtext("mass", "0")) for b in root.iter("Body"))
    except Exception:
        return None


def find_comak_ik(results: Path, prefix: str) -> Path | None:
    for p in (results.parent / "comak_ik" / f"{prefix}_comak_ik.mot",
              *results.parent.glob("comak_ik/*_comak_ik.mot"),
              *results.glob("*comak_ik*.mot")):
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------------ figures
def style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
        "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": 150,
    })


def mark_events(ax, events, failed=None, label=False):
    """Event lines (grey dashed) and shading for frames that did not converge."""
    if failed is not None:
        for t0, t1 in failed:
            ax.axvspan(t0, t1, color="#d9d9d9", alpha=0.45, lw=0, zorder=0)
    for name, te in events:
        ax.axvline(te, color=INK_2, ls="--", lw=1, zorder=1)
        if label:
            ax.annotate(name, (te, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", va="top", fontsize=8, color=INK_2)


def failed_spans(conv: Table | None):
    if conv is None or conv.get("converged") is None:
        return []
    t, ok = conv.t, conv.get("converged") > 0.5
    half = (t[1] - t[0]) / 2 if len(t) > 1 else 0
    return [(ti - half, ti + half) for ti, o in zip(t, ok) if not o]


def fig_convergence(plt, conv: Table, events, tol, worst):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    t, ok = conv.t, conv.get("converged") > 0.5
    it, err = conv.get("iterations"), conv.get("max_udot_error")
    spans = failed_spans(conv)
    a1.plot(t, it, color=SERIES[0], marker="o", ms=3.5)
    a1.set_ylabel("Iterations")
    a1.set_title(f"COMAK convergence: {ok.sum()}/{len(ok)} frames converged")
    a2.semilogy(t, np.maximum(err, 1e-4), color=SERIES[0], marker="o", ms=3.5)
    reset = err >= worst - 1e-9
    if reset.any():
        a2.plot(t[reset], err[reset], ls="none", marker="X", ms=8, color="#ec4647",
                label="no iteration under worst case: previous frame reused")
        a2.legend(loc="upper left")
    for y, name in ((tol, "tolerance"), (worst, "worst case")):
        a2.axhline(y, color=INK_2, lw=1, ls=":")
        a2.annotate(name, (1, y), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                    textcoords="offset points", ha="right", fontsize=8, color=INK_2)
    a2.set_ylabel("Max udot error (kept iteration)")
    a2.set_xlabel("Time (s)")
    for ax in (a1, a2):
        mark_events(ax, events, spans, label=ax is a1)
    fig.text(0.01, 0.005, "Grey bands: frames that did not reach the tolerance (best iteration kept).",
             fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


def coord_series(tab: Table, name, side, from_radians):
    y = tab.get(f"{name}_{side}")
    if y is None:
        return None
    is_trans = name.split("_")[-1] in ("tx", "ty", "tz")
    if is_trans:
        return y * 1000.0
    return np.rad2deg(y) if from_radians else y


def fig_kinematics(plt, names, title, comak: Table, ik: Table | None, side, events, spans):
    n = len(names)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 3.0 * nrow), sharex=True, squeeze=False)
    for ax, name in zip(axes.flat, names):
        y = coord_series(comak, name, side, not comak.in_degrees)
        if y is None:
            ax.set_visible(False)
            continue
        is_trans = name.split("_")[-1] in ("tx", "ty", "tz")
        ax.plot(comak.t, y, color=SERIES[0], label="COMAK")
        if ik is not None:
            yi = coord_series(ik, name, side, not ik.in_degrees)
            if yi is not None:
                m = (ik.t >= comak.t[0] - 1e-9) & (ik.t <= comak.t[-1] + 1e-9)
                ax.plot(ik.t[m], yi[m], color=SERIES[1], ls="--", label="COMAK-IK")
        ax.set_title(LABELS.get(name, name))
        ax.set_ylabel("mm" if is_trans else "deg")
        mark_events(ax, events, spans)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def grouped(tab: Table, side):
    """{group: [(muscle, series), ...]} sorted by peak, plus muscles left over."""
    used, out = set(), {}
    for g, base in GROUPS.items():
        ms = [(f"{b}_{side}", tab.get(f"{b}_{side}")) for b in base]
        ms = [(n, y) for n, y in ms if y is not None]
        used.update(n for n, _ in ms)
        if ms:
            out[g] = sorted(ms, key=lambda m: -np.nanmax(np.abs(m[1])))
    other = [(n, y) for n, y in tab.cols.items()
             if n not in used and "reserve" not in n and n.endswith(f"_{side}")]
    if other:
        out["Other"] = sorted(other, key=lambda m: -np.nanmax(np.abs(m[1])))
    return out


def fig_muscles(plt, tab: Table, side, scale, ylabel, title, events, spans, ylim=None):
    groups = grouped(tab, side)
    ncol = 3
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.8 * nrow), sharex=True, squeeze=False)
    for ax, (g, ms) in zip(axes.flat, groups.items()):
        for k, (n, y) in enumerate(ms[:4]):
            ax.plot(tab.t, y * scale, color=SERIES[k], label=n[: -len(side) - 1])
        hidden = len(ms) - 4
        ax.set_title(g + (f" (top 4 of {len(ms)})" if hidden > 0 else ""))
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
        mark_events(ax, events, spans)
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def fig_reserves(plt, force: Table, events, spans):
    res = sorted(((n, y) for n, y in force.cols.items() if "reserve" in n),
                 key=lambda m: -np.nanmax(np.abs(m[1])))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    peak = max((np.nanmax(np.abs(y)) for _, y in res), default=0.0)
    for k, (n, y) in enumerate(res[:4]):
        ax.plot(force.t, y, color=SERIES[k], label=n.replace("_reserve", ""))
    ax.set_title(f"Reserve actuators: largest 4 of {len(res)}, peak |value| {peak:.3g} "
                 "(N·m rotations, N translations)")
    ax.set_ylabel("Generalised force")
    ax.set_xlabel("Time (s)")
    if res:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    mark_events(ax, events, spans, label=True)
    fig.tight_layout()
    return fig


def fig_residuals(plt, res_json: Path, res_sto: Path, primary_names, side, events, spans):
    import json
    summ = json.loads(res_json.read_text())
    fr = summ["frames"]
    t = np.array([f["time"] for f in fr])
    pct = np.array([f["pct"] for f in fr])
    reset = np.array([f.get("max_udot_error", 0) >= 49.99 for f in fr])
    tab = Table(res_sto)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    a1.semilogy(t, np.maximum(pct, 1e-3), color=SERIES[0], marker="o", ms=3.5)
    if reset.any():
        a1.plot(t[reset], np.maximum(pct[reset], 1e-3), ls="none", marker="X", ms=8,
                color="#ec4647", label="reset to previous frame")
        a1.legend(loc="upper left")
    a1.axhline(summ["flag_pct"], color=INK_2, lw=1, ls=":")
    a1.annotate(f"flag {summ['flag_pct']:g}%", (1, summ["flag_pct"]), xycoords=("axes fraction", "data"),
                xytext=(-2, 2), textcoords="offset points", ha="right", fontsize=8, color=INK_2)
    a1.set_ylabel("Worst secondary residual\n(% of structure load)")
    a1.set_title(f"Equilibrium residuals: {len(summ['flagged_times'])}/{len(fr)} frames above "
                 f"{summ['flag_pct']:g}%")
    for k, n in enumerate(primary_names[:4]):
        y = tab.get(f"{n}_{side}_residual")
        if y is not None:
            a2.plot(tab.t, y, color=SERIES[k], label=n)
    a2.set_ylabel("Primary residual (N·m)")
    a2.set_xlabel("Time (s)")
    a2.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in (a1, a2):
        mark_events(ax, events, spans, label=ax is a1)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- main
def plot_comak_results(results_dir, prefix=None, comak_ik=None, events=(), side="r",
                       mass=None, out_dir=None, tol=1.0, worst=50.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    results = Path(results_dir)
    if prefix is None:
        conv_files = sorted(results.glob("*_convergence.sto"))
        if not conv_files:
            raise SystemExit(f"No *_convergence.sto in {results}")
        prefix = conv_files[0].name[: -len("_convergence.sto")]
    f = lambda kind: results / f"{prefix}_{kind}.sto"
    settings = results / "comak_settings.xml"
    if settings.exists():
        root = ET.parse(settings).getroot()
        tol = float(root.findtext(".//udot_tolerance", tol))
        worst = float(root.findtext(".//udot_worse_case_tolerance", worst))
        if mass is None:
            mass = model_mass(settings)
    out = Path(out_dir) if out_dir else results / "plots"
    out.mkdir(parents=True, exist_ok=True)

    conv = Table(f("convergence")) if f("convergence").exists() else None
    values = Table(f("values"))
    acts = Table(f("activations")) if f("activations").exists() else None
    force = Table(f("force")) if f("force").exists() else None
    ik_path = Path(comak_ik) if comak_ik else find_comak_ik(results, prefix)
    ik = Table(ik_path) if ik_path and ik_path.exists() else None
    spans = failed_spans(conv)
    events = list(events)

    style(plt)
    figs = []
    if conv is not None:
        figs.append(("convergence", fig_convergence(plt, conv, events, tol, worst)))
    figs.append(("kinematics_primary", fig_kinematics(
        plt, PRIMARY, "Primary coordinates", values, ik, side, events, spans)))
    figs.append(("kinematics_tf", fig_kinematics(
        plt, TF, "Tibiofemoral kinematics (COMAK-IK = passive sweep path)", values, ik, side, events, spans)))
    figs.append(("kinematics_pf", fig_kinematics(
        plt, PF, "Patellofemoral kinematics (COMAK-IK = passive sweep path)", values, ik, side, events, spans)))
    if acts is not None:
        figs.append(("activations", fig_muscles(
            plt, acts, side, 1.0, "Activation", "Muscle activations", events, spans, ylim=(0, 1.02))))
    if force is not None:
        bw = mass * 9.81 if mass else None
        figs.append(("muscle_forces", fig_muscles(
            plt, force, side, 1.0 / bw if bw else 1.0, "Force (BW)" if bw else "Force (N)",
            "Muscle forces" + (f" (BW = {bw:.0f} N)" if bw else ""), events, spans)))
        figs.append(("reserves", fig_reserves(plt, force, events, spans)))
    if f("residuals").exists() and (results / f"{prefix}_residuals.json").exists():
        figs.append(("residuals", fig_residuals(
            plt, results / f"{prefix}_residuals.json", f("residuals"),
            ["hip_flex", "knee_flex", "ankle_flex", "hip_add"], side, events, spans)))

    pdf_path = out / f"{prefix}_comak_review.pdf"
    with PdfPages(pdf_path) as pdf:
        for name, fig in figs:
            fig.savefig(out / f"{prefix}_{name}.png")
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote {len(figs)} figures to {out} ({pdf_path.name})"
          + ("" if ik is not None else "; COMAK-IK motion not found, no overlay"))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", help="COMAKTool results directory")
    p.add_argument("--prefix", help="results prefix (default: from *_convergence.sto)")
    p.add_argument("--comak-ik", help="COMAK-IK .mot to overlay (default: ../comak_ik/<prefix>_comak_ik.mot)")
    p.add_argument("--event", action="append", default=[], metavar="NAME=TIME",
                   help="vertical event line, e.g. IC=2.255 (repeatable)")
    p.add_argument("--side", default="r", help="side of the COMAK knee (default r)")
    p.add_argument("--mass", type=float, help="body mass (kg) for BW scaling (default: from the model)")
    p.add_argument("--out", help="output folder (default: <results_dir>/plots)")
    a = p.parse_args(argv)
    events = []
    for e in a.event:
        name, _, t = e.partition("=")
        events.append((name, float(t)))
    plot_comak_results(a.results_dir, a.prefix, a.comak_ik, events, a.side, a.mass, a.out)


if __name__ == "__main__":
    main()
