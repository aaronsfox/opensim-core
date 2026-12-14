#!/usr/bin/env python3
"""
Quasi-statically settle the passive 6-DOF knee coordinates of an IK trajectory.

IK locks the secondary knee coordinates (knee_add/rot/tx/ty/tz) at 0. With the
smooth contact surrogate and ligaments, that pose is far from equilibrium
(secondary accelerations of 1e2-1e3 m/s^2 or rad/s^2), which makes the IK-seeded
Moco guess badly infeasible. This script does what COMAK's settling step does:
for every IK frame it holds the other coordinates at their IK values and solves
for the secondary coordinates at which the generalized forces on them vanish
(static equilibrium of ligaments, articular contact and gravity), then writes a
copy of the IK file with those columns replaced. Use it as --states-ref so the
Moco guess (and the zero-weight tracking reference) start from a settled knee.

Equilibrium residual: InverseDynamicsSolver with zero speeds and zero udot gives
the generalized force each mobility would need to hold the pose; the entries for
the secondary coordinates must be zero because they have no actuators.
Foot-ground contact spheres are disabled while settling (pelvis height is free in
Moco, so their IK-pose forces are meaningless); muscles/actuators produce no force
without controls.

Example (inside opensim_jam_moco.sif on HPC):
  python3 scripts/jam_moco/settle_knee_guess.py \\
      --model results/calib_mesh50/calibration/landing_torque_smooth_moco_calibration.osim \\
      --ik data/scherpereel_ab05/jump_1_ik.sto \\
      --bounds-json scripts/jam_moco/configs/lenhart2015_tfj_bounds.json \\
      --output data/scherpereel_ab05/jump_1_ik_settled.sto
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_COORDS = ["knee_add_r", "knee_rot_r", "knee_tx_r", "knee_ty_r", "knee_tz_r"]


def _is_rotational(coord) -> bool:
    import opensim as osim

    rot = getattr(osim.Coordinate, "Rotational", 1)
    return coord.getMotionType() == rot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quasi-statically settle secondary knee coordinates in an IK file.")
    p.add_argument("--model", required=True, type=Path, help="Moco-ready smooth model (.osim) used by the study.")
    p.add_argument("--ik", required=True, type=Path, help="IK .sto/.mot (coordinate-name columns).")
    p.add_argument("--output", required=True, type=Path, help="Settled IK .sto to write.")
    p.add_argument("--coords", nargs="+", default=DEFAULT_COORDS, help="Coordinates to settle.")
    p.add_argument("--bounds-json", type=Path, default=None, help="Optional [min, max] per settled coordinate.")
    p.add_argument("--t0", type=float, default=None, help="Optional first time to settle (others copy nearest).")
    p.add_argument("--t1", type=float, default=None, help="Optional last time to settle.")
    p.add_argument("--max-iter", type=int, default=40, help="Levenberg-Marquardt iterations per frame.")
    p.add_argument("--force-scale", type=float, default=50.0, help="Residual scale for translations (N).")
    p.add_argument("--moment-scale", type=float, default=2.0, help="Residual scale for rotations (N*m).")
    p.add_argument("--tol", type=float, default=0.1, help="Stop when max |scaled residual| < tol.")
    p.add_argument(
        "--regularization",
        type=float,
        default=1e-3,
        help="Weight pulling each frame toward the previous frame's solution (keeps flat, slack regions well posed).",
    )
    return p.parse_args()


class KneeSettler:
    def __init__(self, model_path: Path, coord_names: list[str]):
        import opensim as osim

        self.osim = osim
        osim.Logger.setLevelString("error")
        model = osim.Model(str(model_path))
        n_off = 0
        for i in range(model.getForceSet().getSize()):
            f = model.getForceSet().get(i)
            if f.getConcreteClassName() == "SmoothSphereHalfSpaceForce":
                f.set_appliesForce(False)
                n_off += 1
        self.state = model.initSystem()
        self.model = model
        self.cs = model.getCoordinateSet()
        self.coord_names = coord_names
        self.coords = [self.cs.get(n) for n in coord_names]
        self.id_solver = osim.InverseDynamicsSolver(model)
        self.nu = self.state.getNU()
        # Mobility (u) index of every settled coordinate: set its speed alone and find it in U.
        for j in range(self.cs.getSize()):
            self.cs.get(j).setSpeedValue(self.state, 0.0)
        self.u_idx: list[int] = []
        for c in self.coords:
            c.setSpeedValue(self.state, 1.0)
            u = self.state.getU()
            hits = [i for i in range(self.nu) if abs(u.get(i) - 1.0) < 1e-12]
            if len(hits) != 1:
                raise RuntimeError(f"Could not map coordinate {c.getName()} to a unique mobility index.")
            self.u_idx.append(hits[0])
            c.setSpeedValue(self.state, 0.0)
        self.udot_zero = osim.Vector(self.nu, 0.0)
        print(f"Disabled {n_off} foot-ground contact sphere force(s) while settling.", flush=True)

    def set_pose(self, values: dict[str, float]) -> None:
        for name, v in values.items():
            if self.cs.contains(name):
                self.cs.get(name).setValue(self.state, float(v), False)
        for j in range(self.cs.getSize()):
            self.cs.get(j).setSpeedValue(self.state, 0.0)

    def residual(self, x: np.ndarray) -> np.ndarray:
        for c, v in zip(self.coords, x):
            c.setValue(self.state, float(v), False)
        self.model.realizeVelocity(self.state)
        tau = self.id_solver.solve(self.state, self.udot_zero)
        return np.array([tau.get(i) for i in self.u_idx], dtype=np.float64)


def _solve_frame(
    settler: KneeSettler,
    x0: np.ndarray,
    x_prev: np.ndarray,
    sx: np.ndarray,
    sr: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, float, int]:
    """Bounded Levenberg-Marquardt on scaled variables z = x / sx."""
    reg = math.sqrt(max(args.regularization, 0.0))

    def f(z: np.ndarray) -> np.ndarray:
        r = settler.residual(z * sx) / sr
        if reg > 0.0:
            r = np.concatenate([r, reg * (z - x_prev / sx)])
        return r

    z_lo, z_hi = lo / sx, hi / sx
    z = np.clip(x0 / sx, z_lo, z_hi)
    r = f(z)
    cost = float(r @ r)
    lam = 1e-2
    n = len(z)
    it = 0
    for it in range(1, args.max_iter + 1):
        if np.max(np.abs(r[:n])) < args.tol:
            break
        h = 1e-3
        J = np.empty((len(r), n))
        for k in range(n):
            dz = np.zeros(n)
            dz[k] = h
            J[:, k] = (f(z + dz) - r) / h

        # Flat directions (out of contact, ligaments slack: only gravity acts) give no
        # gradient. Walk such a coordinate the way the unbalanced load pushes it
        # (opposite to the holding force) until its residual starts to change.
        walked = False
        for k in range(n):
            if abs(r[k]) > args.tol and np.max(np.abs(J[:n, k])) < 1e-6:
                for step in (0.5, 1.0, 2.0, 4.0, 8.0):
                    z_try = z.copy()
                    z_try[k] = np.clip(z[k] - np.sign(r[k]) * step, z_lo[k], z_hi[k])
                    if z_try[k] == z[k]:
                        break
                    r_try = f(z_try)
                    if abs(r_try[k] - r[k]) > 1e-6:
                        z, r, cost = z_try, r_try, float(r_try @ r_try)
                        walked = True
                        break
        if walked:
            continue

        A = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(8):
            try:
                step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            z_new = np.clip(z + step, z_lo, z_hi)
            r_new = f(z_new)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                z, r, cost = z_new, r_new, c_new
                lam = max(lam / 3.0, 1e-7)
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
    return z * sx, float(np.max(np.abs(r[:n]))), it


def main() -> None:
    args = parse_args()
    import opensim as osim

    table = osim.TimeSeriesTable(str(args.ik))
    labels = list(table.getColumnLabels())
    times = np.array(list(table.getIndependentColumn()), dtype=np.float64)
    in_deg = table.hasTableMetaDataKey("inDegrees") and (
        str(table.getTableMetaDataString("inDegrees")).strip().lower() == "yes"
    )
    data = np.array(
        [[table.getRowAtIndex(r)[c] for c in range(len(labels))] for r in range(table.getNumRows())],
        dtype=np.float64,
    )

    settler = KneeSettler(args.model, args.coords)
    rot = np.array([_is_rotational(c) for c in settler.coords])
    sx = np.where(rot, math.radians(1.0), 1e-3)  # 1 deg / 1 mm
    sr = np.where(rot, args.moment_scale, args.force_scale)

    bounds = json.loads(args.bounds_json.read_text(encoding="utf-8")) if args.bounds_json else {}
    lo = np.array([bounds.get(n, [-np.inf, np.inf])[0] for n in args.coords], dtype=np.float64)
    hi = np.array([bounds.get(n, [-np.inf, np.inf])[1] for n in args.coords], dtype=np.float64)
    lo = np.where(np.isfinite(lo), lo, np.where(rot, -0.5, -0.03))
    hi = np.where(np.isfinite(hi), hi, np.where(rot, 0.5, 0.03))

    # Model coordinates present in the IK file (values converted to model units).
    col_of = {name: labels.index(name) for name in labels}
    model_coords = [settler.cs.get(j) for j in range(settler.cs.getSize())]
    present = [c for c in model_coords if c.getName() in col_of]

    def row_values(r: int) -> dict[str, float]:
        out = {}
        for c in present:
            v = data[r, col_of[c.getName()]]
            if in_deg and _is_rotational(c):
                v = math.radians(v)
            out[c.getName()] = v
        return out

    t_lo = args.t0 if args.t0 is not None else -np.inf
    t_hi = args.t1 if args.t1 is not None else np.inf
    rows = [r for r in range(len(times)) if t_lo - 1e-9 <= times[r] <= t_hi + 1e-9]
    if not rows:
        raise ValueError("No IK rows in the requested time range.")

    settled = np.zeros((len(times), len(args.coords)))
    x_prev = np.zeros(len(args.coords))
    worst = 0.0
    print(
        f"Settling {args.coords} over {len(rows)} frame(s) "
        f"[{times[rows[0]]:.4f}, {times[rows[-1]]:.4f}] s...",
        flush=True,
    )
    header = "  " + "  ".join(f"{n:>11s}" for n in args.coords)
    print(f"  {'time':>8s} {'flex(deg)':>9s} {'|r0|max':>9s} {'|r|max':>8s} {'iters':>5s}{header}")
    for k, r in enumerate(rows):
        settler.set_pose(row_values(r))
        r0 = settler.residual(np.zeros(len(args.coords))) / sr
        x, rmax, iters = _solve_frame(settler, x_prev, x_prev, sx, sr, lo, hi, args)
        settled[r] = x
        x_prev = x
        worst = max(worst, rmax)
        if k % max(1, len(rows) // 20) == 0 or k == len(rows) - 1:
            flex = row_values(r).get("knee_flex_r", float("nan"))
            shown = "  ".join(
                f"{(math.degrees(v) if is_r else 1000.0 * v):+11.3f}" for v, is_r in zip(x, rot)
            )
            print(
                f"  {times[r]:8.4f} {math.degrees(flex):9.2f} {np.max(np.abs(r0)):9.2f} "
                f"{rmax:8.3f} {iters:5d}  {shown}",
                flush=True,
            )
    print("  (secondary values: rotations in deg, translations in mm; residuals scaled by "
          f"{args.force_scale:g} N / {args.moment_scale:g} N*m)")

    # Rows outside the settled window copy the nearest settled row.
    for r in range(len(times)):
        if r < rows[0]:
            settled[r] = settled[rows[0]]
        elif r > rows[-1]:
            settled[r] = settled[rows[-1]]

    out_data = data.copy()
    for j, name in enumerate(args.coords):
        vals = settled[:, j]
        if in_deg and rot[j]:
            vals = np.degrees(vals)
        if name in col_of:
            out_data[:, col_of[name]] = vals
        else:
            labels.append(name)
            col_of[name] = len(labels) - 1
            out_data = np.column_stack([out_data, vals])

    # Write the .sto as text (the RowVector setters differ between SWIG builds).
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{args.output.stem}\n")
        fh.write("version=1\n")
        fh.write(f"nRows={len(times)}\n")
        fh.write(f"nColumns={len(labels) + 1}\n")
        fh.write(f"inDegrees={'yes' if in_deg else 'no'}\n")
        fh.write("endheader\n")
        fh.write("time\t" + "\t".join(labels) + "\n")
        for r in range(len(times)):
            fh.write(f"{times[r]:.8f}\t" + "\t".join(f"{v:.10g}" for v in out_data[r]) + "\n")
    status = "OK" if worst < args.tol else "WARNING: some frames did not reach tolerance"
    print(f"Worst final scaled residual = {worst:.3f} ({status}).")
    print(f"Wrote settled IK to {args.output}")


if __name__ == "__main__":
    main()
