#!/usr/bin/env python3
"""
Parallel 6-DOF articular contact sampler for OpenSim-JAM + Moco surrogate training.

Evaluates `Smith2018ArticularContactForce` across physiological 6-DOF relative
joint poses (from Latin-Hypercube bounds and/or perturbations around an existing
kinematics `.sto`/`.mot` trajectory) and saves a compressed `.npz` dataset
matching the exact input/output conventions of
`SmoothSurrogateArticularContactForce`:

  Inputs X (N, 6):
      [tx, ty, tz, rx, ry, rz]
      Relative pose of `casting_frame` expressed in `target_frame` using
      `casting_frame.findTransformBetween(state, target_frame)` and
      `convertRotationToBodyFixedXYZ()`.

  Outputs Y (N, 9):
      [Fx, Fy, Fz, Mx, My, Mz, mean_pressure, smooth_max_pressure, contact_area]
      where (F, M) is the net contact wrench that `computeForce()` actually applies
      TO the target mesh body, about the target mesh-frame origin, expressed in
      that frame (`calcTargetAppliedContactForce/Moment`), i.e. exactly what
      `SmoothSurrogateArticularContactForce::computeForce` applies to `target_frame`.

Force-targeted sampling:
  Independent box sampling puts most poses deep in cartilage interpenetration
  (tens of kN) or out of contact. With `--target-force-coord` each pose is moved
  along a search line (Illinois root find, ~5 contact evaluations per pose) until
  |F| matches a target drawn as F_max * u**gamma, and a fraction of poses are
  placed just out of contact, so the dataset covers the physiological range.
    Axis mode   (TFJ): --target-force-coord knee_ty_r
    Radial mode (PFJ): --target-force-coord pf_tx_r pf_ty_r --radial-center CX CY
                       (rays from the centre of the arc the patella rides on; the
                       angle replaces the sampled pf_tx/pf_ty, the radius is searched)

Example (inside opensim_jam_moco.sif on HPC):
  python3 scripts/jam_moco/sample_articular_contact.py \\
      --model knee_6dof_jam.osim \\
      --contact-force /forceset/tf_contact \\
      --coords knee_tx knee_ty knee_tz knee_adduction knee_rotation knee_flexion \\
      --bounds-json tfj_bounds.json \\
      --num-samples 20000 \\
      --workers 16 \\
      --output tfj_samples.npz
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

# Worker globals (initialized once per process)
_WORKER_STATE: dict[str, Any] = {}


def _latin_hypercube(n_samples: int, low: np.ndarray, high: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stratified Latin Hypercube samples in [low, high]."""
    dim = len(low)
    samples = np.empty((n_samples, dim), dtype=np.float64)
    for d in range(dim):
        perm = rng.permutation(n_samples)
        u = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / n_samples
        samples[:, d] = low[d] + u * (high[d] - low[d])
    return samples


def _load_trajectory_anchors(
    sto_path: Path, coord_names: list[str], n_samples: int, jitter_std: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample joint coordinates by perturbing poses from an OpenSim .sto/.mot file."""
    import opensim as osim

    table = osim.TimeSeriesTable(str(sto_path))
    labels = list(table.getColumnLabels())
    in_degrees = table.hasTableMetaDataKey("inDegrees") and (
        str(table.getTableMetaDataString("inDegrees")).strip().lower() == "yes"
    )

    col_indices: list[int] = []
    for name in coord_names:
        matched = None
        for idx, lbl in enumerate(labels):
            if lbl == name or lbl.endswith(f"/{name}/value") or lbl.endswith(f"/{name}"):
                matched = idx
                break
        if matched is None:
            raise ValueError(f"Coordinate '{name}' not found in trajectory file {sto_path}")
        col_indices.append(matched)

    n_rows = table.getNumRows()
    traj = np.empty((n_rows, len(coord_names)), dtype=np.float64)
    for r in range(n_rows):
        row = table.getRowAtIndex(r)
        for c_i, col in enumerate(col_indices):
            traj[r, c_i] = row[col]

    # Convert rotational columns from degrees to radians if needed
    # (heuristic: any coordinate whose range exceeds 0.5 and isn't a translation *_t* or *_x/y/z)
    if in_degrees:
        for c_i, name in enumerate(coord_names):
            lname = name.lower()
            is_trans = any(tok in lname for tok in ("_tx", "_ty", "_tz", "trans", "shift"))
            if not is_trans:
                traj[:, c_i] = np.deg2rad(traj[:, c_i])

    pick = rng.integers(0, n_rows, size=n_samples)
    base = traj[pick]
    noise = rng.normal(0.0, jitter_std, size=base.shape)
    return base + noise


def _vec3(v) -> np.ndarray:
    return np.array([v.get(0), v.get(1), v.get(2)], dtype=np.float64)


def target_applied_wrench(contact, state) -> tuple[np.ndarray, np.ndarray]:
    """(F_T, M_T): wrench applied by computeForce() to the target mesh body, about the
    target mesh-frame origin, expressed in the target mesh frame. Requires >= Position."""
    return (
        _vec3(contact.calcTargetAppliedContactForce(state)),
        _vec3(contact.calcTargetAppliedContactMoment(state)),
    )


def target_wrench_from_stats(contact, state, casting_frame, target_frame) -> tuple[np.ndarray, np.ndarray]:
    """(F_T, M_T) rebuilt from the casting_total_contact_* outputs via Newton's 3rd law.
    Only used as a convention cross-check against target_applied_wrench()."""
    X_TC = casting_frame.findTransformBetween(state, target_frame)
    rot = X_TC.R()
    R_TC = np.array([[rot.get(r, c) for c in range(3)] for r in range(3)], dtype=np.float64)
    p_TC = _vec3(X_TC.p())
    F_C = _vec3(contact.getCastingTotalContactForce(state))
    M_C = _vec3(contact.getCastingTotalContactMoment(state))
    F_T = -(R_TC @ F_C)
    M_T = -(R_TC @ M_C) + np.cross(p_TC, F_T)
    return F_T, M_T


def report_mesh_scale_factors(model) -> None:
    """Print each Smith2018ContactMesh's scale_factors (all 1.0 on a scaled model is suspicious)."""
    import opensim as osim

    cg_set = model.getContactGeometrySet()
    for i in range(cg_set.getSize()):
        mesh = osim.Smith2018ContactMesh.safeDownCast(cg_set.get(i))
        if mesh is None:
            continue
        sf = mesh.get_scale_factors()
        vals = [float(sf.get(k)) for k in range(3)]
        flag = "  <-- unscaled?" if all(abs(v - 1.0) < 1e-12 for v in vals) else ""
        print(f"  mesh '{mesh.getName()}' scale_factors = {vals}{flag}", flush=True)


def _init_worker(
    model_path: str,
    contact_force_path: str,
    coord_names: list[str],
    search_cfg: dict[str, Any] | None = None,
) -> None:
    import opensim as osim

    osim.Logger.setLevelString("error")
    model = osim.Model(model_path)

    # Disable all forces except the target contact force so realizeDynamics() does not
    # waste time evaluating 80+ muscles, 76 ligaments, or unrelated contact meshes.
    target_name = contact_force_path.rstrip("/").split("/")[-1]
    force_set = model.updForceSet()
    for i in range(force_set.getSize()):
        f = force_set.get(i)
        if f.getName() != target_name:
            f.set_appliesForce(False)

    state = model.initSystem()

    force_comp = model.getComponent(contact_force_path)
    contact = osim.Smith2018ArticularContactForce.safeDownCast(force_comp)
    if contact is None:
        raise RuntimeError(
            f"Component '{contact_force_path}' is not a Smith2018ArticularContactForce."
        )

    target_mesh = osim.Smith2018ContactMesh.safeDownCast(
        contact.getSocket("target_mesh").getConnecteeAsObject()
    )
    casting_mesh = osim.Smith2018ContactMesh.safeDownCast(
        contact.getSocket("casting_mesh").getConnecteeAsObject()
    )

    coords = [model.getCoordinateSet().get(c) for c in coord_names]

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "model": model,
            "state": state,
            "contact": contact,
            "target_frame": target_mesh.getMeshFrame(),
            "casting_frame": casting_mesh.getMeshFrame(),
            "coords": coords,
        }
    )
    if search_cfg is not None:
        _WORKER_STATE.update(
            {
                "search_rtol": float(search_cfg["rtol"]),
                "search_max_iter": int(search_cfg["max_iter"]),
            }
        )


def _eval_pose(q_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Set one coordinate row, realize, and return (x[6], y[9], diag[2])."""
    model = _WORKER_STATE["model"]
    state = _WORKER_STATE["state"]
    contact = _WORKER_STATE["contact"]
    target_frame = _WORKER_STATE["target_frame"]
    casting_frame = _WORKER_STATE["casting_frame"]
    coords = _WORKER_STATE["coords"]

    for c_i, coord in enumerate(coords):
        coord.setValue(state, float(q_row[c_i]), False)
    model.realizeDynamics(state)

    # Exact relative pose X_TC matching SmoothSurrogateArticularContactForce.cpp
    X_TC = casting_frame.findTransformBetween(state, target_frame)
    p = X_TC.p()
    eul = X_TC.R().convertRotationToBodyFixedXYZ()
    x = np.array(
        [p.get(0), p.get(1), p.get(2), eul.get(0), eul.get(1), eul.get(2)], dtype=np.float64
    )

    # Ground truth: the wrench computeForce() actually applies to the target
    # body, about the target mesh-frame origin, expressed in the target mesh frame
    # (exactly what SmoothSurrogateArticularContactForce applies to target_frame).
    F_T, M_T = target_applied_wrench(contact, state)
    y = np.empty(9, dtype=np.float64)
    y[0:3] = F_T
    y[3:6] = M_T
    y[6] = float(contact.getCastingTotalMeanPressure(state))
    y[7] = float(contact.getCastingTotalSmoothMaxPressure(state))
    y[8] = float(contact.getCastingTotalContactArea(state))
    diag = np.array(
        [
            float(contact.getCastingTotalMaxPressure(state)),
            float(contact.getCastingNumContactingTriangles(state)),
        ],
        dtype=np.float64,
    )
    return x, y, diag


def _force_mag(y: np.ndarray) -> float:
    return float(np.linalg.norm(y[0:3]))


# Root finding works on |F|**_FORCE_POWER: elastic-foundation contact force grows roughly
# as penetration**(1.2-2), so this transform is close to linear in the search coordinate
# once in contact (and stays finite on the zero-force plateau).
_FORCE_POWER = 0.6


def _h(force: float, seek: float) -> float:
    return force ** _FORCE_POWER - seek ** _FORCE_POWER


def _search_target_force(
    q0: np.ndarray, v: np.ndarray, s_lo: float, s_hi: float, target: float, gap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """Move the pose along the line q(s) = q0 + s*v, s in [s_lo, s_hi], until |F| ~= target.

    Axis mode: v is a unit vector on one coordinate and q0 has that coordinate zeroed,
    so s is the coordinate value. Radial mode: v points from an arc centre in two
    translation coordinates and s is the radius.

    target >= 0: Illinois (regula falsi) root find on |F|**p - target**p
                 between the shallow and deep ends of the line.
    target <  0: no-contact sample: find contact onset (|F| ~ a few N), then step
                 `gap` further toward the shallow end.

    Returns (q_final, x, y, diag, n_evals, hit) where `hit` says the target was reached
    within tolerance (for no-contact samples: that the pose ended out of contact).
    """
    rtol = _WORKER_STATE["search_rtol"]
    max_iter = _WORKER_STATE["search_max_iter"]

    evals = 0
    cands: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    s_of: list[float] = []

    def evaluate(sv: float) -> float:
        nonlocal evals
        q = q0 + sv * v
        x, y, d = _eval_pose(q)
        evals += 1
        cands.append((q, x, y, d))
        s_of.append(sv)
        return _force_mag(y)

    f_lo = evaluate(s_lo)
    f_hi = evaluate(s_hi)
    if max(f_lo, f_hi) <= 0.0:
        # This pose never contacts anywhere along the line: keep the first-end
        # evaluation as a genuine no-contact sample.
        q, x, y, d = cands[0]
        return q, x, y, d, evals, target < 0.0

    # Deep end = end with the larger contact force.
    if f_hi >= f_lo:
        s, f_s, dp, f_d = s_lo, f_lo, s_hi, f_hi
        i_s, i_d = 0, 1
    else:
        s, f_s, dp, f_d = s_hi, f_hi, s_lo, f_lo
        i_s, i_d = 1, 0
    shallow_end = s

    seek = target if target >= 0.0 else 5.0
    tol = rtol * seek + 2.0
    if f_s >= seek:
        q, x, y, d = cands[i_s]
        return q, x, y, d, evals, abs(f_s - seek) <= tol and target >= 0.0
    if f_d <= seek:
        q, x, y, d = cands[i_d]
        return q, x, y, d, evals, abs(f_d - seek) <= tol and target >= 0.0

    h_s = _h(f_s, seek)  # < 0
    h_d = _h(f_d, seek)  # > 0
    best_i = i_s if abs(h_s) < abs(h_d) else i_d
    best_h = min(abs(h_s), abs(h_d))
    side = 0
    for _ in range(max_iter):
        t = s - h_s * (dp - s) / (h_d - h_s)
        # Keep the new point strictly inside the bracket.
        a, b = min(s, dp), max(s, dp)
        t = min(max(t, a + 0.02 * (b - a)), b - 0.02 * (b - a))
        f_t = evaluate(t)
        h_t = _h(f_t, seek)
        if abs(h_t) < best_h:
            best_h, best_i = abs(h_t), len(cands) - 1
        if abs(f_t - seek) <= tol or abs(dp - s) < 1e-7:
            break
        if h_t < 0.0:
            s, h_s = t, h_t
            if side == -1:
                h_d *= 0.5  # Illinois modification
            side = -1
        else:
            dp, h_d = t, h_t
            if side == 1:
                h_s *= 0.5
            side = 1

    q, x, y, d = cands[best_i]
    if target >= 0.0:
        return q, x, y, d, evals, abs(_force_mag(y) - target) <= rtol * target + 2.0

    # No-contact sample: step from onset further toward the shallow end, then re-evaluate.
    s_best = s_of[best_i]
    direction = 1.0 if shallow_end > s_best else -1.0
    sv = float(np.clip(s_best + direction * gap, min(s_lo, s_hi), max(s_lo, s_hi)))
    f_nc = evaluate(sv)
    q, x, y, d = cands[-1]
    return q, x, y, d, evals, f_nc <= 0.0


def _eval_batch(
    batch: np.ndarray | tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a chunk of coordinate rows.

    `batch` is either a coordinate array (plain mode) or the tuple
    (coords, targets, gaps, line_q0, line_v, s_lo, s_hi) for force-targeted mode, where
    targets are NaN (plain eval of `coords`), >= 0 (target |F| in N) or < 0 (no-contact
    sample), and the line arrays define each pose's search line (see _search_target_force).

    Returns (X_pose, Y_targets, diag, Q_final, n_evals, hit).
    """
    if isinstance(batch, tuple):
        coord_batch, targets, gaps, line_q0, line_v, s_lo, s_hi = batch
    else:
        coord_batch = batch
        targets = np.full(coord_batch.shape[0], np.nan)
        gaps = line_q0 = line_v = s_lo = s_hi = None

    n = coord_batch.shape[0]
    X = np.empty((n, 6), dtype=np.float64)
    Y = np.empty((n, 9), dtype=np.float64)
    diag = np.empty((n, 2), dtype=np.float64)  # [max_pressure, num_contacting_tris]
    Q = np.array(coord_batch, dtype=np.float64, copy=True)
    n_evals = np.ones(n, dtype=np.int64)
    hit = np.ones(n, dtype=bool)

    for row_idx in range(n):
        q_row = np.asarray(coord_batch[row_idx], dtype=np.float64)
        tgt = float(targets[row_idx])
        if np.isnan(tgt) or "search_rtol" not in _WORKER_STATE:
            X[row_idx], Y[row_idx], diag[row_idx] = _eval_pose(q_row)
            continue
        q, x, y, d, ne, ok = _search_target_force(
            np.asarray(line_q0[row_idx], dtype=np.float64),
            np.asarray(line_v[row_idx], dtype=np.float64),
            float(s_lo[row_idx]),
            float(s_hi[row_idx]),
            tgt,
            float(gaps[row_idx]),
        )
        Q[row_idx], X[row_idx], Y[row_idx], diag[row_idx] = q, x, y, d
        n_evals[row_idx] = ne
        hit[row_idx] = ok

    return X, Y, diag, Q, n_evals, hit


def _smoke_check_conventions(coord_rows: np.ndarray) -> None:
    """Print mesh scale factors and the worst mismatch between the applied wrench and the
    wrench rebuilt from the contact-stat outputs (should be ~0 after the moment-sign fix)."""
    model = _WORKER_STATE["model"]
    state = _WORKER_STATE["state"]
    contact = _WORKER_STATE["contact"]
    coords = _WORKER_STATE["coords"]
    report_mesh_scale_factors(model)
    worst_f = 0.0
    worst_m = 0.0
    for q_row in coord_rows:
        for c_i, coord in enumerate(coords):
            coord.setValue(state, float(q_row[c_i]), False)
        model.realizeDynamics(state)
        F_a, M_a = target_applied_wrench(contact, state)
        F_s, M_s = target_wrench_from_stats(
            contact, state, _WORKER_STATE["casting_frame"], _WORKER_STATE["target_frame"]
        )
        worst_f = max(worst_f, float(np.linalg.norm(F_a - F_s)))
        worst_m = max(worst_m, float(np.linalg.norm(M_a - M_s)))
    print(
        f"  Convention check over {len(coord_rows)} poses: max |F_applied - F_stats| = {worst_f:.3g} N, "
        f"max |M_applied - M_stats| = {worst_m:.3g} N*m",
        flush=True,
    )


def _build_search_lines(
    all_coords: np.ndarray,
    coord_names: list[str],
    search_coords: list[str],
    bounds_map: dict[str, list[float]],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Per-pose search lines q(s) = q0 + s*v for force-targeted sampling.

    Returns (q0, v, s_lo, s_hi, valid, description). Rows with an empty line
    (radial ray that leaves the bounds box before R_LO) have valid = False.
    """
    for c in search_coords:
        if c not in coord_names:
            raise ValueError(f"--target-force-coord '{c}' is not in --coords.")
    n = len(all_coords)
    q0 = np.array(all_coords, dtype=np.float64, copy=True)
    v = np.zeros_like(q0)

    if len(search_coords) == 1:
        if args.radial_center is not None:
            raise ValueError("--radial-center needs two --target-force-coord coordinates.")
        c = search_coords[0]
        k = coord_names.index(c)
        lo, hi = float(bounds_map[c][0]), float(bounds_map[c][1])
        q0[:, k] = 0.0
        v[:, k] = 1.0
        return (
            q0, v, np.full(n, lo), np.full(n, hi), np.ones(n, dtype=bool),
            f"axis '{c}' in [{lo:g}, {hi:g}]",
        )

    if len(search_coords) != 2 or args.radial_center is None:
        raise ValueError(
            "Radial force-targeted sampling needs exactly two --target-force-coord "
            "coordinates and --radial-center."
        )
    c1, c2 = search_coords
    k1, k2 = coord_names.index(c1), coord_names.index(c2)
    cx, cy = args.radial_center
    a_lo, a_hi = np.deg2rad(args.radial_angle_range[0]), np.deg2rad(args.radial_angle_range[1])
    # Stratified angles so the arc is covered evenly.
    phi = a_lo + (rng.permutation(n) + rng.uniform(size=n)) / n * (a_hi - a_lo)
    d1, d2 = np.cos(phi), np.sin(phi)
    q0[:, k1] = cx
    q0[:, k2] = cy
    v[:, k1] = d1
    v[:, k2] = d2

    r_lo, r_hi = args.radial_radius_range
    s_lo = np.full(n, float(r_lo))
    s_hi = np.full(n, float(r_hi))
    # Clip the ray to the bounds box of both coordinates (Moco cannot leave it either).
    for k, c, cen, d in ((k1, c1, cx, d1), (k2, c2, cy, d2)):
        lo, hi = float(bounds_map[c][0]), float(bounds_map[c][1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t_a = (lo - cen) / d
            t_b = (hi - cen) / d
        t_min = np.where(np.abs(d) > 1e-12, np.minimum(t_a, t_b), -np.inf)
        t_max = np.where(np.abs(d) > 1e-12, np.maximum(t_a, t_b), np.inf)
        inside = (np.abs(d) > 1e-12) | ((cen >= lo) & (cen <= hi))
        s_lo = np.maximum(s_lo, t_min)
        s_hi = np.minimum(s_hi, t_max)
        s_hi = np.where(inside, s_hi, -np.inf)
    valid = s_hi > s_lo + 1e-6
    desc = (
        f"radial in ({c1}, {c2}) about ({cx:g}, {cy:g}), angles "
        f"[{args.radial_angle_range[0]:g}, {args.radial_angle_range[1]:g}] deg, "
        f"radius [{r_lo:g}, {r_hi:g}] m"
    )
    return q0, v, s_lo, s_hi, valid, desc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample 6-DOF articular contact poses using Smith2018ArticularContactForce."
    )
    parser.add_argument("--model", required=True, type=Path, help="Path to OpenSim .osim model.")
    parser.add_argument(
        "--contact-force",
        required=True,
        help="Component path of Smith2018ArticularContactForce (e.g., /forceset/tf_contact).",
    )
    parser.add_argument(
        "--coords",
        required=True,
        nargs="+",
        help="Coordinate names to vary during sampling (typically the 6 knee DOFs).",
    )
    parser.add_argument(
        "--bounds-json",
        type=Path,
        default=None,
        help='JSON mapping coordinate name -> [min, max] (radians for rotations, meters for translations).',
    )
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=None,
        help="Optional .sto/.mot kinematics file to sample around (can be combined with --bounds-json).",
    )
    parser.add_argument(
        "--jitter-std",
        type=float,
        nargs="+",
        default=None,
        help="Per-coordinate Gaussian perturbation std when sampling around --trajectory.",
    )
    parser.add_argument("--num-samples", type=int, default=10000, help="Total number of poses to evaluate.")
    parser.add_argument(
        "--trajectory-fraction",
        type=float,
        default=0.7,
        help="Fraction of samples drawn around --trajectory when both --trajectory and --bounds-json are given.",
    )
    parser.add_argument(
        "--target-force-coord",
        nargs="+",
        default=None,
        help=(
            "Force-targeted sampling. One coordinate (axis mode, e.g. knee_ty_r): it is "
            "searched within its --bounds-json range. Two translation coordinates with "
            "--radial-center (radial mode, e.g. pf_tx_r pf_ty_r): the pose is moved along a "
            "ray from the centre at a sampled angle. Omit for plain sampling."
        ),
    )
    parser.add_argument(
        "--radial-center",
        type=float,
        nargs=2,
        default=None,
        metavar=("C1", "C2"),
        help="Radial mode: arc centre in the two --target-force-coord coordinates (m).",
    )
    parser.add_argument(
        "--radial-angle-range",
        type=float,
        nargs=2,
        default=[-105.0, 30.0],
        metavar=("DEG_LO", "DEG_HI"),
        help="Radial mode: ray angles atan2(d2, d1) sampled uniformly in this range, degrees (default -105 30).",
    )
    parser.add_argument(
        "--radial-radius-range",
        type=float,
        nargs=2,
        default=[0.012, 0.050],
        metavar=("R_LO", "R_HI"),
        help="Radial mode: search bracket along the ray (m), also clipped to --bounds-json (default 0.012 0.050).",
    )
    parser.add_argument(
        "--target-force-max",
        type=float,
        default=10000.0,
        help="Upper end of the target |F| distribution in N (default 10000).",
    )
    parser.add_argument(
        "--target-force-gamma",
        type=float,
        default=1.5,
        help="Targets are F_max * u**gamma, u ~ U(0,1); gamma > 1 puts more samples at low force (default 1.5).",
    )
    parser.add_argument(
        "--no-contact-fraction",
        type=float,
        default=0.15,
        help="Fraction of force-targeted poses placed just out of contact (default 0.15).",
    )
    parser.add_argument(
        "--no-contact-gap",
        type=float,
        default=0.002,
        help="Max separation past contact onset for no-contact poses, in coordinate units (default 0.002 m).",
    )
    parser.add_argument(
        "--search-rtol",
        type=float,
        default=0.03,
        help="Relative |F| tolerance for the force-targeted search (default 0.03).",
    )
    parser.add_argument(
        "--search-max-iter",
        type=int,
        default=12,
        help="Max root-finding iterations per pose after bracketing (default 12).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", required=True, type=Path, help="Output .npz dataset path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    if args.bounds_json is None and args.trajectory is None:
        raise ValueError("Provide at least one of --bounds-json or --trajectory.")

    coord_chunks: list[np.ndarray] = []
    n_traj = 0
    if args.trajectory is not None:
        n_traj = (
            int(round(args.num_samples * args.trajectory_fraction))
            if args.bounds_json is not None
            else args.num_samples
        )
        if args.jitter_std is not None:
            if len(args.jitter_std) != len(args.coords):
                raise ValueError("--jitter-std length must match --coords length.")
            jitter = np.asarray(args.jitter_std, dtype=np.float64)
        else:
            jitter = np.array(
                [0.0015 if any(k in c.lower() for k in ("_tx", "_ty", "_tz", "trans", "shift")) else 0.05 for c in args.coords],
                dtype=np.float64,
            )
        coord_chunks.append(
            _load_trajectory_anchors(args.trajectory, args.coords, n_traj, jitter, rng)
        )

    n_lhs = args.num_samples - n_traj
    if args.bounds_json is not None and n_lhs > 0:
        bounds_map = json.loads(args.bounds_json.read_text(encoding="utf-8"))
        low = np.array([bounds_map[c][0] for c in args.coords], dtype=np.float64)
        high = np.array([bounds_map[c][1] for c in args.coords], dtype=np.float64)
        coord_chunks.append(_latin_hypercube(n_lhs, low, high, rng))

    all_coords = np.vstack(coord_chunks)
    if args.bounds_json is not None:
        bounds_map = json.loads(args.bounds_json.read_text(encoding="utf-8"))
        low = np.array([bounds_map[c][0] for c in args.coords], dtype=np.float64)
        high = np.array([bounds_map[c][1] for c in args.coords], dtype=np.float64)
        all_coords = np.clip(all_coords, low, high)

    # Force-targeted sampling: draw a target |F| (or a no-contact flag) per pose and a
    # search line per pose; the pose is then moved along its line until it hits the target.
    search_cfg: dict[str, Any] | None = None
    n_all = len(all_coords)
    targets = np.full(n_all, np.nan)
    gaps = np.zeros(n_all)
    line_q0 = np.array(all_coords, dtype=np.float64, copy=True)
    line_v = np.zeros_like(line_q0)
    s_lo = np.zeros(n_all)
    s_hi = np.zeros(n_all)
    if args.target_force_coord is not None:
        if args.bounds_json is None:
            raise ValueError("--target-force-coord requires --bounds-json (its search range).")
        bounds_map = json.loads(args.bounds_json.read_text(encoding="utf-8"))
        line_q0, line_v, s_lo, s_hi, valid, desc = _build_search_lines(
            all_coords, args.coords, args.target_force_coord, bounds_map, args, rng
        )
        search_cfg = {"rtol": args.search_rtol, "max_iter": args.search_max_iter}
        no_contact = rng.uniform(size=n_all) < args.no_contact_fraction
        targets = args.target_force_max * rng.uniform(size=n_all) ** args.target_force_gamma
        targets[no_contact] = -1.0
        targets[~valid] = np.nan  # empty search line: plain evaluation of the sampled pose
        gaps = rng.uniform(0.0, args.no_contact_gap, size=n_all)
        print(
            f"Force-targeted sampling ({desc}): targets = "
            f"{args.target_force_max:g} N * u^{args.target_force_gamma:g}, "
            f"{int((no_contact & valid).sum())} no-contact poses, "
            f"{int((~valid).sum())} poses with an empty search line (plain eval).",
            flush=True,
        )

    n_workers = max(1, min(args.workers, n_all))
    n_chunks = n_workers * 4 if n_workers > 1 else 1
    idx_chunks = np.array_split(np.arange(n_all), n_chunks)
    batches = [
        (all_coords[ix], targets[ix], gaps[ix], line_q0[ix], line_v[ix], s_lo[ix], s_hi[ix])
        for ix in idx_chunks
    ]

    print(
        f"Sampling {len(all_coords)} poses for {args.contact_force} "
        f"using {n_workers} worker(s)...",
        flush=True,
    )

    init_args = (str(args.model), args.contact_force, args.coords, search_cfg)
    if n_workers == 1:
        _init_worker(*init_args)
        _smoke_check_conventions(all_coords[: min(len(all_coords), 200)])
        results = [_eval_batch(b) for b in batches]
    else:
        # Fail-fast 1-pose smoke test in main process so Pool never hangs respawning workers
        _init_worker(*init_args)
        _eval_batch(tuple(arr[:1] for arr in batches[0]))
        _smoke_check_conventions(all_coords[: min(len(all_coords), 200)])
        _WORKER_STATE.clear()

        results = []
        with Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=init_args,
        ) as pool:
            total_batches = len(batches)
            report_every = max(1, total_batches // 8)
            evals_so_far = 0
            rows_so_far = 0
            for b_idx, res in enumerate(pool.imap(_eval_batch, batches), start=1):
                results.append(res)
                evals_so_far += int(res[4].sum())
                rows_so_far += len(res[4])
                if b_idx % report_every == 0 or b_idx == total_batches:
                    print(
                        f"  Completed batch {b_idx}/{total_batches} "
                        f"({evals_so_far / max(rows_so_far, 1):.1f} contact evals/pose)",
                        flush=True,
                    )

    X = np.vstack([r[0] for r in results])
    Y = np.vstack([r[1] for r in results])
    diag = np.vstack([r[2] for r in results])
    final_coords = np.vstack([r[3] for r in results])
    n_evals = np.concatenate([r[4] for r in results])
    hit = np.concatenate([r[5] for r in results])

    contact_mask = diag[:, 1] > 0
    contact_frac = float(np.mean(contact_mask))
    print(
        f"Done. Contacting poses: {int(contact_mask.sum())}/{len(X)} "
        f"({100.0 * contact_frac:.1f}%). Contact evals: {int(n_evals.sum())} "
        f"({float(n_evals.mean()):.1f}/pose)."
    )
    if search_cfg is not None:
        tgt_mask = targets >= 0.0
        nc_mask = targets < 0.0
        print(
            f"  Force targets hit within tolerance: {int(hit[tgt_mask].sum())}/{int(tgt_mask.sum())}; "
            f"no-contact poses out of contact: {int(hit[nc_mask].sum())}/{int(nc_mask.sum())}."
        )
    if np.any(contact_mask):
        f_mag = np.linalg.norm(Y[contact_mask, 0:3], axis=1)
        print(
            f"  Contact force magnitude: median={np.median(f_mag):.1f} N, "
            f"p95={np.percentile(f_mag, 95):.1f} N, max={np.max(f_mag):.1f} N"
        )
        print(
            f"  Smooth max pressure:     median={np.median(Y[contact_mask, 7]) / 1e6:.2f} MPa, "
            f"max={np.max(Y[contact_mask, 7]) / 1e6:.2f} MPa"
        )
    f_all = np.linalg.norm(Y[:, 0:3], axis=1)
    edges = [0.0, 1.0, 500.0, 1000.0, 2000.0, 4000.0, 6000.0, 10000.0, 25000.0, 1e12]
    counts, _ = np.histogram(f_all, edges)
    print("  |F| histogram (all poses):")
    for a, b, c in zip(edges[:-1], edges[1:], counts):
        hi_label = f"{b:<7.0f}" if b < 1e11 else "max    "
        print(f"    {a:>7.0f} - {hi_label} N: {int(c)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=X,
        Y=Y,
        coords=final_coords,
        target_force=targets,
        target_hit=hit,
        n_evals=n_evals,
        coord_names=np.array(args.coords),
        max_pressure=diag[:, 0],
        num_contacting_triangles=diag[:, 1],
        contact_force_path=args.contact_force,
        model_path=str(args.model),
    )
    print(f"Saved dataset to {args.output}")


if __name__ == "__main__":
    main()
