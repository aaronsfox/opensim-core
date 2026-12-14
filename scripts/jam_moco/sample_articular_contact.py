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


def _init_worker(model_path: str, contact_force_path: str, coord_names: list[str]) -> None:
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


def _eval_batch(coord_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a chunk of coordinate rows and return (X_pose, Y_targets, diag)."""
    model = _WORKER_STATE["model"]
    state = _WORKER_STATE["state"]
    contact = _WORKER_STATE["contact"]
    target_frame = _WORKER_STATE["target_frame"]
    casting_frame = _WORKER_STATE["casting_frame"]
    coords = _WORKER_STATE["coords"]

    n = coord_batch.shape[0]
    X = np.empty((n, 6), dtype=np.float64)
    Y = np.empty((n, 9), dtype=np.float64)
    diag = np.empty((n, 2), dtype=np.float64)  # [max_pressure, num_contacting_tris]

    for row_idx in range(n):
        q_row = coord_batch[row_idx]
        for c_i, coord in enumerate(coords):
            coord.setValue(state, float(q_row[c_i]), False)

        model.realizeDynamics(state)

        # Exact relative pose X_TC matching SmoothSurrogateArticularContactForce.cpp
        X_TC = casting_frame.findTransformBetween(state, target_frame)
        p = X_TC.p()
        rot = X_TC.R()
        eul = rot.convertRotationToBodyFixedXYZ()
        X[row_idx, 0] = p.get(0)
        X[row_idx, 1] = p.get(1)
        X[row_idx, 2] = p.get(2)
        X[row_idx, 3] = eul.get(0)
        X[row_idx, 4] = eul.get(1)
        X[row_idx, 5] = eul.get(2)

        # Ground truth: the wrench computeForce() actually applies to the target
        # body, about the target mesh-frame origin, expressed in the target mesh frame
        # (exactly what SmoothSurrogateArticularContactForce applies to target_frame).
        n_tris = float(contact.getCastingNumContactingTriangles(state))
        F_T, M_T = target_applied_wrench(contact, state)

        mean_p = float(contact.getCastingTotalMeanPressure(state))
        smooth_max_p = float(contact.getCastingTotalSmoothMaxPressure(state))
        area = float(contact.getCastingTotalContactArea(state))
        max_p = float(contact.getCastingTotalMaxPressure(state))

        Y[row_idx, 0:3] = F_T
        Y[row_idx, 3:6] = M_T
        Y[row_idx, 6] = mean_p
        Y[row_idx, 7] = smooth_max_p
        Y[row_idx, 8] = area
        diag[row_idx, 0] = max_p
        diag[row_idx, 1] = n_tris

    return X, Y, diag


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

    n_workers = max(1, min(args.workers, len(all_coords)))
    batches = np.array_split(all_coords, n_workers * 4 if n_workers > 1 else 1)

    print(
        f"Sampling {len(all_coords)} poses for {args.contact_force} "
        f"using {n_workers} worker(s)...",
        flush=True,
    )

    if n_workers == 1:
        _init_worker(str(args.model), args.contact_force, args.coords)
        _smoke_check_conventions(all_coords[: min(len(all_coords), 200)])
        results = [_eval_batch(b) for b in batches]
    else:
        # Fail-fast 1-pose smoke test in main process so Pool never hangs respawning workers
        _init_worker(str(args.model), args.contact_force, args.coords)
        _eval_batch(all_coords[:1])
        _smoke_check_conventions(all_coords[: min(len(all_coords), 200)])
        _WORKER_STATE.clear()

        results = []
        with Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(str(args.model), args.contact_force, args.coords),
        ) as pool:
            total_batches = len(batches)
            report_every = max(1, total_batches // 8)
            for b_idx, res in enumerate(pool.imap(_eval_batch, batches), start=1):
                results.append(res)
                if b_idx % report_every == 0 or b_idx == total_batches:
                    print(f"  Completed batch {b_idx}/{total_batches}", flush=True)

    X = np.vstack([r[0] for r in results])
    Y = np.vstack([r[1] for r in results])
    diag = np.vstack([r[2] for r in results])

    contact_mask = diag[:, 1] > 0
    contact_frac = float(np.mean(contact_mask))
    print(
        f"Done. Contacting poses: {int(contact_mask.sum())}/{len(X)} "
        f"({100.0 * contact_frac:.1f}%)."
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=X,
        Y=Y,
        coords=all_coords,
        coord_names=np.array(args.coords),
        max_pressure=diag[:, 0],
        num_contacting_triangles=diag[:, 1],
        contact_force_path=args.contact_force,
        model_path=str(args.model),
    )
    print(f"Saved dataset to {args.output}")


if __name__ == "__main__":
    main()
