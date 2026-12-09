#!/usr/bin/env python3
"""
Post-hoc validation & active-retraining helper for Moco trajectories.

Replays a converged OpenSim Moco trajectory (.sto) through the high-fidelity
`Smith2018ArticularContactForce` mesh oracle and compares its 6-DOF contact
wrench and cartilage pressure metrics against the trained surrogate JSON used
during optimization.

If any trajectory frames exceed `--force-tol` or `--pressure-tol`, those poses
are flagged and optionally exported as a `.npz` patch dataset that can be
appended to `train_surrogate_contact.py --datasets orig.npz patch.npz` for
active retraining.

Example:
  python3 scripts/jam_moco/validate_surrogate_trajectory.py \\
      --model knee_6dof_jam.osim \\
      --contact-force /forceset/tf_contact \\
      --trajectory moco_solution.sto \\
      --surrogate-json tfj_surrogate.json \\
      --export-retrain-npz tfj_active_patch.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train_surrogate_contact import CHANNEL_NAMES, eval_surrogate_json


def _evaluate_trajectory_on_mesh(
    model_path: Path, contact_force_path: str, sto_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay all frames in `sto_path` through Smith2018ArticularContactForce."""
    import opensim as osim

    osim.Logger.setLevelString("error")
    model = osim.Model(str(model_path))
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
    target_frame = target_mesh.getMeshFrame()
    casting_frame = casting_mesh.getMeshFrame()

    n_faces = casting_mesh.getNumFaces()
    areas = np.array([casting_mesh.getTriangleAreas().get(i) for i in range(n_faces)], dtype=np.float64)
    centers_c = np.array(
        [[casting_mesh.getTriangleCenters().get(i).get(k) for k in range(3)] for i in range(n_faces)],
        dtype=np.float64,
    )
    normals_c = np.array(
        [[casting_mesh.getTriangleNormals().get(i).get(k) for k in range(3)] for i in range(n_faces)],
        dtype=np.float64,
    )

    table = osim.TimeSeriesTable(str(sto_path))
    times = np.array(list(table.getIndependentColumn()), dtype=np.float64)
    labels = list(table.getColumnLabels())

    # Map every matching coordinate value column in the trajectory to model coords
    coord_set = model.getCoordinateSet()
    coord_cols: list[tuple[int, object]] = []
    for i in range(coord_set.getSize()):
        coord = coord_set.get(i)
        cname = coord.getName()
        for col_idx, lbl in enumerate(labels):
            if lbl == cname or lbl.endswith(f"/{cname}/value"):
                coord_cols.append((col_idx, coord))
                break

    in_degrees = table.hasTableMetaDataKey("inDegrees") and (
        str(table.getTableMetaDataString("inDegrees")).strip().lower() == "yes"
    )

    n_rows = table.getNumRows()
    X = np.empty((n_rows, 6), dtype=np.float64)
    Y = np.empty((n_rows, 9), dtype=np.float64)
    max_p_arr = np.empty(n_rows, dtype=np.float64)

    for r in range(n_rows):
        row = table.getRowAtIndex(r)
        state.setTime(float(times[r]))
        for col_idx, coord in coord_cols:
            val = float(row[col_idx])
            if in_degrees and coord.getMotionType() == osim.Coordinate.Rotational:
                val = float(np.deg2rad(val))
            coord.setValue(state, val, False)

        model.realizeDynamics(state)

        X_TC = casting_frame.findTransformBetween(state, target_frame)
        p = X_TC.p()
        rot = X_TC.R()
        eul = rot.convertRotationToBodyFixedXYZ()
        X[r] = [p.get(0), p.get(1), p.get(2), eul.get(0), eul.get(1), eul.get(2)]

        R_TC = np.array([[rot.get(a, b) for b in range(3)] for a in range(3)], dtype=np.float64)
        p_TC = np.array([p.get(0), p.get(1), p.get(2)], dtype=np.float64)

        tri_p_vec = contact.getCastingTrianglePressure(state)
        tri_p = np.fromiter((tri_p_vec.get(i) for i in range(n_faces)), dtype=np.float64, count=n_faces)
        active = tri_p > 0.0
        if np.any(active):
            mag = tri_p[active] * areas[active]
            f_T_tri = (normals_c[active] * mag[:, None]) @ R_TC.T
            r_T_tri = centers_c[active] @ R_TC.T + p_TC[None, :]
            F_T = f_T_tri.sum(axis=0)
            M_T = np.cross(r_T_tri, f_T_tri).sum(axis=0)
        else:
            F_T = np.zeros(3, dtype=np.float64)
            M_T = np.zeros(3, dtype=np.float64)

        Y[r, 0:3] = F_T
        Y[r, 3:6] = M_T
        Y[r, 6] = float(contact.getCastingTotalMeanPressure(state))
        Y[r, 7] = float(contact.getCastingTotalSmoothMaxPressure(state))
        Y[r, 8] = float(contact.getCastingTotalContactArea(state))
        max_p_arr[r] = float(contact.getCastingTotalMaxPressure(state))

    return times, X, Y, max_p_arr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a surrogate against Smith2018ArticularContactForce along a Moco trajectory."
    )
    parser.add_argument("--model", required=True, type=Path, help="OpenSim .osim model with Smith2018ArticularContactForce.")
    parser.add_argument("--contact-force", required=True, help="Component path of Smith2018ArticularContactForce.")
    parser.add_argument("--trajectory", required=True, type=Path, help="Moco solution or kinematics .sto file.")
    parser.add_argument("--surrogate-json", required=True, type=Path, help="Trained surrogate JSON file.")
    parser.add_argument("--force-tol", type=float, default=150.0, help="Force magnitude error threshold (N) to flag OOD frames.")
    parser.add_argument("--pressure-tol", type=float, default=1.0e6, help="Smooth max pressure error threshold (Pa) to flag OOD frames.")
    parser.add_argument(
        "--export-retrain-npz",
        type=Path,
        default=None,
        help="Optional output .npz path to save all trajectory frames (or flagged frames) for active retraining.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.surrogate_json.read_text(encoding="utf-8"))

    times, X, Y_mesh, max_p_mesh = _evaluate_trajectory_on_mesh(
        args.model, args.contact_force, args.trajectory
    )
    Y_surr = eval_surrogate_json(payload, X)

    print(f"Post-Hoc Validation across {len(times)} frames ({times[0]:.3f}s -> {times[-1]:.3f}s):")
    print(f"  {'Channel':<26s} {'RMSE':>12s} {'Peak Mesh':>12s} {'Peak Surr':>12s}")
    for c_i, name in enumerate(CHANNEL_NAMES):
        rmse = float(np.sqrt(np.mean((Y_surr[:, c_i] - Y_mesh[:, c_i]) ** 2)))
        pk_m = float(np.max(np.abs(Y_mesh[:, c_i])))
        pk_s = float(np.max(np.abs(Y_surr[:, c_i])))
        print(f"  {name:<26s} {rmse:12.4g} {pk_m:12.4g} {pk_s:12.4g}")

    f_err = np.linalg.norm(Y_surr[:, 0:3] - Y_mesh[:, 0:3], axis=1)
    p_err = np.abs(Y_surr[:, 7] - Y_mesh[:, 7])
    flagged = (f_err > args.force_tol) | (p_err > args.pressure_tol)

    print(
        f"\nPeak force error: {np.max(f_err):.1f} N | "
        f"Peak smooth_max_pressure error: {np.max(p_err) / 1e6:.2f} MPa | "
        f"Mesh true max pressure: {np.max(max_p_mesh) / 1e6:.2f} MPa"
    )
    print(f"Flagged OOD frames: {int(flagged.sum())}/{len(times)}")

    if args.export_retrain_npz is not None:
        args.export_retrain_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.export_retrain_npz,
            X=X,
            Y=Y_mesh,
            times=times,
            flagged=flagged,
            max_pressure=max_p_mesh,
        )
        print(
            f"Exported {len(X)} ground-truth trajectory samples to "
            f"{args.export_retrain_npz} for active retraining."
        )


if __name__ == "__main__":
    main()
