#!/usr/bin/env python3
"""
Preprocess Scherpereel et al. (2023) AB05 C3D trials for OpenSim-JAM + Moco.

Runs inside `opensim_jam_moco.sif` (uses OpenSim's built-in `C3DFileAdapter`,
`ScaleTool`, and `InverseKinematicsTool`).

What this script does:
  1. Reads `static_3.c3d` and `jump_1.c3d` via `opensim.C3DFileAdapter`.
  2. Rotates Vicon lab coordinates (Z-up) to OpenSim coordinates (Y-up) and
     converts markers from mm -> m if needed.
  3. Automatically detects and fixes the swapped `C7` / `STRN` / `LSHO` labels
     in `static_3.c3d` (and checks `jump_1.c3d`) using pelvis-referenced
     anatomical directions (anterior = STRN, posterior = C7, left = LSHO).
  4. Filters markers (6 Hz, 5th-order zero-lag Butterworth) and force-plate
     GRFs (20 Hz, 20 N threshold) per Scherpereel et al. (2023), exporting
     `.trc`, `jump_1_grf.mot`, and `jump_1_external_loads.xml` (auto-mapping
     specified force plates, e.g. 4 & 3, to `calcn_r` and `calcn_l` by COP
     proximity to `RCAL` / `LCAL`).
  5. Augments `lenhart2015.osim` with the 35 Scherpereel 2023 modified Helen
     Hayes markers, runs `ScaleTool` (with secondary 6-DOF knee/PFJ DOFs locked)
     to produce `lenhart2015_AB05_scaled.osim`, and runs `InverseKinematicsTool`
     to produce `jump_1_ik.sto`.
  6. Prints the detected landing contact window `[t0, t1]` and ready-to-run
     surrogate training & Moco commands.

Example (inside opensim_jam_moco.sif on HPC):
  python3 scripts/jam_moco/prep_scherpereel_landing.py \\
      --base-model models/lenhart2015/lenhart2015.osim \\
      --static-c3d data/scherpereel_ab05/static_3.c3d \\
      --jump-c3d data/scherpereel_ab05/jump_1.c3d \\
      --subject-mass 75.0 \\
      --landing-plates 4 3 \\
      --output-dir data/scherpereel_ab05
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "studies"))
from moco_jam_utils import simplify_upper_limb


def _read_c3d_pure_python(
    c3d_path: Path,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None, dict[str, np.ndarray] | None]:
    """Zero-dependency pure-Python C3D reader (Intel little-endian, Type 2/4 force plates).

    Used automatically when OpenSim was built without ezc3d (`OPENSIM_C3D_PARSER=none`).
    Returns:
      marker_times: (N_m,) seconds
      markers: {label: (N_m, 3) ndarray in native C3D units (usually mm)}
      force_times: (N_f,) seconds or None
      forces: {'f1': (N_f, 3), 'p1': (N_f, 3), 'm1': (N_f, 3), ...} in lab frame (N, mm, N*mm) or None
    """
    raw = c3d_path.read_bytes()
    if len(raw) < 1024 or raw[1] != 0x50:
        raise ValueError(f"Not a valid C3D file: {c3d_path}")

    param_block = raw[0]
    n_points, n_analog_per_frame, first_frame, last_frame = struct.unpack_from("<4H", raw, 2)
    scale_factor = struct.unpack_from("<f", raw, 12)[0]
    data_start_block, analog_per_3d = struct.unpack_from("<2H", raw, 16)
    point_rate = struct.unpack_from("<f", raw, 20)[0]

    # Parse parameter section
    p_off = (param_block - 1) * 512
    proc_type = raw[p_off + 3]
    if proc_type != 84:
        raise NotImplementedError(
            f"Unsupported C3D processor type {proc_type} (only Intel little-endian=84 supported)."
        )

    groups: dict[int, str] = {}
    params: dict[tuple[str, str], Any] = {}
    raw_params: list[tuple[int, str, Any]] = []

    pos = p_off + 4
    while pos + 2 < len(raw):
        name_len_signed = struct.unpack_from("<b", raw, pos)[0]
        gid = struct.unpack_from("<b", raw, pos + 1)[0]
        pos += 2
        if name_len_signed == 0:
            break
        nlen = abs(name_len_signed)
        name = raw[pos : pos + nlen].decode("ascii", errors="ignore").strip().upper()
        pos += nlen
        next_rel = struct.unpack_from("<h", raw, pos)[0]
        next_pos = pos + next_rel if next_rel > 0 else len(raw)
        rec_pos = pos + 2

        if gid < 0:
            groups[-gid] = name
        elif gid > 0:
            dtype = struct.unpack_from("<b", raw, rec_pos)[0]
            ndims = raw[rec_pos + 1]
            dims = list(raw[rec_pos + 2 : rec_pos + 2 + ndims])
            data_pos = rec_pos + 2 + ndims
            count = 1
            for d in dims:
                count *= d

            val: Any
            if dtype == -1:
                buf = raw[data_pos : data_pos + count]
                if ndims == 0:
                    val = buf.decode("ascii", errors="ignore").strip()
                elif ndims == 1:
                    val = buf.decode("ascii", errors="ignore").strip()
                elif ndims == 2:
                    strlen, nstr = dims[0], dims[1]
                    val = [
                        buf[i * strlen : (i + 1) * strlen].decode("ascii", errors="ignore").strip()
                        for i in range(nstr)
                    ]
                else:
                    val = buf
            elif dtype == 1:
                arr = np.frombuffer(raw, dtype="<i1", count=count, offset=data_pos)
                val = arr.reshape(dims, order="F") if ndims > 0 else int(arr[0])
            elif dtype == 2:
                arr = np.frombuffer(raw, dtype="<i2", count=count, offset=data_pos)
                val = arr.reshape(dims, order="F") if ndims > 0 else int(arr[0])
            elif dtype == 4:
                arr = np.frombuffer(raw, dtype="<f4", count=count, offset=data_pos)
                val = arr.reshape(dims, order="F") if ndims > 0 else float(arr[0])
            else:
                val = None
            raw_params.append((gid, name, val))

        if next_rel <= 0:
            break
        pos = next_pos

    for gid, pname, val in raw_params:
        gname = groups.get(gid, str(gid))
        params[(gname, pname)] = val

    def _pget(g: str, k: str, default: Any = None) -> Any:
        return params.get((g, k), default)

    # Resolve header overrides from parameters (handles >32767 frames & >255 blocks)
    n_points = int(_pget("POINT", "USED", n_points))
    n_frames_param = _pget("POINT", "LONG_FRAMES", _pget("POINT", "FRAMES", None))
    if n_frames_param is not None:
        n_frames = int(n_frames_param) & 0xFFFF if isinstance(n_frames_param, int) and n_frames_param < 0 else int(n_frames_param)
    else:
        n_frames = max(0, last_frame - first_frame + 1)

    p_data_start = _pget("POINT", "DATA_START", data_start_block)
    if isinstance(p_data_start, int) and p_data_start < 0:
        p_data_start = p_data_start & 0xFFFF
    data_start_block = int(p_data_start)
    point_rate = float(_pget("POINT", "RATE", point_rate))
    scale_factor = float(_pget("POINT", "SCALE", scale_factor))
    labels = list(_pget("POINT", "LABELS", [f"M{i+1}" for i in range(n_points)]))
    if len(labels) < n_points:
        labels.extend(f"M{i+1}" for i in range(len(labels), n_points))

    n_analog_ch = int(_pget("ANALOG", "USED", 0))
    analog_rate = float(_pget("ANALOG", "RATE", point_rate * max(1, analog_per_3d)))
    samples_per_frame = int(round(analog_rate / point_rate)) if (n_analog_ch > 0 and point_rate > 0) else 0
    n_analog_per_frame = n_analog_ch * samples_per_frame

    # Read binary point + analog data block
    d_off = (data_start_block - 1) * 512
    is_float = scale_factor < 0.0
    if is_float:
        frame_floats = n_points * 4 + n_analog_per_frame
        avail_frames = (len(raw) - d_off) // (frame_floats * 4)
        n_frames = min(n_frames, avail_frames)
        block = np.frombuffer(raw, dtype="<f4", count=n_frames * frame_floats, offset=d_off)
        block = block.reshape((n_frames, frame_floats))
        pts_raw = block[:, : n_points * 4].reshape((n_frames, n_points, 4))
        pts_xyz = pts_raw[:, :, :3].astype(np.float64)
        invalid = pts_raw[:, :, 3] < 0.0
        pts_xyz[invalid] = np.nan
        analog_raw = (
            block[:, n_points * 4 :].reshape((n_frames, samples_per_frame, n_analog_ch)).astype(np.float64)
            if n_analog_per_frame > 0
            else None
        )
    else:
        frame_ints = n_points * 4 + n_analog_per_frame
        avail_frames = (len(raw) - d_off) // (frame_ints * 2)
        n_frames = min(n_frames, avail_frames)
        block = np.frombuffer(raw, dtype="<i2", count=n_frames * frame_ints, offset=d_off)
        block = block.reshape((n_frames, frame_ints))
        pts_raw = block[:, : n_points * 4].reshape((n_frames, n_points, 4))
        pts_xyz = pts_raw[:, :, :3].astype(np.float64) * abs(scale_factor)
        invalid = pts_raw[:, :, 3] < 0
        pts_xyz[invalid] = np.nan
        analog_raw = (
            block[:, n_points * 4 :].reshape((n_frames, samples_per_frame, n_analog_ch)).astype(np.float64)
            if n_analog_per_frame > 0
            else None
        )

    marker_times = np.arange(n_frames, dtype=np.float64) / point_rate
    markers: dict[str, np.ndarray] = {}
    for i in range(n_points):
        lbl = labels[i].strip() or f"M{i+1}"
        markers[lbl] = pts_xyz[:, i, :]

    # Calibrate analog & compute force plate forces/COP/free-moment if present
    fp_used = int(_pget("FORCE_PLATFORM", "USED", 0))
    if fp_used <= 0 or analog_raw is None:
        return marker_times, markers, None, None

    analog = analog_raw.reshape((n_frames * samples_per_frame, n_analog_ch))
    gen_scale = float(_pget("ANALOG", "GEN_SCALE", 1.0))
    a_scales = np.asarray(_pget("ANALOG", "SCALE", np.ones(n_analog_ch)), dtype=np.float64).ravel()
    a_offsets = np.asarray(_pget("ANALOG", "OFFSET", np.zeros(n_analog_ch)), dtype=np.float64).ravel()
    a_units = _pget("ANALOG", "UNITS", [])
    if isinstance(a_units, str):
        a_units = [a_units]

    for ch in range(n_analog_ch):
        sc = a_scales[ch] if ch < len(a_scales) else 1.0
        of = a_offsets[ch] if ch < len(a_offsets) else 0.0
        analog[:, ch] = (analog[:, ch] - of) * sc * gen_scale

    fp_types = np.asarray(_pget("FORCE_PLATFORM", "TYPE", [2] * fp_used), dtype=int).ravel()
    fp_channels = np.asarray(_pget("FORCE_PLATFORM", "CHANNEL"), dtype=int)
    fp_corners = np.asarray(_pget("FORCE_PLATFORM", "CORNERS"), dtype=np.float64)
    fp_origins = np.asarray(_pget("FORCE_PLATFORM", "ORIGIN"), dtype=np.float64)
    fp_cal = _pget("FORCE_PLATFORM", "CAL_MATRIX", None)

    force_times = np.arange(analog.shape[0], dtype=np.float64) / analog_rate
    forces_out: dict[str, np.ndarray] = {}

    for p in range(fp_used):
        ptype = int(fp_types[p]) if p < len(fp_types) else 2
        if ptype not in (2, 4):
            continue
        chs = fp_channels[:6, p] - 1  # 1-based -> 0-based
        ch_data = analog[:, chs].copy()  # (N_f, 6)
        if ptype == 4 and fp_cal is not None:
            cal_arr = np.asarray(fp_cal, dtype=np.float64)
            cal_mat = cal_arr[:6, :6, p] if cal_arr.ndim == 3 else cal_arr[:6, :6]
            ch_data = ch_data @ cal_mat.T

        f_local = ch_data[:, :3]  # Fx, Fy, Fz in plate frame (N)
        m_local = ch_data[:, 3:6]  # Mx, My, Mz in plate frame (N*mm or N*m)

        # Check moment units (Nmm vs Nm); normalize m_local to N*mm to match mm corners/origin
        m_unit = str(a_units[chs[3]]).lower() if chs[3] < len(a_units) else "nmm"
        if "mm" not in m_unit:
            m_local = m_local * 1000.0

        # Plate local axes in lab frame from 4 corners: corners shape (3, 4, P)
        c = fp_corners[:, :, p]  # (3, 4)
        center = np.mean(c, axis=1)  # (3,) mm
        # Standard C3D corner numbering: 0=(+x,+y), 1=(-x,+y), 2=(-x,-y), 3=(+x,-y)
        x_ax = (c[:, 0] - c[:, 1]) + (c[:, 3] - c[:, 2])
        x_ax /= np.linalg.norm(x_ax) + 1e-12
        y_ax = (c[:, 0] - c[:, 3]) + (c[:, 1] - c[:, 2])
        y_ax /= np.linalg.norm(y_ax) + 1e-12
        z_ax = np.cross(x_ax, y_ax)
        z_ax /= np.linalg.norm(z_ax) + 1e-12
        # Re-orthogonalize y_ax
        y_ax = np.cross(z_ax, x_ax)
        R_lab_plate = np.column_stack([x_ax, y_ax, z_ax])

        origin = fp_origins[:, p]  # (3,) mm in plate local frame

        # Moment about plate surface center (0, 0, 0 in surface frame; electrical origin at `origin`)
        # M_surface = M_origin + origin x F_local
        m_surf = m_local + np.cross(origin[None, :], f_local)

        # COP on top surface (z = 0 in plate local frame):
        # Mx_surf = y_cop * Fz  =>  y_cop = Mx_surf / Fz
        # My_surf = -x_cop * Fz =>  x_cop = -My_surf / Fz
        fz = f_local[:, 2]
        valid_fz = np.abs(fz) > 10.0
        cop_local = np.zeros_like(f_local)
        cop_local[valid_fz, 0] = -m_surf[valid_fz, 1] / fz[valid_fz]
        cop_local[valid_fz, 1] = m_surf[valid_fz, 0] / fz[valid_fz]

        # Free vertical moment about COP: Tz_free = Mz_surf - (x_cop * Fy - y_cop * Fx)
        tz_free = np.zeros_like(fz)
        tz_free[valid_fz] = m_surf[valid_fz, 2] - (
            cop_local[valid_fz, 0] * f_local[valid_fz, 1]
            - cop_local[valid_fz, 1] * f_local[valid_fz, 0]
        )
        m_free_local = np.zeros_like(f_local)
        m_free_local[:, 2] = tz_free

        # Transform to lab frame; negate action -> ground reaction force on foot
        f_lab = -(f_local @ R_lab_plate.T)
        p_lab = center[None, :] + (cop_local @ R_lab_plate.T)
        m_lab = -(m_free_local @ R_lab_plate.T)

        # Sanity-check vertical GRF sign (in Vicon Z-up lab frame, GRF on foot should be +Z)
        active = np.abs(f_lab[:, 2]) > 50.0
        if np.any(active) and float(np.median(f_lab[active, 2])) < 0.0:
            f_lab = -f_lab
            m_lab = -m_lab

        pid = p + 1
        forces_out[f"f{pid}"] = f_lab
        forces_out[f"p{pid}"] = p_lab
        forces_out[f"m{pid}"] = m_lab

    return marker_times, markers, force_times, forces_out


def _load_c3d_markers_and_forces(
    c3d_path: Path, need_forces: bool = False
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None, dict[str, np.ndarray] | None]:
    """Load markers (and optionally force plates) from a C3D file.

    Uses `opensim.C3DFileAdapter` if compiled with ezc3d, otherwise automatically
    falls back to the built-in pure-Python C3D reader.
    """
    import opensim as osim

    if hasattr(osim, "C3DFileAdapter"):
        c3d = osim.C3DFileAdapter()
        tables = c3d.read(str(c3d_path.resolve()))
        m_times, m_dict = _table_vec3_to_dict(c3d.getMarkersTable(tables))
        if need_forces:
            f_times, f_dict = _table_vec3_to_dict(c3d.getForcesTable(tables))
            return m_times, m_dict, f_times, f_dict
        return m_times, m_dict, None, None

    print(
        "Note: opensim.C3DFileAdapter not compiled in container; "
        "using built-in pure-Python C3D reader."
    )
    return _read_c3d_pure_python(c3d_path)


def _butter_lowpass_zero_lag(
    data: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 5
) -> np.ndarray:
    """Zero-lag Butterworth filter with linear interpolation across NaN gaps."""
    from scipy.signal import butter, filtfilt

    out = data.copy()
    nyq = 0.5 * fs_hz
    if cutoff_hz <= 0.0 or cutoff_hz >= nyq or out.shape[0] < 3 * (order + 1):
        return out

    b, a = butter(order, cutoff_hz / nyq, btype="low")
    t_idx = np.arange(out.shape[0])
    for col in range(out.shape[1]):
        series = out[:, col]
        valid = np.isfinite(series)
        if valid.sum() < 3 * (order + 1):
            continue
        if not np.all(valid):
            series = np.interp(t_idx, t_idx[valid], series[valid])
        out[:, col] = filtfilt(b, a, series)
    return out


def _rotation_matrix_x(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rotation_matrix_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotation_matrix_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _table_vec3_to_dict(table) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract (times, {label: (N, 3) ndarray}) from an OpenSim TimeSeriesTableVec3."""
    times = np.array(list(table.getIndependentColumn()), dtype=np.float64)
    labels = list(table.getColumnLabels())
    n = len(times)
    out: dict[str, np.ndarray] = {}
    for col_idx, lbl in enumerate(labels):
        col = table.getDependentColumnAtIndex(col_idx)
        arr = np.empty((n, 3), dtype=np.float64)
        for r in range(n):
            v = col.get(r)
            arr[r, 0] = v.get(0)
            arr[r, 1] = v.get(1)
            arr[r, 2] = v.get(2)
        # Treat exact (0,0,0) dropouts as NaN for markers
        out[lbl.strip()] = arr
    return times, out


def _apply_rotation_and_units(
    markers: dict[str, np.ndarray], rot: np.ndarray
) -> tuple[dict[str, np.ndarray], float]:
    """Convert mm -> m if median norm > 10 and apply 3x3 lab->OpenSim rotation."""
    norms = []
    for arr in markers.values():
        finite = np.all(np.isfinite(arr), axis=1) & (np.linalg.norm(arr, axis=1) > 1e-9)
        if np.any(finite):
            norms.append(float(np.median(np.linalg.norm(arr[finite], axis=1))))
    scale = 1e-3 if (norms and float(np.median(norms)) > 10.0) else 1.0

    transformed: dict[str, np.ndarray] = {}
    for lbl, arr in markers.items():
        pts = arr.copy()
        zero_mask = np.linalg.norm(pts, axis=1) < 1e-9
        pts[zero_mask] = np.nan
        pts = (pts * scale) @ rot.T
        transformed[lbl] = pts
    return transformed, scale


def _fix_swapped_torso_markers(
    markers: dict[str, np.ndarray], trial_label: str
) -> dict[str, np.ndarray]:
    """Disambiguate C7, STRN, and LSHO using pelvis-referenced anatomical axes.

    Scherpereel et al. (2023) Fig. 2:
      - LSHO: left acromion (most lateral along pelvis +left axis)
      - STRN: anterior sternum (more anterior along pelvis +forward axis)
      - C7:   posterior base of neck (more posterior along pelvis +forward axis)
    """
    required_pelvis = ("RASI", "LASI", "RPSI", "LPSI")
    torso_keys = ("C7", "STRN", "LSHO")
    if not all(k in markers for k in required_pelvis + torso_keys):
        print(f"[{trial_label}] Skipping C7/STRN/LSHO check (missing required markers).")
        return markers

    def _med(name: str) -> np.ndarray:
        return np.nanmedian(markers[name], axis=0)

    rasi, lasi = _med("RASI"), _med("LASI")
    rpsi, lpsi = _med("RPSI"), _med("LPSI")
    mid_asis = 0.5 * (rasi + lasi)
    mid_psis = 0.5 * (rpsi + lpsi)
    pelvis_mid = 0.5 * (mid_asis + mid_psis)

    forward = mid_asis - mid_psis
    forward /= np.linalg.norm(forward) + 1e-12
    left = lasi - rasi
    left /= np.linalg.norm(left) + 1e-12

    rel = {k: _med(k) - pelvis_mid for k in torso_keys}
    left_proj = {k: float(np.dot(rel[k], left)) for k in torso_keys}
    fwd_proj = {k: float(np.dot(rel[k], forward)) for k in torso_keys}

    # 1. Most lateral on the left side is LSHO
    lsho_src = max(torso_keys, key=lambda k: left_proj[k])
    remaining = [k for k in torso_keys if k != lsho_src]
    # 2. Among the two midline markers, more anterior is STRN, more posterior is C7
    strn_src = max(remaining, key=lambda k: fwd_proj[k])
    c7_src = [k for k in remaining if k != strn_src][0]

    mapping = {"LSHO": lsho_src, "STRN": strn_src, "C7": c7_src}
    swapped = any(dst != src for dst, src in mapping.items())
    if swapped:
        print(
            f"[{trial_label}] Detected swapped torso labels! Remapping "
            f"(canonical <- original): {mapping}"
        )
        print(
            f"  Projections along pelvis +left:    { {k: round(v, 3) for k, v in left_proj.items()} }"
        )
        print(
            f"  Projections along pelvis +forward: { {k: round(v, 3) for k, v in fwd_proj.items()} }"
        )
        fixed = dict(markers)
        for dst, src in mapping.items():
            fixed[dst] = markers[src].copy()
        return fixed

    print(f"[{trial_label}] Torso markers (C7, STRN, LSHO) are already anatomically consistent.")
    return markers


def _write_trc(
    path: Path, times: np.ndarray, markers: dict[str, np.ndarray], rate_hz: float
) -> None:
    """Write an OpenSim-compatible .trc file in meters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(markers.keys())
    n_frames = len(times)
    n_markers = len(labels)

    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{rate_hz:.3f}\t{rate_hz:.3f}\t{n_frames}\t{n_markers}\tm\t{rate_hz:.3f}\t1\t{n_frames}",
        "Frame#\tTime\t" + "\t\t\t".join(labels) + "\t\t",
        "\t\t" + "\t".join(f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(n_markers)),
        "",
    ]

    for r in range(n_frames):
        row = [str(r + 1), f"{times[r]:.6f}"]
        for lbl in labels:
            xyz = markers[lbl][r]
            if np.all(np.isfinite(xyz)):
                row.extend([f"{xyz[0]:.6f}", f"{xyz[1]:.6f}", f"{xyz[2]:.6f}"])
            else:
                row.extend(["", "", ""])
        lines.append("\t".join(row))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _detect_contact_bouts(
    times: np.ndarray,
    active_mask: np.ndarray,
    min_gap_s: float = 0.10,
    min_duration_s: float = 0.05,
) -> list[tuple[float, float]]:
    """Split a boolean contact mask into distinct (t_start, t_end) bouts."""
    idx = np.where(active_mask)[0]
    if len(idx) == 0:
        return []
    bouts: list[tuple[float, float]] = []
    start_i = idx[0]
    prev_i = idx[0]
    for cur_i in idx[1:]:
        if (times[cur_i] - times[prev_i]) > min_gap_s:
            if (times[prev_i] - times[start_i]) >= min_duration_s:
                bouts.append((float(times[start_i]), float(times[prev_i])))
            start_i = cur_i
        prev_i = cur_i
    if (times[prev_i] - times[start_i]) >= min_duration_s:
        bouts.append((float(times[start_i]), float(times[prev_i])))
    return bouts


def _crop_markers(
    times: np.ndarray, markers: dict[str, np.ndarray], t_start: float, t_end: float
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a time-cropped copy of (times, markers) on [t_start, t_end]."""
    mask = (times >= t_start - 1e-9) & (times <= t_end + 1e-9)
    return times[mask], {k: v[mask] for k, v in markers.items()}


def _extract_and_write_grf(
    f_times: np.ndarray,
    f_dict: dict[str, np.ndarray],
    rot: np.ndarray,
    landing_plates: list[int],
    markers: dict[str, np.ndarray],
    marker_times: np.ndarray,
    mot_path: Path,
    ext_loads_xml_path: Path,
    grf_cutoff_hz: float = 20.0,
    grf_threshold_n: float = 20.0,
    landing_index: int = 0,
    pre_pad_s: float = 0.05,
    post_duration_s: float = 0.35,
    crop_t0: float | None = None,
    crop_t1: float | None = None,
) -> tuple[float, float, float, float, dict[int, str]]:
    """Filter full force-plate trial, detect landing bouts, crop to one landing, and write .mot + ExternalLoads XML."""
    fs_grf = 1.0 / float(np.median(np.diff(f_times))) if len(f_times) > 1 else 1000.0

    # Identify available force plate numbers from C3DFileAdapter labels (f1, p1, m1, ...)
    plate_ids = sorted(
        {
            int(k[1:])
            for k in f_dict
            if k.startswith("f") and k[1:].isdigit()
        }
    )
    print(f"Detected force plates in jump C3D: {plate_ids} (fs={fs_grf:.1f} Hz)")

    # Determine point/moment mm->m scale
    p_norms = []
    for pid in plate_ids:
        if f"p{pid}" in f_dict:
            arr = f_dict[f"p{pid}"]
            nz = np.linalg.norm(arr, axis=1) > 1e-9
            if np.any(nz):
                p_norms.append(float(np.median(np.linalg.norm(arr[nz], axis=1))))
    pos_scale = 1e-3 if (p_norms and float(np.median(p_norms)) > 10.0) else 1.0

    # Filter on the FULL trial first to avoid Butterworth edge artifacts at the crop boundary
    processed_plates: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid in plate_ids:
        f_raw = f_dict[f"f{pid}"] @ rot.T
        p_raw = (f_dict[f"p{pid}"] * pos_scale) @ rot.T
        m_raw = (f_dict[f"m{pid}"] * pos_scale) @ rot.T

        f_filt = _butter_lowpass_zero_lag(f_raw, grf_cutoff_hz, fs_grf, order=5)
        p_filt = _butter_lowpass_zero_lag(p_raw, grf_cutoff_hz, fs_grf, order=5)
        m_filt = _butter_lowpass_zero_lag(m_raw, grf_cutoff_hz, fs_grf, order=5)

        # Threshold by vertical GRF (OpenSim +Y)
        inactive = f_filt[:, 1] < grf_threshold_n
        f_filt[inactive] = 0.0
        p_filt[inactive] = 0.0
        m_filt[inactive] = 0.0

        processed_plates[pid] = (f_filt, p_filt, m_filt)

    # Detect distinct contact bouts on requested landing_plates
    active_mask = np.zeros(len(f_times), dtype=bool)
    for pid in landing_plates:
        if pid not in processed_plates:
            raise ValueError(
                f"Requested landing plate {pid} not found in C3D (available: {plate_ids})."
            )
        active_mask |= processed_plates[pid][0][:, 1] >= grf_threshold_n

    bouts = _detect_contact_bouts(f_times, active_mask)
    if bouts:
        print(f"Detected {len(bouts)} contact bout(s) on plates {landing_plates}:")
        for bi, (bt0, bt1) in enumerate(bouts):
            bmask = (f_times >= bt0) & (f_times <= bt1)
            peaks = ", ".join(
                f"p{pid}={np.max(processed_plates[pid][0][bmask, 1]):.0f}N"
                for pid in landing_plates
            )
            print(f"  [{bi}] {bt0:.4f} s -> {bt1:.4f} s (dur={bt1 - bt0:.3f} s; peak Fy: {peaks})")
        if landing_index < 0 or landing_index >= len(bouts):
            raise ValueError(
                f"--landing-index {landing_index} out of range (found {len(bouts)} bout(s))."
            )
        t_touchdown, t_bout_end = bouts[landing_index]
    else:
        t_touchdown, t_bout_end = float(f_times[0]), float(f_times[-1])
        print("WARNING: No frames exceeded GRF threshold on landing plates; using full trial range.")

    # Compute cropped window: just before touchdown through load acceptance
    win_start = (
        crop_t0
        if crop_t0 is not None
        else max(float(f_times[0]), t_touchdown - pre_pad_s)
    )
    win_end = (
        crop_t1
        if crop_t1 is not None
        else min(float(f_times[-1]), t_bout_end, t_touchdown + post_duration_s)
    )
    print(
        f"Cropping jump trial to landing bout #{landing_index}: "
        f"[{win_start:.4f}, {win_end:.4f}] s (touchdown={t_touchdown:.4f} s)"
    )

    f_crop_mask = (f_times >= win_start - 1e-9) & (f_times <= win_end + 1e-9)
    f_times_crop = f_times[f_crop_mask]

    # Auto-assign each landing plate to calcn_r or calcn_l by COP proximity to RCAL/LCAL within cropped landing
    plate_to_body: dict[int, str] = {}
    rcal = markers.get("RCAL")
    lcal = markers.get("LCAL")
    for pid in landing_plates:
        f_arr = processed_plates[pid][0][f_crop_mask]
        p_arr = processed_plates[pid][1][f_crop_mask]
        contact = f_arr[:, 1] >= grf_threshold_n
        if not np.any(contact) or rcal is None or lcal is None:
            plate_to_body[pid] = "calcn_r" if pid == landing_plates[0] else "calcn_l"
            continue
        cop_med = np.nanmedian(p_arr[contact], axis=0)
        t_mid = float(np.median(f_times_crop[contact]))
        m_idx = int(np.argmin(np.abs(marker_times - t_mid)))
        d_r = float(np.linalg.norm(cop_med[[0, 2]] - rcal[m_idx, [0, 2]]))
        d_l = float(np.linalg.norm(cop_med[[0, 2]] - lcal[m_idx, [0, 2]]))
        body = "calcn_r" if d_r <= d_l else "calcn_l"
        plate_to_body[pid] = body
        print(
            f"Plate {pid} (cropped): peak Fy={np.max(f_arr[:, 1]):.1f} N, "
            f"dist(COP, RCAL)={d_r:.3f} m, dist(COP, LCAL)={d_l:.3f} m -> {body}"
        )

    # Write cropped OpenSim .mot file (only landing_plates columns to keep file compact)
    mot_path.parent.mkdir(parents=True, exist_ok=True)
    col_names = ["time"]
    col_arrays = [f_times_crop[:, None]]
    for pid in landing_plates:
        f_arr = processed_plates[pid][0][f_crop_mask]
        p_arr = processed_plates[pid][1][f_crop_mask]
        m_arr = processed_plates[pid][2][f_crop_mask]
        col_names.extend(
            [
                f"ground_force_{pid}_vx",
                f"ground_force_{pid}_vy",
                f"ground_force_{pid}_vz",
                f"ground_force_{pid}_px",
                f"ground_force_{pid}_py",
                f"ground_force_{pid}_pz",
                f"ground_torque_{pid}_x",
                f"ground_torque_{pid}_y",
                f"ground_torque_{pid}_z",
            ]
        )
        col_arrays.extend([f_arr, p_arr, m_arr])

    mat = np.hstack(col_arrays)
    header = [
        mot_path.name,
        "version=1",
        f"nRows={mat.shape[0]}",
        f"nColumns={mat.shape[1]}",
        "inDegrees=no",
        "endheader",
        "\t".join(col_names),
    ]
    with mot_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(header) + "\n")
        np.savetxt(fh, mat, delimiter="\t", fmt="%.6f")
    print(f"Wrote cropped filtered GRF table ({mat.shape[0]} rows) to {mot_path}")

    # Write OpenSim ExternalLoads XML
    force_blocks = []
    for pid, body in plate_to_body.items():
        side = "right" if body == "calcn_r" else "left"
        force_blocks.append(
            f"""      <ExternalForce name="grf_{side}_plate{pid}">
        <applied_to_body>{body}</applied_to_body>
        <force_expressed_in_body>ground</force_expressed_in_body>
        <point_expressed_in_body>ground</point_expressed_in_body>
        <force_identifier>ground_force_{pid}_v</force_identifier>
        <point_identifier>ground_force_{pid}_p</point_identifier>
        <torque_identifier>ground_torque_{pid}_</torque_identifier>
      </ExternalForce>"""
        )

    xml_text = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <ExternalLoads name="jump_1_external_loads">
    <objects>
{chr(10).join(force_blocks)}
    </objects>
    <datafile>{mot_path.name}</datafile>
  </ExternalLoads>
</OpenSimDocument>
"""
    ext_loads_xml_path.write_text(xml_text, encoding="utf-8")
    print(f"Wrote ExternalLoads XML to {ext_loads_xml_path}")

    return t_touchdown, t_bout_end, win_start, win_end, plate_to_body


def _add_scherpereel_markers_to_lenhart(
    base_model_path: Path,
    out_model_path: Path,
    simplify_upper: bool = True,
) -> None:
    """Clone lenhart2015.osim, optionally weld neckhead + lump arms into torso, and attach the 35 Scherpereel markers."""
    import opensim as osim

    model = osim.Model(str(base_model_path))
    model.finalizeConnections()

    if simplify_upper:
        simplify_upper_limb(model, lump_arms=True, weld_neckhead=True)

    _connect_mesh_scale_frames(model)

    # Reference locations from lenhart2015.osim (verified directly from XML)
    # Format: name -> (parent_body_path, (x, y, z), fixed_during_marker_placement)
    scherpereel_markers: dict[str, tuple[str, tuple[float, float, float], bool]] = {
        # Torso
        "LSHO": ("/bodyset/torso", (-0.0259, 0.3754, -0.1928), True),
        "STRN": ("/bodyset/torso", (0.0650, 0.3100, 0.0000), False),
        "C7": ("/bodyset/torso", (-0.0850, 0.4300, 0.0000), True),
        # Pelvis
        "RASI": ("/bodyset/pelvis", (0.0467, -0.0002, 0.1266), True),
        "LASI": ("/bodyset/pelvis", (0.0427, 0.0017, -0.1287), True),
        "RPSI": ("/bodyset/pelvis", (-0.1965, 0.0285, 0.0516), True),
        "LPSI": ("/bodyset/pelvis", (-0.1932, 0.0372, -0.0542), True),
        # Right femur (anatomical + cluster)
        "RGTR": ("/bodyset/femur_r", (-0.0100, -0.0100, 0.1050), False),
        "RKNE": ("/bodyset/femur_r", (0.0013, -0.3667, 0.0702), True),
        "RMKNE": ("/bodyset/femur_r", (0.0013, -0.3667, -0.0550), True),
        "RTHC": ("/bodyset/femur_r", (0.0847, -0.1518, 0.0941), False),
        "RTHL": ("/bodyset/femur_r", (-0.0675, -0.1486, 0.0739), False),
        "RTHR": ("/bodyset/femur_r", (-0.0654, -0.2222, 0.0589), False),
        # Left femur (anatomical + cluster)
        "LGTR": ("/bodyset/femur_l", (-0.0100, -0.0100, -0.1050), False),
        "LKNE": ("/bodyset/femur_l", (0.0000, -0.3701, -0.0555), True),
        "LMKNE": ("/bodyset/femur_l", (0.0000, -0.3701, 0.0555), True),
        "LTHC": ("/bodyset/femur_l", (0.0813, -0.1808, -0.0892), False),
        "LTHL": ("/bodyset/femur_l", (0.0950, -0.2585, -0.0653), False),
        "LTHR": ("/bodyset/femur_l", (-0.0649, -0.1951, -0.0700), False),
        # Right tibia (anatomical + cluster)
        "RANK": ("/bodyset/tibia_r", (-0.0085, -0.3963, 0.0493), True),
        "RMANK": ("/bodyset/tibia_r", (-0.0085, -0.3963, -0.0450), True),
        "RSHC": ("/bodyset/tibia_r", (0.0282, -0.1278, 0.0885), False),
        "RSHL": ("/bodyset/tibia_r", (0.0280, -0.2013, 0.0740), False),
        "RSHR": ("/bodyset/tibia_r", (-0.0834, -0.1179, 0.0469), False),
        # Left tibia (anatomical + cluster)
        "LANK": ("/bodyset/tibia_l", (0.0023, -0.3875, -0.0469), True),
        "LMANK": ("/bodyset/tibia_l", (0.0023, -0.3875, 0.0450), True),
        "LSHC": ("/bodyset/tibia_l", (0.0449, -0.0849, -0.0678), False),
        "LSHL": ("/bodyset/tibia_l", (-0.0655, -0.0789, -0.0486), False),
        "LSHR": ("/bodyset/tibia_l", (-0.0731, -0.1563, -0.0536), False),
        # Right foot
        "RCAL": ("/bodyset/calcn_r", (-0.0252, 0.0181, -0.0101), True),
        "RMT5": ("/bodyset/calcn_r", (0.1734, -0.0001, 0.0628), True),
        "RMT1": ("/bodyset/calcn_r", (0.1900, 0.0050, -0.0450), True),
        # Left foot
        "LCAL": ("/bodyset/calcn_l", (-0.0252, 0.0181, 0.0101), True),
        "LMT5": ("/bodyset/calcn_l", (0.1601, 0.0052, -0.0664), True),
        "LMT1": ("/bodyset/calcn_l", (0.1900, 0.0050, 0.0450), True),
    }

    # Replace existing marker set cleanly so only Scherpereel 2023 markers are present
    mset = model.updMarkerSet()
    mset.clearAndDestroy()
    for mname, (frame_path, loc, fixed) in scherpereel_markers.items():
        m = osim.Marker()
        m.setName(mname)
        m.setParentFrameName(frame_path)
        m.set_location(osim.Vec3(loc[0], loc[1], loc[2]))
        m.set_fixed(fixed)
        model.addMarker(m)

    model.finalizeConnections()
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.printToXML(str(out_model_path))
    print(f"Saved lenhart2015 model with 35 Scherpereel markers to {out_model_path}")


def _run_scale_tool(
    marker_model_path: Path,
    static_trc_path: Path,
    static_t0: float,
    static_t1: float,
    subject_mass: float,
    scaled_model_path: Path,
    scale_setup_xml: Path,
    simplify_upper: bool = True,
) -> None:
    """Generate ScaleTool XML and scale lenhart2015 to AB05."""
    import opensim as osim

    # Lock secondary 6-DOF knee/PFJ (and upper-limb coords if kept) during static pose fitting
    locked_coords = [
        "knee_add_r", "knee_rot_r", "knee_tx_r", "knee_ty_r", "knee_tz_r",
        "pf_flex_r", "pf_rot_r", "pf_tilt_r", "pf_tx_r", "pf_ty_r", "pf_tz_r",
        "mtp_angle_r", "mtp_angle_l",
    ]
    if not simplify_upper:
        locked_coords.extend([
            "neck_ext", "neck_latbend", "neck_rot",
            "arm_add_r", "arm_flex_r", "arm_rot_r", "elbow_flex_r", "pro_sup_r", "wrist_flex_r",
            "arm_add_l", "arm_flex_l", "arm_rot_l", "elbow_flex_l", "pro_sup_l", "wrist_flex_l",
        ])
    coord_tasks = "\n".join(
        f"""          <IKCoordinateTask name="{c}">
            <apply>true</apply>
            <weight>1000</weight>
            <value_type>default_value</value_type>
            <value>0</value>
          </IKCoordinateTask>"""
        for c in locked_coords
    )

    anatomical_markers = [
        ("RASI", 10), ("LASI", 10), ("RPSI", 10), ("LPSI", 10),
        ("C7", 5), ("STRN", 5), ("LSHO", 5),
        ("RGTR", 2), ("LGTR", 2),
        ("RKNE", 10), ("RMKNE", 10), ("LKNE", 10), ("LMKNE", 10),
        ("RANK", 10), ("RMANK", 10), ("LANK", 10), ("LMANK", 10),
        ("RCAL", 10), ("RMT1", 5), ("RMT5", 5),
        ("LCAL", 10), ("LMT1", 5), ("LMT5", 5),
        ("RTHC", 1), ("RTHL", 1), ("RTHR", 1),
        ("LTHC", 1), ("LTHL", 1), ("LTHR", 1),
        ("RSHC", 1), ("RSHL", 1), ("RSHR", 1),
        ("LSHC", 1), ("LSHL", 1), ("LSHR", 1),
    ]
    marker_tasks = "\n".join(
        f"""          <IKMarkerTask name="{m}">
            <apply>true</apply>
            <weight>{w}</weight>
          </IKMarkerTask>"""
        for m, w in anatomical_markers
    )

    torso_scale_bodies = [
        "torso",
        "neckhead",
    ]
    if not simplify_upper:
        torso_scale_bodies.extend([
            "humerus_r", "ulna_r", "radius_r", "hand_r",
            "humerus_l", "ulna_l", "radius_l", "hand_l",
        ])
    torso_body_scales = "\n".join(
        f'                <BodyScale name="{b}"><axes>X Y Z</axes></BodyScale>'
        for b in torso_scale_bodies
    )

    xml_text = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <ScaleTool name="AB05_scale">
    <mass>{subject_mass:.3f}</mass>
    <height>-1</height>
    <age>-1</age>
    <GenericModelMaker>
      <model_file>{marker_model_path.name}</model_file>
    </GenericModelMaker>
    <ModelScaler>
      <apply>true</apply>
      <scaling_order>measurements</scaling_order>
      <MeasurementSet>
        <objects>
          <Measurement name="pelvis">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>RASI LASI</markers></MarkerPair>
                <MarkerPair><markers>RASI RPSI</markers></MarkerPair>
                <MarkerPair><markers>LASI LPSI</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="pelvis"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="torso">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>RPSI C7</markers></MarkerPair>
                <MarkerPair><markers>LPSI C7</markers></MarkerPair>
                <MarkerPair><markers>LASI LSHO</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
{torso_body_scales}
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="femur_r">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>RASI RKNE</markers></MarkerPair>
                <MarkerPair><markers>RGTR RKNE</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="femur_r"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="femur_distal_r"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="patella_r"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="femur_l">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>LASI LKNE</markers></MarkerPair>
                <MarkerPair><markers>LGTR LKNE</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="femur_l"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="patella_l"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="tibia_r">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>RKNE RANK</markers></MarkerPair>
                <MarkerPair><markers>RMKNE RMANK</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="tibia_r"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="tibia_proximal_r"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="tibia_l">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>LKNE LANK</markers></MarkerPair>
                <MarkerPair><markers>LMKNE LMANK</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="tibia_l"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="foot_r">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>RCAL RMT5</markers></MarkerPair>
                <MarkerPair><markers>RCAL RMT1</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="talus_r"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="calcn_r"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="toes_r"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
          <Measurement name="foot_l">
            <apply>true</apply>
            <MarkerPairSet>
              <objects>
                <MarkerPair><markers>LCAL LMT5</markers></MarkerPair>
                <MarkerPair><markers>LCAL LMT1</markers></MarkerPair>
              </objects>
            </MarkerPairSet>
            <BodyScaleSet>
              <objects>
                <BodyScale name="talus_l"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="calcn_l"><axes>X Y Z</axes></BodyScale>
                <BodyScale name="toes_l"><axes>X Y Z</axes></BodyScale>
              </objects>
            </BodyScaleSet>
          </Measurement>
        </objects>
      </MeasurementSet>
      <marker_file>{static_trc_path.name}</marker_file>
      <time_range>{static_t0:.4f} {static_t1:.4f}</time_range>
      <preserve_mass_distribution>true</preserve_mass_distribution>
      <output_model_file>Unassigned</output_model_file>
      <output_scale_file>AB05_scale_factors.xml</output_scale_file>
    </ModelScaler>
    <MarkerPlacer>
      <apply>true</apply>
      <IKTaskSet>
        <objects>
{marker_tasks}
{coord_tasks}
        </objects>
      </IKTaskSet>
      <marker_file>{static_trc_path.name}</marker_file>
      <time_range>{static_t0:.4f} {static_t1:.4f}</time_range>
      <output_model_file>{scaled_model_path.name}</output_model_file>
      <output_motion_file>static_pose_ik.mot</output_motion_file>
      <max_marker_movement>-1</max_marker_movement>
    </MarkerPlacer>
  </ScaleTool>
</OpenSimDocument>
"""
    scale_setup_xml.write_text(xml_text, encoding="utf-8")
    # Absolute path: ScaleTool chdirs into the setup file's directory and then also
    # prefixes output files with that directory, so a relative path gets doubled.
    tool = osim.ScaleTool(str(scale_setup_xml.resolve()))
    ok = tool.run()
    if not ok:
        raise RuntimeError(f"OpenSim ScaleTool failed for {scale_setup_xml}")
    print(f"Scaled model saved to {scaled_model_path}")
    _check_contact_mesh_scaling(scaled_model_path)


def _connect_mesh_scale_frames(model: Any) -> None:
    """Point each Smith2018ContactMesh `scale_frame` socket at the body the mesh is on.

    Upstream lenhart2015.osim ships with `socket_scale_frame` = /ground. Ground is
    never in the ScaleTool's ScaleSet, so the cartilage meshes would keep
    scale_factors = 1 while the bones they sit on are scaled.
    """
    import opensim as osim

    model.finalizeConnections()
    cg = model.updContactGeometrySet()
    changed = False
    for i in range(cg.getSize()):
        mesh = osim.Smith2018ContactMesh.safeDownCast(cg.get(i))
        if mesh is None:
            continue
        body_path = mesh.getFrame().findBaseFrame().getAbsolutePathString()
        socket = mesh.updSocket("scale_frame")
        current = socket.getConnecteePath()
        if current != body_path:
            print(f"  Contact mesh '{mesh.getName()}': scale_frame {current} -> {body_path}")
            socket.setConnecteePath(body_path)
            changed = True
    if changed:
        model.finalizeConnections()


def _check_contact_mesh_scaling(scaled_model_path: Path) -> None:
    """Fail if any Smith2018ContactMesh kept scale_factors = 1 (or <= 0) after scaling.

    Cartilage meshes are scaled through their `scale_frame` socket at ScaleTool time;
    unscaled meshes would make the contact model (and any surrogate trained on it)
    use the generic cartilage geometry on the subject's bones.
    """
    import opensim as osim

    model = osim.Model(str(scaled_model_path))
    model.finalizeFromProperties()
    cg_set = model.getContactGeometrySet()
    unscaled: list[str] = []
    for i in range(cg_set.getSize()):
        mesh = osim.Smith2018ContactMesh.safeDownCast(cg_set.get(i))
        if mesh is None:
            continue
        sf = mesh.get_scale_factors()
        vals = [float(sf.get(k)) for k in range(3)]
        print(f"  Contact mesh '{mesh.getName()}' scale_factors = {[round(v, 4) for v in vals]}")
        if all(abs(v - 1.0) < 1e-9 for v in vals) or any(v <= 0.0 for v in vals):
            unscaled.append(mesh.getName())
    if unscaled:
        raise RuntimeError(
            "Smith2018ContactMesh(es) not scaled (scale_factors == 1 or <= 0): "
            f"{', '.join(unscaled)}. Check their scale_frame sockets and the ScaleSet."
        )


def _run_ik_tool(
    scaled_model_path: Path,
    jump_trc_path: Path,
    t0: float,
    t1: float,
    ik_output_sto: Path,
    ik_setup_xml: Path,
    simplify_upper: bool = True,
    ik_method: str = "comak",
    comak_opts: dict | None = None,
    ik_accuracy: float = 1e-5,
) -> None:
    """Run inverse kinematics on jump_1.trc.

    ik_method="comak" (default) replicates OpenSim-JAM's COMAKInverseKinematicsTool:
    a passive settle + knee-flexion sweep forward simulation gives spline functions of
    the knee/PFJ secondary coordinates vs knee_flex_r, which are added as
    CoordinateCouplerConstraints before ordinary marker IK (see comak_ik.py).

    ik_method="locked" holds the secondary DOFs at their default values (locked in the
    IK model). Either way nothing is pinned with heavily weighted coordinate tasks any
    more: weight-1000 tasks made the IK objective badly scaled, so the solver stalled
    for several frames and then jumped (2.7 cm RMS marker error).
    """
    import opensim as osim

    locked_coords = [
        "knee_add_r", "knee_rot_r", "knee_tx_r", "knee_ty_r", "knee_tz_r",
        "pf_flex_r", "pf_rot_r", "pf_tilt_r", "pf_tx_r", "pf_ty_r", "pf_tz_r",
        "mtp_angle_r", "mtp_angle_l",
    ]
    if not simplify_upper:
        locked_coords.extend([
            "neck_ext", "neck_latbend", "neck_rot",
            "arm_add_r", "arm_flex_r", "arm_rot_r", "elbow_flex_r", "pro_sup_r", "wrist_flex_r",
            "arm_add_l", "arm_flex_l", "arm_rot_l", "elbow_flex_l", "pro_sup_l", "wrist_flex_l",
        ])

    ik_model_path = scaled_model_path
    if ik_method == "comak":
        from comak_ik import (
            COMAK_SECONDARY_COORDS,
            run_secondary_constraint_sim,
            summarize_functions,
            write_constrained_model,
            write_function_set,
        )

        comak_dir = ik_output_sto.parent / "comak_ik"
        functions = run_secondary_constraint_sim(
            scaled_model_path, comak_dir, **(comak_opts or {})
        )
        summarize_functions(functions)
        tmp_model = osim.Model(str(scaled_model_path))
        coord_paths = {
            n: tmp_model.getCoordinateSet().get(n).getAbsolutePathString() for n in functions
        }
        del tmp_model
        write_function_set(
            comak_dir / "secondary_coordinate_constraint_functions.xml", functions, coord_paths
        )
        ik_model_path = ik_output_sto.parent / f"{scaled_model_path.stem}_comak_ik_constrained.osim"
        write_constrained_model(scaled_model_path, ik_model_path, functions)
        print(f"COMAK-IK constrained model: {ik_model_path}", flush=True)
        locked_coords = [c for c in locked_coords if c not in COMAK_SECONDARY_COORDS]
    elif ik_method != "locked":
        raise ValueError(f"Unknown ik_method {ik_method!r} (use 'comak' or 'locked').")

    # Higher weight on rigid-segment clusters + anatomical landmarks during dynamic landing
    marker_weights = [
        ("RASI", 10), ("LASI", 10), ("RPSI", 10), ("LPSI", 10),
        ("C7", 5), ("STRN", 5), ("LSHO", 5),
        ("RTHC", 10), ("RTHL", 10), ("RTHR", 10),
        ("LTHC", 10), ("LTHL", 10), ("LTHR", 10),
        ("RKNE", 5), ("RMKNE", 2), ("LKNE", 5), ("LMKNE", 2),
        ("RSHC", 10), ("RSHL", 10), ("RSHR", 10),
        ("LSHC", 10), ("LSHL", 10), ("LSHR", 10),
        ("RANK", 5), ("RMANK", 2), ("LANK", 5), ("LMANK", 2),
        ("RCAL", 10), ("RMT1", 5), ("RMT5", 5),
        ("LCAL", 10), ("LMT1", 5), ("LMT5", 5),
    ]
    marker_tasks = "\n".join(
        f"""        <IKMarkerTask name="{m}">
          <apply>true</apply>
          <weight>{w}</weight>
        </IKMarkerTask>"""
        for m, w in marker_weights
    )

    scaled_abs = str(Path(ik_model_path).resolve())
    trc_abs = str(jump_trc_path.resolve())
    ik_abs = str(ik_output_sto.resolve())

    xml_text = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <InverseKinematicsTool>
    <model_file>{scaled_abs}</model_file>
    <marker_file>{trc_abs}</marker_file>
    <time_range>{t0:.4f} {t1:.4f}</time_range>
    <output_motion_file>{ik_abs}</output_motion_file>
    <report_errors>true</report_errors>
    <report_marker_locations>false</report_marker_locations>
    <accuracy>{ik_accuracy:g}</accuracy>
    <IKTaskSet>
      <objects>
{marker_tasks}
      </objects>
    </IKTaskSet>
  </InverseKinematicsTool>
</OpenSimDocument>
"""
    ik_setup_xml.write_text(xml_text, encoding="utf-8")
    ik = osim.InverseKinematicsTool(str(ik_setup_xml.resolve()))
    # Keep ik_model alive in a local variable; setModel() stores a non-owning C++ reference.
    ik_model = osim.Model(scaled_abs)
    coord_set = ik_model.updCoordinateSet()
    locked = []
    for name in locked_coords:
        if coord_set.contains(name):
            coord_set.get(name).set_locked(True)
            locked.append(name)
    ik_model.finalizeConnections()
    print(f"IK: locked {len(locked)} coordinate(s) at their default values: {', '.join(locked)}")
    ik.setModel(ik_model)
    ok = ik.run()
    if not ok:
        raise RuntimeError(f"OpenSim InverseKinematicsTool failed for {ik_setup_xml}")
    print(f"Inverse kinematics saved to {ik_output_sto}")
    _report_ik_smoothness(ik_output_sto)


def _report_ik_smoothness(ik_sto: Path) -> None:
    """Flag IK stalls: frames where a moving joint angle does not change, then jumps."""
    import opensim as osim

    table = osim.TimeSeriesTable(str(ik_sto))
    labels = list(table.getColumnLabels())
    n = table.getNumRows()
    in_deg = table.hasTableMetaDataKey("inDegrees") and (
        str(table.getTableMetaDataString("inDegrees")).strip().lower() == "yes"
    )
    print("IK smoothness (frame-to-frame steps, deg):")
    worst_stall = 0.0
    for name in ("hip_flex_r", "knee_flex_r", "ankle_flex_r", "hip_flex_l", "lumbar_ext"):
        if name not in labels:
            continue
        col = table.getDependentColumn(name)
        q = np.array([float(col[i]) for i in range(n)])
        if not in_deg:
            q = np.degrees(q)
        step = np.abs(np.diff(q))
        moving = step.max() > 1.0
        stall_frac = float(np.mean(step < 0.02 * step.max())) if moving else 0.0
        worst_stall = max(worst_stall, stall_frac)
        print(f"  {name:14s} median {np.median(step):6.3f}  max {step.max():6.3f}  "
              f"near-zero steps {100 * stall_frac:5.1f}%")
    if worst_stall > 0.25:
        print("WARNING: IK joint angles hold for several frames and then jump (solver stalling). "
              "Check marker weights / accuracy before using this IK as a tracking reference.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess Scherpereel 2023 AB05 static + jump C3Ds for OpenSim-JAM + Moco."
    )
    parser.add_argument("--base-model", required=True, type=Path, help="Path to lenhart2015.osim.")
    parser.add_argument("--static-c3d", required=True, type=Path, help="Path to static_3.c3d.")
    parser.add_argument("--jump-c3d", required=True, type=Path, help="Path to jump_1.c3d.")
    parser.add_argument(
        "--subject-mass",
        type=float,
        default=75.0,
        help="Participant mass in kg (update with AB05 mass from Scherpereel 2023 metadata if known).",
    )
    parser.add_argument(
        "--landing-plates",
        type=int,
        nargs="+",
        default=[4, 3],
        help="Force plate numbers contacted during the forward jump landing (default: 4 3).",
    )
    parser.add_argument(
        "--landing-index",
        type=int,
        default=0,
        help="0-based index of the contact bout on --landing-plates to crop and export (default: 0).",
    )
    parser.add_argument(
        "--pre-pad",
        type=float,
        default=0.05,
        help="Seconds before initial contact to include in the cropped landing window (default: 0.05 s).",
    )
    parser.add_argument(
        "--post-duration",
        type=float,
        default=0.35,
        help="Seconds after initial contact (load acceptance) to include in the cropped window (default: 0.35 s).",
    )
    parser.add_argument("--crop-t0", type=float, default=None, help="Optional manual crop start time (s).")
    parser.add_argument("--crop-t1", type=float, default=None, help="Optional manual crop end time (s).")
    parser.add_argument(
        "--rot-x",
        type=float,
        default=-90.0,
        help="Lab-to-OpenSim X rotation in degrees (default -90 maps Vicon Z-up -> OpenSim Y-up).",
    )
    parser.add_argument(
        "--rot-y",
        type=float,
        default=0.0,
        help="Optional additional rotation about OpenSim Y (vertical) in degrees.",
    )
    parser.add_argument("--marker-cutoff", type=float, default=6.0, help="Marker low-pass cutoff (Hz).")
    parser.add_argument("--grf-cutoff", type=float, default=20.0, help="GRF low-pass cutoff (Hz).")
    parser.add_argument("--grf-threshold", type=float, default=20.0, help="Vertical GRF contact threshold (N).")
    parser.add_argument(
        "--simplify-upper-limb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Weld torso_neckhead and lump arm masses/inertias into torso while removing arm bodies/joints (default: True).",
    )
    parser.add_argument(
        "--ik-method",
        choices=["comak", "locked"],
        default="comak",
        help=(
            "comak (default): COMAK-IK secondary constraint simulation + coupled IK (comak_ik.py). "
            "locked: hold the knee/PFJ secondary coordinates at their defaults during IK."
        ),
    )
    parser.add_argument("--ik-accuracy", type=float, default=1e-5,
                        help="InverseKinematicsTool accuracy (COMAK default 1e-5).")
    parser.add_argument("--comak-sweep-range", type=float, nargs=2, default=[0.0, 100.0],
                        metavar=("START_DEG", "STOP_DEG"),
                        help="knee_flex_r sweep range for the COMAK-IK constraint simulation (deg).")
    parser.add_argument("--comak-sweep-time", type=float, default=1.0,
                        help="Duration of the quadratic knee-flexion sweep (s, COMAK default 1.0).")
    parser.add_argument("--comak-settle-threshold", type=float, default=1e-5,
                        help="Settle until max secondary change per 0.01 s step is below this (COMAK 1e-5).")
    parser.add_argument("--comak-integrator-accuracy", type=float, default=1e-6,
                        help="Integrator accuracy for the settle/sweep simulations (COMAK default 1e-6).")
    parser.add_argument("--comak-step-limit", type=int, default=-1,
                        help="Integrator internal step limit (-1 = none, COMAK default).")
    parser.add_argument("--comak-num-points", type=int, default=20,
                        help="Spline interpolation points per secondary coordinate (COMAK default 20).")
    parser.add_argument("--skip-scale-ik", action="store_true", help="Only export .trc, .mot, and ExternalLoads XML.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for processed files.")
    return parser.parse_args()


def main() -> None:
    import opensim as osim

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rot = _rotation_matrix_y(args.rot_y) @ _rotation_matrix_x(args.rot_x)

    # 1. Process static_3.c3d
    print(f"Reading static C3D: {args.static_c3d}")
    s_times, s_markers_raw, _, _ = _load_c3d_markers_and_forces(
        args.static_c3d, need_forces=False
    )
    s_fs = 1.0 / float(np.median(np.diff(s_times))) if len(s_times) > 1 else 200.0
    s_markers, s_scale = _apply_rotation_and_units(s_markers_raw, rot)
    s_markers = _fix_swapped_torso_markers(s_markers, "static_3")
    for k in s_markers:
        s_markers[k] = _butter_lowpass_zero_lag(s_markers[k], args.marker_cutoff, s_fs, order=5)

    # Sanity-check vertical height from C7 to RCAL
    if "C7" in s_markers and "RCAL" in s_markers:
        h_est = float(np.nanmedian(s_markers["C7"][:, 1] - s_markers["RCAL"][:, 1]))
        print(f"Static vertical C7-to-RCAL height = {h_est:.3f} m (unit_scale={s_scale:g})")

    static_trc = args.output_dir / "static_3_fixed.trc"
    _write_trc(static_trc, s_times, s_markers, s_fs)
    print(f"Wrote static TRC to {static_trc}")

    # 2. Process jump_1.c3d
    print(f"\nReading jump C3D: {args.jump_c3d}")
    j_times, j_markers_raw, f_times, f_dict = _load_c3d_markers_and_forces(
        args.jump_c3d, need_forces=True
    )
    if f_times is None or f_dict is None:
        raise RuntimeError(f"No force plate data found in {args.jump_c3d}")
    j_fs = 1.0 / float(np.median(np.diff(j_times))) if len(j_times) > 1 else 200.0
    j_markers, _ = _apply_rotation_and_units(j_markers_raw, rot)
    j_markers = _fix_swapped_torso_markers(j_markers, "jump_1")
    for k in j_markers:
        j_markers[k] = _butter_lowpass_zero_lag(j_markers[k], args.marker_cutoff, j_fs, order=5)

    mot_path = args.output_dir / "jump_1_grf.mot"
    ext_loads_xml = args.output_dir / "jump_1_external_loads.xml"
    t_touchdown, t_bout_end, win_start, win_end, plate_map = _extract_and_write_grf(
        f_times=f_times,
        f_dict=f_dict,
        rot=rot,
        landing_plates=args.landing_plates,
        markers=j_markers,
        marker_times=j_times,
        mot_path=mot_path,
        ext_loads_xml_path=ext_loads_xml,
        grf_cutoff_hz=args.grf_cutoff,
        grf_threshold_n=args.grf_threshold,
        landing_index=args.landing_index,
        pre_pad_s=args.pre_pad,
        post_duration_s=args.post_duration,
        crop_t0=args.crop_t0,
        crop_t1=args.crop_t1,
    )

    # Crop markers to the exact same landing window [win_start, win_end] (after full-trial filtering)
    j_times_crop, j_markers_crop = _crop_markers(j_times, j_markers, win_start, win_end)
    jump_trc = args.output_dir / "jump_1.trc"
    _write_trc(jump_trc, j_times_crop, j_markers_crop, j_fs)
    print(f"Wrote cropped jump TRC ({len(j_times_crop)} frames) to {jump_trc}")

    summary: dict[str, Any] = {
        "static_trc": str(static_trc),
        "jump_trc": str(jump_trc),
        "grf_mot": str(mot_path),
        "external_loads_xml": str(ext_loads_xml),
        "landing_plate_assignment": {str(k): v for k, v in plate_map.items()},
        "landing_bout_index": args.landing_index,
        "landing_touchdown_t": t_touchdown,
        "landing_bout_end_t": t_bout_end,
        "cropped_window": [win_start, win_end],
        "recommended_moco_t0": win_start,
        "recommended_moco_t1": win_end,
    }

    if not args.skip_scale_ik:
        marker_model = args.output_dir / "lenhart2015_scherpereel_markers.osim"
        scaled_model = args.output_dir / "lenhart2015_AB05_scaled.osim"
        ik_sto = args.output_dir / "jump_1_ik.sto"

        _add_scherpereel_markers_to_lenhart(
            args.base_model, marker_model, simplify_upper=args.simplify_upper_limb
        )

        # Use middle 0.5 s of static trial for scaling
        s_mid = 0.5 * (float(s_times[0]) + float(s_times[-1]))
        s_t0 = max(float(s_times[0]), s_mid - 0.25)
        s_t1 = min(float(s_times[-1]), s_mid + 0.25)

        _run_scale_tool(
            marker_model_path=marker_model,
            static_trc_path=static_trc,
            static_t0=s_t0,
            static_t1=s_t1,
            subject_mass=args.subject_mass,
            scaled_model_path=scaled_model,
            scale_setup_xml=args.output_dir / "setup_scale_AB05.xml",
            simplify_upper=args.simplify_upper_limb,
        )

        _run_ik_tool(
            scaled_model_path=scaled_model,
            jump_trc_path=jump_trc,
            t0=float(j_times_crop[0]),
            t1=float(j_times_crop[-1]),
            ik_output_sto=ik_sto,
            ik_setup_xml=args.output_dir / "setup_ik_jump_1.xml",
            simplify_upper=args.simplify_upper_limb,
            ik_method=args.ik_method,
            ik_accuracy=args.ik_accuracy,
            comak_opts=dict(
                start_deg=args.comak_sweep_range[0],
                stop_deg=args.comak_sweep_range[1],
                sweep_time=args.comak_sweep_time,
                settle_threshold=args.comak_settle_threshold,
                accuracy=args.comak_integrator_accuracy,
                step_limit=args.comak_step_limit,
                num_points=args.comak_num_points,
            ),
        )
        summary["scaled_model"] = str(scaled_model)
        summary["ik_sto"] = str(ik_sto)

    summary_path = args.output_dir / "prep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Preprocessing Complete ({summary_path}) ===")
    print(f"Selected landing bout #{args.landing_index}: touchdown={t_touchdown:.4f} s, end={t_bout_end:.4f} s")
    print(
        f"Cropped landing window (TRC/GRF/IK/Moco): --t0 {win_start:.4f} --t1 {win_end:.4f}"
    )


if __name__ == "__main__":
    main()
