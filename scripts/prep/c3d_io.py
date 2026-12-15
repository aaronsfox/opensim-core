"""C3D input/output helpers shared by the data-prep scripts.

- read_c3d: markers + force plates (pure-Python reader, no ezc3d needed).
- Force plates come back per plate as GRF on the body (f), centre of pressure
  (p) and free moment (m) in the lab frame.
- process_grf: rotate to OpenSim, filter force and moment about the lab origin
  (continuous through flight, unlike COP), then recompute COP and free torque
  on the plate surface from the filtered signals.
- write_trc / write_grf_mot / write_external_loads: OpenSim files.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np


def read_c3d_pure_python(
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


def read_c3d(c3d_path: Path, need_forces: bool = True):
    """Markers and force plates from a C3D file (pure-Python reader).

    One reader everywhere (opensim.C3DFileAdapter needs an ezc3d build, which the
    container does not have), so local and HPC prep give identical files.
    Returns marker_times, {label: (N,3)} (C3D units, usually mm), force_times,
    {f<i>, p<i>, m<i>: (N,3)} or None: lab-frame GRF on the body (N), COP
    (C3D length units) and free moment (N*length).
    """
    m_times, markers, f_times, forces = read_c3d_pure_python(Path(c3d_path))
    if not need_forces:
        return m_times, markers, None, None
    return m_times, markers, f_times, forces


def butter_lowpass(data: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 4) -> np.ndarray:
    """Zero-lag Butterworth low-pass per column; interpolates across NaN gaps."""
    from scipy.signal import butter, filtfilt

    out = np.array(data, dtype=np.float64, copy=True)
    squeeze = out.ndim == 1
    if squeeze:
        out = out[:, None]
    nyq = 0.5 * fs_hz
    if cutoff_hz <= 0 or cutoff_hz >= nyq or out.shape[0] < 3 * (order + 1):
        return out[:, 0] if squeeze else out
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    idx = np.arange(out.shape[0])
    for c in range(out.shape[1]):
        s = out[:, c]
        ok = np.isfinite(s)
        if ok.sum() < 3 * (order + 1):
            continue
        if not ok.all():
            s = np.interp(idx, idx[ok], s[ok])
        out[:, c] = filtfilt(b, a, s)
    return out[:, 0] if squeeze else out


def length_scale(markers: dict[str, np.ndarray]) -> float:
    """1e-3 if the data look like mm (median marker distance from origin > 10)."""
    norms = [np.nanmedian(np.linalg.norm(a, axis=1)) for a in markers.values()
             if np.isfinite(a).any()]
    return 1e-3 if norms and float(np.median(norms)) > 10.0 else 1.0


def markers_to_opensim(markers: dict[str, np.ndarray], rot: np.ndarray,
                       scale: float) -> dict[str, np.ndarray]:
    """Lab -> OpenSim frame (rows of rot = OpenSim axes in lab coords), units -> m.

    Exact (0,0,0) samples are treated as gaps.
    """
    out = {}
    for lbl, arr in markers.items():
        a = np.array(arr, dtype=np.float64, copy=True)
        a[np.linalg.norm(a, axis=1) < 1e-9] = np.nan
        out[lbl] = (a * scale) @ rot.T
    return out


def process_grf(f_times: np.ndarray, forces: dict[str, np.ndarray], plate: int,
                rot: np.ndarray, scale: float, cutoff_hz: float,
                threshold_n: float = 20.0) -> dict[str, np.ndarray]:
    """One plate -> filtered OpenSim-frame GRF, COP and free torque.

    Returns {"time", "force", "cop", "torque", "fy_raw"} (N, m, N*m), with
    force/torque zeroed and COP held at the last valid point while the
    filtered vertical force is below threshold_n.
    """
    fs = 1.0 / float(np.median(np.diff(f_times)))
    f = forces[f"f{plate}"] @ rot.T
    p = (forces[f"p{plate}"] * scale) @ rot.T
    m = (forces[f"m{plate}"] * scale) @ rot.T
    # GRF on the body has a positive vertical (OpenSim +Y) component in stance.
    loaded = np.abs(f[:, 1]) > 50.0
    if loaded.any() and float(np.median(f[loaded, 1])) < 0:
        f, m = -f, -m
    p = np.nan_to_num(p)
    fy_raw = f[:, 1].copy()

    # Moment about the lab origin is continuous through flight (COP is not).
    m_origin = np.cross(p, f) + m
    f_filt = butter_lowpass(f, cutoff_hz, fs)
    m_filt = butter_lowpass(m_origin, cutoff_hz, fs)

    # Plate surface height: median COP height while loaded.
    on = fy_raw > threshold_n
    h = float(np.median(p[on, 1])) if on.any() else 0.0

    cop = np.zeros_like(f_filt)
    torque = np.zeros_like(f_filt)
    active = f_filt[:, 1] > threshold_n
    fx, fy, fz = f_filt[:, 0], f_filt[:, 1], f_filt[:, 2]
    mx, my, mz = m_filt[:, 0], m_filt[:, 1], m_filt[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        px = (mz + h * fx) / fy
        pz = (h * fz - mx) / fy
    cop[:, 0], cop[:, 1], cop[:, 2] = px, h, pz
    torque[:, 1] = my - (pz * fx - px * fz)
    # Outside contact: no load; COP held at the nearest valid value.
    if active.any():
        first, last = np.argmax(active), len(active) - 1 - np.argmax(active[::-1])
        cop[:first] = cop[first]
        cop[last + 1:] = cop[last]
        gaps = ~active
        idx = np.arange(len(active))
        for k in (0, 2):
            cop[gaps, k] = np.interp(idx[gaps], idx[active], cop[active, k])
    else:
        cop[:] = 0.0
    f_filt[~active] = 0.0
    torque[~active] = 0.0
    cop[:, 1] = h
    return {"time": f_times, "force": f_filt, "cop": cop, "torque": torque, "fy_raw": fy_raw}


def write_trc(path: Path, times: np.ndarray, markers: dict[str, np.ndarray], rate_hz: float) -> None:
    """OpenSim .trc in metres; NaN samples written as blanks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(markers)
    n = len(times)
    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{rate_hz:.3f}\t{rate_hz:.3f}\t{n}\t{len(labels)}\tm\t{rate_hz:.3f}\t1\t{n}",
        "Frame#\tTime\t" + "\t\t\t".join(labels) + "\t\t",
        "\t\t" + "\t".join(f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(len(labels))),
        "",
    ]
    for r in range(n):
        row = [str(r + 1), f"{times[r]:.6f}"]
        for lbl in labels:
            xyz = markers[lbl][r]
            row.extend([f"{v:.6f}" for v in xyz] if np.all(np.isfinite(xyz)) else ["", "", ""])
        lines.append("\t".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_grf_mot(path: Path, grfs: dict[str, dict[str, np.ndarray]]) -> None:
    """GRF .mot with columns <name>_force_v{x,y,z}, <name>_force_p{x,y,z}, <name>_torque_{x,y,z}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(grfs)
    t = grfs[names[0]]["time"]
    cols, data = ["time"], [t[:, None]]
    for nm in names:
        g = grfs[nm]
        cols += [f"{nm}_force_v{a}" for a in "xyz"] + [f"{nm}_force_p{a}" for a in "xyz"] \
            + [f"{nm}_torque_{a}" for a in "xyz"]
        data += [g["force"], g["cop"], g["torque"]]
    mat = np.hstack(data)
    head = [path.name, "version=1", f"nRows={mat.shape[0]}", f"nColumns={mat.shape[1]}",
            "inDegrees=no", "endheader", "\t".join(cols)]
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(head) + "\n")
        np.savetxt(fh, mat, delimiter="\t", fmt="%.6f")


def write_external_loads(path: Path, mot_name: str, bodies: dict[str, str]) -> None:
    """ExternalLoads XML: {grf name in the .mot: body it is applied to}."""
    blocks = "\n".join(
        f"""      <ExternalForce name="{nm}">
        <applied_to_body>{body}</applied_to_body>
        <force_expressed_in_body>ground</force_expressed_in_body>
        <point_expressed_in_body>ground</point_expressed_in_body>
        <force_identifier>{nm}_force_v</force_identifier>
        <point_identifier>{nm}_force_p</point_identifier>
        <torque_identifier>{nm}_torque_</torque_identifier>
      </ExternalForce>""" for nm, body in bodies.items())
    path.write_text(f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <ExternalLoads name="{path.stem}">
    <objects>
{blocks}
    </objects>
    <datafile>{mot_name}</datafile>
  </ExternalLoads>
</OpenSimDocument>
""", encoding="utf-8")
