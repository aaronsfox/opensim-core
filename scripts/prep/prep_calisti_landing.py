"""Calisti et al. 2025 single-leg landing prep: scaling, standard IK, COMAK-IK.

Data: Calisti et al. 2025, Sci Data 12:1645, figshare 10.6084/m9.figshare.28890545
(CC BY 4.0). Model: OpenSim-JAM full-body Lenhart 2015 (jam-resources, the model
the COMAK walking reference uses; fetch with scripts/comak/fetch_jam_resources.sh).

Per subject (once):
  1. Generic Lenhart + Calisti marker set (Plug-in Gait full body, medial knee and
     ankle, GT, iliac crest, thigh/shank clusters) + fixed virtual joint-centre
     markers (HJC/KJC/AJC) -> models/lenhart2015_calisti.osim (+ Geometry copy).
  2. static.c3d -> static.trc with virtual joint centres: HJC by Harrington 2007
     (pelvis width/depth), KJC/AJC = epicondyle / malleolus midpoints.
  3. ScaleTool: segment lengths from joint centres (femur HJC-KJC, tibia KJC-AJC),
     knee bodies by their mean, pelvis by inter-ASIS width, foot HEE-TOE, torso
     ASI-SHO, arms SHO-ELB-WRA; mass
     from participant_log.xlsx; marker placement on the static pose with the knee
     secondaries, subtalar and MTP held at default. Cartilage meshes scale with
     their bones (scale_frame sockets fixed before scaling, checked after).
  4. COMAK-IK secondary-constraint sweep settings (settle + 0-100 deg knee flexion
     sweep, exampleWalking.m settings) on the scaled model; run with --run-comak-sweep.

Per landing trial (plate 1 for SLH):
  5. Initial contact (IC) = first sustained plate-1 vertical force > 20 N.
     Analysis window (COMAK / Moco) = [IC - pre, IC + post], default
     [IC - 50 ms, IC + 100 ms]. Processing window = analysis window padded by
     --pad (default 100 ms) each side; TRC, GRF and IK cover the processing window.
  6. Markers and GRF low-pass filtered on the full trial (default 15 Hz,
     3rd-order zero-lag Butterworth, as in Calisti et al.), then cropped.
     GRF applied to calcn_<side> from the trial name (_r_ / _l_).
  7. Standard IK (knee secondaries locked at default) -> results/<sub>/<trial>/ik.
  8. COMAK-IK settings (constrained IK with the subject's sweep functions) and
     COMAKTool settings over the analysis window; run COMAK-IK with
     --run-comak-ik (needs the sweep) and COMAKTool + inverse dynamics with
     --run-comak (needs COMAK-IK; summary in comak/<trial>_comak_summary.json;
                 then inverse dynamics and JointMechanicsTool -> joint_mechanics/).

Layout (project root default projects/calisti2025_landing):
  data/raw/<sub>/{static.c3d, <trial>.c3d}, data/raw/participant_log.xlsx
  data/processed/<sub>/{static.trc, <trial>.trc, <trial>_grf.mot,
                        <trial>_external_loads.xml, <trial>_landing.json}
  models/{Geometry, lenhart2015_calisti[_viz].osim, <sub>_*.osim, <sub>_comak_ik/}
         (*_viz.osim: bodies, joints, markers only, for standard OpenSim 4.6)
  results/<sub>/<trial>/{ik, comak_ik, comak, inverse_dynamics}

Example (repository root):
  python3 -u scripts/prep/prep_calisti_landing.py --subject sub14 --trials s14_SLH_f_r_t1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path, PurePosixPath

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "comak"))

import c3d_io  # noqa: E402
import model_prep as mp  # noqa: E402

def rel(path: Path, base: Path) -> str:
    """`path` relative to `base` (POSIX). Setup files store paths relative to their own
    folder (the OpenSim/COMAK tools chdir there when run from the file), so a project
    folder can be copied between machines unchanged."""
    import os

    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


JAM_MODEL_DIR = Path("projects/comak_walking/data/jam-resources/models/knee_healthy/lenhart2015")

# Marker weights for marker placement on the static trial (0 = not used).
STATIC_WEIGHTS = {
    "RASI": 10, "LASI": 10, "RPSI": 10, "LPSI": 10,
    "RHJC": 5, "LHJC": 5, "RKJC": 10, "LKJC": 10, "RAJC": 10, "LAJC": 10,
    "RKNE": 2, "RKNEM": 2, "LKNE": 2, "LKNEM": 2, "RANK": 2, "RANKM": 2, "LANK": 2, "LANKM": 2,
    "RHEE": 10, "RTOE": 10, "LHEE": 10, "LTOE": 10,
    "C7": 5, "CLAV": 5, "STRN": 2, "T10": 2, "RSHO": 5, "LSHO": 5,
    "RELB": 2, "LELB": 2, "RWRA": 2, "RWRB": 2, "LWRA": 2, "LWRB": 2,
    "RTHI1": 1, "RTHI2": 1, "RTHI3": 1, "RTHI4": 1, "LTHI1": 1, "LTHI2": 1, "LTHI3": 1, "LTHI4": 1,
    "RTIB1": 1, "RTIB2": 1, "RTIB3": 1, "RTIB4": 1, "LTIB1": 1, "LTIB2": 1, "LTIB3": 1, "LTIB4": 1,
    "RGT": 0, "LGT": 0, "RCI": 0, "LCI": 0, "RBAK": 0,
    "LFHD": 1, "RFHD": 1, "LBHD": 1, "RBHD": 1,
    "RUPA": 0, "LUPA": 0, "RFRM": 0, "LFRM": 0, "RFIN": 0, "LFIN": 0,
}

# Marker weights for the landing IK: clusters and foot markers carry the legs; skin
# markers over large soft tissue (GT, iliac crest, upper arm) low.
DYNAMIC_WEIGHTS = {
    "RASI": 10, "LASI": 10, "RPSI": 10, "LPSI": 10, "RCI": 1, "LCI": 1, "RGT": 1, "LGT": 1,
    "RTHI1": 10, "RTHI2": 10, "RTHI3": 10, "RTHI4": 10, "LTHI1": 5, "LTHI2": 5, "LTHI3": 5, "LTHI4": 5,
    "RKNE": 5, "RKNEM": 5, "LKNE": 2, "LKNEM": 2,
    "RTIB1": 10, "RTIB2": 10, "RTIB3": 10, "RTIB4": 10, "LTIB1": 5, "LTIB2": 5, "LTIB3": 5, "LTIB4": 5,
    "RANK": 5, "RANKM": 5, "LANK": 2, "LANKM": 2,
    "RHEE": 10, "RTOE": 10, "LHEE": 5, "LTOE": 5,
    "C7": 5, "T10": 2, "CLAV": 5, "STRN": 5, "RBAK": 1, "RSHO": 5, "LSHO": 5,
    "LFHD": 1, "RFHD": 1, "LBHD": 1, "RBHD": 1,
    "RUPA": 1, "LUPA": 1, "RELB": 2, "LELB": 2, "RFRM": 1, "LFRM": 1,
    "RWRA": 2, "RWRB": 2, "LWRA": 2, "LWRB": 2, "RFIN": 1, "LFIN": 1,
}
VIRTUAL = ["RHJC", "LHJC", "RKJC", "LKJC", "RAJC", "LAJC"]


# --------------------------------------------------------------------------- model

def build_marker_model(generic: Path, out_model: Path) -> None:
    """Generic Lenhart with the Calisti markers + fixed virtual joint-centre markers.

    Positions are set in the default pose in ground (x anterior, y up, z right)
    and stored body-local. Markers used for scaling come from the model's own
    landmarks (ASIS, PSIS, lateral epicondyle/malleolus, heel, acromion, elbow,
    wrist) or exact joint centres; the rest are approximate and are moved onto the
    subject by the ScaleTool marker placer.
    """
    import opensim as osim

    model = osim.Model(str(generic))
    s = model.initSystem()
    old = {model.getMarkerSet().get(i).getName(): model.getMarkerSet().get(i)
           for i in range(model.getMarkerSet().getSize())}

    def g(name):  # model marker in ground
        return mp.vec3(old[name].getLocationInGround(s))

    def body_of(name):
        return old[name].getParentFrame().findBaseFrame().getName()

    def jc(joint, child=False):
        j = model.getJointSet().get(joint)
        f = j.getChildFrame() if child else j.getParentFrame()
        return mp.vec3(f.getPositionInGround(s))

    mk: dict[str, tuple[str, np.ndarray]] = {}
    for side, S, sign in (("r", "R", 1.0), ("l", "L", -1.0)):
        knee_c = jc(f"knee_{side}", child=True)
        ankle_c = jc(f"ankle_{side}")
        hip_c = jc(f"hip_{side}")
        mtp_c = jc(f"mtp_{side}")
        knee_lat, ank_lat = g(f"{S}.Knee"), g(f"{S}.Ankle")
        mk[f"{S}ASI"] = ("pelvis", g(f"{S}.ASIS"))
        mk[f"{S}PSI"] = ("pelvis", g(f"{S}.PSIS"))
        mk[f"{S}KNE"] = (f"femur_{side}", knee_lat)
        mk[f"{S}KNEM"] = (f"femur_{side}", np.array([knee_lat[0], knee_lat[1], 2 * knee_c[2] - knee_lat[2]]))
        mk[f"{S}ANK"] = (f"tibia_{side}", ank_lat)
        mk[f"{S}ANKM"] = (f"tibia_{side}", np.array([ank_lat[0] + 0.005, ank_lat[1] + 0.01,
                                                     2 * ankle_c[2] - ank_lat[2]]))
        mk[f"{S}HEE"] = (f"calcn_{side}", g(f"{S}.Heel"))
        mk[f"{S}TOE"] = (f"calcn_{side}", mtp_c + np.array([0.0, 0.021, -0.005 * sign]))
        mk[f"{S}SHO"] = ("torso", g(f"{S}.Shoulder"))
        mk[f"{S}ELB"] = (body_of(f"{S}.Elbow"), g(f"{S}.Elbow"))
        mk[f"{S}WRA"] = (body_of(f"{S}.Wrist"), g(f"{S}.Wrist"))
        wrist_c = jc(f"radius_hand_{side}")
        mk[f"{S}WRB"] = (f"ulna_{side}", 2 * wrist_c - g(f"{S}.Wrist"))
        mk[f"{S}UPA"] = (body_of(f"{S}.Bicep"), g(f"{S}.Bicep"))
        mk[f"{S}FRM"] = (body_of(f"{S}.Forearm"), g(f"{S}.Forearm"))
        mk[f"{S}FIN"] = (f"hand_{side}", wrist_c + np.array([-0.005, -0.10, 0.01 * sign]))
        mk[f"{S}GT"] = (f"femur_{side}", hip_c + np.array([-0.01, -0.02, 0.08 * sign]))
        mk[f"{S}CI"] = ("pelvis", np.array([-0.03, 1.06, 0.14 * sign]))
        for k, (dx, dy) in enumerate(((0.03, 0.12), (-0.04, 0.12), (0.03, 0.04), (-0.04, 0.04)), start=1):
            mk[f"{S}THI{k}"] = (f"femur_{side}", np.array([knee_c[0] + dx, knee_c[1] + dy + 0.10, 0.15 * sign]))
            mk[f"{S}TIB{k}"] = (f"tibia_{side}", np.array([ankle_c[0] + dx, ankle_c[1] + dy + 0.14, 0.12 * sign]))
        mk[f"{S}FHD"] = ("neckhead", np.array([-0.06, 1.62, 0.05 * sign]))
        mk[f"{S}BHD"] = ("neckhead", np.array([-0.20, 1.60, 0.05 * sign]))
        # Virtual joint centres (fixed: the placer must not move them).
        mk[f"{S}HJC"] = (f"femur_{side}", hip_c)
        mk[f"{S}KJC"] = (f"femur_{side}", knee_c)
        mk[f"{S}AJC"] = (f"tibia_{side}", ankle_c)
    mk["C7"] = ("torso", np.array([-0.19, 1.44, 0.0]))
    mk["T10"] = ("torso", np.array([-0.21, 1.21, 0.0]))
    mk["CLAV"] = ("torso", 0.5 * (g("R.Clavicle") + g("L.Clavicle")))
    mk["STRN"] = ("torso", np.array([-0.03, 1.26, 0.0]))
    mk["RBAK"] = ("torso", np.array([-0.22, 1.32, 0.09]))

    mset = model.updMarkerSet()
    mset.clearAndDestroy()
    mp.add_markers_from_ground(model, s, mk, fixed=set(VIRTUAL))
    mp.connect_mesh_scale_frames(model)
    model.setName("lenhart2015_calisti")
    model.finalizeConnections()
    model.printToXML(str(out_model))
    print(f"Marker model ({len(mk)} markers) -> {out_model}")


def model_joint_centre_check(model_path: Path) -> None:
    """Print model distances that the scaling measurements compare against."""
    import opensim as osim

    m = osim.Model(str(model_path))
    s = m.initSystem()
    ms = m.getMarkerSet()
    p = {ms.get(i).getName(): mp.vec3(ms.get(i).getLocationInGround(s)) for i in range(ms.getSize())}
    for a, b in (("RHJC", "RKJC"), ("RKJC", "RAJC"), ("RASI", "LASI"), ("RHEE", "RTOE"),
                 ("RASI", "RSHO"), ("RSHO", "RELB"), ("RELB", "RWRA")):
        print(f"  {m.getName()} {a}-{b}: {np.linalg.norm(p[a] - p[b]):.4f} m")


def write_scale_setup(models_dir: Path, marker_model: Path, static_trc: Path, t0: float, t1: float,
                      mass: float, height: float, sub: str) -> tuple[Path, Path]:
    """ScaleTool XML in models_dir (paths relative to it: the tool chdirs there)."""
    rel_m = lambda p: rel(p, models_dir)  # noqa: E731
    scaled = models_dir / f"{sub}_lenhart2015_scaled.osim"

    def meas(name, pairs, bodies):
        mp_xml = "".join(f"<MarkerPair><markers>{a} {b}</markers></MarkerPair>" for a, b in pairs)
        b_xml = "".join(f"<BodyScale name=\"{b}\"><axes>X Y Z</axes></BodyScale>" for b in bodies)
        return (f"          <Measurement name=\"{name}\"><apply>true</apply>\n"
                f"            <MarkerPairSet><objects>{mp_xml}</objects></MarkerPairSet>\n"
                f"            <BodyScaleSet><objects>{b_xml}</objects></BodyScaleSet>\n"
                f"          </Measurement>")

    measurements = "\n".join([
        # Inter-ASIS width only: Lenhart's PSIS markers sit well posterior of skin PSIS.
        meas("pelvis", [("RASI", "LASI")], ["pelvis"]),
        # Femur/tibia shafts by joint-centre lengths; the articulating knee bodies
        # (distal femur, proximal tibia, patella: cartilage, ligaments) share one
        # factor, the mean of the two, so the contact geometry stays congruent.
        meas("femur_r", [("RHJC", "RKJC")], ["femur_r"]),
        meas("tibia_r", [("RKJC", "RAJC")], ["tibia_r"]),
        meas("knee_r", [("RHJC", "RKJC"), ("RKJC", "RAJC")], ["femur_distal_r", "tibia_proximal_r", "patella_r"]),
        meas("femur_l", [("LHJC", "LKJC")], ["femur_l", "patella_l"]),
        meas("tibia_l", [("LKJC", "LAJC")], ["tibia_l"]),
        meas("foot_r", [("RHEE", "RTOE")], ["talus_r", "calcn_r", "toes_r"]),
        meas("foot_l", [("LHEE", "LTOE")], ["talus_l", "calcn_l", "toes_l"]),
        meas("torso", [("RASI", "RSHO"), ("LASI", "LSHO")], ["torso", "neckhead"]),
        meas("arms", [("RSHO", "RELB"), ("RELB", "RWRA"), ("LSHO", "LELB"), ("LELB", "LWRA")],
             ["humerus_r", "ulna_r", "radius_r", "hand_r", "humerus_l", "ulna_l", "radius_l", "hand_l"]),
    ])
    held = mp.KNEE_SECONDARY_R + mp.FOOT_LOCKED + mp.LEFT_PATELLA
    tasks = mp.ik_task_xml(STATIC_WEIGHTS, held)
    setup = models_dir / f"{sub}_scale_setup.xml"
    setup.write_text(f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <ScaleTool name="{sub}">
    <mass>{mass:.3f}</mass>
    <height>{height * 1000:.1f}</height>
    <age>-1</age>
    <GenericModelMaker><model_file>{rel_m(marker_model)}</model_file></GenericModelMaker>
    <ModelScaler>
      <apply>true</apply>
      <scaling_order>measurements</scaling_order>
      <MeasurementSet>
        <objects>
{measurements}
        </objects>
      </MeasurementSet>
      <marker_file>{rel_m(static_trc)}</marker_file>
      <time_range>{t0:.4f} {t1:.4f}</time_range>
      <preserve_mass_distribution>true</preserve_mass_distribution>
      <output_model_file>Unassigned</output_model_file>
      <output_scale_file>{sub}_scale_factors.xml</output_scale_file>
    </ModelScaler>
    <MarkerPlacer>
      <apply>true</apply>
      <IKTaskSet>
        <objects>
{tasks}
        </objects>
      </IKTaskSet>
      <marker_file>{rel_m(static_trc)}</marker_file>
      <time_range>{t0:.4f} {t1:.4f}</time_range>
      <output_model_file>{scaled.name}</output_model_file>
      <output_motion_file>{sub}_static_pose.mot</output_motion_file>
      <output_marker_file>{sub}_static_markers_placed.trc</output_marker_file>
      <max_marker_movement>-1</max_marker_movement>
    </MarkerPlacer>
  </ScaleTool>
</OpenSimDocument>
""", encoding="utf-8")
    return setup, scaled


# ---------------------------------------------------------------------------- data

def read_xlsx_rows(path: Path) -> list[list]:
    """Rows of the first worksheet of an .xlsx (cached values), standard library only.

    The container has no openpyxl; an .xlsx is a zip of XML parts. Numbers come back
    as int/float, text as str, empty cells as None.
    """
    import xml.etree.ElementTree as ET
    import zipfile

    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rid = wb.find("m:sheets/m:sheet", ns).get(f"{{{ns['r']}}}id")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels if r.get("Id") == rid)
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        sheet = ET.fromstring(z.read(target))

    def col_index(ref: str) -> int:
        n = 0
        for ch in ref:
            if not ch.isalpha():
                break
            n = n * 26 + ord(ch.upper()) - 64
        return n - 1

    rows = []
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        vals: dict[int, object] = {}
        for c in row.findall("m:c", ns):
            t, v = c.get("t"), c.find("m:v", ns)
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{ns['m']}}}t"))
            elif v is None or v.text is None:
                val = None
            elif t in ("str", "e"):
                val = v.text
            elif t == "b":
                val = v.text == "1"
            else:
                f = float(v.text)
                val = int(f) if f.is_integer() else f
            vals[col_index(c.get("r"))] = val
        r = int(row.get("r", len(rows) + 1)) - 1  # keep empty rows (absent from the XML)
        rows.extend([] for _ in range(r - len(rows)))
        rows.append([vals.get(i) for i in range(max(vals) + 1)] if vals else [])
    return rows


def participant_info(log_path: Path, sub: str) -> dict:
    for row in read_xlsx_rows(log_path):
        row = row + [None] * max(0, 16 - len(row))
        if row and isinstance(row[0], str) and row[0].strip().lower() == sub.lower():
            return {"group": {1: "ACL", 2: "control"}.get(row[1], row[1]),
                    "sex": {1: "female", 2: "male"}.get(row[2], row[2]), "age": row[3],
                    "height_m": float(row[4]), "mass_kg": float(row[5]),
                    "leg_length_cm": row[7], "dominant_leg": {1: "right", 2: "left"}.get(row[15], row[15])}
    raise KeyError(f"{sub} not found in {log_path}")


def lab_to_opensim(markers: dict[str, np.ndarray], window: slice | None = None) -> np.ndarray:
    """Rotation (rows = OpenSim axes in lab coords) for Z-up lab data.

    OpenSim X = walking/facing direction (heel -> toe, snapped to the nearest lab
    horizontal axis), Y = lab Z (up), Z = X x Y (subject's right). Checked
    against RASI/LASI.
    """
    sl = window or slice(None)
    fwd = np.zeros(3)
    for s in "RL":
        d = markers[f"{s}TOE"][sl] - markers[f"{s}HEE"][sl]
        fwd += np.nanmean(d, axis=0)
    fwd[2] = 0.0
    k = int(np.argmax(np.abs(fwd[:2])))
    x = np.zeros(3)
    x[k] = np.sign(fwd[k])
    y = np.array([0.0, 0.0, 1.0])
    z = np.cross(x, y)
    rot = np.vstack([x, y, z])
    right = np.nanmean(markers["RASI"][sl] - markers["LASI"][sl], axis=0) @ z
    if right <= 0:
        raise RuntimeError("Facing-direction check failed: RASI is not on the +Z (right) side.")
    return rot


def filter_markers(markers: dict[str, np.ndarray], fs: float, cutoff: float, order: int,
                   max_gap: int) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Low-pass each marker; fill gaps <= max_gap frames, leave longer gaps as NaN."""
    out, gaps = {}, {}
    for lbl, a in markers.items():
        miss = ~np.isfinite(a).all(axis=1)
        f = c3d_io.butter_lowpass(a, cutoff, fs, order)
        if miss.any():
            idx = np.flatnonzero(miss)
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            longest = max(len(r) for r in runs)
            gaps[lbl] = int(longest)
            for r in runs:
                if len(r) > max_gap or r[0] == 0 or r[-1] == len(a) - 1:
                    f[r] = np.nan
        out[lbl] = f
    return out, gaps


def harrington_hjc(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Harrington et al. 2007 HJC (pelvis width/depth regression), OpenSim frame, metres."""
    rasi, lasi, rpsi, lpsi = m["RASI"], m["LASI"], m["RPSI"], m["LPSI"]
    o = 0.5 * (rasi + lasi)
    z = rasi - lasi
    pw = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / pw
    x = o - 0.5 * (rpsi + lpsi)
    pd = np.linalg.norm(x, axis=1, keepdims=True)
    x = x - np.sum(x * z, axis=1, keepdims=True) * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    pw_mm, pd_mm = pw * 1000.0, pd * 1000.0
    ax = (-0.24 * pd_mm - 9.9) / 1000.0
    ay = (-0.30 * pw_mm - 10.9) / 1000.0
    az = (0.33 * pw_mm + 7.3) / 1000.0
    r = o + ax * x + ay * y + az * z
    l = o + ax * x + ay * y - az * z
    return r, l


def prep_static(c3d: Path, out_trc: Path) -> tuple[float, float]:
    t, raw, _, _ = c3d_io.read_c3d(c3d, need_forces=False)
    rot = lab_to_opensim(raw)
    m = c3d_io.markers_to_opensim(raw, rot, c3d_io.length_scale(raw))
    m = {k: v for k, v in m.items() if not k.startswith("*")}
    m["RHJC"], m["LHJC"] = harrington_hjc(m)
    for S in "RL":
        m[f"{S}KJC"] = 0.5 * (m[f"{S}KNE"] + m[f"{S}KNEM"])
        m[f"{S}AJC"] = 0.5 * (m[f"{S}ANK"] + m[f"{S}ANKM"])
    fs = 1.0 / float(np.median(np.diff(t)))
    c3d_io.write_trc(out_trc, t, m, fs)
    d = {k: np.nanmean(np.linalg.norm(m[a] - m[b], axis=1)) for k, (a, b) in
         {"femur HJC-KJC": ("RHJC", "RKJC"), "tibia KJC-AJC": ("RKJC", "RAJC"),
          "pelvis width": ("RASI", "LASI"), "foot HEE-TOE": ("RHEE", "RTOE")}.items()}
    print(f"Static {c3d.name}: {len(t)} frames -> {out_trc}; "
          + ", ".join(f"{k} {v:.4f} m" for k, v in d.items()))
    return float(t[0]), float(t[-1])


def detect_ic(t: np.ndarray, fy_raw: np.ndarray, threshold: float, min_contact_s: float = 0.1) -> float:
    """First sustained plate contact that does not start at the beginning of the trial."""
    on = fy_raw > threshold
    edges = np.flatnonzero(np.diff(on.astype(int)) == 1) + 1
    fs = 1.0 / float(np.median(np.diff(t)))
    for i in edges:
        if on[i:i + int(min_contact_s * fs)].all():
            return float(t[i])
    raise RuntimeError(f"No sustained contact > {threshold} N found on the landing plate.")


def prep_trial(c3d: Path, proc: Path, trial: str, side: str, mass: float, args) -> dict:
    t, raw, ft, forces = c3d_io.read_c3d(c3d)
    if forces is None or f"f{args.plate}" not in forces:
        raise RuntimeError(f"{c3d.name}: force plate {args.plate} not found")
    fs = 1.0 / float(np.median(np.diff(t)))
    scale = c3d_io.length_scale(raw)

    # IC from the unfiltered vertical force (any Y-up rotation will do), then the
    # facing direction from the feet around IC.
    raw = {k: v for k, v in raw.items() if not k.startswith("*")}
    y_up = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    grf0 = c3d_io.process_grf(ft, forces, args.plate, y_up, scale, 0)
    ic = args.ic_time if args.ic_time is not None else detect_ic(ft, grf0["fy_raw"], args.threshold)
    ic_frame = int(np.argmin(np.abs(t - ic)))
    rot = lab_to_opensim(raw, slice(max(0, ic_frame - 12), ic_frame + 25))

    markers = c3d_io.markers_to_opensim(raw, rot, scale)
    markers, gaps = filter_markers(markers, fs, args.cutoff, args.order, args.max_gap_frames)
    grf = c3d_io.process_grf(ft, forces, args.plate, rot, scale, args.cutoff, args.threshold)

    a0, a1 = ic - args.pre, ic + args.post
    p0 = max(float(t[0]), a0 - args.pad)
    p1 = min(float(t[-1]), a1 + args.pad)
    mk = (t >= p0 - 1e-9) & (t <= p1 + 1e-9)
    fk = (ft >= p0 - 1e-9) & (ft <= p1 + 1e-9)
    trc = proc / f"{trial}.trc"
    c3d_io.write_trc(trc, t[mk], {k: v[mk] for k, v in markers.items()}, fs)
    crop = {k: (v[fk] if isinstance(v, np.ndarray) and len(v) == len(ft) else v) for k, v in grf.items()}
    grf_name = f"plate{args.plate}"
    mot = proc / f"{trial}_grf.mot"
    c3d_io.write_grf_mot(mot, {grf_name: crop})
    ext = proc / f"{trial}_external_loads.xml"
    c3d_io.write_external_loads(ext, mot.name, {grf_name: f"calcn_{side}"})

    # Other plate: should be unloaded in a single-leg landing.
    other = {}
    for k in forces:
        if k.startswith("f") and k[1:].isdigit() and int(k[1:]) != args.plate:
            fz = np.abs(forces[k][:, 2])
            other[k[1:]] = float(np.max(fz[fk])) if fk.any() else 0.0

    bw = mass * 9.81
    fy, fyr = grf["force"][:, 1], grf["fy_raw"]
    in_a = (ft >= a0) & (ft <= a1)
    i_pk, i_pkr = np.flatnonzero(in_a)[np.argmax(fy[in_a])], np.flatnonzero(in_a)[np.argmax(fyr[in_a])]
    i100 = int(np.argmin(np.abs(ft - (ic + 0.1))))
    in_win = {k: v for k, v in gaps.items() if np.isnan(markers[k][mk]).any()}
    summary = {
        "trial": trial, "c3d": c3d.name, "side": side, "plate": args.plate,
        "ic_time": round(ic, 4), "ic_threshold_n": args.threshold,
        "analysis_window": [round(a0, 4), round(a1, 4)],
        "processing_window": [round(p0, 4), round(p1, 4)],
        "filter": {"cutoff_hz": args.cutoff, "order": args.order, "type": "zero-lag Butterworth"},
        "lab_to_opensim_rotation": rot.tolist(),
        "body_weight_n": round(bw, 1),
        "peak_vgrf_filtered": {"n": round(float(fy[i_pk]), 1), "bw": round(float(fy[i_pk] / bw), 2),
                               "t_after_ic_ms": round((ft[i_pk] - ic) * 1000, 1)},
        "peak_vgrf_raw": {"n": round(float(fyr[i_pkr]), 1), "bw": round(float(fyr[i_pkr] / bw), 2),
                          "t_after_ic_ms": round((ft[i_pkr] - ic) * 1000, 1)},
        "vgrf_ic_plus_100ms_bw": round(float(fy[i100] / bw), 2),
        "other_plate_max_n": other,
        "marker_gaps_frames": gaps, "markers_missing_in_window": sorted(in_win),
        "files": {"trc": trc.name, "grf": mot.name, "external_loads": ext.name},
    }
    (proc / f"{trial}_landing.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{trial}: IC {ic:.3f} s; analysis [{a0:.3f}, {a1:.3f}] s; processing [{p0:.3f}, {p1:.3f}] s; "
          f"peak vGRF {fy[i_pk]:.0f} N ({fy[i_pk] / bw:.2f} BW) at IC+{(ft[i_pk] - ic) * 1000:.0f} ms "
          f"(raw {fyr[i_pkr]:.0f} N at IC+{(ft[i_pkr] - ic) * 1000:.0f} ms)")
    if any(v > 50 for v in other.values()):
        print(f"  WARNING: other plate loaded in the window: {other}")
    if in_win:
        print(f"  WARNING: markers with unfilled gaps in the window: {sorted(in_win)}")
    return summary


# ------------------------------------------------------------------------------ IK

def run_standard_ik(model: Path, trc: Path, t0: float, t1: float, out_dir: Path, trial: str) -> Path:
    import opensim as osim

    out_dir.mkdir(parents=True, exist_ok=True)
    mot = out_dir / f"{trial}_ik.mot"
    setup = out_dir / f"{trial}_ik_setup.xml"
    setup.write_text(f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <InverseKinematicsTool name="{trial}">
    <results_directory>.</results_directory>
    <model_file>{rel(model, out_dir)}</model_file>
    <marker_file>{rel(trc, out_dir)}</marker_file>
    <time_range>{t0:.4f} {t1:.4f}</time_range>
    <output_motion_file>{mot.name}</output_motion_file>
    <report_errors>true</report_errors>
    <report_marker_locations>false</report_marker_locations>
    <accuracy>1e-05</accuracy>
    <IKTaskSet>
      <objects>
{mp.ik_task_xml(DYNAMIC_WEIGHTS)}
      </objects>
    </IKTaskSet>
  </InverseKinematicsTool>
</OpenSimDocument>
""", encoding="utf-8")
    # InverseKinematicsTool opens model_file before it changes to the setup folder, so
    # hand it the model here; the setup keeps the portable relative path (run it from
    # its own folder, or with opensim-cmd from there).
    tool = osim.InverseKinematicsTool(str(setup.resolve()))
    ik_model = osim.Model(str(model.resolve()))  # keep a reference: the tool does not own it
    tool.setModel(ik_model)
    ok = tool.run()
    del tool, ik_model
    if not ok:
        raise RuntimeError(f"InverseKinematicsTool failed ({setup})")
    return mot


def ik_tasks(osim, weights: dict[str, float]):
    tasks = osim.IKTaskSet()
    for name, w in weights.items():
        task = osim.IKMarkerTask()
        task.setName(name)
        task.setWeight(w)
        task.setApply(w > 0)
        tasks.cloneAndAppend(task)
    return tasks


def comak_sweep_tool(osim, model: Path, sweep_dir: Path):
    """Subject-level COMAK-IK secondary-constraint sweep (exampleWalking.m settings)."""
    from run_comak_walking import build_comak_ik

    ik = build_comak_ik(osim, PurePosixPath(rel(model, sweep_dir)), PurePosixPath("unused.trc"),
                        PurePosixPath("."), 0.0, 0.0)
    ik.set_results_prefix("sweep")
    ik.set_perform_inverse_kinematics(False)
    ik.set_constrained_model_file("comak_ik_constrained_model.osim")
    ik.set_secondary_constraint_function_file("secondary_coordinate_constraint_functions.xml")
    ik.set_marker_file("")
    ik.set_output_motion_file("")
    ik.set_IKTaskSet(osim.IKTaskSet())
    return ik


def comak_ik_tool(osim, model: Path, functions: Path, trc: Path, out_dir: Path, trial: str,
                  t0: float, t1: float):
    """Trial COMAK-IK: marker IK with secondaries coupled to knee_flex_r by the sweep splines."""
    from run_comak_walking import build_comak_ik

    ik = build_comak_ik(osim, PurePosixPath(rel(model, out_dir)), PurePosixPath(rel(trc, out_dir)),
                        PurePosixPath("."), t0, t1)
    ik.set_results_prefix(trial)
    # Hard secondary coupling. The walking example's soft weight (100) let the
    # solver stall and then jump on the landing (13 deg ankle step in 4 ms,
    # staircase knee/hip, 2-5 deg off standard IK); hard constraints track
    # standard IK within 1 deg with lower marker error (17.4 vs 19.2 mm RMS).
    ik.set_ik_constraint_weight(float("inf"))
    ik.set_perform_secondary_constraint_sim(False)
    ik.set_secondary_constraint_function_file(rel(functions, out_dir))
    ik.set_constrained_model_file("comak_ik_constrained_model.osim")
    ik.set_output_motion_file(f"{trial}_comak_ik.mot")
    ik.set_IKTaskSet(ik_tasks(osim, DYNAMIC_WEIGHTS))
    return ik


def comak_tool(osim, model: Path, ik_mot: Path, ext: Path, reserves: Path, out_dir: Path, trial: str,
               t0: float, t1: float, dt: float, lowpass: float, worst_case_tol: float):
    from run_comak_walking import build_comak

    r = lambda q: PurePosixPath(rel(q, out_dir))  # noqa: E731
    c = build_comak(osim, r(model), r(ik_mot), r(ext), r(reserves), PurePosixPath("."), t0, t1)
    c.set_results_prefix(trial)
    c.set_settle_sim_results_prefix(f"{trial}_settle_sim")
    c.set_time_step(dt)
    # COMAK differentiates the IK twice; unfiltered IK jitter gave 1e5 deg/s^2 ankle
    # accelerations and no frame converged on the sub14 landing. Filtering the IK at
    # the marker/GRF cutoff (15 Hz) converged in 3-4 iterations.
    c.set_lowpass_filter_frequency(lowpass)
    # With the default worst case (50) COMAK reused the previous frame's knee/PF
    # pose when no iteration got under 50, leaving 18-200% force residuals at peak
    # load (sub14, IC+57-75 ms). Keeping the best iteration instead left every frame
    # under 5% (comak_residuals.py), with udot errors up to 85. The residual check
    # run after COMAK is the acceptance test.
    c.set_udot_worse_case_tolerance(worst_case_tol)
    return c


def read_sto(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().lower() == "endheader")
    return lines[i + 1].split("\t"), np.loadtxt(lines[i + 2:], ndmin=2)


def run_inverse_dynamics(osim, model: Path, values: Path, ext: Path, out_dir: Path, trial: str,
                         t0: float, t1: float, cutoff: float) -> Path:
    """ID on the COMAK coordinates (all model forces excluded): net joint moments for the
    reserve / moment checks. Setup paths are relative to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sto = f"{trial}_inverse_dynamics.sto"
    setup = out_dir / f"{trial}_id_setup.xml"
    setup.write_text(f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <InverseDynamicsTool name="{trial}">
    <results_directory>.</results_directory>
    <model_file>{rel(model, out_dir)}</model_file>
    <time_range>{t0:.4f} {t1:.4f}</time_range>
    <forces_to_exclude>ALL</forces_to_exclude>
    <external_loads_file>{rel(ext, out_dir)}</external_loads_file>
    <coordinates_file>{rel(values, out_dir)}</coordinates_file>
    <lowpass_cutoff_frequency_for_coordinates>{cutoff:g}</lowpass_cutoff_frequency_for_coordinates>
    <output_gen_force_file>{sto}</output_gen_force_file>
  </InverseDynamicsTool>
</OpenSimDocument>
""", encoding="utf-8")
    tool = osim.InverseDynamicsTool(str(setup.resolve()))
    id_model = osim.Model(str(model.resolve()))  # opened before the tool changes folder
    tool.setModel(id_model)
    ok = tool.run()
    del tool, id_model
    if not ok:
        raise RuntimeError(f"InverseDynamicsTool failed ({setup})")
    return out_dir / sto


def run_joint_mechanics(osim, model: Path, states: Path, out_dir: Path, trial: str,
                        write_vtp: bool) -> Path:
    """JointMechanicsTool on the COMAK states: <trial>_ligaments.sto, _contacts.sto,
    _muscles.sto, _coordinates.sto (and .vtp files with --write-vtp)."""
    from run_comak_walking import build_joint_mechanics

    out_dir.mkdir(parents=True, exist_ok=True)
    comak_file = lambda kind: PurePosixPath(rel(states.with_name(f"{trial}_{kind}.sto"), out_dir))  # noqa: E731
    jm = build_joint_mechanics(osim, PurePosixPath(rel(model, out_dir)),
                               PurePosixPath(rel(states, out_dir)), PurePosixPath("."),
                               trial, write_vtp=write_vtp,
                               activations_sto=comak_file("activations"),
                               forces_sto=comak_file("force"))
    xml = out_dir / "joint_mechanics_settings.xml"
    jm.printToXML(str(xml))
    del jm
    if not osim.JointMechanicsTool(str(xml.resolve())).run():
        raise RuntimeError("JointMechanicsTool failed")
    return xml


def summarise_comak(comak_dir: Path, trial: str, ic: float) -> dict:
    """Convergence, reserve use and the most active muscles from the COMAK outputs."""
    out: dict = {}
    cols, d = read_sto(comak_dir / f"{trial}_convergence.sto")
    conv = d[:, cols.index("converged")]
    it = d[:, cols.index("iterations")]
    ud = d[:, cols.index("max_udot_error")]
    out["frames"] = int(len(d))
    out["converged"] = int(conv.sum())
    out["iterations_max"] = int(it.max())
    out["max_udot_error_max"] = round(float(ud.max()), 3)
    out["not_converged_times"] = [round(float(t), 4) for t in d[conv < 0.5, 0]]
    cols, a = read_sto(comak_dir / f"{trial}_activations.sto")
    act = {c: a[:, k] for k, c in enumerate(cols) if k > 0}
    muscles = {c: v for c, v in act.items() if "reserve" not in c.lower()}
    top = sorted(muscles.items(), key=lambda kv: -float(kv[1].max()))[:8]
    out["top_activations"] = {c: {"max": round(float(v.max()), 3),
                                  "t_after_ic_ms": round(float(a[np.argmax(v), 0] - ic) * 1000, 1)}
                              for c, v in top}
    f = comak_dir / f"{trial}_force.sto"
    if f.exists():
        cols, fd = read_sto(f)
        res = {c: float(np.abs(fd[:, k]).max()) for k, c in enumerate(cols)
               if k > 0 and c not in muscles}
        out["reserve_max_abs"] = {c: round(v, 2) for c, v in sorted(res.items(), key=lambda kv: -kv[1])[:8]}
    return out


# ---------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, default=Path("projects/calisti2025_landing"))
    p.add_argument("--subject", required=True, help="Participant id as in participant_log.xlsx, e.g. sub14")
    p.add_argument("--trials", nargs="*", default=[], help="Trial names (C3D stems), e.g. s14_SLH_f_r_t1")
    p.add_argument("--raw-dir", type=Path, help="Default <project>/data/raw/<subject>")
    p.add_argument("--static", type=Path, help="Static C3D (default: *static*.c3d in --raw-dir)")
    p.add_argument("--participant-log", type=Path, help="Default <project>/data/raw/participant_log.xlsx")
    p.add_argument("--mass", type=float, help="Override mass (kg)")
    p.add_argument("--height", type=float, help="Override height (m)")
    p.add_argument("--jam-model-dir", type=Path, default=JAM_MODEL_DIR)
    p.add_argument("--plate", type=int, default=1, help="Landing force plate (SLH: 1)")
    p.add_argument("--threshold", type=float, default=20.0, help="Contact threshold (N)")
    p.add_argument("--ic-time", type=float, help="Override initial contact time (s)")
    p.add_argument("--pre", type=float, default=0.05, help="Analysis window before IC (s)")
    p.add_argument("--post", type=float, default=0.10, help="Analysis window after IC (s)")
    p.add_argument("--pad", type=float, default=0.10, help="Processing pad each side of the analysis window (s)")
    p.add_argument("--cutoff", type=float, default=15.0, help="Marker and GRF low-pass cutoff (Hz)")
    p.add_argument("--order", type=int, default=3, help="Butterworth order (applied forwards+backwards)")
    p.add_argument("--max-gap-frames", type=int, default=10, help="Longest marker gap to fill (frames)")
    # 2 ms: on the sub14 landing every frame through the vGRF peak kept a solution
    # (max udot error <= 40); at 4 ms the patellar solve fell back to the previous
    # frame after IC + 60 ms.
    p.add_argument("--comak-time-step", type=float, default=0.002, help="COMAKTool time step (s)")
    p.add_argument("--comak-lowpass", type=float, default=15.0,
                   help="COMAKTool low-pass of the IK coordinates (Hz; -1 = off, which fails on landings)")
    p.add_argument("--comak-worst-case-tol", type=float, default=1000.0,
                   help="COMAK udot_worse_case_tolerance: frames whose best iteration is above this "
                        "reuse the previous frame (COMAK default 50; checked by the residuals)")
    p.add_argument("--skip-scale", action="store_true", help="Reuse the existing scaled model")
    p.add_argument("--skip-ik", action="store_true", help="Do not run standard IK")
    p.add_argument("--run-comak-sweep", action="store_true",
                   help="Run the subject COMAK-IK settle + knee-flexion sweep (slow)")
    p.add_argument("--run-comak-ik", action="store_true", help="Run trial COMAK-IK (needs the sweep)")
    p.add_argument("--run-comak", action="store_true",
                   help="Run COMAKTool over the analysis window, then inverse dynamics (needs COMAK-IK)")
    p.add_argument("--skip-joint-mechanics", action="store_true",
                   help="with --run-comak: do not run JointMechanicsTool on the COMAK states")
    p.add_argument("--write-vtp", action="store_true",
                   help="JointMechanicsTool also writes .vtp contact/ligament files (large)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import opensim as osim

    sub = args.subject
    proj = args.project
    raw_dir = args.raw_dir or proj / "data" / "raw" / sub
    proc = proj / "data" / "processed" / sub
    models = proj / "models"
    for d in (proc, models):
        d.mkdir(parents=True, exist_ok=True)

    info = {}
    log = args.participant_log or proj / "data" / "raw" / "participant_log.xlsx"
    if log.exists():
        info = participant_info(log, sub)
        print(f"{sub}: {info}")
    mass = args.mass or info.get("mass_kg")
    height = args.height or info.get("height_m", -1.0)
    if not mass:
        raise SystemExit("Subject mass unknown: pass --mass or --participant-log")

    jam = args.jam_model_dir
    generic = jam / "lenhart2015.osim"
    if not generic.exists():
        raise SystemExit(f"{generic} not found (bash scripts/comak/fetch_jam_resources.sh)")
    if not (models / "Geometry").exists():
        shutil.copytree(jam / "Geometry", models / "Geometry")
    reserves = models / "lenhart2015_reserve_actuators.xml"
    if not reserves.exists():
        shutil.copy2(jam / "lenhart2015_reserve_actuators.xml", reserves)
    marker_model = models / "lenhart2015_calisti.osim"
    if not marker_model.exists():
        build_marker_model(generic, marker_model)

    scaled = models / f"{sub}_lenhart2015_scaled.osim"
    if not args.skip_scale:
        static = args.static or next(iter(sorted(raw_dir.glob("*static*.c3d"))), None)
        if static is None:
            raise SystemExit(f"No static C3D in {raw_dir}")
        static_trc = proc / "static.trc"
        t0, t1 = prep_static(static, static_trc)
        setup, scaled = write_scale_setup(models, marker_model, static_trc, t0, t1, mass, height, sub)
        if not osim.ScaleTool(str(setup.resolve())).run():
            raise RuntimeError(f"ScaleTool failed ({setup})")
        sf = mp.check_contact_mesh_scaling(scaled)
        print("Contact mesh scale factors: " + ", ".join(f"{k} {np.round(v, 3).tolist()}" for k, v in sf.items()))
        model_joint_centre_check(marker_model)
        model_joint_centre_check(scaled)
    # Plain OpenSim 4.6 copies (no muscles/ligaments/contact) for viewing in the GUI.
    mp.write_visual_model(marker_model, models / "lenhart2015_calisti_viz.osim")
    mp.write_visual_model(scaled, models / f"{sub}_lenhart2015_scaled_viz.osim")
    locked = models / f"{sub}_lenhart2015_scaled_ik_locked.osim"
    mp.write_locked_model(scaled, locked, mp.KNEE_SECONDARY_R + mp.FOOT_LOCKED + mp.LEFT_PATELLA)
    comak_ik_model = models / f"{sub}_lenhart2015_scaled_comak_ik.osim"
    mp.write_locked_model(scaled, comak_ik_model, mp.FOOT_LOCKED + mp.LEFT_PATELLA)

    has_comak = hasattr(osim, "COMAKInverseKinematicsTool")
    if not has_comak:
        print("WARNING: this opensim has no COMAK bindings (opensim.comak); COMAK settings are skipped.")
    sweep_dir = models / f"{sub}_comak_ik"
    sweep_dir.mkdir(exist_ok=True)
    functions = sweep_dir / "secondary_coordinate_constraint_functions.xml"
    if has_comak:
        sweep = comak_sweep_tool(osim, comak_ik_model, sweep_dir)
        sweep_xml = sweep_dir / "comak_ik_sweep_settings.xml"
        sweep.printToXML(str(sweep_xml))
    if has_comak and args.run_comak_sweep:
        print("Running COMAK-IK secondary constraint sweep...", flush=True)
        # Run from the file so relative paths resolve against its folder.
        if not osim.COMAKInverseKinematicsTool(str(sweep_xml.resolve())).run():
            raise RuntimeError("COMAK-IK sweep failed")

    for trial in args.trials:
        side_m = re.search(r"_([rl])_t\d+$", trial)
        side = side_m.group(1) if side_m else "r"
        if side != "r":
            print(f"WARNING: {trial} lands on the left leg; the Lenhart knee/muscles are on the right.")
        summary = prep_trial(raw_dir / f"{trial}.c3d", proc, trial, side, mass, args)
        trc = proc / summary["files"]["trc"]
        ext = proc / summary["files"]["external_loads"]
        p0, p1 = summary["processing_window"]
        a0, a1 = summary["analysis_window"]
        res = proj / "results" / sub / trial
        if not args.skip_ik:
            mot = run_standard_ik(locked, trc, p0, p1, res / "ik", trial)
            print(f"  standard IK -> {mot}")
        if not has_comak:
            continue
        cik_dir = res / "comak_ik"
        cik_dir.mkdir(parents=True, exist_ok=True)
        cik = comak_ik_tool(osim, comak_ik_model, functions, trc, cik_dir, trial, p0, p1)
        cik_xml = cik_dir / "comak_ik_settings.xml"
        cik.printToXML(str(cik_xml))
        comak_dir = res / "comak"
        comak_dir.mkdir(parents=True, exist_ok=True)
        ctool = comak_tool(osim, scaled, cik_dir / f"{trial}_comak_ik.mot", ext, reserves, comak_dir,
                           trial, a0, a1, args.comak_time_step, args.comak_lowpass, args.comak_worst_case_tol)
        comak_xml = comak_dir / "comak_settings.xml"
        ctool.printToXML(str(comak_xml))
        if args.run_comak_ik:
            if not functions.exists():
                raise SystemExit(f"{functions} missing: run with --run-comak-sweep first")
            print(f"Running COMAK-IK for {trial}...", flush=True)
            if not osim.COMAKInverseKinematicsTool(str(cik_xml.resolve())).run():
                raise RuntimeError("COMAK-IK failed")
        if args.run_comak:
            cik_mot = cik_dir / f"{trial}_comak_ik.mot"
            if not cik_mot.exists():
                raise SystemExit(f"{cik_mot} missing: run with --run-comak-ik first")
            import time

            print(f"Running COMAKTool for {trial} over [{a0:.3f}, {a1:.3f}] s...", flush=True)
            t_start = time.time()
            if not osim.COMAKTool(str(comak_xml.resolve())).run():
                raise RuntimeError("COMAKTool failed")
            elapsed = time.time() - t_start
            id_sto = run_inverse_dynamics(osim, scaled, comak_dir / f"{trial}_values.sto", ext,
                                          res / "inverse_dynamics", trial, a0, a1, args.cutoff)
            summ = summarise_comak(comak_dir, trial, summary["ic_time"])
            summ["runtime_s"] = round(elapsed, 1)
            summ["inverse_dynamics"] = id_sto.name
            (comak_dir / f"{trial}_comak_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
            print(f"  COMAK: {summ['converged']}/{summ['frames']} frames converged, max {summ['iterations_max']} "
                  f"iterations, max udot error {summ['max_udot_error_max']}, {elapsed:.0f} s")
            print(f"  top activations: " + ", ".join(f"{k} {v['max']}" for k, v in summ["top_activations"].items()))
            if "reserve_max_abs" in summ:
                print(f"  largest non-muscle actuator forces: {summ['reserve_max_abs']}")
            from comak_residuals import compute_residuals
            _, resid = compute_residuals(comak_dir, trial)
            print(f"  equilibrium residuals: {len(resid['flagged_times'])} frames above "
                  f"{resid['flag_pct']}% of the knee structure load {resid['flagged_times']}")
            if not args.skip_joint_mechanics:
                jm_xml = run_joint_mechanics(osim, scaled, comak_dir / f"{trial}_states.sto",
                                             res / "joint_mechanics", trial, args.write_vtp)
                print(f"  joint mechanics: {jm_xml.parent}")
            ic_arg = f"IC={summary['ic_time']}"
            try:
                import matplotlib  # noqa: F401  (not in the container)
                from plot_comak_results import plot_comak_results
                plot_comak_results(comak_dir, trial, events=[("IC", summary["ic_time"])])
            except ImportError:
                print(f"  matplotlib not available; for review plots run locally:\n"
                      f"    python scripts/comak/plot_comak_results.py {rel(comak_dir, HERE.parents[1])} --event {ic_arg}")
    print("Done.")


if __name__ == "__main__":
    main()
