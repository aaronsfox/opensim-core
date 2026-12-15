"""Model-side helpers for data prep: marker sets, contact-mesh scaling, setups.

Everything here works on the OpenSim-JAM Lenhart 2015 full-body model
(jam-resources models/knee_healthy/lenhart2015), which needs osimJam loaded
(opensim.Smith2018ContactMesh etc.).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Knee/patellofemoral secondary coordinates (COMAK secondaries).
KNEE_SECONDARY_R = [
    "knee_add_r", "knee_rot_r", "knee_tx_r", "knee_ty_r", "knee_tz_r",
    "pf_flex_r", "pf_rot_r", "pf_tilt_r", "pf_tx_r", "pf_ty_r", "pf_tz_r",
]
# Not observable from a two-marker foot (heel + toe) or not needed.
FOOT_LOCKED = ["subt_angle_r", "mtp_angle_r", "subt_angle_l", "mtp_angle_l"]
# Left patella coordinates of the simple left knee (no markers on the patella).
LEFT_PATELLA = ["pf_l_r3", "pf_l_tx", "pf_l_ty"]


def vec3(v) -> np.ndarray:
    return np.array([v.get(i) for i in range(3)], dtype=np.float64)


def add_markers_from_ground(model, state, markers: dict[str, tuple[str, np.ndarray]],
                            fixed: set[str] | None = None) -> None:
    """Add markers given (body, position in ground at `state`) and store them body-local."""
    import opensim as osim

    fixed = fixed or set()
    ground = model.getGround()
    mset = model.updMarkerSet()
    for name, (body_name, p_ground) in markers.items():
        body = model.getBodySet().get(body_name)
        local = ground.findStationLocationInAnotherFrame(state, osim.Vec3(*map(float, p_ground)), body)
        mk = osim.Marker(name, body, local)
        mk.set_fixed(name in fixed)
        mset.adoptAndAppend(mk)


def joint_centre_in_body(model, state, joint: str, body: str, use_child: bool = False) -> np.ndarray:
    import opensim as osim

    j = model.getJointSet().get(joint)
    frame = j.getChildFrame() if use_child else j.getParentFrame()
    return vec3(frame.findStationLocationInAnotherFrame(state, osim.Vec3(0, 0, 0),
                                                        model.getBodySet().get(body)))


def connect_mesh_scale_frames(model) -> None:
    """Point each Smith2018ContactMesh `scale_frame` socket at the body the mesh is on.

    Upstream lenhart2015.osim ships with socket_scale_frame = /ground, which is never
    in the ScaleTool's ScaleSet, so the cartilage would keep the generic size.
    """
    model.finalizeConnections()
    cg = model.updContactGeometrySet()
    for i in range(cg.getSize()):
        mesh = cg.get(i)
        if mesh.getConcreteClassName() != "Smith2018ContactMesh":
            continue
        # connect() (not setConnecteePath): finalizeConnections() rewrites the
        # path from the connected object, so a bare path edit is lost.
        mesh.updSocket("scale_frame").connect(mesh.getFrame().findBaseFrame())
    model.finalizeConnections()


def check_contact_mesh_scaling(scaled_model_path: Path) -> dict[str, list[float]]:
    """Fail if any Smith2018ContactMesh kept scale_factors == 1 after scaling."""
    import opensim as osim

    model = osim.Model(str(scaled_model_path))
    model.finalizeFromProperties()
    cg = model.getContactGeometrySet()
    out: dict[str, list[float]] = {}
    for i in range(cg.getSize()):
        mesh = cg.get(i)
        if mesh.getConcreteClassName() != "Smith2018ContactMesh":
            continue
        # Generic property access: works without the opensim.jam bindings.
        txt = mesh.getPropertyByName("scale_factors").toString()
        vals = [float(v) for v in txt.strip("()[] ").replace(",", " ").split()]
        out[mesh.getName()] = vals
    bad = [n for n, v in out.items() if all(abs(x - 1.0) < 1e-9 for x in v) or min(v) <= 0]
    if bad:
        raise RuntimeError(f"Contact meshes not scaled: {', '.join(bad)} (check scale_frame sockets)")
    return out


def ik_task_xml(marker_weights: dict[str, float], coord_defaults: list[str] | None = None,
                indent: str = "        ") -> str:
    """IKTaskSet <objects> body: marker tasks (weight 0 -> apply false) and coordinate tasks
    holding coordinates at their default values."""
    lines = []
    for m, w in marker_weights.items():
        lines.append(f"{indent}<IKMarkerTask name=\"{m}\"><apply>{'true' if w > 0 else 'false'}</apply>"
                     f"<weight>{w:g}</weight></IKMarkerTask>")
    for c in coord_defaults or []:
        lines.append(f"{indent}<IKCoordinateTask name=\"{c}\"><apply>true</apply><weight>1000</weight>"
                     f"<value_type>default_value</value_type></IKCoordinateTask>")
    return "\n".join(lines)


def write_locked_model(model_path: Path, out_path: Path, coords: list[str]) -> None:
    """Copy of a model with `coords` locked at their default values (standard IK model)."""
    import opensim as osim

    model = osim.Model(str(model_path))
    cs = model.updCoordinateSet()
    for c in coords:
        if cs.contains(c):
            cs.get(c).set_locked(True)
    model.finalizeConnections()
    model.printToXML(str(out_path))


def write_visual_model(model_path: Path, out_path: Path, name_suffix: str = "_viz") -> None:
    """Plain-OpenSim copy for visualisation: bodies, joints, markers and bone meshes only.

    Empties the ForceSet (muscles, Blankevoort ligaments, Smith2018 contact forces,
    springs), ContactGeometrySet (Smith2018 contact meshes), ConstraintSet, ProbeSet
    and ControllerSet, so the model opens in a standard OpenSim 4.6 install without
    osimJam. Done on the XML, so it also needs no plugin to run. Cartilage STLs stay as
    ordinary display meshes on their bodies. Coordinates are left as in the source.
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(model_path)
    model = tree.getroot().find("Model")
    for set_name in ("ForceSet", "ContactGeometrySet", "ConstraintSet", "ProbeSet", "ControllerSet"):
        s = model.find(set_name)
        if s is not None and s.find("objects") is not None:
            s.find("objects").clear()
    comps = model.find("components")
    if comps is not None:
        comps.clear()
    model.set("name", model.get("name", "model") + name_suffix)
    tree.write(out_path, encoding="UTF-8", xml_declaration=True)
