#!/usr/bin/env python3
"""
Shared utilities for whole-body OpenSim-JAM + Moco predictive studies.

Provides:
  1. Programmatic conversion of a reference JAM `.osim` model (e.g., Lenhart /
     Smith 2018 6-DOF knee with `Blankevoort1991Ligament` and
     `Smith2018ArticularContactForce`) into a C-infinity Moco-ready model using
     `SmoothBlankevoort1991Ligament` and `SmoothSurrogateArticularContactForce`.
  2. Standardized `MocoCasADiSolver` configuration (explicit/implicit dynamics,
     parallel collocation nodes, central finite differences, ma57 via ipopt.opt
     when libcoinhsl is available, otherwise mumps).
  3. Trajectory output extraction and Baseline vs. Minimized A/B comparison
     reporting.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def _has_coinhsl() -> bool:
    """Check whether libcoinhsl.so is available on LD_LIBRARY_PATH."""
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    for entry in ld_path.split(":"):
        if entry and (Path(entry) / "libcoinhsl.so").exists():
            return True
    return False


PASSIVE_KNEE_COORDS = {
    "knee_add_r",
    "knee_rot_r",
    "knee_tx_r",
    "knee_ty_r",
    "knee_tz_r",
    "pf_flex_r",
    "pf_rot_r",
    "pf_tilt_r",
    "pf_tx_r",
    "pf_ty_r",
    "pf_tz_r",
    "pf_l_r3",
    "pf_l_tx",
    "pf_l_ty",
}

PELVIS_COORDS = {
    "pelvis_tilt",
    "pelvis_list",
    "pelvis_rot",
    "pelvis_tx",
    "pelvis_ty",
    "pelvis_tz",
}

UPPER_LIMB_AND_NECK_PREFIXES = (
    "neck_",
    "arm_",
    "elbow_",
    "pro_sup_",
    "wrist_",
)

ARM_BODIES = (
    "humerus_r",
    "ulna_r",
    "radius_r",
    "hand_r",
    "humerus_l",
    "ulna_l",
    "radius_l",
    "hand_l",
)

ARM_JOINTS = (
    "acromial_r",
    "elbow_r",
    "radioulnar_r",
    "radius_hand_r",
    "acromial_l",
    "elbow_l",
    "radioulnar_l",
    "radius_hand_l",
)


def _body_inertia_tensor_about_com(body) -> np.ndarray:
    """Return 3x3 inertia tensor (SimTK::SymMat33 convention) about the body's COM."""
    Ivec = body.get_inertia()
    ixx, iyy, izz = float(Ivec.get(0)), float(Ivec.get(1)), float(Ivec.get(2))
    ixy, ixz, iyz = float(Ivec.get(3)), float(Ivec.get(4)), float(Ivec.get(5))
    return np.array(
        [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
        dtype=np.float64,
    )


def _weld_joint_in_place(model, joint_name: str) -> bool:
    """Replace a Joint with a 0-DOF WeldJoint preserving parent/child transforms.

    Unlike OpenSim's `ModelFactory::replaceJointWithWeldJoint` (which segfaults when
    a joint's parent or child frame is a Body rather than a PhysicalOffsetFrame),
    this safely resolves both `PhysicalOffsetFrame` and direct `Body` frames.
    """
    import opensim as osim

    joint_set = model.updJointSet()
    if not joint_set.contains(joint_name):
        return False
    old_joint = joint_set.get(joint_name)
    if osim.WeldJoint.safeDownCast(old_joint) is not None:
        return False

    p_frame = old_joint.getParentFrame()
    c_frame = old_joint.getChildFrame()
    p_base_path = p_frame.findBaseFrame().getAbsolutePathString()
    c_base_path = c_frame.findBaseFrame().getAbsolutePathString()
    X_TP = p_frame.findTransformInBaseFrame()
    X_CN = c_frame.findTransformInBaseFrame()

    loc_p = osim.Vec3(float(X_TP.p().get(0)), float(X_TP.p().get(1)), float(X_TP.p().get(2)))
    rp = X_TP.R().convertRotationToBodyFixedXYZ()
    ori_p = osim.Vec3(float(rp.get(0)), float(rp.get(1)), float(rp.get(2)))
    loc_c = osim.Vec3(float(X_CN.p().get(0)), float(X_CN.p().get(1)), float(X_CN.p().get(2)))
    rc = X_CN.R().convertRotationToBodyFixedXYZ()
    ori_c = osim.Vec3(float(rc.get(0)), float(rc.get(1)), float(rc.get(2)))

    p_base = osim.PhysicalFrame.safeDownCast(model.getComponent(p_base_path))
    c_base = osim.PhysicalFrame.safeDownCast(model.getComponent(c_base_path))
    j_idx = joint_set.getIndex(joint_name)
    joint_set.remove(j_idx)

    weld = osim.WeldJoint(joint_name, p_base, loc_p, ori_p, c_base, loc_c, ori_c)
    model.addJoint(weld)
    model.finalizeFromProperties()
    model.finalizeConnections()
    return True


def simplify_upper_limb(
    model,
    lump_arms: bool = True,
    weld_neckhead: bool = True,
) -> None:
    """Simplify upper-limb DOFs when experimental data lacks arm/head markers.

    - Welds `torso_neckhead` (replaces its 3-DOF CustomJoint with a 0-DOF WeldJoint
      preserving its exact offset transform between `torso` and `neckhead`).
    - Removes arm bodies (`humerus_r/l`, `ulna_r/l`, `radius_r/l`, `hand_r/l`) and
      their 8 joints (`acromial_*`, `elbow_*`, `radioulnar_*`, `radius_hand_*`),
      rigidly adding their mass, COM, and parallel-axis-shifted inertia tensor
      to `torso` in the model's default posture.
    Idempotent: safe to call on an already-simplified model.
    """
    import opensim as osim

    # Rebuild Component subcomponent hierarchy from mutated Sets before reconnecting sockets
    model.finalizeFromProperties()
    model.finalizeConnections()
    body_set = model.updBodySet()
    joint_set = model.updJointSet()

    # 1. Lump arm bodies into torso using a read-only clone for initSystem() so we
    # never mutate BodySet/JointSet on a Model that already has a live SimTK::System.
    if lump_arms and body_set.contains("torso"):
        present_arms = [b for b in ARM_BODIES if body_set.contains(b)]
        if present_arms:
            probe_model = osim.Model(model)
            probe_state = probe_model.initSystem()
            probe_bodies = probe_model.getBodySet()
            probe_torso = probe_bodies.get("torso")

            total_mass = float(probe_torso.getMass())
            t_com = probe_torso.getMassCenter()
            coms_in_torso: list[tuple[float, np.ndarray, np.ndarray]] = [
                (
                    total_mass,
                    np.array([t_com.get(0), t_com.get(1), t_com.get(2)], dtype=np.float64),
                    _body_inertia_tensor_about_com(probe_torso),
                )
            ]

            arm_mass_added = 0.0
            for bname in present_arms:
                b = probe_bodies.get(bname)
                m = float(b.getMass())
                arm_mass_added += m
                X_TB = b.findTransformBetween(probe_state, probe_torso)
                R = np.array(
                    [[X_TB.R().get(r, c) for c in range(3)] for r in range(3)],
                    dtype=np.float64,
                )
                p_TB = np.array(
                    [X_TB.p().get(0), X_TB.p().get(1), X_TB.p().get(2)],
                    dtype=np.float64,
                )
                b_com = b.getMassCenter()
                c_local = np.array([b_com.get(0), b_com.get(1), b_com.get(2)], dtype=np.float64)
                c_in_torso = R @ c_local + p_TB
                I_rot = R @ _body_inertia_tensor_about_com(b) @ R.T
                coms_in_torso.append((m, c_in_torso, I_rot))

            del probe_state, probe_model

            M_new = sum(item[0] for item in coms_in_torso)
            C_new = sum(item[0] * item[1] for item in coms_in_torso) / M_new
            I_new = np.zeros((3, 3), dtype=np.float64)
            eye3 = np.eye(3, dtype=np.float64)
            for m, c_i, I_rot in coms_in_torso:
                r_vec = c_i - C_new
                I_pa = m * (float(np.dot(r_vec, r_vec)) * eye3 - np.outer(r_vec, r_vec))
                I_new += I_rot + I_pa

            torso = body_set.get("torso")
            torso.setMass(float(M_new))
            torso.setMassCenter(osim.Vec3(float(C_new[0]), float(C_new[1]), float(C_new[2])))
            torso.set_inertia(
                osim.Vec6(
                    float(I_new[0, 0]),
                    float(I_new[1, 1]),
                    float(I_new[2, 2]),
                    float(I_new[0, 1]),
                    float(I_new[0, 2]),
                    float(I_new[1, 2]),
                )
            )

            # Remove any markers attached to arm bodies before removing the arm bodies
            marker_set = model.updMarkerSet()
            arm_set = set(present_arms)
            markers_to_remove: list[str] = []
            for i in range(marker_set.getSize()):
                m_obj = marker_set.get(i)
                pframe = m_obj.getParentFrameName()
                if any(f"/{ab}" in pframe or pframe == ab for ab in arm_set):
                    markers_to_remove.append(m_obj.getName())
            for mname in markers_to_remove:
                midx = marker_set.getIndex(mname)
                if midx >= 0:
                    marker_set.remove(midx)

            # Remove arm joints first, then arm bodies
            removed_joints = []
            for jname in ARM_JOINTS:
                idx = joint_set.getIndex(jname)
                if idx >= 0:
                    joint_set.remove(idx)
                    removed_joints.append(jname)
            for bname in present_arms:
                idx = body_set.getIndex(bname)
                if idx >= 0:
                    body_set.remove(idx)

            print(
                f"Removed {len(present_arms)} arm bodies, {len(removed_joints)} arm joints"
                + (f", {len(markers_to_remove)} arm markers" if markers_to_remove else "")
                + f"; added {arm_mass_added:.3f} kg into 'torso' (new torso mass={M_new:.3f} kg).",
                flush=True,
            )

    # 2. Replace torso_neckhead CustomJoint -> WeldJoint
    if weld_neckhead and joint_set.contains("torso_neckhead"):
        old_joint = joint_set.get("torso_neckhead")
        if osim.WeldJoint.safeDownCast(old_joint) is None and body_set.contains("torso") and body_set.contains("neckhead"):
            X_TP = old_joint.getParentFrame().findTransformInBaseFrame()
            X_CN = old_joint.getChildFrame().findTransformInBaseFrame()
            loc_p = osim.Vec3(float(X_TP.p().get(0)), float(X_TP.p().get(1)), float(X_TP.p().get(2)))
            rp = X_TP.R().convertRotationToBodyFixedXYZ()
            ori_p = osim.Vec3(float(rp.get(0)), float(rp.get(1)), float(rp.get(2)))
            loc_c = osim.Vec3(float(X_CN.p().get(0)), float(X_CN.p().get(1)), float(X_CN.p().get(2)))
            rc = X_CN.R().convertRotationToBodyFixedXYZ()
            ori_c = osim.Vec3(float(rc.get(0)), float(rc.get(1)), float(rc.get(2)))

            torso_body = body_set.get("torso")
            head_body = body_set.get("neckhead")
            j_idx = joint_set.getIndex("torso_neckhead")
            joint_set.remove(j_idx)

            weld = osim.WeldJoint(
                "torso_neckhead",
                torso_body,
                loc_p,
                ori_p,
                head_body,
                loc_c,
                ori_c,
            )
            model.addJoint(weld)
            print("Welded 'torso_neckhead' (replaced 3-DOF CustomJoint with WeldJoint).", flush=True)

    # Rebuild Component subcomponent hierarchy from mutated Sets before reconnecting sockets
    model.finalizeFromProperties()
    model.finalizeConnections()


def _ligament_attaches_to_body(lig, body_substr: str) -> bool:
    """Return True if any PathPoint of a ligament attaches to a frame containing body_substr."""
    path = lig.getPath()
    gp = None
    try:
        import opensim as osim

        gp = osim.GeometryPath.safeDownCast(path)
    except Exception:
        gp = None
    if gp is None:
        return False
    pps = gp.getPathPointSet()
    for i in range(pps.getSize()):
        pp = pps.get(i)
        parent_name = pp.getParentFrame().getAbsolutePathString()
        if body_substr in parent_name:
            return True
    return False


def _add_coordinate_actuator(
    model,
    coord_name: str,
    optimal_force: float,
    name_prefix: str = "act",
    min_control: float = -10.0,
    max_control: float = 10.0,
) -> None:
    """Add a CoordinateActuator with wide control bounds so optimal_force scales effort
    cost without creating artificial hard-bound infeasibility during high-GRF impact."""
    import opensim as osim

    act = osim.CoordinateActuator(coord_name)
    act.setName(f"{name_prefix}_{coord_name}")
    act.setOptimalForce(float(optimal_force))
    act.setMinControl(float(min_control))
    act.setMaxControl(float(max_control))
    model.addForce(act)


def add_foot_ground_contact_spheres(
    model,
    ground_y: float = 0.0,
    stiffness: float = 3.0e6,
    dissipation: float = 2.0,
    friction: float = 0.8,
) -> tuple[list[str], list[str]]:
    """Attach a symmetric 6-sphere-per-foot SmoothSphereHalfSpaceForce contact model.

    All 6 spheres per side attach to `calcn_r` / `calcn_l` (matching `ExternalForce`
    `applied_to_body` directly for `MocoContactTrackingGoal`) and contact a flat
    `ContactHalfSpace` floor at `y = ground_y` with outward normal `+Y`.
    Returns `(right_force_paths, left_force_paths)`.
    """
    import math
    import opensim as osim

    # Remove any pre-existing floor/foot contact spheres to keep idempotent
    floor_name = "ground_floor"
    cg_set = model.updContactGeometrySet()
    if cg_set.contains(floor_name):
        floor = osim.ContactHalfSpace.safeDownCast(cg_set.get(floor_name))
    else:
        floor = osim.ContactHalfSpace(
            osim.Vec3(0.0, float(ground_y), 0.0),
            osim.Vec3(0.0, 0.0, -0.5 * math.pi),
            model.getGround(),
            floor_name,
        )
        model.addContactGeometry(floor)

    # 6 symmetric spheres on calcn_r (x=anterior, y=superior, z=lateral); mirrored in z for calcn_l
    right_specs = [
        ("heel_med", (0.000, 0.012, -0.018), 0.030),
        ("heel_lat", (0.000, 0.012, 0.022), 0.030),
        ("mid_med", (0.085, 0.008, -0.020), 0.025),
        ("mid_lat", (0.085, 0.008, 0.032), 0.025),
        ("fore_med", (0.175, 0.006, -0.032), 0.025),
        ("fore_lat", (0.175, 0.006, 0.048), 0.025),
    ]

    body_set = model.getBodySet()
    right_paths: list[str] = []
    left_paths: list[str] = []

    for side, body_name, z_sign, out_list in (
        ("r", "calcn_r", 1.0, right_paths),
        ("l", "calcn_l", -1.0, left_paths),
    ):
        body = body_set.get(body_name)
        for tag, (x, y, z), rad in right_specs:
            sname = f"sphere_{side}_{tag}"
            fname = f"contact_{side}_{tag}"
            sphere = osim.ContactSphere(
                float(rad),
                osim.Vec3(float(x), float(y), float(z * z_sign)),
                body,
                sname,
            )
            model.addContactGeometry(sphere)

            cforce = osim.SmoothSphereHalfSpaceForce(fname, sphere, floor)
            cforce.set_stiffness(float(stiffness))
            cforce.set_dissipation(float(dissipation))
            cforce.set_static_friction(float(friction))
            cforce.set_dynamic_friction(float(friction))
            cforce.set_viscous_friction(0.5)
            cforce.set_transition_velocity(0.2)
            cforce.set_constant_contact_force(1e-5)
            cforce.set_hertz_smoothing(300.0)
            cforce.set_hunt_crossley_smoothing(50.0)
            model.addForce(cforce)
            out_list.append(f"/forceset/{fname}")

    model.finalizeFromProperties()
    model.finalizeConnections()
    print(
        f"Added {len(right_paths)} right + {len(left_paths)} left SmoothSphereHalfSpaceForce "
        f"foot-ground contacts (floor y={ground_y:.3f} m, E={stiffness:.1e}).",
        flush=True,
    )
    return right_paths, left_paths


def get_foot_contact_force_paths(model) -> tuple[list[str], list[str]]:
    """Return `(right_paths, left_paths)` for SmoothSphereHalfSpaceForce components in `model`."""
    import opensim as osim

    right_paths: list[str] = []
    left_paths: list[str] = []
    fset = model.getForceSet()
    for i in range(fset.getSize()):
        f = fset.get(i)
        if osim.SmoothSphereHalfSpaceForce.safeDownCast(f) is None:
            continue
        name = f.getName()
        if name.startswith("contact_r_"):
            right_paths.append(f"/forceset/{name}")
        elif name.startswith("contact_l_"):
            left_paths.append(f"/forceset/{name}")
    return right_paths, left_paths


def convert_jam_model_to_smooth_moco(
    base_model_path: Path,
    surrogate_map: dict[str, Path],
    lock_upper_limb: bool = False,
    smooth_mesh_contacts: dict[str, str] | None = None,
    external_loads_xml: Path | None = None,
    ground_contact: bool = False,
    ground_y: float = 0.0,
    include_pelvis_residuals: bool | None = None,
    smooth_ligaments: bool = True,
    strain_smoothing_width: float = 0.002,
    force_smoothing_width: float = 1.0,
    contact_damping: float = 0.05,
    replace_muscles_with_dgf: bool = True,
    ignore_tendon_compliance: bool = True,
    pelvis_residual_force: float = 50.0,
    muscle_reserve_force: float = 25.0,
    add_coordinate_actuators: bool = True,
    output_model_path: Path | None = None,
):
    """Convert a reference JAM `.osim` model into a Moco-smooth `opensim.Model`.

    Parameters
    ----------
    base_model_path : Path
        Reference `.osim` model (e.g., scaled Lenhart/Smith 6-DOF knee model).
    surrogate_map : dict[str, Path]
        Mapping from `Smith2018ArticularContactForce` component name (e.g.,
        `"tf_contact"`, `"pf_contact"`) to its trained surrogate JSON file.
    Muscle-driven only (DeGroote-Fregly muscles + light reserves/residuals),
    with the full 6-DOF knee and patellofemoral joint. The torque-driven mode
    (muscles removed, patella welded) has been retired: COMAK never simplifies
    the knee that way and torque actuators cannot drive the patella.
    lock_upper_limb : bool
        If True, locks neck, shoulder, elbow, forearm, and wrist coordinates
        (useful for lower-limb-only marker sets like Scherpereel 2023).
    external_loads_xml : Path | None
        Optional OpenSim ExternalLoads XML file (e.g., force-plate GRFs).
    smooth_mesh_contacts : dict[str, str] | None
        Mapping from `Smith2018ArticularContactForce` name to a force direction
        ("normal" or "gradient"): these contacts become
        `Smith2018SmoothArticularContactForce` on the same meshes (smooth
        elastic foundation from a precomputed distance field) instead of a
        surrogate. A name may not be in both maps.
    smooth_ligaments : bool
        If True, replaces every `Blankevoort1991Ligament` in the ForceSet with
        `SmoothBlankevoort1991Ligament` preserving geometry path & parameters.
    add_coordinate_actuators : bool
        If False, adds no reserves, residuals or torque actuators (the caller
        sets up its own actuation, e.g. the COMAK replica).
    """
    import opensim as osim

    if include_pelvis_residuals is None:
        # Predictive foot-ground contact runs with ZERO pelvis residuals (100% dynamically consistent)
        include_pelvis_residuals = not ground_contact

    model = osim.Model(str(base_model_path))
    # Rebuild Component subcomponent hierarchy from mutated Sets before reconnecting sockets
    model.finalizeFromProperties()
    model.finalizeConnections()

    # 0. Optional upper-limb simplification (weld torso_neckhead, lump arms into torso)
    if lock_upper_limb:
        simplify_upper_limb(model, lump_arms=True, weld_neckhead=True)

    force_set = model.updForceSet()

    effective_surrogate_map = dict(surrogate_map)

    # 1. Replace Blankevoort1991Ligament -> SmoothBlankevoort1991Ligament
    if smooth_ligaments:
        lig_names_to_replace: list[str] = []
        new_ligaments: list[Any] = []

        for i in range(force_set.getSize()):
            force = force_set.get(i)
            lig = osim.Blankevoort1991Ligament.safeDownCast(force)
            if lig is None:
                continue

            smooth_lig = osim.SmoothBlankevoort1991Ligament(
                lig.getName(),
                float(lig.get_linear_stiffness()),
                float(lig.get_slack_length()),
                float(lig.get_transition_strain()),
                float(lig.get_damping_coefficient()),
            )
            smooth_lig.set_enable_smooth_transitions(True)
            smooth_lig.set_strain_smoothing_width(strain_smoothing_width)
            smooth_lig.set_force_smoothing_width(force_smoothing_width)

            # Clone the underlying GeometryPath / AbstractGeometryPath
            src_path = lig.getPath()
            smooth_lig.set_path(src_path.clone())

            lig_names_to_replace.append(lig.getName())
            new_ligaments.append(smooth_lig)

        for name in lig_names_to_replace:
            idx = force_set.getIndex(name)
            if idx >= 0:
                force_set.remove(idx)
        for new_lig in new_ligaments:
            model.addForce(new_lig)

        if new_ligaments:
            print(
                f"Converted {len(new_ligaments)} Blankevoort1991Ligament(s) -> "
                "SmoothBlankevoort1991Ligament."
            )

    # 2a. Replace Smith2018ArticularContactForce -> Smith2018SmoothArticularContactForce
    smooth_mesh_contacts = dict(smooth_mesh_contacts or {})
    both = set(smooth_mesh_contacts) & set(effective_surrogate_map)
    if both:
        raise ValueError(f"Contacts given both a surrogate and a smooth mesh model: {sorted(both)}")
    if smooth_mesh_contacts:
        base_dir = Path(base_model_path).resolve().parent
        replaced = []
        for fname, direction in smooth_mesh_contacts.items():
            idx = force_set.getIndex(fname)
            smith = osim.Smith2018ArticularContactForce.safeDownCast(force_set.get(idx)) if idx >= 0 else None
            if smith is None:
                raise RuntimeError(f"'{fname}' is not a Smith2018ArticularContactForce in the model.")
            target_mesh = osim.Smith2018ContactMesh.safeDownCast(
                smith.getSocket("target_mesh").getConnecteeAsObject())
            casting_mesh = osim.Smith2018ContactMesh.safeDownCast(
                smith.getSocket("casting_mesh").getConnecteeAsObject())
            smooth = osim.Smith2018SmoothArticularContactForce()
            smooth.setName(fname)
            smooth.set_elastic_foundation_formulation(smith.get_elastic_foundation_formulation())
            smooth.set_use_lumped_contact_model(smith.get_use_lumped_contact_model())
            smooth.set_force_direction(direction)
            smooth.updSocket("target_mesh").setConnecteePath(target_mesh.getAbsolutePathString())
            smooth.updSocket("casting_mesh").setConnecteePath(casting_mesh.getAbsolutePathString())
            force_set.remove(idx)
            model.addForce(smooth)
            replaced.append(f"{fname} ({direction})")
        # Keep the meshes findable when the model is saved elsewhere: store
        # absolute paths (Smith2018ContactMesh resolves relative mesh paths
        # against the working directory at load, not the model's folder).
        cg_set = model.updContactGeometrySet()
        for i in range(cg_set.getSize()):
            mesh = osim.Smith2018ContactMesh.safeDownCast(cg_set.get(i))
            if mesh is None:
                continue
            for prop in ("mesh_file", "mesh_back_file"):
                if prop == "mesh_back_file" and mesh.getPropertyByName(prop).size() == 0:
                    continue
                rel = mesh.get_mesh_file() if prop == "mesh_file" else mesh.get_mesh_back_file()
                if not rel or Path(rel).is_absolute():
                    continue
                for cand in (base_dir / rel, base_dir / "Geometry" / rel):
                    if cand.exists():
                        (mesh.set_mesh_file if prop == "mesh_file" else mesh.set_mesh_back_file)(str(cand))
                        break
        print(f"Converted Smith2018ArticularContactForce -> Smith2018SmoothArticularContactForce: {', '.join(replaced)}")

    # 2b. Replace Smith2018ArticularContactForce -> SmoothSurrogateArticularContactForce
    if effective_surrogate_map:
        contact_names_to_remove: list[str] = []
        new_contacts: list[Any] = []

        for i in range(force_set.getSize()):
            force = force_set.get(i)
            fname = force.getName()
            if fname not in effective_surrogate_map:
                continue
            smith = osim.Smith2018ArticularContactForce.safeDownCast(force)
            if smith is None:
                raise RuntimeError(
                    f"Force '{fname}' in --surrogate-map is not a Smith2018ArticularContactForce."
                )

            target_mesh = osim.Smith2018ContactMesh.safeDownCast(
                smith.getSocket("target_mesh").getConnecteeAsObject()
            )
            casting_mesh = osim.Smith2018ContactMesh.safeDownCast(
                smith.getSocket("casting_mesh").getConnecteeAsObject()
            )

            # The surrogate is trained in the mesh frames (getMeshFrame()) but is wired to
            # the mesh bodies' frames here, because the meshes are stripped from the saved
            # model below. That is only equivalent when the mesh offsets are zero.
            for mesh in (target_mesh, casting_mesh):
                loc = mesh.get_location()
                ori = mesh.get_orientation()
                if any(abs(float(loc.get(k))) > 1e-12 or abs(float(ori.get(k))) > 1e-12 for k in range(3)):
                    raise RuntimeError(
                        f"Smith2018ContactMesh '{mesh.getName()}' has a non-zero location/orientation; "
                        "the surrogate frames would not match the training frames."
                    )

            surr_path = Path(effective_surrogate_map[fname]).resolve()
            if not surr_path.exists():
                raise FileNotFoundError(
                    f"Surrogate JSON for '{fname}' not found: {surr_path}"
                )

            surr = osim.SmoothSurrogateArticularContactForce(
                fname,
                target_mesh.getFrame(),
                casting_mesh.getFrame(),
                str(surr_path),
            )
            surr.set_damping_coefficient(contact_damping)
            contact_names_to_remove.append(fname)
            new_contacts.append(surr)

        for name in contact_names_to_remove:
            idx = force_set.getIndex(name)
            if idx >= 0:
                force_set.remove(idx)
        for new_c in new_contacts:
            model.addForce(new_c)

        print(
            f"Converted {len(new_contacts)} Smith2018ArticularContactForce(s) -> "
            "SmoothSurrogateArticularContactForce."
        )

    # Remove unused Smith2018ContactMesh objects if no Smith2018ArticularContactForce remains,
    # so saved smooth Moco .osim models load cleanly without requiring external .stl meshes.
    has_smith_contact = any(
        osim.Smith2018ArticularContactForce.safeDownCast(force_set.get(i)) is not None
        or osim.Smith2018SmoothArticularContactForce.safeDownCast(force_set.get(i)) is not None
        for i in range(force_set.getSize())
    )
    if not has_smith_contact:
        cg_set = model.updContactGeometrySet()
        mesh_names = [
            cg_set.get(i).getName()
            for i in range(cg_set.getSize())
            if osim.Smith2018ContactMesh.safeDownCast(cg_set.get(i)) is not None
        ]
        for mname in mesh_names:
            idx = cg_set.getIndex(mname)
            if idx >= 0:
                cg_set.remove(idx)
        if mesh_names:
            print(f"Removed {len(mesh_names)} unused Smith2018ContactMesh(es) for self-contained smooth model.")

    # Rebuild Component subcomponent hierarchy from mutated Sets before reconnecting sockets
    model.finalizeFromProperties()
    model.finalizeConnections()

    # 3. Replace fully locked joints with WeldJoints directly (avoids upstream OpenSim
    # ModelFactory::replaceJointWithWeldJoint nullptr segfault on Body child frames).
    joints_to_weld: list[str] = []
    joint_set = model.getJointSet()
    # Weld any joint whose coordinates are all marked default_locked
    for i in range(joint_set.getSize()):
        j = joint_set.get(i)
        jname = j.getName()
        if jname in joints_to_weld or osim.WeldJoint.safeDownCast(j) is not None:
            continue
        nc = j.numCoordinates()
        if nc > 0 and all(j.get_coordinates(k).getDefaultLocked() for k in range(nc)):
            joints_to_weld.append(jname)

    welded_names: list[str] = []
    for jname in joints_to_weld:
        if _weld_joint_in_place(model, jname):
            welded_names.append(jname)
    if welded_names:
        print(f"Replaced joint(s) with WeldJoints for MocoCasADiSolver: {', '.join(welded_names)}", flush=True)

    # 4. Apply actuation and external loads via ModelProcessor
    processor = osim.ModelProcessor(model)

    if replace_muscles_with_dgf:
        processor.append(osim.ModOpReplaceMusclesWithDeGrooteFregly2016())
        processor.append(osim.ModOpIgnorePassiveFiberForcesDGF())
        processor.append(osim.ModOpScaleActiveFiberForceCurveWidthDGF(1.5))
    if ignore_tendon_compliance:
        processor.append(osim.ModOpIgnoreTendonCompliance())

    if external_loads_xml is not None and not ground_contact:
        ext_path = Path(external_loads_xml).resolve()
        if not ext_path.exists():
            raise FileNotFoundError(f"ExternalLoads XML not found: {ext_path}")
        processor.append(osim.ModOpAddExternalLoads(str(ext_path)))
        print(f"Attached ExternalLoads from {ext_path}")

    moco_model = processor.process()
    moco_model.finalizeFromProperties()
    moco_model.finalizeConnections()

    if ground_contact:
        add_foot_ground_contact_spheres(moco_model, ground_y=ground_y)

    # 5. Add CoordinateActuators (reserves/residuals; lumbar/upper limb have no muscles)
    # Strictly exclude passive 6-DOF knee/PFJ secondary coordinates so contact + ligaments govern them.
    moco_coords = moco_model.getCoordinateSet()
    added_acts = 0
    for i in range(moco_coords.getSize() if add_coordinate_actuators else 0):
        c = moco_coords.get(i)
        cname = c.getName()
        if c.getDefaultLocked() or cname in PASSIVE_KNEE_COORDS:
            continue
        if cname in PELVIS_COORDS:
            if include_pelvis_residuals:
                _add_coordinate_actuator(
                    moco_model, cname, pelvis_residual_force, name_prefix="residual"
                )
                added_acts += 1
        else:
            # Muscle mode: lumbar/upper-limb have no muscles in lenhart2015, so give them torque actuators;
            # lower-limb joints get small reserves for dynamic feasibility.
            if cname.startswith(("lumbar_",) + UPPER_LIMB_AND_NECK_PREFIXES):
                _add_coordinate_actuator(moco_model, cname, 100.0, name_prefix="torque")
            else:
                _add_coordinate_actuator(
                    moco_model, cname, muscle_reserve_force, name_prefix="reserve"
                )
            added_acts += 1

    moco_model.finalizeFromProperties()
    moco_model.finalizeConnections()
    print(
        f"Muscle-driven model, "
        f"ground_contact={ground_contact}, pelvis_residuals={include_pelvis_residuals}: "
        f"added {added_acts} CoordinateActuator(s) (excluding passive 6-DOF knee/PFJ coordinates).",
        flush=True,
    )

    if output_model_path is not None:
        output_model_path.parent.mkdir(parents=True, exist_ok=True)
        _print_model_with_relative_surrogates(moco_model, output_model_path)
        print(f"Saved Moco-ready smooth model to {output_model_path}")

    return moco_model


def _print_model_with_relative_surrogates(model, output_model_path: Path) -> None:
    """Save `model`, storing surrogate_file paths relative to the saved file's folder.

    SmoothSurrogateArticularContactForce resolves relative paths against the model
    file's directory, so the saved .osim stays portable (e.g., HPC <-> Windows GUI).
    The in-memory model keeps its absolute paths.
    """
    import opensim as osim

    out_dir = Path(output_model_path).resolve().parent
    fset = model.updForceSet()
    originals: list[tuple[Any, str]] = []
    for i in range(fset.getSize()):
        surr = osim.SmoothSurrogateArticularContactForce.safeDownCast(fset.get(i))
        if surr is None:
            continue
        abs_path = surr.get_surrogate_file()
        if abs_path and Path(abs_path).is_absolute():
            originals.append((surr, abs_path))
            surr.set_surrogate_file(Path(os.path.relpath(abs_path, out_dir)).as_posix())
    try:
        model.printToXML(str(output_model_path))
    finally:
        for surr, abs_path in originals:
            surr.set_surrogate_file(abs_path)
        if originals:
            model.finalizeFromProperties()
            model.finalizeConnections()


_IPOPT_OPT_MARKER = "# written by moco_jam_utils.configure_moco_casadi_solver"


def _write_ipopt_option_file(linear_solver: str, directory: Path | None = None,
                             options: dict | None = None) -> None:
    """Select IPOPT's linear solver through an `ipopt.opt` file in the working directory.

    MocoCasADiSolver has no property for IPOPT's `linear_solver`, but IPOPT reads
    `ipopt.opt` from the current working directory. Confirm it took effect in the
    IPOPT log (with print_user_options it lists `linear_solver`). A stale file we
    wrote earlier is removed when ma57 is not available, so runs never request it
    without libcoinhsl.
    """
    opt_path = (directory or Path.cwd()) / "ipopt.opt"
    ours = opt_path.exists() and _IPOPT_OPT_MARKER in opt_path.read_text(encoding="utf-8")
    opts = dict(options or {})
    if linear_solver != "mumps":
        opts = {"linear_solver": linear_solver, **opts}
    if not opts:
        if ours:
            opt_path.unlink()
        return
    if opt_path.exists() and not ours:
        print(f"Note: leaving user-provided {opt_path} untouched (wanted {opts}).")
        return
    body = "".join(f"{k} {v}\n" for k, v in opts.items())
    opt_path.write_text(f"{_IPOPT_OPT_MARKER}\n{body}", encoding="utf-8")
    print(f"Wrote {opt_path} ({', '.join(f'{k} {v}' for k, v in opts.items())}).", flush=True)


def configure_moco_casadi_solver(
    study,
    num_mesh_intervals: int = 50,
    threads: int = 8,
    convergence_tol: float = 1e-3,
    constraint_tol: float = 1e-3,
    max_iterations: int = 2000,
    fd_scheme: str = "central",
    linear_solver: str = "auto",
    dynamics_mode: str = "explicit",
    accel_weight: float = 1e-6,
    ipopt_options: dict | None = None,
):
    """Initialize and configure MocoCasADiSolver for smooth 6-DOF knee models.

    ipopt_options: extra IPOPT options written to ipopt.opt in the working
    directory (e.g. {"bound_push": 1e-8}).
    """
    solver = study.initCasADiSolver()
    solver.set_num_mesh_intervals(num_mesh_intervals)
    solver.set_transcription_scheme("hermite-simpson")
    solver.set_multibody_dynamics_mode(dynamics_mode)
    if dynamics_mode == "implicit":
        solver.set_minimize_implicit_multibody_accelerations(True)
        solver.set_implicit_multibody_accelerations_weight(accel_weight)
    solver.set_optim_finite_difference_scheme(fd_scheme)
    solver.set_optim_convergence_tolerance(convergence_tol)
    solver.set_optim_constraint_tolerance(constraint_tol)
    solver.set_optim_max_iterations(max_iterations)
    solver.set_parallel(max(1, threads))

    if linear_solver == "auto":
        chosen_ls = "ma57" if _has_coinhsl() else "mumps"
    else:
        chosen_ls = linear_solver
    solver.set_optim_solver("ipopt")
    solver.set_optim_ipopt_print_level(5)
    _write_ipopt_option_file(chosen_ls, options=ipopt_options)
    print(
        f"Configured MocoCasADiSolver: intervals={num_mesh_intervals}, "
        f"threads={threads}, dynamics={dynamics_mode}, fd={fd_scheme}, "
        f"ipopt_linear_solver={chosen_ls} (via ipopt.opt)",
        flush=True,
    )
    return solver


def extract_scalar_outputs(
    model, trajectory, output_paths: list[str]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate scalar OpenSim Outputs along a converged MocoTrajectory."""
    import opensim as osim

    path_vec = osim.StdVectorString()
    for p in output_paths:
        # analyzeMocoTrajectory interprets strings as regex; escape literal '|'
        regex_p = p.replace("|", r"\|") if r"\|" not in p else p
        path_vec.append(regex_p)

    if hasattr(osim, "analyzeMocoTrajectory"):
        table = osim.analyzeMocoTrajectory(model, trajectory, path_vec)
    else:
        table = osim.analyze(
            model,
            trajectory.exportToStatesTable(),
            trajectory.exportToControlsTable(),
            path_vec,
        )
    times = np.array(list(table.getIndependentColumn()), dtype=np.float64)
    labels = list(table.getColumnLabels())
    results: dict[str, np.ndarray] = {}
    for col_idx, lbl in enumerate(labels):
        col = table.getDependentColumnAtIndex(col_idx)
        results[lbl] = np.array([float(col[r]) for r in range(col.size())], dtype=np.float64)
    return times, results


def objective_breakdown(solution) -> dict[str, float]:
    """Per-goal objective values of a MocoSolution (empty for a MocoTrajectory read from file)."""
    terms: dict[str, float] = {}
    if not hasattr(solution, "getObjectiveTermNames"):
        return terms
    try:
        for name in list(solution.getObjectiveTermNames()):
            terms[str(name)] = float(solution.getObjectiveTerm(name))
    except Exception:
        return {}
    return terms


def summarize_ab_comparison(
    baseline_metrics: dict[str, float],
    minimized_metrics: dict[str, float],
    title: str,
    save_json: Path | None = None,
) -> dict[str, Any]:
    """Print and optionally save a Baseline vs. Minimized comparison table."""
    report: dict[str, Any] = {"title": title, "metrics": {}}
    print(f"\n=== {title} ===")
    print(f"  {'Metric':<38s} {'Baseline':>12s} {'Minimized':>12s} {'Delta (%)':>10s}")
    for key, base_val in baseline_metrics.items():
        min_val = minimized_metrics.get(key, float("nan"))
        pct = (
            100.0 * (min_val - base_val) / (abs(base_val) + 1e-12)
            if np.isfinite(base_val) and np.isfinite(min_val)
            else float("nan")
        )
        report["metrics"][key] = {
            "baseline": float(base_val),
            "minimized": float(min_val),
            "delta_pct": float(pct),
        }
        print(f"  {key:<38s} {base_val:12.4g} {min_val:12.4g} {pct:+10.2f}")

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved A/B comparison report to {save_json}")
    return report
