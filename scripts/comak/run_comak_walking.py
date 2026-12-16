"""COMAK reference run: the OpenSim-JAM walking example through our build.

Reproduces jam-resources/matlab/example/Walking/Walking/exampleWalking.m with
the COMAK tools ported into OpenSim/Comak (opensim.COMAKInverseKinematicsTool,
opensim.COMAKTool):

1. COMAKInverseKinematicsTool: passive settle + knee-flexion sweep of the
   11 knee/PF secondary coordinates -> spline constraint functions vs
   knee_flex_r -> constrained marker IK of overground_17.
2. COMAKTool: per-frame muscle-redundancy solve with the secondary coordinates
   in quasi-static equilibrium, external loads applied, reserves on the
   joints without muscles.
3. InverseDynamicsTool on the COMAK kinematics (optional).
4. JointMechanicsTool on the COMAK states: ligament, contact and muscle
   outputs as .sto tables in joint-mechanics/ (optional .vtp files).

The settings match the MATLAB example exactly (only the time window and
output folder are options), so the results can be compared with OpenSim-JAM
release outputs and later with the Moco COMAK replica.

Data: bash scripts/comak/fetch_jam_resources.sh (projects/comak_walking/data/jam-resources).

Example (container on HPC, from the repository root bound at /work):
  python3 -u scripts/comak/run_comak_walking.py \
      --jam-resources projects/comak_walking/data/jam-resources --stop-time 2.36 \
      --output-dir projects/comak_walking/results
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

SECONDARY = [
    ("/jointset/knee_r/knee_add_r", 0.01),
    ("/jointset/knee_r/knee_rot_r", 0.01),
    ("/jointset/knee_r/knee_tx_r", 0.05),
    ("/jointset/knee_r/knee_ty_r", 0.05),
    ("/jointset/knee_r/knee_tz_r", 0.05),
    ("/jointset/pf_r/pf_flex_r", 0.01),
    ("/jointset/pf_r/pf_rot_r", 0.01),
    ("/jointset/pf_r/pf_tilt_r", 0.01),
    ("/jointset/pf_r/pf_tx_r", 0.005),
    ("/jointset/pf_r/pf_ty_r", 0.005),
    ("/jointset/pf_r/pf_tz_r", 0.005),
]

PRESCRIBED = [
    "/jointset/gnd_pelvis/pelvis_tx", "/jointset/gnd_pelvis/pelvis_ty",
    "/jointset/gnd_pelvis/pelvis_tz", "/jointset/gnd_pelvis/pelvis_tilt",
    "/jointset/gnd_pelvis/pelvis_list", "/jointset/gnd_pelvis/pelvis_rot",
    "/jointset/subtalar_r/subt_angle_r", "/jointset/mtp_r/mtp_angle_r",
    "/jointset/hip_l/hip_flex_l", "/jointset/hip_l/hip_add_l",
    "/jointset/hip_l/hip_rot_l", "/jointset/pf_l/pf_l_r3",
    "/jointset/pf_l/pf_l_tx", "/jointset/pf_l/pf_l_ty",
    "/jointset/knee_l/knee_flex_l", "/jointset/ankle_l/ankle_flex_l",
    "/jointset/subtalar_l/subt_angle_l", "/jointset/mtp_l/mtp_angle_l",
    "/jointset/pelvis_torso/lumbar_ext", "/jointset/pelvis_torso/lumbar_latbend",
    "/jointset/pelvis_torso/lumbar_rot", "/jointset/torso_neckhead/neck_ext",
    "/jointset/torso_neckhead/neck_latbend", "/jointset/torso_neckhead/neck_rot",
    "/jointset/acromial_r/arm_add_r", "/jointset/acromial_r/arm_flex_r",
    "/jointset/acromial_r/arm_rot_r", "/jointset/elbow_r/elbow_flex_r",
    "/jointset/radioulnar_r/pro_sup_r", "/jointset/radius_hand_r/wrist_flex_r",
    "/jointset/acromial_l/arm_add_l", "/jointset/acromial_l/arm_flex_l",
    "/jointset/acromial_l/arm_rot_l", "/jointset/elbow_l/elbow_flex_l",
    "/jointset/radioulnar_l/pro_sup_l", "/jointset/radius_hand_l/wrist_flex_l",
]

PRIMARY = [
    "/jointset/hip_r/hip_flex_r", "/jointset/hip_r/hip_add_r",
    "/jointset/hip_r/hip_rot_r", "/jointset/knee_r/knee_flex_r",
    "/jointset/ankle_r/ankle_flex_r",
]

MARKER_WEIGHTS = {
    "S2": 10, "R.ASIS": 10, "R.PSIS": 10, "L.ASIS": 10, "L.PSIS": 10,
    "R.Clavicle": 1, "L.Clavicle": 1, "R.Shoulder": 1, "L.Shoulder": 1,
    "R.Bicep": 1, "R.Elbow": 1, "R.Forearm": 1, "R.Wrist": 1,
    "L.Bicep": 1, "L.Elbow": 1, "L.Forearm": 1, "L.Wrist": 1,
    "R.Knee": 10, "R.TH1": 5, "R.TH2": 5, "R.TH3": 5, "R.Ankle": 10,
    "R.SH1": 5, "R.SH2": 5, "R.SH3": 5, "R.MT5": 5, "R.Heel": 5,
    "L.Knee": 10, "L.TH1": 5, "L.TH2": 5, "L.TH3": 5, "L.TH4": 5,
    "L.Ankle": 10, "L.SH1": 5, "L.SH2": 5, "L.SH3": 5, "L.MT5": 5, "L.Heel": 5,
}


def build_comak_ik(osim, model_file: Path, trc_file: Path, ik_dir: Path,
                   start: float, stop: float):
    ik = osim.COMAKInverseKinematicsTool()
    ik.set_model_file(str(model_file))
    ik.set_results_directory(str(ik_dir))
    ik.set_results_prefix("walking")
    ik.set_perform_secondary_constraint_sim(True)
    for path, _ in SECONDARY:
        ik.append_secondary_coordinates(path)
    ik.set_secondary_coupled_coordinate("/jointset/knee_r/knee_flex_r")
    ik.set_secondary_constraint_sim_settle_threshold(1e-4)
    ik.set_secondary_constraint_sim_sweep_time(3.0)
    ik.set_secondary_coupled_coordinate_start_value(0)
    ik.set_secondary_coupled_coordinate_stop_value(100)
    ik.set_secondary_constraint_sim_integrator_accuracy(1e-2)
    ik.set_secondary_constraint_sim_internal_step_limit(10000)
    ik.set_secondary_constraint_function_file(
        str(ik_dir / "secondary_coordinate_constraint_functions.xml"))
    ik.set_constraint_function_num_interpolation_points(20)
    ik.set_print_secondary_constraint_sim_results(True)
    ik.set_constrained_model_file(str(ik_dir / "ik_constrained_model.osim"))
    ik.set_perform_inverse_kinematics(True)
    ik.set_marker_file(str(trc_file))
    ik.set_output_motion_file("overground_17_ik.mot")
    ik.set_time_range(0, start)
    ik.set_time_range(1, stop)
    ik.set_report_errors(True)
    ik.set_report_marker_locations(False)
    ik.set_ik_constraint_weight(100)
    ik.set_ik_accuracy(1e-5)
    ik.set_use_visualizer(False)
    tasks = osim.IKTaskSet()
    for name, weight in MARKER_WEIGHTS.items():
        task = osim.IKMarkerTask()
        task.setName(name)
        task.setWeight(weight)
        tasks.cloneAndAppend(task)
    ik.set_IKTaskSet(tasks)
    return ik


def build_comak(osim, model_file: Path, ik_mot: Path, ext_loads: Path,
                reserves: Path, comak_dir: Path, start: float, stop: float):
    comak = osim.COMAKTool()
    comak.set_model_file(str(model_file))
    comak.set_coordinates_file(str(ik_mot))
    comak.set_external_loads_file(str(ext_loads))
    comak.set_results_directory(str(comak_dir))
    comak.set_results_prefix("walking")
    comak.set_replace_force_set(False)
    comak.set_force_set_file(str(reserves))
    comak.set_start_time(start)
    comak.set_stop_time(stop)
    comak.set_time_step(0.01)
    comak.set_lowpass_filter_frequency(6)
    comak.set_print_processed_input_kinematics(False)
    for path in PRESCRIBED:
        comak.append_prescribed_coordinates(path)
    for path in PRIMARY:
        comak.append_primary_coordinates(path)
    sec_set = osim.COMAKSecondaryCoordinateSet()
    for path, max_change in SECONDARY:
        sc = osim.COMAKSecondaryCoordinate()
        sc.setName(path.rsplit("/", 1)[-1])
        sc.set_coordinate(path)
        sc.set_max_change(max_change)
        sec_set.cloneAndAppend(sc)
    comak.set_COMAKSecondaryCoordinateSet(sec_set)
    comak.set_settle_secondary_coordinates_at_start(True)
    comak.set_settle_threshold(1e-3)
    comak.set_settle_accuracy(1e-2)
    comak.set_settle_internal_step_limit(10000)
    comak.set_print_settle_sim_results(True)
    comak.set_settle_sim_results_directory(str(comak_dir))
    comak.set_settle_sim_results_prefix("walking_settle_sim")
    comak.set_max_iterations(25)
    comak.set_udot_tolerance(1)
    comak.set_udot_worse_case_tolerance(50)
    comak.set_unit_udot_epsilon(1e-6)
    comak.set_optimization_scale_delta_coord(1)
    comak.set_ipopt_diagnostics_level(3)
    comak.set_ipopt_max_iterations(500)
    comak.set_ipopt_convergence_tolerance(1e-4)
    comak.set_ipopt_constraint_tolerance(1e-4)
    comak.set_ipopt_limited_memory_history(200)
    comak.set_ipopt_nlp_scaling_max_gradient(10000)
    comak.set_ipopt_nlp_scaling_min_value(1e-8)
    comak.set_ipopt_obj_scaling_factor(1)
    comak.set_activation_exponent(2)
    comak.set_contact_energy_weight(0)
    comak.set_non_muscle_actuator_weight(1000)
    comak.set_model_assembly_accuracy(1e-12)
    comak.set_use_visualizer(False)
    return comak


def build_joint_mechanics(osim, model_file: Path, states_sto: Path, out_dir: Path,
                          basename: str, start: float = -1, stop: float = -1,
                          write_vtp: bool = False, activations_sto=None, forces_sto=None):
    """JointMechanicsTool on COMAK states, as in exampleWalking.m but with .sto
    tables (<basename>_ligaments/_contacts/_muscles/_coordinates.sto) in place
    of the .h5 file and no cycle normalisation.

    COMAK's _states.sto keeps the default muscle activations (COMAK applies its
    solution as overridden actuator forces), so pass its _activations.sto and
    _force.sto for the muscle outputs. Ligament and contact outputs depend only
    on the kinematics in the states file."""
    jm = osim.JointMechanicsTool()
    jm.set_model_file(str(model_file))
    jm.set_input_states_file(str(states_sto))
    if activations_sto:
        jm.set_input_activations_file(str(activations_sto))
    if forces_sto:
        jm.set_input_forces_file(str(forces_sto))
    jm.set_use_muscle_physiology(False)
    jm.set_results_file_basename(basename)
    jm.set_results_directory(str(out_dir))
    jm.set_start_time(start)
    jm.set_stop_time(stop)
    jm.set_resample_step_size(-1)
    jm.set_normalize_to_cycle(False)
    jm.set_lowpass_filter_frequency(-1)
    jm.set_print_processed_kinematics(False)
    for prop, value in (("contacts", "all"), ("contact_outputs", "all"),
                        ("contact_mesh_properties", "none"), ("ligaments", "all"),
                        ("ligament_outputs", "all"), ("muscles", "all"),
                        ("muscle_outputs", "all"), ("attached_geometry_bodies", "none")):
        getattr(jm, f"set_{prop}")(0, value)
    jm.set_output_orientation_frame("ground")
    jm.set_output_position_frame("ground")
    jm.set_write_vtp_files(write_vtp)
    jm.set_vtp_file_format("binary")
    jm.set_write_sto_files(True)
    jm.set_write_h5_file(False)
    jm.set_write_transforms_file(False)
    jm.set_use_visualizer(False)
    return jm


def run_inverse_dynamics(osim, model_file: Path, ext_loads: Path,
                         values_sto: Path, id_dir: Path, start: float, stop: float):
    id_tool = osim.InverseDynamicsTool()
    id_tool.setResultsDir(str(id_dir))
    id_tool.setModelFileName(str(model_file))
    id_tool.setStartTime(start)
    id_tool.setEndTime(stop)
    exclude = osim.ArrayStr()
    exclude.append("ALL")
    id_tool.setExcludedForces(exclude)
    id_tool.setExternalLoadsFileName(str(ext_loads))
    id_tool.setCoordinatesFileName(str(values_sto))
    id_tool.setLowpassCutoffFrequency(6)
    id_tool.setOutputGenForceFileName("walking_inverse-dynamics.sto")
    return id_tool.run()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jam-resources", type=Path, default=Path("projects/comak_walking/data/jam-resources"))
    p.add_argument("--output-dir", type=Path, default=Path("projects/comak_walking/results"))
    p.add_argument("--start-time", type=float, default=1.16)
    p.add_argument("--stop-time", type=float, default=2.36,
                   help="COMAK stop time (example: 2.36 s; use e.g. 1.26 for a 10-frame smoke test).")
    p.add_argument("--skip-ik", action="store_true",
                   help="Reuse an existing COMAK-IK result in --output-dir.")
    p.add_argument("--skip-comak", action="store_true")
    p.add_argument("--skip-id", action="store_true")
    p.add_argument("--skip-joint-mechanics", action="store_true")
    p.add_argument("--write-vtp", action="store_true",
                   help="JointMechanicsTool also writes .vtp contact/ligament files (large).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import opensim as osim

    model_dir = args.jam_resources.resolve() / "models" / "knee_healthy"
    model_file = model_dir / "lenhart2015" / "lenhart2015.osim"
    reserves = model_dir / "lenhart2015" / "lenhart2015_reserve_actuators.xml"
    motion = model_dir / "experimental_data" / "motion_analysis"
    trc_file = motion / "overground_17.trc"
    ext_loads = motion / "overground_17_ext_loads.xml"
    for f in (model_file, reserves, trc_file, ext_loads):
        if not f.exists():
            raise FileNotFoundError(f"{f} (run scripts/comak/fetch_jam_resources.sh)")

    out = args.output_dir.resolve()
    ik_dir, comak_dir, id_dir = (out / "comak-inverse-kinematics", out / "comak",
                                 out / "inverse-dynamics")
    jm_dir = out / "joint-mechanics"
    inputs = out / "inputs"
    for d in (ik_dir, comak_dir, id_dir, jm_dir, inputs):
        d.mkdir(parents=True, exist_ok=True)
    osim.Logger.setLevelString("Info")

    ik_mot = ik_dir / "overground_17_ik.mot"
    if not args.skip_ik:
        ik = build_comak_ik(osim, model_file, trc_file, ik_dir, args.start_time, 2.36)
        ik.printToXML(str(inputs / "comak_inverse_kinematics_settings.xml"))
        t = time.time()
        print("Running COMAKInverseKinematicsTool...", flush=True)
        if not ik.run():
            raise RuntimeError("COMAKInverseKinematicsTool failed")
        print(f"COMAK-IK done in {time.time() - t:.0f} s -> {ik_mot}", flush=True)

    if not args.skip_comak:
        comak = build_comak(osim, model_file, ik_mot, ext_loads, reserves, comak_dir,
                            args.start_time, args.stop_time)
        comak.printToXML(str(inputs / "comak_settings.xml"))
        t = time.time()
        print(f"Running COMAKTool {args.start_time}-{args.stop_time} s...", flush=True)
        if not comak.run():
            raise RuntimeError("COMAKTool failed")
        print(f"COMAK done in {time.time() - t:.0f} s -> {comak_dir}", flush=True)

    if not args.skip_id:
        values = comak_dir / "walking_values.sto"
        if values.exists():
            run_inverse_dynamics(osim, model_file, ext_loads, values, id_dir,
                                 args.start_time, args.stop_time)
            print(f"Inverse dynamics -> {id_dir}", flush=True)

    if not args.skip_comak:
        from comak_residuals import compute_residuals
        _, resid = compute_residuals(comak_dir, "walking",
                                     settings=inputs / "comak_settings.xml")
        print(f"Equilibrium residuals: {len(resid['flagged_times'])} frames above "
              f"{resid['flag_pct']}% {resid['flagged_times']}", flush=True)

    states = comak_dir / "walking_states.sto"
    if not args.skip_joint_mechanics and states.exists():
        jm = build_joint_mechanics(osim, model_file, states, jm_dir, "walking",
                                   write_vtp=args.write_vtp,
                                   activations_sto=comak_dir / "walking_activations.sto",
                                   forces_sto=comak_dir / "walking_force.sto")
        jm.printToXML(str(inputs / "joint_mechanics_settings.xml"))
        if not jm.run():
            raise RuntimeError("JointMechanicsTool failed")
        print(f"Joint mechanics -> {jm_dir}", flush=True)
    print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
