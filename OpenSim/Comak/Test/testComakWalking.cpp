/* -------------------------------------------------------------------------- *
 *                     OpenSim Comak: testComakWalking.cpp                    *
 * -------------------------------------------------------------------------- *
 * Reference test for the COMAK tools ported from OpenSim-JAM                 *
 * (opensim-jam-org/opensim-core, OpenSim/JAM; Apache-2.0, Colin Smith).      *
 *                                                                            *
 * Reproduces jam-resources/matlab/example/Walking/Walking/exampleWalking.m:  *
 * COMAKInverseKinematicsTool (secondary constraint sim + constrained IK) and *
 * COMAKTool on the Lenhart 2015 model, overground_17 walking trial.          *
 *                                                                            *
 * The data live in https://github.com/opensim-jam-org/jam-resources, not in  *
 * this repository (the upstream testJAMComak.cpp hard-coded a local path to  *
 * that repository). Point the test at a checkout with:                       *
 *     JAM_RESOURCES_DIR=/path/to/jam-resources                               *
 * (scripts/comak/fetch_jam_resources.sh makes a sparse checkout). Without    *
 * it only the settings round-trip test runs and the data test is skipped.    *
 *                                                                            *
 * Optional environment variables:                                            *
 *   COMAK_TEST_RESULTS_DIR  results folder (default ./testComakWalking)      *
 *   COMAK_TEST_STOP_TIME    COMAK stop time (default 1.26 s = 10 frames;     *
 *                           2.36 runs the full example)                      *
 *   COMAK_TEST_SKIP_IK      1 = reuse an existing COMAK-IK result            *
 *   COMAK_TEST_SKIP_COMAK   1 = run COMAK-IK only                            *
 * -------------------------------------------------------------------------- */

#include <OpenSim/Comak/osimComak.h>
#include <OpenSim/Common/IO.h>
#include <OpenSim/Common/TimeSeriesTable.h>
#include <OpenSim/Common/STOFileAdapter.h>
#include <OpenSim/Tools/IKTaskSet.h>
#include <OpenSim/Tools/IKMarkerTask.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace OpenSim;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "  [ok]   " << msg << std::endl;
    } else {
        std::cout << "  [FAIL] " << msg << std::endl;
        ++g_failures;
    }
}

std::string env(const char* name, const std::string& fallback = "") {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : fallback;
}

bool fileExists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

const std::vector<std::string> kSecondary = {
    "/jointset/knee_r/knee_add_r", "/jointset/knee_r/knee_rot_r",
    "/jointset/knee_r/knee_tx_r",  "/jointset/knee_r/knee_ty_r",
    "/jointset/knee_r/knee_tz_r",  "/jointset/pf_r/pf_flex_r",
    "/jointset/pf_r/pf_rot_r",     "/jointset/pf_r/pf_tilt_r",
    "/jointset/pf_r/pf_tx_r",      "/jointset/pf_r/pf_ty_r",
    "/jointset/pf_r/pf_tz_r"};

// max_change per secondary coordinate, as in exampleWalking.m
const std::vector<double> kMaxChange = {
    0.01, 0.01, 0.05, 0.05, 0.05, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005};

const std::vector<std::string> kPrescribed = {
    "/jointset/gnd_pelvis/pelvis_tx", "/jointset/gnd_pelvis/pelvis_ty",
    "/jointset/gnd_pelvis/pelvis_tz", "/jointset/gnd_pelvis/pelvis_tilt",
    "/jointset/gnd_pelvis/pelvis_list", "/jointset/gnd_pelvis/pelvis_rot",
    "/jointset/subtalar_r/subt_angle_r", "/jointset/mtp_r/mtp_angle_r",
    "/jointset/hip_l/hip_flex_l", "/jointset/hip_l/hip_add_l",
    "/jointset/hip_l/hip_rot_l", "/jointset/pf_l/pf_l_r3",
    "/jointset/pf_l/pf_l_tx", "/jointset/pf_l/pf_l_ty",
    "/jointset/knee_l/knee_flex_l", "/jointset/ankle_l/ankle_flex_l",
    "/jointset/subtalar_l/subt_angle_l", "/jointset/mtp_l/mtp_angle_l",
    "/jointset/pelvis_torso/lumbar_ext",
    "/jointset/pelvis_torso/lumbar_latbend",
    "/jointset/pelvis_torso/lumbar_rot",
    "/jointset/torso_neckhead/neck_ext",
    "/jointset/torso_neckhead/neck_latbend",
    "/jointset/torso_neckhead/neck_rot", "/jointset/acromial_r/arm_add_r",
    "/jointset/acromial_r/arm_flex_r", "/jointset/acromial_r/arm_rot_r",
    "/jointset/elbow_r/elbow_flex_r", "/jointset/radioulnar_r/pro_sup_r",
    "/jointset/radius_hand_r/wrist_flex_r", "/jointset/acromial_l/arm_add_l",
    "/jointset/acromial_l/arm_flex_l", "/jointset/acromial_l/arm_rot_l",
    "/jointset/elbow_l/elbow_flex_l", "/jointset/radioulnar_l/pro_sup_l",
    "/jointset/radius_hand_l/wrist_flex_l"};

const std::vector<std::string> kPrimary = {"/jointset/hip_r/hip_flex_r",
    "/jointset/hip_r/hip_add_r", "/jointset/hip_r/hip_rot_r",
    "/jointset/knee_r/knee_flex_r", "/jointset/ankle_r/ankle_flex_r"};

const std::vector<std::pair<std::string, double>> kMarkerWeights = {
    {"S2", 10}, {"R.ASIS", 10}, {"R.PSIS", 10}, {"L.ASIS", 10},
    {"L.PSIS", 10}, {"R.Clavicle", 1}, {"L.Clavicle", 1}, {"R.Shoulder", 1},
    {"L.Shoulder", 1}, {"R.Bicep", 1}, {"R.Elbow", 1}, {"R.Forearm", 1},
    {"R.Wrist", 1}, {"L.Bicep", 1}, {"L.Elbow", 1}, {"L.Forearm", 1},
    {"L.Wrist", 1}, {"R.Knee", 10}, {"R.TH1", 5}, {"R.TH2", 5},
    {"R.TH3", 5}, {"R.Ankle", 10}, {"R.SH1", 5}, {"R.SH2", 5},
    {"R.SH3", 5}, {"R.MT5", 5}, {"R.Heel", 5}, {"L.Knee", 10},
    {"L.TH1", 5}, {"L.TH2", 5}, {"L.TH3", 5}, {"L.TH4", 5},
    {"L.Ankle", 10}, {"L.SH1", 5}, {"L.SH2", 5}, {"L.SH3", 5},
    {"L.MT5", 5}, {"L.Heel", 5}};

COMAKInverseKinematicsTool buildComakIK(const std::string& modelFile,
        const std::string& trcFile, const std::string& ikDir,
        double startTime, double stopTime) {
    COMAKInverseKinematicsTool ik;
    ik.set_model_file(modelFile);
    ik.set_results_directory(ikDir);
    ik.set_results_prefix("walking");
    ik.set_perform_secondary_constraint_sim(true);
    for (const auto& c : kSecondary) ik.append_secondary_coordinates(c);
    ik.set_secondary_coupled_coordinate("/jointset/knee_r/knee_flex_r");
    ik.set_secondary_constraint_sim_settle_threshold(1e-4);
    ik.set_secondary_constraint_sim_sweep_time(3.0);
    ik.set_secondary_coupled_coordinate_start_value(0);
    ik.set_secondary_coupled_coordinate_stop_value(100);
    ik.set_secondary_constraint_sim_integrator_accuracy(1e-2);
    ik.set_secondary_constraint_sim_internal_step_limit(10000);
    ik.set_secondary_constraint_function_file(
            ikDir + "/secondary_coordinate_constraint_functions.xml");
    ik.set_constraint_function_num_interpolation_points(20);
    ik.set_print_secondary_constraint_sim_results(true);
    ik.set_constrained_model_file(ikDir + "/ik_constrained_model.osim");
    ik.set_perform_inverse_kinematics(true);
    ik.set_marker_file(trcFile);
    ik.set_output_motion_file("overground_17_ik.mot");
    ik.set_time_range(0, startTime);
    ik.set_time_range(1, stopTime);
    ik.set_report_errors(true);
    ik.set_report_marker_locations(false);
    ik.set_ik_constraint_weight(100);
    ik.set_ik_accuracy(1e-5);
    ik.set_use_visualizer(false);

    IKTaskSet tasks;
    for (const auto& mw : kMarkerWeights) {
        IKMarkerTask task;
        task.setName(mw.first);
        task.setWeight(mw.second);
        tasks.cloneAndAppend(task);
    }
    ik.set_IKTaskSet(tasks);
    return ik;
}

COMAKTool buildComak(const std::string& modelFile,
        const std::string& coordinatesFile, const std::string& extLoadsFile,
        const std::string& reserveFile, const std::string& comakDir,
        double startTime, double stopTime) {
    COMAKTool comak;
    comak.set_model_file(modelFile);
    comak.set_coordinates_file(coordinatesFile);
    comak.set_external_loads_file(extLoadsFile);
    comak.set_results_directory(comakDir);
    comak.set_results_prefix("walking");
    comak.set_replace_force_set(false);
    comak.set_force_set_file(reserveFile);
    comak.set_start_time(startTime);
    comak.set_stop_time(stopTime);
    comak.set_time_step(0.01);
    comak.set_lowpass_filter_frequency(6);
    comak.set_print_processed_input_kinematics(false);
    for (const auto& c : kPrescribed) comak.append_prescribed_coordinates(c);
    for (const auto& c : kPrimary) comak.append_primary_coordinates(c);

    COMAKSecondaryCoordinateSet secondarySet;
    for (size_t i = 0; i < kSecondary.size(); ++i) {
        COMAKSecondaryCoordinate sc;
        const std::string& path = kSecondary[i];
        sc.setName(path.substr(path.find_last_of('/') + 1));
        sc.set_coordinate(path);
        sc.set_max_change(kMaxChange[i]);
        secondarySet.cloneAndAppend(sc);
    }
    comak.set_COMAKSecondaryCoordinateSet(secondarySet);

    comak.set_settle_secondary_coordinates_at_start(true);
    comak.set_settle_threshold(1e-3);
    comak.set_settle_accuracy(1e-2);
    comak.set_settle_internal_step_limit(10000);
    comak.set_print_settle_sim_results(true);
    comak.set_settle_sim_results_directory(comakDir);
    comak.set_settle_sim_results_prefix("walking_settle_sim");
    comak.set_max_iterations(25);
    comak.set_udot_tolerance(1);
    comak.set_udot_worse_case_tolerance(50);
    comak.set_unit_udot_epsilon(1e-6);
    comak.set_optimization_scale_delta_coord(1);
    comak.set_ipopt_diagnostics_level(3);
    comak.set_ipopt_max_iterations(500);
    comak.set_ipopt_convergence_tolerance(1e-4);
    comak.set_ipopt_constraint_tolerance(1e-4);
    comak.set_ipopt_limited_memory_history(200);
    comak.set_ipopt_nlp_scaling_max_gradient(10000);
    comak.set_ipopt_nlp_scaling_min_value(1e-8);
    comak.set_ipopt_obj_scaling_factor(1);
    comak.set_activation_exponent(2);
    comak.set_contact_energy_weight(0);
    comak.set_non_muscle_actuator_weight(1000);
    comak.set_model_assembly_accuracy(1e-12);
    comak.set_use_visualizer(false);
    return comak;
}

// Settings objects serialize and deserialize (type registration + properties).
void testSettingsRoundTrip(const std::string& dir) {
    std::cout << "\n== Settings round trip" << std::endl;
    auto ik = buildComakIK("model.osim", "markers.trc", dir + "/ik", 0, 1);
    auto comak = buildComak("model.osim", "ik.mot", "loads.xml",
            "reserves.xml", dir + "/comak", 0, 1);
    const std::string ikXml = dir + "/comak_inverse_kinematics_settings.xml";
    const std::string comakXml = dir + "/comak_settings.xml";
    ik.print(ikXml);
    comak.print(comakXml);

    std::unique_ptr<Object> ikObj(Object::makeObjectFromFile(ikXml));
    auto* ik2 = dynamic_cast<COMAKInverseKinematicsTool*>(ikObj.get());
    check(ik2 != nullptr, "COMAKInverseKinematicsTool reloads from XML");
    if (ik2) {
        check(ik2->getProperty_secondary_coordinates().size() == 11,
                "11 secondary coordinates survive the round trip");
        check(ik2->get_IKTaskSet().getSize() ==
                        (int)kMarkerWeights.size(),
                "IK marker tasks survive the round trip");
    }
    std::unique_ptr<Object> cObj(Object::makeObjectFromFile(comakXml));
    auto* c2 = dynamic_cast<COMAKTool*>(cObj.get());
    check(c2 != nullptr, "COMAKTool reloads from XML");
    if (c2) {
        check(c2->getProperty_prescribed_coordinates().size() ==
                        (int)kPrescribed.size(),
                "prescribed coordinates survive the round trip");
        check(c2->get_COMAKSecondaryCoordinateSet().getSize() == 11,
                "secondary coordinate set survives the round trip");
    }
}

void checkSecondaryFunctions(const std::string& file) {
    check(fileExists(file), "secondary constraint function file written");
    if (!fileExists(file)) return;
    FunctionSet fs(file);
    check(fs.getSize() == 11, "11 secondary constraint functions");
    // Spline values must be finite and physiologically bounded over 0-90 deg
    // of knee flexion: translations within 10 cm, pf_flex (which follows knee
    // flexion) within 120 deg, other rotations within 45 deg.
    bool finite = true, bounded = true;
    for (int f = 0; f < fs.getSize(); ++f) {
        for (int k = 0; k <= 9; ++k) {
            SimTK::Vector x(1, SimTK::convertDegreesToRadians(10.0 * k));
            double y = fs.get(f).calcValue(x);
            if (!std::isfinite(y)) finite = false;
            const std::string& name = fs.get(f).getName();
            bool isTrans = name.find("_tx") != std::string::npos ||
                           name.find("_ty") != std::string::npos ||
                           name.find("_tz") != std::string::npos;
            const bool isPfFlex = name.find("pf_flex") != std::string::npos;
            const double limit = isTrans ? 0.1
                    : (isPfFlex ? SimTK::convertDegreesToRadians(120.0)
                                : SimTK::Pi / 4);
            if (std::abs(y) > limit) {
                bounded = false;
                std::cout << "         " << name << " = " << y << " at "
                          << 10 * k << " deg flexion" << std::endl;
            }
        }
    }
    check(finite, "constraint functions finite over 0-90 deg flexion");
    check(bounded, "constraint functions physiologically bounded");
}

void testWalking(const std::string& jamResources, const std::string& dir) {
    std::cout << "\n== COMAK walking reference (" << jamResources << ")"
              << std::endl;
    const std::string modelDir = jamResources + "/models/knee_healthy";
    const std::string modelFile = modelDir + "/lenhart2015/lenhart2015.osim";
    const std::string motionDir = modelDir + "/experimental_data/motion_analysis";
    const std::string trcFile = motionDir + "/overground_17.trc";
    const std::string extLoads = motionDir + "/overground_17_ext_loads.xml";
    const std::string reserves =
            modelDir + "/lenhart2015/lenhart2015_reserve_actuators.xml";
    if (!fileExists(modelFile) || !fileExists(trcFile)) {
        check(false, "jam-resources walking data found under " + modelDir);
        return;
    }

    const double startTime = 1.16;
    const double stopTime = std::stod(env("COMAK_TEST_STOP_TIME", "1.26"));
    const std::string ikDir = dir + "/comak-inverse-kinematics";
    const std::string comakDir = dir + "/comak";
    IO::makeDir(dir);
    IO::makeDir(ikDir);
    IO::makeDir(comakDir);

    const std::string ikMot = ikDir + "/overground_17_ik.mot";
    if (env("COMAK_TEST_SKIP_IK") != "1") {
        auto ik = buildComakIK(modelFile, trcFile, ikDir, startTime, 2.36);
        ik.print(dir + "/comak_inverse_kinematics_settings.xml");
        check(ik.run(), "COMAKInverseKinematicsTool::run()");
    }
    checkSecondaryFunctions(
            ikDir + "/secondary_coordinate_constraint_functions.xml");
    check(fileExists(ikMot), "COMAK-IK motion written");
    if (fileExists(ikMot)) {
        TimeSeriesTable ikTable(ikMot);
        check(ikTable.getNumRows() > 0, "COMAK-IK motion has rows");
        // Secondary coordinates must vary with flexion (coupled), not stay
        // at their defaults as with plain IK.
        bool hasCol = false;
        for (const auto& l : ikTable.getColumnLabels())
            if (l.find("pf_flex_r") != std::string::npos) hasCol = true;
        check(hasCol, "COMAK-IK motion includes pf_flex_r");
    }

    if (env("COMAK_TEST_SKIP_COMAK") == "1") return;
    auto comak = buildComak(modelFile, ikMot, extLoads, reserves, comakDir,
            startTime, stopTime);
    comak.print(dir + "/comak_settings.xml");
    check(comak.run(), "COMAKTool::run()");
    for (const std::string suffix :
            {"_activations.sto", "_values.sto", "_states.sto", "_force.sto"}) {
        check(fileExists(comakDir + "/walking" + suffix),
                "COMAK wrote walking" + suffix);
    }

    // JointMechanicsTool on the COMAK states: ligament and contact tables.
    const std::string jmDir = dir + "/joint-mechanics";
    IO::makeDir(jmDir);
    JointMechanicsTool jm;
    jm.set_model_file(modelFile);
    jm.set_input_states_file(comakDir + "/walking_states.sto");
    jm.set_use_muscle_physiology(false);
    jm.set_results_file_basename("walking");
    jm.set_results_directory(jmDir);
    jm.set_start_time(-1);
    jm.set_stop_time(-1);
    jm.set_normalize_to_cycle(false);
    jm.set_contacts(0, "all");
    jm.set_contact_outputs(0, "all");
    jm.set_ligaments(0, "all");
    jm.set_ligament_outputs(0, "all");
    jm.set_muscles(0, "none");
    jm.set_attached_geometry_bodies(0, "none");
    jm.set_write_vtp_files(false);
    jm.set_write_h5_file(false);
    jm.print(dir + "/joint_mechanics_settings.xml");
    check(jm.run(), "JointMechanicsTool::run()");
    const std::string ligFile = jmDir + "/walking_ligaments.sto";
    const std::string cntFile = jmDir + "/walking_contacts.sto";
    check(fileExists(ligFile), "JointMechanicsTool wrote walking_ligaments.sto");
    check(fileExists(cntFile), "JointMechanicsTool wrote walking_contacts.sto");
    if (fileExists(cntFile)) {
        TimeSeriesTable cnt(cntFile);
        const auto& labels = cnt.getColumnLabels();
        const std::string col = "tf_contact.casting_total_contact_force_y";
        const bool has = std::find(labels.begin(), labels.end(), col) !=
                         labels.end();
        check(has, "contacts table has " + col);
        if (has) {
            const auto f = cnt.getDependentColumn(col);
            double peak = 0;
            for (int i = 0; i < f.size(); ++i)
                peak = std::max(peak, std::abs(f[i]));
            // Stance tibiofemoral contact is ~1-4 BW (61 kg model).
            check(peak > 300 && peak < 5000,
                    "tibiofemoral contact force peak in range (" +
                            std::to_string(peak) + " N)");
        }
    }
}

} // namespace

int main() {
    try {
        const std::string dir =
                env("COMAK_TEST_RESULTS_DIR", "testComakWalking");
        IO::makeDir(dir);
        testSettingsRoundTrip(dir);

        const std::string jamResources = env("JAM_RESOURCES_DIR");
        if (jamResources.empty()) {
            std::cout << "\nJAM_RESOURCES_DIR not set: skipping the COMAK "
                         "walking reference test." << std::endl;
        } else {
            testWalking(jamResources, dir);
        }
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "\n" << (g_failures ? "FAILED" : "PASSED") << " ("
              << g_failures << " failure(s))" << std::endl;
    return g_failures ? 1 : 0;
}
