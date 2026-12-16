#include <OpenSim/Jam/Smith2018ArticularContactForce.h>
#include <OpenSim/Jam/Smith2018ContactMesh.h>
#include <OpenSim/Jam/Smith2018SmoothArticularContactForce.h>
#include <OpenSim/Jam/SmoothBlankevoort1991Ligament.h>
#include <OpenSim/Jam/SmoothSurrogateArticularContactForce.h>
#include <OpenSim/Simulation/Model/Model.h>
#include <OpenSim/Simulation/SimbodyEngine/FreeJoint.h>
#include <OpenSim/Simulation/SimbodyEngine/SliderJoint.h>
#include <OpenSim/Simulation/SimbodyEngine/WeldJoint.h>

#include <catch2/catch_all.hpp>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace OpenSim;

TEST_CASE("SmoothBlankevoort1991Ligament continuity and model evaluation") {
    SmoothBlankevoort1991Ligament lig("acl_am", 5000.0, 0.03, 0.03, 50.0);
    lig.set_enable_smooth_transitions(true);
    lig.set_strain_smoothing_width(0.002);
    lig.set_force_smoothing_width(1.0);
    lig.finalizeFromProperties();

    SECTION("Matches Blankevoort (1991) asymptotically in linear regime") {
        const double e = 0.10;
        const double fExact = 5000.0 * (e - 0.5 * 0.03);
        const double fSmooth = lig.calcSpringForceFromStrain(e);
        REQUIRE(std::abs(fSmooth - fExact) < 1e-2);
    }

    SECTION("Eliminates zero-strain damping discontinuity") {
        const double h = 1e-5;
        const double edot = 2.0;
        for (double e0 : {0.0, 0.06}) {
            const double fm = lig.calcTotalForceFromStrainAndRate(e0 - h, edot);
            const double f0 = lig.calcTotalForceFromStrainAndRate(e0, edot);
            const double fp = lig.calcTotalForceFromStrainAndRate(e0 + h, edot);
            const double dfwd = (fp - f0) / h;
            const double dbwd = (f0 - fm) / h;
            const double relGap =
                std::abs(dfwd - dbwd) / (std::abs(dfwd) + 1e-9);
            REQUIRE(relGap < 1e-2);
        }
    }

    SECTION("Damping acts only while taut and lengthening (as in opensim-jam)") {
        const double e = 0.10;
        const double fSpring = lig.calcSpringForceFromStrain(e);
        // Shortening: no damping, so total force stays at the spring force.
        REQUIRE(lig.calcTotalForceFromStrainAndRate(e, -2.0) ==
                Catch::Approx(fSpring).margin(1e-2));
        // Lengthening: damping adds c * strain_rate.
        REQUIRE(lig.calcTotalForceFromStrainAndRate(e, 2.0) ==
                Catch::Approx(fSpring + 50.0 * 2.0).epsilon(1e-3));
        // Slack: (near) zero regardless of strain rate, never negative.
        for (double edot : {-5.0, 0.0, 5.0}) {
            const double f = lig.calcTotalForceFromStrainAndRate(-0.05, edot);
            REQUIRE(f >= 0.0);
            REQUIRE(f < 1e-3);
        }
        // Small positive strain is not biased low by any extra gate/clamp
        // (shortening, so damping is ~0 and total == spring exactly).
        REQUIRE(lig.calcTotalForceFromStrainAndRate(0.03, -1.0) ==
                Catch::Approx(lig.calcSpringForceFromStrain(0.03)).margin(1e-6));
    }

    SECTION("Piecewise mode matches OpenSim Blankevoort1991Ligament") {
        SmoothBlankevoort1991Ligament pw("pw", 5000.0, 0.03, 0.03, 50.0);
        pw.set_enable_smooth_transitions(false);
        pw.finalizeFromProperties();
        REQUIRE(pw.calcTotalForceFromStrainAndRate(0.10, -1.0) ==
                Catch::Approx(5000.0 * 0.085));
        REQUIRE(pw.calcTotalForceFromStrainAndRate(0.10, 1.0) ==
                Catch::Approx(5000.0 * 0.085 + 50.0));
        // Toe region: F = k e^2 / (2 e_t)
        REQUIRE(pw.calcTotalForceFromStrainAndRate(0.02, -1.0) ==
                Catch::Approx(0.5 * 5000.0 * 0.02 * 0.02 / 0.03));
        REQUIRE(pw.calcTotalForceFromStrainAndRate(-0.01, 1.0) == 0.0);
    }

    SECTION("Evaluates cleanly in an OpenSim Model and exposes Outputs") {
        Model model;
        auto* body = new Body("tibia", 1.0, SimTK::Vec3(0), SimTK::Inertia(1));
        model.addBody(body);
        auto* joint = new SliderJoint("slider", model.getGround(), *body);
        model.addJoint(joint);

        auto* modelLig =
            new SmoothBlankevoort1991Ligament("acl_am", 5000.0, 0.03, 0.03, 5.0);
        modelLig->updGeometryPath().appendNewPathPoint(
            "origin", model.getGround(), SimTK::Vec3(0));
        modelLig->updGeometryPath().appendNewPathPoint(
            "insertion", *body, SimTK::Vec3(0.03, 0, 0));
        model.addForce(modelLig);

        SimTK::State s = model.initSystem();
        // Stretch by 3 mm -> 10% strain
        joint->getCoordinate().setValue(s, 0.003);
        joint->getCoordinate().setSpeedValue(s, 0.01);
        model.realizeDynamics(s);

        REQUIRE(modelLig->getStrain(s) == Catch::Approx(0.10).margin(1e-6));
        REQUIRE(modelLig->getTotalForce(s) > 300.0);
    }
}

TEST_CASE("SmoothSurrogateArticularContactForce JSON load and equilibrium") {
    // Write a tiny 1-layer linear surrogate JSON to a temporary file
    const std::string jsonPath = "test_surrogate_contact_unit.json";
    {
        std::ofstream ofs(jsonPath);
        ofs << "{\n"
            << "  \"x_mean\": [0, 0, 0, 0, 0, 0],\n"
            << "  \"x_std\": [1, 1, 1, 1, 1, 1],\n"
            << "  \"y_mean\": [0, -100, 0, 0, 0, 0, 500000, 900000, 0.0002],\n"
            << "  \"y_std\": [1, 1, 1, 1, 1, 1, 1, 1, 1],\n"
            << "  \"num_layers\": 1,\n"
            << "  \"layer_0_in\": 6,\n"
            << "  \"layer_0_out\": 9,\n"
            << "  \"layer_0_tanh\": 0,\n"
            << "  \"layer_0_W\": ["
            << "0,0,0,0,0,0, 0,-50000,0,0,0,0, 0,0,0,0,0,0, "
            << "0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, "
            << "0,10000000,0,0,0,0, 0,20000000,0,0,0,0, 0,0,0,0,0,0],\n"
            << "  \"layer_0_b\": [0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
            << "}\n";
    }

    Model model;
    auto* femur = new Body("femur", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    auto* tibia = new Body("tibia", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    model.addBody(femur);
    model.addBody(tibia);

    auto* jFemur = new WeldJoint("ground_femur", model.getGround(), *femur);
    auto* jKnee = new FreeJoint("knee_6dof", *femur, *tibia);
    model.addJoint(jFemur);
    model.addJoint(jKnee);

    auto* contact = new SmoothSurrogateArticularContactForce(
        "tf_contact", *femur, *tibia, jsonPath);
    model.addForce(contact);

    SimTK::State s = model.initSystem();
    // Apply 2 mm superior translation (index 4 = ty on FreeJoint)
    jKnee->getCoordinate(FreeJoint::Coord::TranslationY).setValue(s, 0.002);
    model.realizeDynamics(s);

    const SimTK::Vec3 F = contact->getContactForce(s);
    REQUIRE(F[1] == Catch::Approx(-200.0).margin(1e-2));
    REQUIRE(contact->getContactForceMagnitude(s) == Catch::Approx(200.0).margin(1e-2));
    REQUIRE(contact->getMeanPressure(s) > 5.0e5);
    REQUIRE(contact->getSmoothMaxPressure(s) > 9.0e5);
    REQUIRE(contact->getContactArea(s) > 1.0e-4);

    std::remove(jsonPath.c_str());
}

TEST_CASE("Smith2018ContactMesh and Smith2018ArticularContactForce elastic foundation") {
    const auto cwd = std::filesystem::current_path();
    const std::string targetObj = (cwd / "test_jam_target_quad.obj").string();
    const std::string castingObj = (cwd / "test_jam_casting_quad.obj").string();

    {
        std::ofstream ofs(targetObj);
        ofs << "v 0.0 -0.01 -0.01\n"
            << "v 0.0  0.01 -0.01\n"
            << "v 0.0  0.01  0.01\n"
            << "v 0.0 -0.01  0.01\n"
            << "f 1 2 3\n"
            << "f 1 3 4\n";
    }
    {
        std::ofstream ofs(castingObj);
        ofs << "v 0.0 -0.01 -0.01\n"
            << "v 0.0  0.01 -0.01\n"
            << "v 0.0  0.01  0.01\n"
            << "v 0.0 -0.01  0.01\n"
            << "f 1 3 2\n"
            << "f 1 4 3\n";
    }

    Model model;
    auto* femur = new Body("femur", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    auto* tibia = new Body("tibia", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    model.addBody(femur);
    model.addBody(tibia);

    auto* jFemur = new WeldJoint("ground_femur", model.getGround(), *femur);
    auto* jSlide = new SliderJoint("knee_slide", *femur, *tibia);
    model.addJoint(jFemur);
    model.addJoint(jSlide);

    auto* targetMesh = new Smith2018ContactMesh("femur_cart", targetObj, *femur);
    targetMesh->set_elastic_modulus(1.0e6);
    targetMesh->set_poissons_ratio(0.45);
    targetMesh->set_thickness(0.005);

    auto* castingMesh = new Smith2018ContactMesh("tibia_cart", castingObj, *tibia);
    castingMesh->set_elastic_modulus(1.0e6);
    castingMesh->set_poissons_ratio(0.45);
    castingMesh->set_thickness(0.005);

    model.addContactGeometry(targetMesh);
    model.addContactGeometry(castingMesh);

    auto* contact = new Smith2018ArticularContactForce(
        "tf_mesh_contact", *targetMesh, *castingMesh);
    contact->set_elastic_foundation_formulation("linear");
    contact->set_use_lumped_contact_model(true);
    contact->set_min_proximity(0.0);
    contact->set_max_proximity(0.01);
    model.addForce(contact);

    SimTK::State s = model.initSystem();
    // Compress casting mesh 1 mm into target mesh along -X
    jSlide->getCoordinate().setValue(s, -0.001);
    model.realizeDynamics(s);

    const double E = 1.0e6;
    const double v = 0.45;
    const double h = 0.01; // lumped h_target + h_casting
    const double K = (1.0 - v) * E / ((1.0 + v) * (1.0 - 2.0 * v));
    const double expectedPressure = K * 0.001 / h;

    REQUIRE(contact->getCastingNumContactingTriangles(s) == 2);
    REQUIRE(contact->getCastingTotalMaxPressure(s) ==
            Catch::Approx(expectedPressure).epsilon(1e-4));
    REQUIRE(contact->getCastingTotalSmoothMaxPressure(s) ==
            Catch::Approx(expectedPressure).epsilon(1e-4));
    REQUIRE(contact->getCastingTotalContactArea(s) ==
            Catch::Approx(4.0e-4).epsilon(1e-4));
    REQUIRE(contact->getCastingTotalContactForce(s)[0] > 0.0);

    std::remove(targetObj.c_str());
    std::remove(castingObj.c_str());
}

namespace {
void writeConstantForceSurrogate(const std::string& path, double fy) {
    // 1 linear layer with zero weights; output = y_mean, i.e. a constant
    // force of fy (N) on the target along +Y of the target frame.
    std::ofstream ofs(path);
    ofs << "{\n"
        << "  \"x_mean\": [0, 0, 0, 0, 0, 0],\n"
        << "  \"x_std\": [1, 1, 1, 1, 1, 1],\n"
        << "  \"y_mean\": [0, " << fy << ", 0, 0, 0, 0, 0, 0, 0],\n"
        << "  \"y_std\": [1, 1, 1, 1, 1, 1, 1, 1, 1],\n"
        << "  \"num_layers\": 1,\n"
        << "  \"layer_0_in\": 6,\n"
        << "  \"layer_0_out\": 9,\n"
        << "  \"layer_0_tanh\": 0,\n"
        << "  \"layer_0_W\": [";
    for (int i = 0; i < 54; ++i) ofs << (i ? ",0" : "0");
    ofs << "],\n"
        << "  \"layer_0_b\": [0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
        << "}\n";
}
} // namespace

TEST_CASE("Smith2018ArticularContactForce moment output matches applied forces") {
    // Same quads as above but offset +5 cm along Y, so the contact moment
    // about the mesh origin is non-zero: r x F with r = (0, 0.05, 0).
    const auto cwd = std::filesystem::current_path();
    const std::string targetObj = (cwd / "test_jam_target_offset.obj").string();
    const std::string castingObj = (cwd / "test_jam_casting_offset.obj").string();
    {
        std::ofstream ofs(targetObj);
        ofs << "v 0.0 0.04 -0.01\nv 0.0 0.06 -0.01\nv 0.0 0.06 0.01\n"
            << "v 0.0 0.04 0.01\nf 1 2 3\nf 1 3 4\n";
    }
    {
        std::ofstream ofs(castingObj);
        ofs << "v 0.0 0.04 -0.01\nv 0.0 0.06 -0.01\nv 0.0 0.06 0.01\n"
            << "v 0.0 0.04 0.01\nf 1 3 2\nf 1 4 3\n";
    }

    Model model;
    auto* femur = new Body("femur", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    auto* tibia = new Body("tibia", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    model.addBody(femur);
    model.addBody(tibia);
    model.addJoint(new WeldJoint("ground_femur", model.getGround(), *femur));
    auto* jSlide = new SliderJoint("knee_slide", *femur, *tibia);
    model.addJoint(jSlide);

    auto* targetMesh = new Smith2018ContactMesh("femur_cart", targetObj, *femur);
    auto* castingMesh = new Smith2018ContactMesh("tibia_cart", castingObj, *tibia);
    for (auto* m : {targetMesh, castingMesh}) {
        m->set_elastic_modulus(1.0e6);
        m->set_poissons_ratio(0.45);
        m->set_thickness(0.005);
        model.addContactGeometry(m);
    }
    auto* contact = new Smith2018ArticularContactForce(
        "tf_mesh_contact", *targetMesh, *castingMesh);
    contact->set_elastic_foundation_formulation("linear");
    contact->set_use_lumped_contact_model(true);
    contact->set_min_proximity(0.0);
    contact->set_max_proximity(0.01);
    model.addForce(contact);

    SimTK::State s = model.initSystem();
    jSlide->getCoordinate().setValue(s, -0.001);
    model.realizeDynamics(s);

    const SimTK::Vec3 F_stat = contact->getCastingTotalContactForce(s);
    const SimTK::Vec3 M_stat = contact->getCastingTotalContactMoment(s);
    const SimTK::Vec3 F_app = contact->calcCastingAppliedContactForce(s);
    const SimTK::Vec3 M_app = contact->calcCastingAppliedContactMoment(s);

    REQUIRE(F_app[0] > 0.0);
    // Analytic: r x F with r = (0, 0.05, 0), F = (Fx, 0, 0) -> Mz = -0.05 Fx.
    REQUIRE(M_app[2] == Catch::Approx(-0.05 * F_app[0]).epsilon(1e-6));
    for (int i = 0; i < 3; ++i) {
        REQUIRE(F_stat[i] == Catch::Approx(F_app[i]).margin(1e-6));
        REQUIRE(M_stat[i] == Catch::Approx(M_app[i]).margin(1e-6));
    }
    // Newton's 3rd law between the two (axis-aligned) mesh frames.
    const SimTK::Vec3 F_tgt = contact->calcTargetAppliedContactForce(s);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(F_tgt[i] == Catch::Approx(-F_app[i]).margin(1e-6));
    }

    std::remove(targetObj.c_str());
    std::remove(castingObj.c_str());
}

TEST_CASE("SmoothSurrogateArticularContactForce damping increases force on approach") {
    const std::string jsonPath = "test_surrogate_constant_force.json";
    writeConstantForceSurrogate(jsonPath, 100.0);

    // Target = ground; the constant force on the target is +Y, i.e. the
    // casting body sits below and pushes the target up. Moving the casting
    // body +Y therefore means approaching (penetrating).
    Model model;
    auto* tibia = new Body("tibia", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    model.addBody(tibia);
    auto* freeJoint = new FreeJoint("free", model.getGround(), *tibia);
    model.addJoint(freeJoint);
    auto* contact = new SmoothSurrogateArticularContactForce(
        "contact", model.getGround(), *tibia, jsonPath);
    contact->set_damping_coefficient(0.05);
    model.addForce(contact);

    SimTK::State s = model.initSystem();
    const Coordinate& ty =
        freeJoint->getCoordinate(FreeJoint::Coord::TranslationY);
    ty.setValue(s, -0.05);

    ty.setSpeedValue(s, 1.0); // approaching
    model.realizeDynamics(s);
    const double fApproach = contact->getContactForce(s)[1];

    ty.setSpeedValue(s, -1.0); // separating
    model.realizeDynamics(s);
    const double fSeparate = contact->getContactForce(s)[1];

    REQUIRE(fApproach == Catch::Approx(105.0).epsilon(1e-3));
    REQUIRE(fSeparate == Catch::Approx(95.0).epsilon(1e-3));

    std::remove(jsonPath.c_str());
}

TEST_CASE("SmoothSurrogateArticularContactForce rejects mis-shaped networks") {
    const std::string jsonPath = "test_surrogate_bad_shape.json";
    {
        // Last layer outputs 8 channels instead of 9.
        std::ofstream ofs(jsonPath);
        ofs << "{\n"
            << "  \"x_mean\": [0, 0, 0, 0, 0, 0],\n"
            << "  \"x_std\": [1, 1, 1, 1, 1, 1],\n"
            << "  \"y_mean\": [0, 0, 0, 0, 0, 0, 0, 0, 0],\n"
            << "  \"y_std\": [1, 1, 1, 1, 1, 1, 1, 1, 1],\n"
            << "  \"num_layers\": 1,\n"
            << "  \"layer_0_in\": 6,\n"
            << "  \"layer_0_out\": 8,\n"
            << "  \"layer_0_tanh\": 0,\n"
            << "  \"layer_0_W\": [";
        for (int i = 0; i < 48; ++i) ofs << (i ? ",0" : "0");
        ofs << "],\n"
            << "  \"layer_0_b\": [0, 0, 0, 0, 0, 0, 0, 0]\n"
            << "}\n";
    }
    Model model;
    auto* tibia = new Body("tibia", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    model.addBody(tibia);
    model.addJoint(new FreeJoint("free", model.getGround(), *tibia));
    model.addForce(new SmoothSurrogateArticularContactForce(
        "contact", model.getGround(), *tibia, jsonPath));
    REQUIRE_THROWS(model.initSystem());
    std::remove(jsonPath.c_str());
}

TEST_CASE("Smith2018SmoothArticularContactForce matches Smith2018 on flat meshes") {
    // Facing 2 cm x 2 cm quads 5 cm off the X axis (non-zero moment), the
    // casting quad pushed 1 mm into the target along -X.
    const auto cwd = std::filesystem::current_path();
    const std::string targetObj = (cwd / "test_jam_smooth_target.obj").string();
    const std::string castingObj = (cwd / "test_jam_smooth_casting.obj").string();
    {
        std::ofstream ofs(targetObj);
        ofs << "v 0.0 0.04 -0.01\nv 0.0 0.06 -0.01\nv 0.0 0.06 0.01\n"
            << "v 0.0 0.04 0.01\nf 1 2 3\nf 1 3 4\n";
    }
    {
        std::ofstream ofs(castingObj);
        ofs << "v 0.0 0.04 -0.01\nv 0.0 0.06 -0.01\nv 0.0 0.06 0.01\n"
            << "v 0.0 0.04 0.01\nf 1 3 2\nf 1 4 3\n";
    }
    Model model;
    auto* femur = new Body("femur", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    auto* tibia = new Body("tibia", 2.0, SimTK::Vec3(0), SimTK::Inertia(1));
    model.addBody(femur);
    model.addBody(tibia);
    model.addJoint(new WeldJoint("ground_femur", model.getGround(), *femur));
    auto* jSlide = new SliderJoint("knee_slide", *femur, *tibia);
    model.addJoint(jSlide);
    auto* targetMesh = new Smith2018ContactMesh("femur_cart", targetObj, *femur);
    auto* castingMesh = new Smith2018ContactMesh("tibia_cart", castingObj, *tibia);
    for (auto* m : {targetMesh, castingMesh}) {
        m->set_elastic_modulus(1.0e6);
        m->set_poissons_ratio(0.45);
        m->set_thickness(0.005);
        model.addContactGeometry(m);
    }
    auto* smith = new Smith2018ArticularContactForce(
        "smith", *targetMesh, *castingMesh);
    smith->set_elastic_foundation_formulation("nonlinear");
    smith->set_appliesForce(false);
    model.addForce(smith);
    std::vector<Smith2018SmoothArticularContactForce*> smooth;
    for (std::string dir : {"normal", "gradient"}) {
        auto* f = new Smith2018SmoothArticularContactForce(
            "smooth_" + dir, *targetMesh, *castingMesh);
        f->set_elastic_foundation_formulation("nonlinear");
        f->set_force_direction(dir);
        f->set_appliesForce(false);
        model.addForce(f);
        smooth.push_back(f);
    }
    SimTK::State s = model.initSystem();
    auto& q = jSlide->getCoordinate();

    q.setValue(s, -0.001);
    model.realizeDynamics(s);
    const SimTK::Vec3 F = smith->calcTargetAppliedContactForce(s);
    const SimTK::Vec3 M = smith->calcTargetAppliedContactMoment(s);
    REQUIRE(F.norm() > 0.0);
    for (auto* f : smooth) {
        // Interior points of a plane: same overlap, so the same wrench (to
        // within the softplus shift of the 1 mm overlap).
        REQUIRE((f->getContactForce(s) - F).norm() < 1e-3 * F.norm());
        REQUIRE((f->getContactMoment(s) - M).norm() < 1e-3 * M.norm());
        REQUIRE(f->getContactArea(s) == Catch::Approx(4.0e-4).epsilon(1e-3));
        REQUIRE(f->getMaxPressure(s) ==
                Catch::Approx(smith->getCastingTotalMaxPressure(s)).epsilon(2e-3));
    }

    // Gradient mode is conservative: generalized force == -dU/dq.
    {
        auto* f = smooth[1];
        const double h = 1e-7, q0 = q.getValue(s);
        q.setValue(s, q0 + h); model.realizePosition(s);
        const double up = f->getContactEnergy(s);
        q.setValue(s, q0 - h); model.realizePosition(s);
        const double um = f->getContactEnergy(s);
        q.setValue(s, q0); model.realizeDynamics(s);
        // The slider moves the tibia along +X; force on the tibia is -F (target).
        const double Q = -f->getContactForce(s)[0];
        REQUIRE(Q == Catch::Approx(-(up - um) / (2 * h)).epsilon(1e-4));
    }

    // Separated by 1 mm: (essentially) no force.
    q.setValue(s, 0.001);
    model.realizeDynamics(s);
    for (auto* f : smooth) REQUIRE(f->getContactForceMagnitude(s) < 1e-6);

    std::remove(targetObj.c_str());
    std::remove(castingObj.c_str());
}
