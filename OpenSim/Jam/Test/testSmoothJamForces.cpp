#include <OpenSim/Jam/Smith2018ArticularContactForce.h>
#include <OpenSim/Jam/Smith2018ContactMesh.h>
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

using namespace OpenSim;

TEST_CASE("SmoothBlankevoort1991Ligament continuity and model evaluation") {
    SmoothBlankevoort1991Ligament lig("acl_am", 5000.0, 0.03, 0.03, 50.0);
    lig.set_enable_smooth_transitions(true);
    lig.set_strain_smoothing_width(0.002);
    lig.set_force_smoothing_width(1.0);
    lig.finalizeFromProperties();

    SECTION("Matches Blankevoort (1991) asymptotically in linear regime") {
        const double e = 0.10;
        const double fExact = 5000.0 * (e - 0.03);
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
