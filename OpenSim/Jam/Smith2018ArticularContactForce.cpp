/* -------------------------------------------------------------------------- *
 *                 Smith2018ArticularContactForce.cpp                         *
 * -------------------------------------------------------------------------- *
 * The OpenSim API is a toolkit for musculoskeletal modeling and simulation.  *
 * See http://opensim.stanford.edu and the NOTICE file for more information.  *
 * OpenSim is developed at Stanford University and supported by the US        *
 * National Institutes of Health (U54 GM072970, R24 HD065690) and by DARPA    *
 * through the Warrior Web program.                                           *
 *                                                                            *
 * Author(s): Colin Smith                                                     *
 *                                                                            *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may    *
 * not use this file except in compliance with the License. You may obtain a  *
 * copy of the License at http://www.apache.org/licenses/LICENSE-2.0.         *
 *                                                                            *
 * Unless required by applicable law or agreed to in writing, software        *
 * distributed under the License is distributed on an "AS IS" BASIS,          *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.   *
 * See the License for the specific language governing permissions and        *
 * limitations under the License.                                             *
 * -------------------------------------------------------------------------- */

#include "Smith2018ArticularContactForce.h"
#include "Smith2018ContactMesh.h"
#include <OpenSim/Common/Exception.h>
#include <OpenSim/Common/Lmdif.h>
#include <OpenSim/Simulation/Model/Model.h>
#include <algorithm>
#include <cmath>

using namespace OpenSim;
using namespace SimTK;

//=============================================================================
// CONSTRUCTORS
//=============================================================================
Smith2018ArticularContactForce::Smith2018ArticularContactForce() : Force() {
    setNull();
    constructProperties();
}

Smith2018ArticularContactForce::Smith2018ArticularContactForce(
    const std::string& name,
    Smith2018ContactMesh& target_mesh, Smith2018ContactMesh& casting_mesh)
    : Smith2018ArticularContactForce() {
    setName(name);
    updSocket<Smith2018ContactMesh>("target_mesh").connect(target_mesh);
    updSocket<Smith2018ContactMesh>("casting_mesh").connect(casting_mesh);
}

void Smith2018ArticularContactForce::setNull() {
    setAuthors("Colin Smith");
    setReferences(
        "Smith, C. R., Won Choi, K., Negrut, D., & Thelen, D. G. (2018). "
        "Efficient computation of cartilage contact pressures within dynamic "
        "simulations of movement. Computer Methods in Biomechanics and "
        "Biomedical Engineering: Imaging & Visualization, 6(5), 491-498.");
}

void Smith2018ArticularContactForce::constructProperties() {
    constructProperty_min_proximity(0.0);
    constructProperty_max_proximity(0.01);
    constructProperty_elastic_foundation_formulation("linear");
    constructProperty_use_lumped_contact_model(true);
    constructProperty_smooth_max_pressure_rho(1.0e-5);
}

void Smith2018ArticularContactForce::extendFinalizeFromProperties() {
    Super::extendFinalizeFromProperties();
    OPENSIM_THROW_IF_FRMOBJ(get_smooth_max_pressure_rho() <= 0.0,
        InvalidPropertyValue, getProperty_smooth_max_pressure_rho().getName(),
        "smooth_max_pressure_rho must be strictly positive.");
}

void Smith2018ArticularContactForce::extendAddToSystem(
    MultibodySystem& system) const {
    Super::extendAddToSystem(system);

    const int target_mesh_nTri =
        getSocket<Smith2018ContactMesh>("target_mesh").getConnectee().getNumFaces();
    const int casting_mesh_nTri =
        getSocket<Smith2018ContactMesh>("casting_mesh").getConnectee().getNumFaces();

    Vector target_mesh_def_vec(target_mesh_nTri, -1.0);
    Vector casting_mesh_def_vec(casting_mesh_nTri, -1.0);
    Vector_<Vec3> target_mesh_def_vec3(target_mesh_nTri, Vec3(0.0));
    Vector_<Vec3> casting_mesh_def_vec3(casting_mesh_nTri, Vec3(0.0));
    std::vector<int> target_mesh_def_vector_int(target_mesh_nTri, -1);
    std::vector<int> casting_mesh_def_vector_int(casting_mesh_nTri, -1);

    this->_target_triangle_previous_contacting_triangleCV = addCacheVariable(
        "target_triangle_previous_contacting_triangle",
        target_mesh_def_vector_int, Stage::LowestRuntime);
    this->_casting_triangle_previous_contacting_triangleCV = addCacheVariable(
        "casting_triangle_previous_contacting_triangle",
        casting_mesh_def_vector_int, Stage::LowestRuntime);

    this->_target_num_active_trianglesCV =
        addCacheVariable("target_num_active_triangles", 0, Stage::Position);
    this->_casting_num_active_trianglesCV =
        addCacheVariable("casting_num_active_triangles", 0, Stage::Position);

    this->_target_num_contacting_trianglesCV =
        addCacheVariable("target_num_contacting_triangles", 0, Stage::Position);
    this->_casting_num_contacting_trianglesCV =
        addCacheVariable("casting_num_contacting_triangles", 0, Stage::Position);

    this->_target_num_contacting_triangles_sameCV = addCacheVariable(
        "target_num_contacting_triangles_same", 0, Stage::Position);
    this->_casting_num_contacting_triangles_sameCV = addCacheVariable(
        "casting_num_contacting_triangles_same", 0, Stage::Position);

    this->_target_num_contacting_triangles_neighborCV = addCacheVariable(
        "target_num_contacting_triangles_neighbor", 0, Stage::Position);
    this->_casting_num_contacting_triangles_neighborCV = addCacheVariable(
        "casting_num_contacting_triangles_neighbor", 0, Stage::Position);

    this->_target_num_contacting_triangles_differentCV = addCacheVariable(
        "target_num_contacting_triangles_different", 0, Stage::Position);
    this->_casting_num_contacting_triangles_differentCV = addCacheVariable(
        "casting_num_contacting_triangles_different", 0, Stage::Position);

    this->_target_triangle_proximityCV = addCacheVariable(
        "target_triangle_proximity", target_mesh_def_vec, Stage::Position);
    this->_casting_triangle_proximityCV = addCacheVariable(
        "casting_triangle_proximity", casting_mesh_def_vec, Stage::Position);

    this->_target_triangle_pressureCV = addCacheVariable(
        "target_triangle_pressure", target_mesh_def_vec, Stage::Position);
    this->_casting_triangle_pressureCV = addCacheVariable(
        "casting_triangle_pressure", casting_mesh_def_vec, Stage::Position);

    this->_target_triangle_potential_energyCV = addCacheVariable(
        "target_triangle_potential_energy", target_mesh_def_vec, Stage::Position);
    this->_casting_triangle_potential_energyCV = addCacheVariable(
        "casting_triangle_potential_energy", casting_mesh_def_vec, Stage::Position);

    this->_target_triangle_forceCV = addCacheVariable(
        "target_triangle_force", target_mesh_def_vec3, Stage::Position);
    this->_casting_triangle_forceCV = addCacheVariable(
        "casting_triangle_force", casting_mesh_def_vec3, Stage::Position);

    // Lazy summary metric caches
    this->_target_total_contact_areaCV =
        addCacheVariable("target_total_contact_area", 0.0, Stage::Position);
    this->_target_total_mean_proximityCV =
        addCacheVariable("target_total_mean_proximity", 0.0, Stage::Position);
    this->_target_total_max_proximityCV =
        addCacheVariable("target_total_max_proximity", 0.0, Stage::Position);
    this->_target_total_center_of_proximityCV = addCacheVariable(
        "target_total_center_of_proximity", Vec3(0), Stage::Position);
    this->_target_total_mean_pressureCV =
        addCacheVariable("target_total_mean_pressure", 0.0, Stage::Position);
    this->_target_total_max_pressureCV =
        addCacheVariable("target_total_max_pressure", 0.0, Stage::Position);
    this->_target_total_smooth_max_pressureCV = addCacheVariable(
        "target_total_smooth_max_pressure", 0.0, Stage::Position);
    this->_target_total_center_of_pressureCV = addCacheVariable(
        "target_total_center_of_pressure", Vec3(0), Stage::Position);
    this->_target_total_contact_forceCV =
        addCacheVariable("target_total_contact_force", Vec3(0), Stage::Position);
    this->_target_total_contact_momentCV =
        addCacheVariable("target_total_contact_moment", Vec3(0), Stage::Position);

    this->_casting_total_contact_areaCV =
        addCacheVariable("casting_total_contact_area", 0.0, Stage::Position);
    this->_casting_total_mean_proximityCV =
        addCacheVariable("casting_total_mean_proximity", 0.0, Stage::Position);
    this->_casting_total_max_proximityCV =
        addCacheVariable("casting_total_max_proximity", 0.0, Stage::Position);
    this->_casting_total_center_of_proximityCV = addCacheVariable(
        "casting_total_center_of_proximity", Vec3(0), Stage::Position);
    this->_casting_total_mean_pressureCV =
        addCacheVariable("casting_total_mean_pressure", 0.0, Stage::Position);
    this->_casting_total_max_pressureCV =
        addCacheVariable("casting_total_max_pressure", 0.0, Stage::Position);
    this->_casting_total_smooth_max_pressureCV = addCacheVariable(
        "casting_total_smooth_max_pressure", 0.0, Stage::Position);
    this->_casting_total_center_of_pressureCV = addCacheVariable(
        "casting_total_center_of_pressure", Vec3(0), Stage::Position);
    this->_casting_total_contact_forceCV =
        addCacheVariable("casting_total_contact_force", Vec3(0), Stage::Position);
    this->_casting_total_contact_momentCV =
        addCacheVariable("casting_total_contact_moment", Vec3(0), Stage::Position);

    this->_target_regional_contact_areaCV = addCacheVariable(
        "target_regional_contact_area", Vector(6, 0.0), Stage::Position);
    this->_target_regional_mean_proximityCV = addCacheVariable(
        "target_regional_mean_proximity", Vector(6, 0.0), Stage::Position);
    this->_target_regional_max_proximityCV = addCacheVariable(
        "target_regional_max_proximity", Vector(6, 0.0), Stage::Position);
    this->_target_regional_center_of_proximityCV = addCacheVariable(
        "target_regional_center_of_proximity", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);
    this->_target_regional_mean_pressureCV = addCacheVariable(
        "target_regional_mean_pressure", Vector(6, 0.0), Stage::Position);
    this->_target_regional_max_pressureCV = addCacheVariable(
        "target_regional_max_pressure", Vector(6, 0.0), Stage::Position);
    this->_target_regional_center_of_pressureCV = addCacheVariable(
        "target_regional_center_of_pressure", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);
    this->_target_regional_contact_forceCV = addCacheVariable(
        "target_regional_contact_force", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);
    this->_target_regional_contact_momentCV = addCacheVariable(
        "target_regional_contact_moment", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);

    this->_casting_regional_contact_areaCV = addCacheVariable(
        "casting_regional_contact_area", Vector(6, 0.0), Stage::Position);
    this->_casting_regional_mean_proximityCV = addCacheVariable(
        "casting_regional_mean_proximity", Vector(6, 0.0), Stage::Position);
    this->_casting_regional_max_proximityCV = addCacheVariable(
        "casting_regional_max_proximity", Vector(6, 0.0), Stage::Position);
    this->_casting_regional_center_of_proximityCV = addCacheVariable(
        "casting_regional_center_of_proximity", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);
    this->_casting_regional_mean_pressureCV = addCacheVariable(
        "casting_regional_mean_pressure", Vector(6, 0.0), Stage::Position);
    this->_casting_regional_max_pressureCV = addCacheVariable(
        "casting_regional_max_pressure", Vector(6, 0.0), Stage::Position);
    this->_casting_regional_center_of_pressureCV = addCacheVariable(
        "casting_regional_center_of_pressure", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);
    this->_casting_regional_contact_forceCV = addCacheVariable(
        "casting_regional_contact_force", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);
    this->_casting_regional_contact_momentCV = addCacheVariable(
        "casting_regional_contact_moment", Vector_<Vec3>(6, Vec3(0)),
        Stage::Position);

    addModelingOption("flip_meshes", 1);
}

void Smith2018ArticularContactForce::computeMeshProximity(
    const State& state, const Smith2018ContactMesh& casting_mesh,
    const Smith2018ContactMesh& target_mesh,
    const std::string& cache_mesh_name) const {
    SimTK::Vector triangle_proximity;
    computeMeshProximity(
        state, casting_mesh, target_mesh, cache_mesh_name, triangle_proximity);
}

void Smith2018ArticularContactForce::computeMeshProximity(
    const State& state, const Smith2018ContactMesh& casting_mesh,
    const Smith2018ContactMesh& target_mesh,
    const std::string& cache_mesh_name,
    SimTK::Vector& triangle_proximity) const {
    const Vector_<SimTK::Vec3>& tri_cen = casting_mesh.getTriangleCenters();
    const Vector_<SimTK::UnitVec3>& tri_nor = casting_mesh.getTriangleNormals();

    Transform MeshCtoMeshT = casting_mesh.getMeshFrame().findTransformBetween(
        state, target_mesh.getMeshFrame());

    int nActiveTri = 0;
    int nContactingTri = 0;

    triangle_proximity.resize(casting_mesh.getNumFaces());
    triangle_proximity = 0.0;

    std::vector<int>& target_tri = (cache_mesh_name == "target")
        ? this->updCacheVariableValue(
              state, this->_target_triangle_previous_contacting_triangleCV)
        : this->updCacheVariableValue(
              state, this->_casting_triangle_previous_contacting_triangleCV);

    int nSameTri = 0;
    int nNeighborTri = 0;
    int nDiffTri = 0;

    for (int i = 0; i < casting_mesh.getNumFaces(); ++i) {
        bool contact_detected = false;
        double distance = 0.0;
        SimTK::Vec3 contact_point;
        SimTK::Vec3 origin = MeshCtoMeshT.shiftFrameStationToBase(tri_cen(i));
        SimTK::UnitVec3 direction(
            MeshCtoMeshT.xformFrameVecToBase(tri_nor(i)));

        if (target_tri[i] >= 0) {
            if (target_mesh._obb.rayIntersectTri(target_mesh.getPolygonalMesh(),
                    origin, -direction, target_tri[i], contact_point, distance)) {
                if (distance >= get_min_proximity() &&
                    distance <= get_max_proximity()) {
                    triangle_proximity(i) = distance;
                    nActiveTri++;
                    nSameTri++;
                    if (triangle_proximity(i) > 0.0) {
                        nContactingTri++;
                    }
                }
                continue;
            }

            const std::set<int>& neighborTris =
                target_mesh.getNeighborTris(target_tri[i]);
            for (int neighbor_tri : neighborTris) {
                if (target_mesh._obb.rayIntersectTri(
                        target_mesh.getPolygonalMesh(), origin, -direction,
                        neighbor_tri, contact_point, distance)) {
                    if (distance >= get_min_proximity() &&
                        distance <= get_max_proximity()) {
                        triangle_proximity(i) = distance;
                        target_tri[i] = neighbor_tri;
                        nActiveTri++;
                        nNeighborTri++;
                        if (triangle_proximity(i) > 0.0) {
                            nContactingTri++;
                        }
                        contact_detected = true;
                        break;
                    }
                }
            }
            if (contact_detected) {
                continue;
            }
        }

        int contact_target_tri = -1;
        if (target_mesh.rayIntersectMesh(origin, -direction,
                get_min_proximity(), get_max_proximity(),
                contact_target_tri, contact_point, distance)) {
            target_tri[i] = contact_target_tri;
            triangle_proximity(i) = distance;
            nActiveTri++;
            nDiffTri++;
            if (triangle_proximity(i) > 0.0) {
                nContactingTri++;
            }
            continue;
        }

        target_tri[i] = -1;
    }

    if (cache_mesh_name == "casting") {
        this->setCacheVariableValue(
            state, this->_casting_triangle_proximityCV, triangle_proximity);
        this->setCacheVariableValue(state,
            this->_casting_triangle_previous_contacting_triangleCV, target_tri);
        this->setCacheVariableValue(
            state, this->_casting_num_active_trianglesCV, nActiveTri);
        this->setCacheVariableValue(
            state, this->_casting_num_contacting_trianglesCV, nContactingTri);
        this->setCacheVariableValue(
            state, this->_casting_num_contacting_triangles_sameCV, nSameTri);
        this->setCacheVariableValue(state,
            this->_casting_num_contacting_triangles_neighborCV, nNeighborTri);
        this->setCacheVariableValue(state,
            this->_casting_num_contacting_triangles_differentCV, nDiffTri);
    } else {
        this->setCacheVariableValue(
            state, this->_target_triangle_proximityCV, triangle_proximity);
        this->setCacheVariableValue(state,
            this->_target_triangle_previous_contacting_triangleCV, target_tri);
        this->setCacheVariableValue(
            state, this->_target_num_active_trianglesCV, nActiveTri);
        this->setCacheVariableValue(
            state, this->_target_num_contacting_trianglesCV, nContactingTri);
        this->setCacheVariableValue(
            state, this->_target_num_contacting_triangles_sameCV, nSameTri);
        this->setCacheVariableValue(state,
            this->_target_num_contacting_triangles_neighborCV, nNeighborTri);
        this->setCacheVariableValue(state,
            this->_target_num_contacting_triangles_differentCV, nDiffTri);
    }
}

void Smith2018ArticularContactForce::computeMeshDynamics(
    const State& state, const Smith2018ContactMesh& casting_mesh,
    const Smith2018ContactMesh& target_mesh) const {
    SimTK::Vector_<SimTK::Vec3> triangle_force;
    SimTK::Vector triangle_pressure;
    SimTK::Vector triangle_energy;

    computeMeshDynamics(state, casting_mesh, target_mesh,
        triangle_force, triangle_pressure, triangle_energy);
}

void Smith2018ArticularContactForce::computeMeshDynamics(
    const State& state, const Smith2018ContactMesh& casting_mesh,
    const Smith2018ContactMesh& target_mesh,
    SimTK::Vector_<SimTK::Vec3>& triangle_force,
    SimTK::Vector& triangle_pressure,
    SimTK::Vector& triangle_energy) const {
    const std::string casting_path =
        getConnectee<Smith2018ContactMesh>("casting_mesh")
            .getAbsolutePathString();
    const bool flipped_meshes =
        (casting_path != casting_mesh.getAbsolutePathString());

    const Vector& triangle_proximity = flipped_meshes
        ? this->getCacheVariableValue(state, this->_target_triangle_proximityCV)
        : this->getCacheVariableValue(
              state, this->_casting_triangle_proximityCV);

    const std::vector<int>& target_tri = flipped_meshes
        ? this->getCacheVariableValue(
              state, this->_target_triangle_previous_contacting_triangleCV)
        : this->getCacheVariableValue(
              state, this->_casting_triangle_previous_contacting_triangleCV);

    const Vector& triangle_area = casting_mesh.getTriangleAreas();

    triangle_pressure.resize(casting_mesh.getNumFaces());
    triangle_pressure = 0.0;
    triangle_energy.resize(casting_mesh.getNumFaces());
    triangle_energy = 0.0;

    for (int i = 0; i < casting_mesh.getNumFaces(); ++i) {
        if (triangle_proximity(i) <= 0.0 || target_tri[i] < 0) {
            triangle_pressure(i) = 0.0;
            triangle_energy(i) = 0.0;
            continue;
        }

        const double hT = target_mesh.getTriangleThickness(target_tri[i]);
        const double ET = target_mesh.getTriangleElasticModulus(target_tri[i]);
        const double vT = target_mesh.getTrianglePoissonsRatio(target_tri[i]);

        const double hC = casting_mesh.getTriangleThickness(i);
        const double EC = casting_mesh.getTriangleElasticModulus(i);
        const double vC = casting_mesh.getTrianglePoissonsRatio(i);

        if (get_use_lumped_contact_model()) {
            const double E = 0.5 * (ET + EC);
            const double v = 0.5 * (vT + vC);
            const double h = hT + hC;
            const double K = (1.0 - v) * E / ((1.0 + v) * (1.0 - 2.0 * v));

            if (get_elastic_foundation_formulation() == "linear") {
                triangle_pressure(i) = K * triangle_proximity(i) / h;
                triangle_energy(i) = 0.5 * triangle_area(i) * K *
                    SimTK::square(triangle_proximity(i)) / h;
                continue;
            }
            if (get_elastic_foundation_formulation() == "nonlinear") {
                triangle_pressure(i) =
                    -K * std::log(1.0 - triangle_proximity(i) / h);
                triangle_energy(i) = -triangle_area(i) * K *
                    ((triangle_proximity(i) - h) *
                            std::log(1.0 - triangle_proximity(i) / h) -
                        triangle_proximity(i));
                continue;
            }
        }

        const double kT =
            ((1.0 - vT) * ET) / ((1.0 + vT) * (1.0 - 2.0 * vT) * hT);
        const double kC =
            ((1.0 - vC) * EC) / ((1.0 + vC) * (1.0 - 2.0 * vC) * hC);

        const double linearPressure =
            (kT * kC) / (kT + kC) * triangle_proximity(i);

        if (get_elastic_foundation_formulation() == "linear") {
            triangle_pressure(i) = linearPressure;
            const double depthT = kC / (kT + kC) * triangle_proximity(i);
            const double depthC = kT / (kT + kC) * triangle_proximity(i);
            const double energyC =
                0.5 * triangle_area(i) * kC * SimTK::square(depthC);
            const double energyT =
                0.5 * triangle_area(i) * kT * SimTK::square(depthT);
            triangle_energy(i) = energyC + energyT;
        } else {
            const double nonlinearPressure =
                calcTrianglePressureVariableNonlinearModel(
                    triangle_proximity(i), hC, hT, EC, ET, vC, vT,
                    linearPressure);
            triangle_pressure(i) = nonlinearPressure;

            const double depthC = hC * (1.0 - std::exp(-nonlinearPressure / kC));
            const double depthT = hT * (1.0 - std::exp(-nonlinearPressure / kT));
            const double energyC = -triangle_area(i) * kC *
                ((depthC - hC) * std::log(1.0 - depthC / hC) - depthC);
            const double energyT = -triangle_area(i) * kT *
                ((depthT - hT) * std::log(1.0 - depthT / hT) - depthT);
            triangle_energy(i) = energyC + energyT;
        }
    }

    const Vector_<UnitVec3>& triangle_normal = casting_mesh.getTriangleNormals();
    triangle_force.resize(casting_mesh.getNumFaces());
    triangle_force = Vec3(0.0);

    for (int i = 0; i < casting_mesh.getNumFaces(); ++i) {
        for (int j = 0; j < 3; ++j) {
            triangle_force(i)(j) =
                triangle_pressure(i) * triangle_area(i) * -triangle_normal(i)(j);
        }
    }

    if (flipped_meshes) {
        this->setCacheVariableValue(
            state, this->_target_triangle_pressureCV, triangle_pressure);
        this->setCacheVariableValue(
            state, this->_target_triangle_potential_energyCV, triangle_energy);
        this->setCacheVariableValue(
            state, this->_target_triangle_forceCV, triangle_force);
    } else {
        this->setCacheVariableValue(
            state, this->_casting_triangle_pressureCV, triangle_pressure);
        this->setCacheVariableValue(
            state, this->_casting_triangle_potential_energyCV, triangle_energy);
        this->setCacheVariableValue(
            state, this->_casting_triangle_forceCV, triangle_force);
    }
}

double Smith2018ArticularContactForce::calcTrianglePressureVariableNonlinearModel(
    double proximity, double casting_thickness, double target_thickness,
    double casting_E, double target_E, double casting_v, double target_v,
    double init_guess) const {
    NonlinearContactParams cp;
    cp.dc = proximity;
    cp.h1 = casting_thickness;
    cp.h2 = target_thickness;
    cp.k1 = (1.0 - casting_v) * casting_E /
            ((1.0 + casting_v) * (1.0 - 2.0 * casting_v));
    cp.k2 = (1.0 - target_v) * target_E /
            ((1.0 + target_v) * (1.0 - 2.0 * target_v));

    int nEqn = 1;
    int nVar = 1;
    double x[1], fvec[1];
    double ftol = 1e-4, xtol = 1e-4, gtol = 0.0;
    int maxfev = 500;
    double epsfcn = 0.0;
    double diag[1];
    int mode = 1;
    double step_factor = 100.0;
    int nprint = 0;
    int info = 0;
    int num_func_calls = 0;
    double fjac[1];
    int ldfjac = 1;
    int ipvt[1];
    double qtf[1];
    double wa1[1], wa2[1], wa3[1], wa4[1];

    x[0] = init_guess;

    lmdif_C(calcNonlinearPressureResidual, nEqn, nVar, x, fvec,
        ftol, xtol, gtol, maxfev, epsfcn, diag, mode, step_factor,
        nprint, &info, &num_func_calls, fjac, ldfjac, ipvt, qtf,
        wa1, wa2, wa3, wa4, static_cast<void*>(&cp));

    return x[0];
}

void Smith2018ArticularContactForce::calcNonlinearPressureResidual(
    int /*nEqn*/, int /*nVar*/, double x[], double fvec[],
    int* /*flag2*/, void* ptr) {
    auto* cp = static_cast<NonlinearContactParams*>(ptr);
    const double P = x[0];
    fvec[0] = cp->h1 * (1.0 - std::exp(-P / cp->k1)) +
              cp->h2 * (1.0 - std::exp(-P / cp->k2)) - cp->dc;
}

void Smith2018ArticularContactForce::computeForce(const State& state,
    Vector_<SpatialVec>& bodyForces,
    Vector& /*generalizedForces*/) const {
    const Smith2018ContactMesh& casting_mesh =
        getConnectee<Smith2018ContactMesh>("casting_mesh");
    const Smith2018ContactMesh& target_mesh =
        getConnectee<Smith2018ContactMesh>("target_mesh");

    SimTK::Vector casting_triangle_proximity;
    if (!this->isCacheVariableValid(state, this->_casting_triangle_proximityCV)) {
        computeMeshProximity(state, casting_mesh, target_mesh, "casting",
            casting_triangle_proximity);
    } else {
        casting_triangle_proximity = this->getCacheVariableValue(
            state, this->_casting_triangle_proximityCV);
    }

    SimTK::Vector casting_triangle_pressure;
    SimTK::Vector casting_triangle_energy;
    SimTK::Vector_<Vec3> casting_triangle_force;

    computeMeshDynamics(state, casting_mesh, target_mesh,
        casting_triangle_force, casting_triangle_pressure,
        casting_triangle_energy);

    const PhysicalFrame& target_frame = target_mesh.getMeshFrame();
    const PhysicalFrame& casting_frame = casting_mesh.getMeshFrame();
    const Vector_<Vec3>& triangle_center = casting_mesh.getTriangleCenters();

    Transform T_casting_to_ground = casting_frame.getTransformInGround(state);
    Transform T_casting_to_target =
        casting_frame.findTransformBetween(state, target_frame);

    for (int i = 0; i < casting_mesh.getNumFaces(); ++i) {
        if (casting_triangle_pressure(i) <= 0.0) {
            continue;
        }
        const Vec3 casting_force_ground =
            T_casting_to_ground.xformFrameVecToBase(casting_triangle_force(i));
        applyForceToPoint(state, casting_frame, triangle_center(i),
            casting_force_ground, bodyForces);

        const Vec3 target_force_ground = -casting_force_ground;
        const Vec3 triangle_center_target =
            T_casting_to_target.shiftFrameStationToBase(triangle_center(i));
        applyForceToPoint(state, target_frame, triangle_center_target,
            target_force_ground, bodyForces);
    }

    if (getModelingOption(state, "flip_meshes")) {
        SimTK::Vector target_triangle_proximity;
        if (!this->isCacheVariableValid(
                state, this->_target_triangle_proximityCV)) {
            computeMeshProximity(state, target_mesh, casting_mesh, "target",
                target_triangle_proximity);
        } else {
            target_triangle_proximity = this->getCacheVariableValue(
                state, this->_target_triangle_proximityCV);
        }

        SimTK::Vector target_triangle_pressure;
        SimTK::Vector_<SimTK::Vec3> target_triangle_force;
        SimTK::Vector target_triangle_energy;
        computeMeshDynamics(state, target_mesh, casting_mesh,
            target_triangle_force, target_triangle_pressure,
            target_triangle_energy);
    }
}

void Smith2018ArticularContactForce::realizeContactMetricCaches(
    const SimTK::State& state) const {
    const Smith2018ContactMesh& casting_mesh =
        getConnectee<Smith2018ContactMesh>("casting_mesh");
    const Smith2018ContactMesh& target_mesh =
        getConnectee<Smith2018ContactMesh>("target_mesh");

    const SimTK::Vector& casting_triangle_proximity =
        this->getCacheVariableValue(state, this->_casting_triangle_proximityCV);
    const SimTK::Vector& casting_triangle_pressure =
        this->getCacheVariableValue(state, this->_casting_triangle_pressureCV);

    std::vector<int> casting_faces(casting_mesh.getNumFaces());
    for (int i = 0; i < casting_mesh.getNumFaces(); ++i) {
        casting_faces[i] = i;
    }

    auto stats = computeContactStats(casting_mesh, casting_triangle_proximity,
        casting_triangle_pressure, casting_faces);

    this->setCacheVariableValue(
        state, this->_casting_total_contact_areaCV, stats.contact_area);
    this->setCacheVariableValue(
        state, this->_casting_total_mean_proximityCV, stats.mean_proximity);
    this->setCacheVariableValue(
        state, this->_casting_total_max_proximityCV, stats.max_proximity);
    this->setCacheVariableValue(state,
        this->_casting_total_center_of_proximityCV, stats.center_of_proximity);
    this->setCacheVariableValue(
        state, this->_casting_total_mean_pressureCV, stats.mean_pressure);
    this->setCacheVariableValue(
        state, this->_casting_total_max_pressureCV, stats.max_pressure);
    this->setCacheVariableValue(state,
        this->_casting_total_smooth_max_pressureCV, stats.smooth_max_pressure);
    this->setCacheVariableValue(state,
        this->_casting_total_center_of_pressureCV, stats.center_of_pressure);
    this->setCacheVariableValue(
        state, this->_casting_total_contact_forceCV, stats.contact_force);
    this->setCacheVariableValue(
        state, this->_casting_total_contact_momentCV, stats.contact_moment);

    SimTK::Vector target_triangle_proximity;
    SimTK::Vector target_triangle_pressure;

    if (getModelingOption(state, "flip_meshes")) {
        target_triangle_proximity = this->getCacheVariableValue(
            state, this->_target_triangle_proximityCV);
        target_triangle_pressure = this->getCacheVariableValue(
            state, this->_target_triangle_pressureCV);

        std::vector<int> Tcasting_faces(target_mesh.getNumFaces());
        for (int i = 0; i < target_mesh.getNumFaces(); ++i) {
            Tcasting_faces[i] = i;
        }

        auto Tstats = computeContactStats(target_mesh,
            target_triangle_proximity, target_triangle_pressure, Tcasting_faces);

        this->setCacheVariableValue(
            state, this->_target_total_contact_areaCV, Tstats.contact_area);
        this->setCacheVariableValue(
            state, this->_target_total_mean_proximityCV, Tstats.mean_proximity);
        this->setCacheVariableValue(
            state, this->_target_total_max_proximityCV, Tstats.max_proximity);
        this->setCacheVariableValue(state,
            this->_target_total_center_of_proximityCV,
            Tstats.center_of_proximity);
        this->setCacheVariableValue(
            state, this->_target_total_mean_pressureCV, Tstats.mean_pressure);
        this->setCacheVariableValue(
            state, this->_target_total_max_pressureCV, Tstats.max_pressure);
        this->setCacheVariableValue(state,
            this->_target_total_smooth_max_pressureCV,
            Tstats.smooth_max_pressure);
        this->setCacheVariableValue(state,
            this->_target_total_center_of_pressureCV, Tstats.center_of_pressure);
        this->setCacheVariableValue(
            state, this->_target_total_contact_forceCV, Tstats.contact_force);
        this->setCacheVariableValue(
            state, this->_target_total_contact_momentCV, Tstats.contact_moment);
    }

    // Regional casting stats
    const auto& casting_region_tri_ind =
        casting_mesh.getRegionalTriangleIndices();

    SimTK::Vector reg_contact_area(6, 0.0);
    SimTK::Vector reg_mean_proximity(6, 0.0);
    SimTK::Vector reg_max_proximity(6, 0.0);
    SimTK::Vector_<SimTK::Vec3> reg_COPrx(6, SimTK::Vec3(0));
    SimTK::Vector reg_mean_pressure(6, 0.0);
    SimTK::Vector reg_max_pressure(6, 0.0);
    SimTK::Vector_<SimTK::Vec3> reg_COP(6, SimTK::Vec3(0));
    SimTK::Vector_<SimTK::Vec3> reg_contact_force(6, SimTK::Vec3(0));
    SimTK::Vector_<SimTK::Vec3> reg_contact_moment(6, SimTK::Vec3(0));

    for (int i = 0; i < 6; ++i) {
        auto rstats = computeContactStats(casting_mesh,
            casting_triangle_proximity, casting_triangle_pressure,
            casting_region_tri_ind[i]);
        reg_contact_area(i) = rstats.contact_area;
        reg_mean_proximity(i) = rstats.mean_proximity;
        reg_max_proximity(i) = rstats.max_proximity;
        reg_COPrx(i) = rstats.center_of_proximity;
        reg_mean_pressure(i) = rstats.mean_pressure;
        reg_max_pressure(i) = rstats.max_pressure;
        reg_COP(i) = rstats.center_of_pressure;
        reg_contact_force(i) = rstats.contact_force;
        reg_contact_moment(i) = rstats.contact_moment;
    }

    this->setCacheVariableValue(
        state, this->_casting_regional_contact_areaCV, reg_contact_area);
    this->setCacheVariableValue(
        state, this->_casting_regional_mean_proximityCV, reg_mean_proximity);
    this->setCacheVariableValue(
        state, this->_casting_regional_max_proximityCV, reg_max_proximity);
    this->setCacheVariableValue(
        state, this->_casting_regional_center_of_proximityCV, reg_COPrx);
    this->setCacheVariableValue(
        state, this->_casting_regional_mean_pressureCV, reg_mean_pressure);
    this->setCacheVariableValue(
        state, this->_casting_regional_max_pressureCV, reg_max_pressure);
    this->setCacheVariableValue(
        state, this->_casting_regional_center_of_pressureCV, reg_COP);
    this->setCacheVariableValue(
        state, this->_casting_regional_contact_forceCV, reg_contact_force);
    this->setCacheVariableValue(
        state, this->_casting_regional_contact_momentCV, reg_contact_moment);

    if (getModelingOption(state, "flip_meshes")) {
        const auto& target_region_tri_ind =
            target_mesh.getRegionalTriangleIndices();

        for (int i = 0; i < 6; ++i) {
            auto rstats = computeContactStats(target_mesh,
                target_triangle_proximity, target_triangle_pressure,
                target_region_tri_ind[i]);
            reg_contact_area(i) = rstats.contact_area;
            reg_mean_proximity(i) = rstats.mean_proximity;
            reg_max_proximity(i) = rstats.max_proximity;
            reg_COPrx(i) = rstats.center_of_proximity;
            reg_mean_pressure(i) = rstats.mean_pressure;
            reg_max_pressure(i) = rstats.max_pressure;
            reg_COP(i) = rstats.center_of_pressure;
            reg_contact_force(i) = rstats.contact_force;
            reg_contact_moment(i) = rstats.contact_moment;
        }

        this->setCacheVariableValue(
            state, this->_target_regional_contact_areaCV, reg_contact_area);
        this->setCacheVariableValue(
            state, this->_target_regional_mean_proximityCV, reg_mean_proximity);
        this->setCacheVariableValue(
            state, this->_target_regional_max_proximityCV, reg_max_proximity);
        this->setCacheVariableValue(
            state, this->_target_regional_center_of_proximityCV, reg_COPrx);
        this->setCacheVariableValue(
            state, this->_target_regional_mean_pressureCV, reg_mean_pressure);
        this->setCacheVariableValue(
            state, this->_target_regional_max_pressureCV, reg_max_pressure);
        this->setCacheVariableValue(
            state, this->_target_regional_center_of_pressureCV, reg_COP);
        this->setCacheVariableValue(
            state, this->_target_regional_contact_forceCV, reg_contact_force);
        this->setCacheVariableValue(
            state, this->_target_regional_contact_momentCV, reg_contact_moment);
    }
}

double Smith2018ArticularContactForce::computePotentialEnergy(
    const SimTK::State& state) const {
    if (!this->isCacheVariableValid(
            state, this->_casting_triangle_potential_energyCV)) {
        const Smith2018ContactMesh& casting_mesh =
            getConnectee<Smith2018ContactMesh>("casting_mesh");
        const Smith2018ContactMesh& target_mesh =
            getConnectee<Smith2018ContactMesh>("target_mesh");
        if (!this->isCacheVariableValid(
                state, this->_casting_triangle_proximityCV)) {
            computeMeshProximity(state, casting_mesh, target_mesh, "casting");
        }
        computeMeshDynamics(state, casting_mesh, target_mesh);
    }
    const SimTK::Vector& triangle_energy = this->getCacheVariableValue(
        state, this->_casting_triangle_potential_energyCV);
    return triangle_energy.sum();
}

Vec3 Smith2018ArticularContactForce::computeContactForceVector(
    double pressure, double area, Vec3 normal) const {
    return normal * pressure * area;
}

Vec3 Smith2018ArticularContactForce::computeContactMomentVector(
    double pressure, double area, Vec3 normal, Vec3 center) const {
    // Moment of the triangle force about the mesh frame origin: r x F.
    // (Upstream opensim-jam used cross(F, r), which has the opposite sign.)
    const Vec3 force = normal * pressure * area;
    return SimTK::cross(center, force);
}

SimTK::SpatialVec Smith2018ArticularContactForce::calcAppliedWrenchOnMesh(
    const State& state, const Smith2018ContactMesh& mesh) const {
    const SimbodyMatterSubsystem& matter = getModel().getMatterSubsystem();
    Vector_<SpatialVec> bodyForces(matter.getNumBodies(),
        SpatialVec(Vec3(0), Vec3(0)));
    Vector generalizedForces(matter.getNumMobilities(), 0.0);
    computeForce(state, bodyForces, generalizedForces);

    const PhysicalFrame& frame = mesh.getMeshFrame();
    const MobilizedBodyIndex mbx = frame.getMobilizedBodyIndex();
    // Body forces are expressed in Ground, about the body origin.
    const SpatialVec& F_B = bodyForces[mbx];
    const Vec3 p_GB = matter.getMobilizedBody(mbx).getBodyOriginLocation(state);
    const Transform& X_GF = frame.getTransformInGround(state);
    const Vec3 M_F_G = F_B[0] + SimTK::cross(p_GB - X_GF.p(), F_B[1]);
    return SpatialVec(~X_GF.R() * M_F_G, ~X_GF.R() * F_B[1]);
}

Vec3 Smith2018ArticularContactForce::calcTargetAppliedContactForce(
    const State& state) const {
    return calcAppliedWrenchOnMesh(state,
        getConnectee<Smith2018ContactMesh>("target_mesh"))[1];
}

Vec3 Smith2018ArticularContactForce::calcTargetAppliedContactMoment(
    const State& state) const {
    return calcAppliedWrenchOnMesh(state,
        getConnectee<Smith2018ContactMesh>("target_mesh"))[0];
}

Vec3 Smith2018ArticularContactForce::calcCastingAppliedContactForce(
    const State& state) const {
    return calcAppliedWrenchOnMesh(state,
        getConnectee<Smith2018ContactMesh>("casting_mesh"))[1];
}

Vec3 Smith2018ArticularContactForce::calcCastingAppliedContactMoment(
    const State& state) const {
    return calcAppliedWrenchOnMesh(state,
        getConnectee<Smith2018ContactMesh>("casting_mesh"))[0];
}

Smith2018ArticularContactForce::ContactStats
Smith2018ArticularContactForce::computeContactStats(
    const Smith2018ContactMesh& mesh,
    const SimTK::Vector& total_triangle_proximity,
    const SimTK::Vector& total_triangle_pressure,
    const std::vector<int>& triIndices) const {
    ContactStats stats;
    const int nTri = static_cast<int>(triIndices.size());
    if (nTri == 0) {
        return stats;
    }

    const SimTK::Vector& total_triangle_area = mesh.getTriangleAreas();
    const SimTK::Vector_<UnitVec3>& total_triangle_normal =
        mesh.getTriangleNormals();
    const SimTK::Vector_<Vec3>& total_triangle_center =
        mesh.getTriangleCenters();

    int nContactingTri = 0;
    double sumPressure = 0.0;
    double sumProximity = 0.0;
    double maxPressure = 0.0;
    double maxProximity = 0.0;
    double contactArea = 0.0;

    double denValPrx = 0.0;
    SimTK::Vec3 numPrx(0.0);
    double denValPres = 0.0;
    SimTK::Vec3 numPres(0.0);

    stats.contact_force = SimTK::Vec3(0.0);
    stats.contact_moment = SimTK::Vec3(0.0);

    for (int i = 0; i < nTri; ++i) {
        const int idx = triIndices[i];
        const double area = total_triangle_area(idx);
        const UnitVec3& normal = total_triangle_normal(idx);
        const Vec3& center = total_triangle_center(idx);
        const double prox = total_triangle_proximity(idx);
        const double pres = total_triangle_pressure(idx);

        sumPressure += pres;
        sumProximity += prox;
        maxPressure = std::max(maxPressure, std::abs(pres));
        maxProximity = std::max(maxProximity, std::abs(prox));

        const double wPrx = prox * area;
        denValPrx += wPrx;
        numPrx += wPrx * center;

        const double wPres = pres * area;
        denValPres += wPres;
        numPres += wPres * center;

        if (pres > 0.0) {
            nContactingTri++;
            contactArea += area;
            stats.contact_force +=
                computeContactForceVector(pres, area, -normal);
            stats.contact_moment +=
                computeContactMomentVector(pres, area, -normal, center);
        }
    }

    stats.contact_area = contactArea;
    stats.max_pressure = maxPressure;
    stats.max_proximity = maxProximity;

    if (nContactingTri == 0) {
        stats.mean_pressure = 0.0;
        stats.mean_proximity = 0.0;
        stats.smooth_max_pressure = 0.0;
    } else {
        stats.mean_pressure = sumPressure / nContactingTri;
        stats.mean_proximity = sumProximity / nContactingTri;

        // Overflow-safe Kreisselmeier-Steinhauser smooth max pressure
        const double rho = get_smooth_max_pressure_rho();
        double sumExp = 0.0;
        for (int i = 0; i < nTri; ++i) {
            const double pres = total_triangle_pressure(triIndices[i]);
            if (pres > 0.0) {
                sumExp += std::exp(rho * (pres - maxPressure));
            }
        }
        stats.smooth_max_pressure = std::max(
            0.0, maxPressure + std::log(sumExp / nContactingTri) / rho);
    }

    if (denValPrx == 0.0) {
        stats.center_of_proximity = SimTK::Vec3(-1.0);
    } else {
        stats.center_of_proximity = numPrx / denValPrx;
    }

    if (denValPres == 0.0) {
        stats.center_of_pressure = SimTK::Vec3(-1.0);
    } else {
        stats.center_of_pressure = numPres / denValPres;
    }

    return stats;
}

OpenSim::Array<std::string>
Smith2018ArticularContactForce::getRecordLabels() const {
    const std::string& c_mesh =
        getSocket<Smith2018ContactMesh>("casting_mesh").getConnectee().getName();
    const std::string& t_mesh =
        getSocket<Smith2018ContactMesh>("target_mesh").getConnectee().getName();

    OpenSim::Array<std::string> labels("");
    auto appendMeshLabels = [&](const std::string& meshName) {
        const std::string base = getName() + "." + meshName;
        labels.append(base + ".total.contact_area");
        labels.append(base + ".total.mean_proximity");
        labels.append(base + ".total.max_proximity");
        labels.append(base + ".total.center_of_proximity_x");
        labels.append(base + ".total.center_of_proximity_y");
        labels.append(base + ".total.center_of_proximity_z");
        labels.append(base + ".total.mean_pressure");
        labels.append(base + ".total.max_pressure");
        labels.append(base + ".total.center_of_pressure_x");
        labels.append(base + ".total.center_of_pressure_y");
        labels.append(base + ".total.center_of_pressure_z");
        labels.append(base + ".total.contact_force_x");
        labels.append(base + ".total.contact_force_y");
        labels.append(base + ".total.contact_force_z");
        labels.append(base + ".total.contact_moment_x");
        labels.append(base + ".total.contact_moment_y");
        labels.append(base + ".total.contact_moment_z");

        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.contact_area_" + std::to_string(r));
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.mean_proximity_" + std::to_string(r));
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.max_proximity_" + std::to_string(r));
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.center_of_proximity_" + std::to_string(r) + "_x");
            labels.append(base + ".regional.center_of_proximity_" + std::to_string(r) + "_y");
            labels.append(base + ".regional.center_of_proximity_" + std::to_string(r) + "_z");
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.mean_pressure_" + std::to_string(r));
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.max_pressure_" + std::to_string(r));
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.center_of_pressure_" + std::to_string(r) + "_x");
            labels.append(base + ".regional.center_of_pressure_" + std::to_string(r) + "_y");
            labels.append(base + ".regional.center_of_pressure_" + std::to_string(r) + "_z");
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.contact_force_" + std::to_string(r) + "_x");
            labels.append(base + ".regional.contact_force_" + std::to_string(r) + "_y");
            labels.append(base + ".regional.contact_force_" + std::to_string(r) + "_z");
        }
        for (int r = 0; r < 6; ++r) {
            labels.append(base + ".regional.contact_moment_" + std::to_string(r) + "_x");
            labels.append(base + ".regional.contact_moment_" + std::to_string(r) + "_y");
            labels.append(base + ".regional.contact_moment_" + std::to_string(r) + "_z");
        }
    };

    appendMeshLabels(c_mesh);
    appendMeshLabels(t_mesh);
    return labels;
}

OpenSim::Array<double> Smith2018ArticularContactForce::getRecordValues(
    const SimTK::State& state) const {
    if (!this->isCacheVariableValid(state, _casting_total_contact_areaCV)) {
        realizeContactMetricCaches(state);
    }

    OpenSim::Array<double> values;
    auto appendVec3 = [&](const SimTK::Vec3& v) {
        values.append(v(0));
        values.append(v(1));
        values.append(v(2));
    };

    values.append(this->getCacheVariableValue(state, _casting_total_contact_areaCV));
    values.append(this->getCacheVariableValue(state, _casting_total_mean_proximityCV));
    values.append(this->getCacheVariableValue(state, _casting_total_max_proximityCV));
    appendVec3(this->getCacheVariableValue(state, _casting_total_center_of_proximityCV));
    values.append(this->getCacheVariableValue(state, _casting_total_mean_pressureCV));
    values.append(this->getCacheVariableValue(state, _casting_total_max_pressureCV));
    appendVec3(this->getCacheVariableValue(state, _casting_total_center_of_pressureCV));
    appendVec3(this->getCacheVariableValue(state, _casting_total_contact_forceCV));
    appendVec3(this->getCacheVariableValue(state, _casting_total_contact_momentCV));

    const auto& cRegArea = this->getCacheVariableValue(state, _casting_regional_contact_areaCV);
    const auto& cRegMeanPrx = this->getCacheVariableValue(state, _casting_regional_mean_proximityCV);
    const auto& cRegMaxPrx = this->getCacheVariableValue(state, _casting_regional_max_proximityCV);
    const auto& cRegCOPrx = this->getCacheVariableValue(state, _casting_regional_center_of_proximityCV);
    const auto& cRegMeanPres = this->getCacheVariableValue(state, _casting_regional_mean_pressureCV);
    const auto& cRegMaxPres = this->getCacheVariableValue(state, _casting_regional_max_pressureCV);
    const auto& cRegCOP = this->getCacheVariableValue(state, _casting_regional_center_of_pressureCV);
    const auto& cRegForce = this->getCacheVariableValue(state, _casting_regional_contact_forceCV);
    const auto& cRegMoment = this->getCacheVariableValue(state, _casting_regional_contact_momentCV);

    for (int r = 0; r < 6; ++r) values.append(cRegArea(r));
    for (int r = 0; r < 6; ++r) values.append(cRegMeanPrx(r));
    for (int r = 0; r < 6; ++r) values.append(cRegMaxPrx(r));
    for (int r = 0; r < 6; ++r) appendVec3(cRegCOPrx(r));
    for (int r = 0; r < 6; ++r) values.append(cRegMeanPres(r));
    for (int r = 0; r < 6; ++r) values.append(cRegMaxPres(r));
    for (int r = 0; r < 6; ++r) appendVec3(cRegCOP(r));
    for (int r = 0; r < 6; ++r) appendVec3(cRegForce(r));
    for (int r = 0; r < 6; ++r) appendVec3(cRegMoment(r));

    if (getModelingOption(state, "flip_meshes")) {
        values.append(this->getCacheVariableValue(state, _target_total_contact_areaCV));
        values.append(this->getCacheVariableValue(state, _target_total_mean_proximityCV));
        values.append(this->getCacheVariableValue(state, _target_total_max_proximityCV));
        appendVec3(this->getCacheVariableValue(state, _target_total_center_of_proximityCV));
        values.append(this->getCacheVariableValue(state, _target_total_mean_pressureCV));
        values.append(this->getCacheVariableValue(state, _target_total_max_pressureCV));
        appendVec3(this->getCacheVariableValue(state, _target_total_center_of_pressureCV));
        appendVec3(this->getCacheVariableValue(state, _target_total_contact_forceCV));
        appendVec3(this->getCacheVariableValue(state, _target_total_contact_momentCV));

        const auto& tRegArea = this->getCacheVariableValue(state, _target_regional_contact_areaCV);
        const auto& tRegMeanPrx = this->getCacheVariableValue(state, _target_regional_mean_proximityCV);
        const auto& tRegMaxPrx = this->getCacheVariableValue(state, _target_regional_max_proximityCV);
        const auto& tRegCOPrx = this->getCacheVariableValue(state, _target_regional_center_of_proximityCV);
        const auto& tRegMeanPres = this->getCacheVariableValue(state, _target_regional_mean_pressureCV);
        const auto& tRegMaxPres = this->getCacheVariableValue(state, _target_regional_max_pressureCV);
        const auto& tRegCOP = this->getCacheVariableValue(state, _target_regional_center_of_pressureCV);
        const auto& tRegForce = this->getCacheVariableValue(state, _target_regional_contact_forceCV);
        const auto& tRegMoment = this->getCacheVariableValue(state, _target_regional_contact_momentCV);

        for (int r = 0; r < 6; ++r) values.append(tRegArea(r));
        for (int r = 0; r < 6; ++r) values.append(tRegMeanPrx(r));
        for (int r = 0; r < 6; ++r) values.append(tRegMaxPrx(r));
        for (int r = 0; r < 6; ++r) appendVec3(tRegCOPrx(r));
        for (int r = 0; r < 6; ++r) values.append(tRegMeanPres(r));
        for (int r = 0; r < 6; ++r) values.append(tRegMaxPres(r));
        for (int r = 0; r < 6; ++r) appendVec3(tRegCOP(r));
        for (int r = 0; r < 6; ++r) appendVec3(tRegForce(r));
        for (int r = 0; r < 6; ++r) appendVec3(tRegMoment(r));
    } else {
        constexpr int nTargetLabels = 119;
        for (int i = 0; i < nTargetLabels; ++i) {
            values.append(-1.0);
        }
    }

    return values;
}
