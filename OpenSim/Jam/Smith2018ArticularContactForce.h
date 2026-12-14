#ifndef OPENSIM_SMITH_2018_ARTICULAR_CONTACT_FORCE_H_
#define OPENSIM_SMITH_2018_ARTICULAR_CONTACT_FORCE_H_
/* -------------------------------------------------------------------------- *
 *                     Smith2018ArticularContactForce.h                       *
 * -------------------------------------------------------------------------- *
 * The OpenSim API is a toolkit for musculoskeletal modeling and simulation.  *
 * See http://opensim.stanford.edu and the NOTICE file for more information.  *
 * OpenSim is developed at Stanford University and supported by the US        *
 * National Institutes of Health (U54 GM072970, R24 HD065690) and by DARPA    *
 * through the Warrior Web program.                                           *
 *                                                                            *
 * Copyright (c) 2005-2017 Stanford University and the Authors                *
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

#include "osimJamDLL.h"
#include "Smith2018ContactMesh.h"
#include <OpenSim/Simulation/Model/Force.h>
#include <string>
#include <vector>

namespace OpenSim {

/**
 * Elastic foundation articular contact force between two triangulated
 * Smith2018ContactMesh surfaces (ported from opensim-jam-org/jam-plugin
 * to OpenSim 4.6).
 *
 * Includes Kreisselmeier-Steinhauser (KS) smooth peak pressure outputs
 * (`casting_total_smooth_max_pressure` and `target_total_smooth_max_pressure`)
 * for surrogate model training and post-hoc validation with OpenSim Moco.
 * The KS value is the mean-normalized form
 *   p_max + log( (1/N) * sum_i exp(rho * (p_i - p_max)) ) / rho,
 * which never exceeds the true max pressure and underestimates it by at most
 * log(N) / rho (N = number of contacting triangles).
 *
 * Contact moment convention: `*_total_contact_moment` and
 * `*_regional_contact_moment` are the moment (r x F) of the triangle contact
 * forces acting on that mesh, about the mesh frame origin, expressed in the
 * mesh frame. NOTE: this intentionally differs from upstream opensim-jam,
 * which reports cross(F, r) = -(r x F). Only the reported outputs are
 * affected; the forces applied in computeForce() are identical.
 */
class OSIMJAM_API Smith2018ArticularContactForce : public Force {
    OpenSim_DECLARE_CONCRETE_OBJECT(Smith2018ArticularContactForce, Force);

    struct ContactStats;

public:
    //=========================================================================
    // PROPERTIES
    //=========================================================================
    OpenSim_DECLARE_PROPERTY(min_proximity, double,
        "The minimum proximity that is valid between contacting meshes to "
        "limit the search distance along the casting_mesh normal ray used for "
        "collision detection. Can be negative if proximity maps should include "
        "triangles that are not in contact. Default is 0.0 meters.");

    OpenSim_DECLARE_PROPERTY(max_proximity, double,
        "The maximum proximity that is valid between contacting meshes to "
        "limit the search distance along the casting_mesh normal ray used for "
        "collision detection. Default is 0.01 meters.");

    OpenSim_DECLARE_PROPERTY(elastic_foundation_formulation, std::string,
        "Formulation for depth-pressure relationship: 'linear' or 'nonlinear'. "
        "Default is 'linear'.");

    OpenSim_DECLARE_PROPERTY(use_lumped_contact_model, bool,
        "Combine the thickness and the average material properties between "
        "the Smith2018ContactMeshes for both meshes and use Bei & Fregly "
        "lumped parameter Elastic Foundation model.");

    OpenSim_DECLARE_PROPERTY(smooth_max_pressure_rho, double,
        "Kreisselmeier-Steinhauser sharpness parameter rho (1/Pa) used to "
        "compute smooth_max_pressure over contacting triangles. "
        "Default is 1.0e-5 (1/Pa).");

    //=========================================================================
    // SOCKETS
    //=========================================================================
    OpenSim_DECLARE_SOCKET(target_mesh, Smith2018ContactMesh,
        "Target mesh for collision detection.");

    OpenSim_DECLARE_SOCKET(casting_mesh, Smith2018ContactMesh,
        "Ray casting mesh for collision detection.");

    //=========================================================================
    // OUTPUTS
    //=========================================================================
    // number of colliding triangles
    OpenSim_DECLARE_OUTPUT(target_num_contacting_triangles, int,
        getTargetNumContactingTriangles, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_num_contacting_triangles, int,
        getCastingNumContactingTriangles, SimTK::Stage::Dynamics);

    // tri proximity
    OpenSim_DECLARE_OUTPUT(target_triangle_proximity, SimTK::Vector,
        getTargetTriangleProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_triangle_proximity, SimTK::Vector,
        getCastingTriangleProximity, SimTK::Stage::Position);

    // tri pressure
    OpenSim_DECLARE_OUTPUT(target_triangle_pressure, SimTK::Vector,
        getTargetTrianglePressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_triangle_pressure, SimTK::Vector,
        getCastingTrianglePressure, SimTK::Stage::Dynamics);

    // tri potential energy
    OpenSim_DECLARE_OUTPUT(target_triangle_potential_energy, SimTK::Vector,
        getTargetTrianglePotentialEnergy, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_triangle_potential_energy, SimTK::Vector,
        getCastingTrianglePotentialEnergy, SimTK::Stage::Dynamics);

    // contact area
    OpenSim_DECLARE_OUTPUT(target_total_contact_area, double,
        getTargetTotalContactArea, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_total_contact_area, double,
        getCastingTotalContactArea, SimTK::Stage::Position);

    OpenSim_DECLARE_OUTPUT(target_regional_contact_area, SimTK::Vector,
        getTargetRegionalContactArea, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_regional_contact_area, SimTK::Vector,
        getCastingRegionalContactArea, SimTK::Stage::Position);

    // mean proximity
    OpenSim_DECLARE_OUTPUT(target_total_mean_proximity, double,
        getTargetTotalMeanProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_total_mean_proximity, double,
        getCastingTotalMeanProximity, SimTK::Stage::Position);

    OpenSim_DECLARE_OUTPUT(target_regional_mean_proximity, SimTK::Vector,
        getTargetRegionalMeanProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_regional_mean_proximity, SimTK::Vector,
        getCastingRegionalMeanProximity, SimTK::Stage::Position);

    // max proximity
    OpenSim_DECLARE_OUTPUT(target_total_max_proximity, double,
        getTargetTotalMaxProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_total_max_proximity, double,
        getCastingTotalMaxProximity, SimTK::Stage::Position);

    OpenSim_DECLARE_OUTPUT(target_regional_max_proximity, SimTK::Vector,
        getTargetRegionalMaxProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_regional_max_proximity, SimTK::Vector,
        getCastingRegionalMaxProximity, SimTK::Stage::Position);

    // mean pressure
    OpenSim_DECLARE_OUTPUT(target_total_mean_pressure, double,
        getTargetTotalMeanPressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_total_mean_pressure, double,
        getCastingTotalMeanPressure, SimTK::Stage::Dynamics);

    OpenSim_DECLARE_OUTPUT(target_regional_mean_pressure, SimTK::Vector,
        getTargetRegionalMeanPressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_regional_mean_pressure, SimTK::Vector,
        getCastingRegionalMeanPressure, SimTK::Stage::Dynamics);

    // max pressure
    OpenSim_DECLARE_OUTPUT(target_total_max_pressure, double,
        getTargetTotalMaxPressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_total_max_pressure, double,
        getCastingTotalMaxPressure, SimTK::Stage::Dynamics);

    // smooth max pressure (Kreisselmeier-Steinhauser aggregation)
    OpenSim_DECLARE_OUTPUT(target_total_smooth_max_pressure, double,
        getTargetTotalSmoothMaxPressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_total_smooth_max_pressure, double,
        getCastingTotalSmoothMaxPressure, SimTK::Stage::Dynamics);

    OpenSim_DECLARE_OUTPUT(target_regional_max_pressure, SimTK::Vector,
        getTargetRegionalMaxPressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_regional_max_pressure, SimTK::Vector,
        getCastingRegionalMaxPressure, SimTK::Stage::Dynamics);

    // center of proximity
    OpenSim_DECLARE_OUTPUT(target_total_center_of_proximity, SimTK::Vec3,
        getTargetTotalCenterOfProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_total_center_of_proximity, SimTK::Vec3,
        getCastingTotalCenterOfProximity, SimTK::Stage::Position);

    OpenSim_DECLARE_OUTPUT(target_regional_center_of_proximity,
        SimTK::Vector_<SimTK::Vec3>, getTargetRegionalCenterOfProximity,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_regional_center_of_proximity,
        SimTK::Vector_<SimTK::Vec3>, getCastingRegionalCenterOfProximity,
        SimTK::Stage::Position);

    // center of pressure
    OpenSim_DECLARE_OUTPUT(target_total_center_of_pressure, SimTK::Vec3,
        getTargetTotalCenterOfPressure, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_total_center_of_pressure, SimTK::Vec3,
        getCastingTotalCenterOfPressure, SimTK::Stage::Dynamics);

    OpenSim_DECLARE_OUTPUT(target_regional_center_of_pressure,
        SimTK::Vector_<SimTK::Vec3>, getTargetRegionalCenterOfPressure,
        SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_regional_center_of_pressure,
        SimTK::Vector_<SimTK::Vec3>, getCastingRegionalCenterOfPressure,
        SimTK::Stage::Dynamics);

    // contact force
    OpenSim_DECLARE_OUTPUT(target_total_contact_force, SimTK::Vec3,
        getTargetTotalContactForce, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_total_contact_force, SimTK::Vec3,
        getCastingTotalContactForce, SimTK::Stage::Dynamics);

    OpenSim_DECLARE_OUTPUT(target_regional_contact_force,
        SimTK::Vector_<SimTK::Vec3>, getTargetRegionalContactForce,
        SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_regional_contact_force,
        SimTK::Vector_<SimTK::Vec3>, getCastingRegionalContactForce,
        SimTK::Stage::Dynamics);

    // contact moment
    OpenSim_DECLARE_OUTPUT(target_total_contact_moment, SimTK::Vec3,
        getTargetTotalContactMoment, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_total_contact_moment, SimTK::Vec3,
        getCastingTotalContactMoment, SimTK::Stage::Dynamics);

    OpenSim_DECLARE_OUTPUT(target_regional_contact_moment,
        SimTK::Vector_<SimTK::Vec3>, getTargetRegionalContactMoment,
        SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(casting_regional_contact_moment,
        SimTK::Vector_<SimTK::Vec3>, getCastingRegionalContactMoment,
        SimTK::Stage::Dynamics);

    //=========================================================================
    // CONSTRUCTORS
    //=========================================================================
    Smith2018ArticularContactForce();

    Smith2018ArticularContactForce(const std::string& name,
        Smith2018ContactMesh& target_mesh, Smith2018ContactMesh& casting_mesh);

    //=========================================================================
    // OUTPUT GETTERS
    //=========================================================================
    int getTargetNumContactingTriangles(const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_target_num_contacting_trianglesCV);
    }

    int getCastingNumContactingTriangles(const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_casting_num_contacting_trianglesCV);
    }

    SimTK::Vector getTargetTriangleProximity(const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_target_triangle_proximityCV);
    }
    SimTK::Vector getCastingTriangleProximity(const SimTK::State& state) const {
        return getCacheVariableValue(
            state, this->_casting_triangle_proximityCV);
    }

    SimTK::Vector getTargetTrianglePressure(const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_target_triangle_pressureCV);
    }
    SimTK::Vector getCastingTrianglePressure(const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_casting_triangle_pressureCV);
    }

    SimTK::Vector getTargetTrianglePotentialEnergy(
        const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_target_triangle_potential_energyCV);
    }
    SimTK::Vector getCastingTrianglePotentialEnergy(
        const SimTK::State& state) const {
        return this->getCacheVariableValue(
            state, this->_casting_triangle_potential_energyCV);
    }

    // Lazy computed outputs
    double getTargetTotalContactArea(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_contact_areaCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_contact_areaCV);
    }

    double getCastingTotalContactArea(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_contact_areaCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_contact_areaCV);
    }

    SimTK::Vector getTargetRegionalContactArea(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_contact_areaCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_contact_areaCV);
    }

    SimTK::Vector getCastingRegionalContactArea(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_contact_areaCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_contact_areaCV);
    }

    double getTargetTotalMeanProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_mean_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_mean_proximityCV);
    }

    double getCastingTotalMeanProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_mean_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_mean_proximityCV);
    }

    SimTK::Vector getTargetRegionalMeanProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_mean_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_mean_proximityCV);
    }

    SimTK::Vector getCastingRegionalMeanProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_mean_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_mean_proximityCV);
    }

    double getTargetTotalMaxProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_max_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_max_proximityCV);
    }

    double getCastingTotalMaxProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_max_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_max_proximityCV);
    }

    SimTK::Vector getTargetRegionalMaxProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_max_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_max_proximityCV);
    }

    SimTK::Vector getCastingRegionalMaxProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_max_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_max_proximityCV);
    }

    double getTargetTotalMeanPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_mean_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_mean_pressureCV);
    }

    double getCastingTotalMeanPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_mean_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_mean_pressureCV);
    }

    SimTK::Vector getTargetRegionalMeanPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_mean_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_mean_pressureCV);
    }

    SimTK::Vector getCastingRegionalMeanPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_mean_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_mean_pressureCV);
    }

    double getTargetTotalMaxPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_max_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_max_pressureCV);
    }

    double getCastingTotalMaxPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_max_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_max_pressureCV);
    }

    double getTargetTotalSmoothMaxPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(
                state, this->_target_total_smooth_max_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_smooth_max_pressureCV);
    }

    double getCastingTotalSmoothMaxPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(
                state, this->_casting_total_smooth_max_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_smooth_max_pressureCV);
    }

    SimTK::Vector getTargetRegionalMaxPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_max_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_max_pressureCV);
    }

    SimTK::Vector getCastingRegionalMaxPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_max_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_max_pressureCV);
    }

    SimTK::Vec3 getTargetTotalCenterOfProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_center_of_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_center_of_proximityCV);
    }

    SimTK::Vec3 getCastingTotalCenterOfProximity(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_center_of_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_center_of_proximityCV);
    }

    SimTK::Vector_<SimTK::Vec3> getTargetRegionalCenterOfProximity(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(
                state, this->_target_regional_center_of_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_center_of_proximityCV);
    }

    SimTK::Vector_<SimTK::Vec3> getCastingRegionalCenterOfProximity(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(
                state, this->_casting_regional_center_of_proximityCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_center_of_proximityCV);
    }

    SimTK::Vec3 getTargetTotalCenterOfPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_center_of_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_center_of_pressureCV);
    }

    SimTK::Vec3 getCastingTotalCenterOfPressure(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_center_of_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_center_of_pressureCV);
    }

    SimTK::Vector_<SimTK::Vec3> getTargetRegionalCenterOfPressure(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(
                state, this->_target_regional_center_of_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_center_of_pressureCV);
    }

    SimTK::Vector_<SimTK::Vec3> getCastingRegionalCenterOfPressure(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(
                state, this->_casting_regional_center_of_pressureCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_center_of_pressureCV);
    }

    SimTK::Vec3 getTargetTotalContactForce(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_contact_forceCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_contact_forceCV);
    }

    SimTK::Vec3 getCastingTotalContactForce(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_contact_forceCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_contact_forceCV);
    }

    SimTK::Vector_<SimTK::Vec3> getTargetRegionalContactForce(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_contact_forceCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_contact_forceCV);
    }

    SimTK::Vector_<SimTK::Vec3> getCastingRegionalContactForce(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_contact_forceCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_contact_forceCV);
    }

    SimTK::Vec3 getTargetTotalContactMoment(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_total_contact_momentCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_total_contact_momentCV);
    }

    SimTK::Vec3 getCastingTotalContactMoment(const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_total_contact_momentCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_total_contact_momentCV);
    }

    SimTK::Vector_<SimTK::Vec3> getTargetRegionalContactMoment(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_target_regional_contact_momentCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_target_regional_contact_momentCV);
    }

    SimTK::Vector_<SimTK::Vec3> getCastingRegionalContactMoment(
        const SimTK::State& state) const {
        if (!this->isCacheVariableValid(state, this->_casting_regional_contact_momentCV)) {
            realizeContactMetricCaches(state);
        }
        return this->getCacheVariableValue(
            state, this->_casting_regional_contact_momentCV);
    }

    /** Net contact force actually applied by computeForce() to the target
    mesh's body, expressed in the target mesh frame. Independent of the
    contact-stat outputs; use it as ground truth (e.g., surrogate training).
    The state must be realized to at least Stage::Position. */
    SimTK::Vec3 calcTargetAppliedContactForce(const SimTK::State& state) const;
    /** Net contact moment actually applied by computeForce() to the target
    mesh's body, about the target mesh frame origin, expressed in the target
    mesh frame. */
    SimTK::Vec3 calcTargetAppliedContactMoment(const SimTK::State& state) const;
    /** As calcTargetAppliedContactForce(), for the casting mesh. */
    SimTK::Vec3 calcCastingAppliedContactForce(const SimTK::State& state) const;
    /** As calcTargetAppliedContactMoment(), for the casting mesh. */
    SimTK::Vec3 calcCastingAppliedContactMoment(const SimTK::State& state) const;

    double computePotentialEnergy(const SimTK::State& state) const override;

    void computeForce(const SimTK::State& state,
        SimTK::Vector_<SimTK::SpatialVec>& bodyForces,
        SimTK::Vector& generalizedForces) const override;

    OpenSim::Array<double> getRecordValues(const SimTK::State& s) const override;
    OpenSim::Array<std::string> getRecordLabels() const override;

protected:
    void extendFinalizeFromProperties() override;
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;

    void computeMeshProximity(const SimTK::State& state,
        const Smith2018ContactMesh& casting_mesh,
        const Smith2018ContactMesh& target_mesh,
        const std::string& cache_mesh_name) const;

    void computeMeshProximity(const SimTK::State& state,
        const Smith2018ContactMesh& casting_mesh,
        const Smith2018ContactMesh& target_mesh,
        const std::string& cache_mesh_name,
        SimTK::Vector& triangle_proximity) const;

    void computeMeshDynamics(const SimTK::State& state,
        const Smith2018ContactMesh& casting_mesh,
        const Smith2018ContactMesh& target_mesh) const;

    void computeMeshDynamics(const SimTK::State& state,
        const Smith2018ContactMesh& casting_mesh,
        const Smith2018ContactMesh& target_mesh,
        SimTK::Vector_<SimTK::Vec3>& triangle_force,
        SimTK::Vector& triangle_pressure,
        SimTK::Vector& triangle_energy) const;

    SimTK::Vec3 computeContactForceVector(
        double pressure, double area, SimTK::Vec3 normal) const;

    SimTK::Vec3 computeContactMomentVector(
        double pressure, double area, SimTK::Vec3 normal,
        SimTK::Vec3 center) const;

#ifndef SWIG
    ContactStats computeContactStats(const Smith2018ContactMesh& mesh,
        const SimTK::Vector& total_triangle_proximity,
        const SimTK::Vector& total_triangle_pressure,
        const std::vector<int>& triIndices) const;
#endif

    void realizeContactMetricCaches(const SimTK::State& state) const;

#ifndef SWIG
    /** Spatial force [moment, force] applied by computeForce() to the body of
    `mesh`, about the mesh frame origin, expressed in the mesh frame. */
    SimTK::SpatialVec calcAppliedWrenchOnMesh(const SimTK::State& state,
        const Smith2018ContactMesh& mesh) const;
#endif

private:
    void setNull();
    void constructProperties();

    double calcTrianglePressureVariableNonlinearModel(double proximity,
        double casting_thickness, double target_thickness,
        double casting_E, double target_E,
        double casting_v, double target_v, double init_guess) const;

    static void calcNonlinearPressureResidual(
        int nEqn, int nVar, double q[], double resid[],
        int* flag2, void* ptr);

    mutable CacheVariable<std::vector<int>> _target_triangle_previous_contacting_triangleCV;
    mutable CacheVariable<std::vector<int>> _casting_triangle_previous_contacting_triangleCV;
    mutable CacheVariable<int> _target_num_active_trianglesCV;
    mutable CacheVariable<int> _casting_num_active_trianglesCV;
    mutable CacheVariable<int> _target_num_contacting_trianglesCV;
    mutable CacheVariable<int> _casting_num_contacting_trianglesCV;
    mutable CacheVariable<int> _target_num_contacting_triangles_sameCV;
    mutable CacheVariable<int> _casting_num_contacting_triangles_sameCV;
    mutable CacheVariable<int> _target_num_contacting_triangles_neighborCV;
    mutable CacheVariable<int> _casting_num_contacting_triangles_neighborCV;
    mutable CacheVariable<int> _target_num_contacting_triangles_differentCV;
    mutable CacheVariable<int> _casting_num_contacting_triangles_differentCV;
    mutable CacheVariable<SimTK::Vector> _target_triangle_proximityCV;
    mutable CacheVariable<SimTK::Vector> _casting_triangle_proximityCV;
    mutable CacheVariable<SimTK::Vector> _target_triangle_pressureCV;
    mutable CacheVariable<SimTK::Vector> _casting_triangle_pressureCV;
    mutable CacheVariable<SimTK::Vector> _target_triangle_potential_energyCV;
    mutable CacheVariable<SimTK::Vector> _casting_triangle_potential_energyCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _target_triangle_forceCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _casting_triangle_forceCV;
    mutable CacheVariable<double> _target_total_contact_areaCV;
    mutable CacheVariable<double> _target_total_mean_proximityCV;
    mutable CacheVariable<double> _target_total_max_proximityCV;
    mutable CacheVariable<SimTK::Vec3> _target_total_center_of_proximityCV;
    mutable CacheVariable<double> _target_total_mean_pressureCV;
    mutable CacheVariable<double> _target_total_max_pressureCV;
    mutable CacheVariable<double> _target_total_smooth_max_pressureCV;
    mutable CacheVariable<SimTK::Vec3> _target_total_center_of_pressureCV;
    mutable CacheVariable<SimTK::Vec3> _target_total_contact_forceCV;
    mutable CacheVariable<SimTK::Vec3> _target_total_contact_momentCV;
    mutable CacheVariable<double> _casting_total_contact_areaCV;
    mutable CacheVariable<double> _casting_total_mean_proximityCV;
    mutable CacheVariable<double> _casting_total_max_proximityCV;
    mutable CacheVariable<SimTK::Vec3> _casting_total_center_of_proximityCV;
    mutable CacheVariable<double> _casting_total_mean_pressureCV;
    mutable CacheVariable<double> _casting_total_max_pressureCV;
    mutable CacheVariable<double> _casting_total_smooth_max_pressureCV;
    mutable CacheVariable<SimTK::Vec3> _casting_total_center_of_pressureCV;
    mutable CacheVariable<SimTK::Vec3> _casting_total_contact_forceCV;
    mutable CacheVariable<SimTK::Vec3> _casting_total_contact_momentCV;
    mutable CacheVariable<SimTK::Vector> _target_regional_contact_areaCV;
    mutable CacheVariable<SimTK::Vector> _target_regional_mean_proximityCV;
    mutable CacheVariable<SimTK::Vector> _target_regional_max_proximityCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _target_regional_center_of_proximityCV;
    mutable CacheVariable<SimTK::Vector> _target_regional_mean_pressureCV;
    mutable CacheVariable<SimTK::Vector> _target_regional_max_pressureCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _target_regional_center_of_pressureCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _target_regional_contact_forceCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _target_regional_contact_momentCV;
    mutable CacheVariable<SimTK::Vector> _casting_regional_contact_areaCV;
    mutable CacheVariable<SimTK::Vector> _casting_regional_mean_proximityCV;
    mutable CacheVariable<SimTK::Vector> _casting_regional_max_proximityCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _casting_regional_center_of_proximityCV;
    mutable CacheVariable<SimTK::Vector> _casting_regional_mean_pressureCV;
    mutable CacheVariable<SimTK::Vector> _casting_regional_max_pressureCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _casting_regional_center_of_pressureCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _casting_regional_contact_forceCV;
    mutable CacheVariable<SimTK::Vector_<SimTK::Vec3>> _casting_regional_contact_momentCV;

#ifndef SWIG
    struct NonlinearContactParams {
        double h1, h2, k1, k2, dc;
    };

    struct ContactStats {
        double contact_area = 0.0;
        double mean_proximity = 0.0;
        double max_proximity = 0.0;
        SimTK::Vec3 center_of_proximity{-1.0};
        double mean_pressure = 0.0;
        double max_pressure = 0.0;
        double smooth_max_pressure = 0.0;
        SimTK::Vec3 center_of_pressure{-1.0};
        SimTK::Vec3 contact_force{0.0};
        SimTK::Vec3 contact_moment{0.0};
    };
#endif
};

} // namespace OpenSim

#endif // OPENSIM_SMITH_2018_ARTICULAR_CONTACT_FORCE_H_
