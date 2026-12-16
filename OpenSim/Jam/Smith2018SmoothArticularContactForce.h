#ifndef OPENSIM_SMITH2018_SMOOTH_ARTICULAR_CONTACT_FORCE_H_
#define OPENSIM_SMITH2018_SMOOTH_ARTICULAR_CONTACT_FORCE_H_
/* -------------------------------------------------------------------------- *
 *                Smith2018SmoothArticularContactForce.h                      *
 * -------------------------------------------------------------------------- *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may    *
 * not use this file except in compliance with the License. You may obtain a  *
 * copy of the License at http://www.apache.org/licenses/LICENSE-2.0.         *
 * -------------------------------------------------------------------------- */

#include "Smith2018ContactMesh.h"
#include "osimJamDLL.h"

#include <OpenSim/Simulation/Model/Force.h>

#include <memory>

namespace OpenSim {

/**
 * A smooth (C2 in the generalized coordinates) version of
 * Smith2018ArticularContactForce for gradient-based optimal control (Moco).
 *
 * The physics is the same elastic foundation model on the same two
 * Smith2018ContactMeshes: each casting-mesh triangle carries a pressure that
 * depends on its overlap with the target mesh, the cartilage thicknesses and
 * the material properties ('linear' or 'nonlinear', lumped or not, exactly as
 * in Smith2018ArticularContactForce). What changes is how the overlap is found:
 *
 *  - Smith2018ArticularContactForce casts a ray from each casting triangle
 *    centre along its normal and takes the distance to the triangle it hits.
 *    The hit triangle changes discretely as the bodies move, and only overlaps
 *    within [min_proximity, max_proximity] count.
 *  - This force precomputes the signed distance to the target cartilage on a
 *    regular grid fixed in the target mesh frame (once per mesh and process)
 *    and interpolates it with an interpolating tricubic B-spline. Each casting
 *    triangle centre is moved into the target frame with the current
 *    casting-to-target transform and looked up: overlap = -signed distance.
 *    The target cartilage thickness is stored on the same grid (smoothing
 *    B-spline of the nearest triangle's thickness).
 *  - Contact onset is smoothed with a softplus of width
 *    proximity_smoothing_width: the per-triangle energy is
 *    U = A * W(softplus(d)), with W the elastic foundation energy density, and
 *    the per-triangle pressure is dU/dd / A = P(softplus(d)) * sigmoid(d/w).
 *
 * The signed distance is positive on the articular side of the target mesh
 * (where its normals point) and negative inside it, using angle-weighted
 * pseudonormals. Points whose closest point lies on the open boundary of the
 * target cartilage are treated as outside, so contact fades out over the
 * cartilage edges.
 *
 * force_direction selects the direction of each triangle's force:
 *  - "normal": along the casting triangle normal, as in
 *    Smith2018ArticularContactForce (closest to COMAK).
 *  - "gradient": the exact negative gradient of contact_energy with respect
 *    to each casting triangle centre: along the target distance-field
 *    gradient, plus a small term from the varying target thickness. The force
 *    is then conservative.
 *
 * The force on the casting body is applied as one wrench; the target body
 * receives the equal and opposite wrench about the same points. contact_force
 * and contact_moment report the wrench applied to the target mesh body, about
 * the target mesh-frame origin and expressed in the target mesh frame, the
 * same convention as Smith2018ArticularContactForce::
 * calcTargetAppliedContactForce/Moment and SmoothSurrogateArticularContactForce.
 */
class OSIMJAM_API Smith2018SmoothArticularContactForce : public Force {
    OpenSim_DECLARE_CONCRETE_OBJECT(Smith2018SmoothArticularContactForce, Force);

public:
    //=========================================================================
    // PROPERTIES
    //=========================================================================
    OpenSim_DECLARE_PROPERTY(elastic_foundation_formulation, std::string,
        "Depth-pressure relationship, as in Smith2018ArticularContactForce: "
        "'linear' or 'nonlinear'. Default 'linear'.");
    OpenSim_DECLARE_PROPERTY(use_lumped_contact_model, bool,
        "Combine the thicknesses and average the material properties of both "
        "meshes (Bei & Fregly 2003 lumped elastic foundation). Default false.");
    OpenSim_DECLARE_PROPERTY(force_direction, std::string,
        "Direction of each triangle's contact force: 'normal' (casting "
        "triangle normal, as Smith2018ArticularContactForce) or 'gradient' "
        "(target distance-field gradient; conservative). Default 'normal'.");
    OpenSim_DECLARE_PROPERTY(proximity_smoothing_width, double,
        "Softplus width (m) smoothing contact onset: overlap d enters the "
        "pressure law as w*log(1 + exp(d/w)). Default 2.5e-5 m.");
    OpenSim_DECLARE_PROPERTY(distance_field_spacing, double,
        "Grid spacing (m) of the precomputed target signed distance field. "
        "Default 5e-4 m.");
    OpenSim_DECLARE_PROPERTY(distance_field_band, double,
        "Half-width (m) of the band around the target cartilage in which the "
        "signed distance is computed; farther points are clamped to +/- this "
        "value (out of contact). Default 5e-3 m.");
    OpenSim_DECLARE_PROPERTY(smooth_max_pressure_rho, double,
        "Kreisselmeier-Steinhauser parameter rho (1/Pa) for "
        "smooth_max_pressure. Default 1e-5.");

    //=========================================================================
    // SOCKETS
    //=========================================================================
    OpenSim_DECLARE_SOCKET(target_mesh, Smith2018ContactMesh,
        "Target mesh: its signed distance field is precomputed.");
    OpenSim_DECLARE_SOCKET(casting_mesh, Smith2018ContactMesh,
        "Casting mesh: its triangles carry the contact pressure.");

    //=========================================================================
    // OUTPUTS
    //=========================================================================
    OpenSim_DECLARE_OUTPUT(contact_force, SimTK::Vec3, getContactForce,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(contact_moment, SimTK::Vec3, getContactMoment,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(contact_force_magnitude, double,
        getContactForceMagnitude, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(contact_area, double, getContactArea,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(mean_pressure, double, getMeanPressure,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(max_pressure, double, getMaxPressure,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(smooth_max_pressure, double, getSmoothMaxPressure,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(contact_energy, double, getContactEnergy,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_triangle_proximity, SimTK::Vector,
        getCastingTriangleProximity, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(casting_triangle_pressure, SimTK::Vector,
        getCastingTrianglePressure, SimTK::Stage::Position);

    //=========================================================================
    // METHODS
    //=========================================================================
    Smith2018SmoothArticularContactForce();
    Smith2018SmoothArticularContactForce(const std::string& name,
        Smith2018ContactMesh& target_mesh, Smith2018ContactMesh& casting_mesh);

    SimTK::Vec3 getContactForce(const SimTK::State& s) const;
    SimTK::Vec3 getContactMoment(const SimTK::State& s) const;
    double getContactForceMagnitude(const SimTK::State& s) const;
    double getContactArea(const SimTK::State& s) const;
    double getMeanPressure(const SimTK::State& s) const;
    double getMaxPressure(const SimTK::State& s) const;
    double getSmoothMaxPressure(const SimTK::State& s) const;
    /** Elastic energy stored in the contact (J); also the model potential
    energy contribution (computePotentialEnergy). */
    double getContactEnergy(const SimTK::State& s) const;
    /** Smoothed overlap (softplus) of each casting triangle (m). */
    SimTK::Vector getCastingTriangleProximity(const SimTK::State& s) const;
    SimTK::Vector getCastingTrianglePressure(const SimTK::State& s) const;

    /** Component i (0-2) of contact_force / contact_moment, for scripting
    environments without Vec3 bindings. */
    double getContactForceComponent(const SimTK::State& s, int i) const;
    double getContactMomentComponent(const SimTK::State& s, int i) const;

#ifndef SWIG
    /** Signed distance (m) to the target cartilage at a point expressed in
    the target mesh frame, and its gradient. For testing. */
    double calcTargetSignedDistance(
        const SimTK::Vec3& point, SimTK::Vec3& gradient) const;
#endif

    double computePotentialEnergy(const SimTK::State& s) const override;
    OpenSim::Array<std::string> getRecordLabels() const override;
    OpenSim::Array<double> getRecordValues(const SimTK::State& s) const override;

#ifndef SWIG
    struct DistanceField;
    struct Result {
        SimTK::Vec3 force_on_target{0.0};   // target mesh frame
        SimTK::Vec3 moment_on_target{0.0};  // about target mesh origin
        SimTK::Vec3 force_on_casting{0.0};  // casting mesh frame
        SimTK::Vec3 moment_on_casting{0.0}; // about casting mesh origin
        double contact_area = 0.0;
        double mean_pressure = 0.0;
        double max_pressure = 0.0;
        double smooth_max_pressure = 0.0;
        double potential_energy = 0.0;
        SimTK::Vector proximity;
        SimTK::Vector pressure;
    };
#endif

protected:
    void extendFinalizeFromProperties() override;
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;
    void computeForce(const SimTK::State& s,
        SimTK::Vector_<SimTK::SpatialVec>& bodyForces,
        SimTK::Vector& generalizedForces) const override;

private:
    void constructProperties();
#ifndef SWIG
    const DistanceField& getField() const;
    const Result& getResult(const SimTK::State& s) const;
    mutable std::shared_ptr<const DistanceField> _field;
#endif
};

} // namespace OpenSim

#endif // OPENSIM_SMITH2018_SMOOTH_ARTICULAR_CONTACT_FORCE_H_
