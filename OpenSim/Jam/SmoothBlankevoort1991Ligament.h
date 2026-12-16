#ifndef OPENSIM_SMOOTH_BLANKEVOORT_1991_LIGAMENT_H_
#define OPENSIM_SMOOTH_BLANKEVOORT_1991_LIGAMENT_H_

#include "osimJamDLL.h"
#include <OpenSim/Simulation/Model/AbstractGeometryPath.h>
#include <OpenSim/Simulation/Model/ForceProducer.h>
#include <OpenSim/Simulation/Model/GeometryPath.h>

namespace OpenSim {

class ScaleSet;

/**
 * A C-infinity smooth viscoelastic ligament force based on Blankevoort et al.
 * (1991), built on OpenSim 4.6's ForceProducer and AbstractGeometryPath APIs
 * (supporting both GeometryPath and Scholz2015GeometryPath) for gradient-based
 * direct collocation in OpenSim Moco (MocoCasADiSolver / IPOPT).
 *
 * Compared with the piecewise Blankevoort (1991) formulation, enabling
 * `enable_smooth_transitions` removes:
 *   1. The C^2 curvature jump at strain = 0 and strain = transition_strain.
 * The force-strain curve follows OpenSim's Blankevoort1991Ligament: toe
 * region F = k e^2 / (2 e_t) for 0 < e < e_t, then F = k (e - e_t / 2).
 *   2. The C^0 force discontinuities caused by gating viscous damping with
 *      (strain > 0) and (strain_rate > 0).
 * As in opensim-jam, damping acts only while the ligament is taut and
 * lengthening, so total_force = f_spring + f_damp is non-negative without
 * any clamp.
 *
 * All per-evaluation quantities are stored in SimTK::State cache variables,
 * ensuring thread-safety under MocoCasADiSolver parallel node evaluation.
 *
 * Moco usage example (minimizing ACL strain during side-stepping):
 *   auto* goal = problem.addGoal<MocoOutputGoal>("acl_strain");
 *   goal->setOutputPath("/forceset/acl_am|strain");
 *   goal->setExponent(2);
 */
class OSIMJAM_API SmoothBlankevoort1991Ligament : public ForceProducer {
    OpenSim_DECLARE_CONCRETE_OBJECT(
        SmoothBlankevoort1991Ligament, ForceProducer);

public:
    //==========================================================================
    // PROPERTIES
    //==========================================================================
    OpenSim_DECLARE_PROPERTY(path, AbstractGeometryPath,
        "Path defining the ligament's attachment and wrapping geometry "
        "(GeometryPath or Scholz2015GeometryPath).");

    OpenSim_DECLARE_PROPERTY(linear_stiffness, double,
        "Slope of the linear region of the force-strain curve (N / unit strain). "
        "Default is 1000.0.");

    OpenSim_DECLARE_PROPERTY(transition_strain, double,
        "Strain e_t at which the toe region ends and the linear region "
        "starts, as in OpenSim's Blankevoort1991Ligament (unitless). Default "
        "is 0.03.");

    OpenSim_DECLARE_PROPERTY(slack_length, double,
        "Zero-load reference length of the ligament (m). Default is 0.03.");

    OpenSim_DECLARE_PROPERTY(damping_coefficient, double,
        "Normalized viscous damping coefficient multiplied by strain rate "
        "(N*s / unit strain). Default is 0.003.");

    OpenSim_DECLARE_PROPERTY(enable_smooth_transitions, bool,
        "If true (default), uses C-infinity smooth blending for the elastic "
        "curve and the damping gates (strain and strain rate) for Moco.");

    OpenSim_DECLARE_PROPERTY(strain_smoothing_width, double,
        "Characteristic strain width (unitless) for tanh/softplus transitions "
        "around strain = 0 and transition_strain. Default is 0.002.");

    OpenSim_DECLARE_PROPERTY(force_smoothing_width, double,
        "DEPRECATED, unused. Formerly the softplus width (N) of a tension "
        "clamp; the force law is now non-negative by construction. Kept so "
        "existing model files still load.");

    OpenSim_DECLARE_PROPERTY(strain_rate_smoothing_width, double,
        "Characteristic strain-rate width (1/s) of the softplus that limits "
        "damping to lengthening (strain_rate > 0), as in opensim-jam. "
        "Default is 0.01 1/s.");

    //==========================================================================
    // OUTPUTS (all scalar doubles -> directly usable in MocoOutputGoal)
    //==========================================================================
    OpenSim_DECLARE_OUTPUT(length, double, getLength, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(lengthening_speed, double, getLengtheningSpeed,
        SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(strain, double, getStrain, SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(strain_rate, double, getStrainRate,
        SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(spring_force, double, getSpringForce,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(damping_force, double, getDampingForce,
        SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(total_force, double, getTotalForce,
        SimTK::Stage::Velocity);

    //==========================================================================
    // CONSTRUCTORS
    //==========================================================================
    SmoothBlankevoort1991Ligament();
    SmoothBlankevoort1991Ligament(const std::string& name,
        double linearStiffness, double slackLength,
        double transitionStrain = 0.03, double dampingCoeff = 0.003);

    //==========================================================================
    // PATH ACCESSORS (matches OpenSim 4.6 Ligament API)
    //==========================================================================
    AbstractGeometryPath& updPath() { return upd_path(); }
    const AbstractGeometryPath& getPath() const { return get_path(); }

    GeometryPath& updGeometryPath() {
        return dynamic_cast<GeometryPath&>(upd_path());
    }
    const GeometryPath& getGeometryPath() const {
        return dynamic_cast<const GeometryPath&>(get_path());
    }

    bool hasVisualPath() const override { return getPath().isVisualPath(); }

    //==========================================================================
    // OUTPUT GETTERS
    //==========================================================================
    double getLength(const SimTK::State& s) const;
    double getLengtheningSpeed(const SimTK::State& s) const;
    double getStrain(const SimTK::State& s) const;
    double getStrainRate(const SimTK::State& s) const;
    double getSpringForce(const SimTK::State& s) const;
    double getDampingForce(const SimTK::State& s) const;
    double getTotalForce(const SimTK::State& s) const;

    // Pure math helpers (exposed for unit testing & derivative verification)
    double calcSpringForceFromStrain(double strain) const;
    double calcDampingForceFromStrainAndRate(
        double strain, double strainRate) const;
    double calcTotalForceFromStrainAndRate(
        double strain, double strainRate) const;

    // Reporting
    OpenSim::Array<std::string> getRecordLabels() const override;
    OpenSim::Array<double> getRecordValues(const SimTK::State& s) const override;

protected:
    void extendFinalizeFromProperties() override;
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;
    void extendPostScale(
        const SimTK::State& s, const ScaleSet& scaleSet) override;

private:
    void implProduceForces(
        const SimTK::State& s, ForceConsumer& forceConsumer) const override;
    void constructProperties();

    static double smoothStep(double x, double width);
    static double smoothPositive(double x, double width);
};

} // namespace OpenSim

#endif // OPENSIM_SMOOTH_BLANKEVOORT_1991_LIGAMENT_H_
