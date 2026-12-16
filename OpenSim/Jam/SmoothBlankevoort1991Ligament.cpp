#include "SmoothBlankevoort1991Ligament.h"

#include <OpenSim/Common/Exception.h>
#include <OpenSim/Common/ScaleSet.h>
#include <OpenSim/Simulation/Model/ForceConsumer.h>
#include <algorithm>
#include <cmath>

using namespace OpenSim;

//==============================================================================
// CONSTRUCTORS
//==============================================================================
SmoothBlankevoort1991Ligament::SmoothBlankevoort1991Ligament() {
    constructProperties();
}

SmoothBlankevoort1991Ligament::SmoothBlankevoort1991Ligament(
    const std::string& name, double linearStiffness, double slackLength,
    double transitionStrain, double dampingCoeff)
    : SmoothBlankevoort1991Ligament() {
    setName(name);
    set_linear_stiffness(linearStiffness);
    set_slack_length(slackLength);
    set_transition_strain(transitionStrain);
    set_damping_coefficient(dampingCoeff);
}

void SmoothBlankevoort1991Ligament::constructProperties() {
    constructProperty_path(GeometryPath());
    constructProperty_linear_stiffness(1000.0);
    constructProperty_transition_strain(0.03);
    constructProperty_slack_length(0.03);
    constructProperty_damping_coefficient(0.003);
    constructProperty_enable_smooth_transitions(true);
    constructProperty_strain_smoothing_width(0.002);
    constructProperty_force_smoothing_width(1.0);
    constructProperty_strain_rate_smoothing_width(0.01);
}

//==============================================================================
// LIFECYCLE
//==============================================================================
void SmoothBlankevoort1991Ligament::extendFinalizeFromProperties() {
    Super::extendFinalizeFromProperties();

    OPENSIM_THROW_IF_FRMOBJ(get_linear_stiffness() < 0.0, InvalidPropertyValue,
        getProperty_linear_stiffness().getName(),
        "linear_stiffness must be non-negative.");
    OPENSIM_THROW_IF_FRMOBJ(get_slack_length() <= 0.0, InvalidPropertyValue,
        getProperty_slack_length().getName(),
        "slack_length must be strictly positive.");
    OPENSIM_THROW_IF_FRMOBJ(get_transition_strain() <= 0.0, InvalidPropertyValue,
        getProperty_transition_strain().getName(),
        "transition_strain must be strictly positive.");
    OPENSIM_THROW_IF_FRMOBJ(get_damping_coefficient() < 0.0, InvalidPropertyValue,
        getProperty_damping_coefficient().getName(),
        "damping_coefficient must be non-negative.");
    OPENSIM_THROW_IF_FRMOBJ(get_strain_smoothing_width() <= 0.0,
        InvalidPropertyValue, getProperty_strain_smoothing_width().getName(),
        "strain_smoothing_width must be strictly positive.");
    OPENSIM_THROW_IF_FRMOBJ(get_force_smoothing_width() <= 0.0,
        InvalidPropertyValue, getProperty_force_smoothing_width().getName(),
        "force_smoothing_width must be strictly positive.");
    OPENSIM_THROW_IF_FRMOBJ(get_strain_rate_smoothing_width() <= 0.0,
        InvalidPropertyValue, getProperty_strain_rate_smoothing_width().getName(),
        "strain_rate_smoothing_width must be strictly positive.");
}

void SmoothBlankevoort1991Ligament::extendAddToSystem(
    SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);
    // Cache variables live in SimTK::State -> safe under parallel Moco nodes.
    addCacheVariable<double>("spring_force", 0.0, SimTK::Stage::Position);
    addCacheVariable<double>("damping_force", 0.0, SimTK::Stage::Velocity);
    addCacheVariable<double>("total_force", 0.0, SimTK::Stage::Velocity);
}

void SmoothBlankevoort1991Ligament::extendPostScale(
    const SimTK::State& s, const ScaleSet& scaleSet) {
    Super::extendPostScale(s, scaleSet);

    AbstractGeometryPath& path = updPath();
    if (path.getPreScaleLength(s) > 0.0) {
        const double scaleFactor = path.getLength(s) / path.getPreScaleLength(s);
        upd_slack_length() *= scaleFactor;
        path.setPreScaleLength(s, 0.0);
    }
}

//==============================================================================
// SMOOTHING PRIMITIVES (C-infinity, overflow-safe)
//==============================================================================
double SmoothBlankevoort1991Ligament::smoothStep(double x, double width) {
    return 0.5 * (1.0 + std::tanh(x / width));
}

double SmoothBlankevoort1991Ligament::smoothPositive(double x, double width) {
    const double z = x / width;
    if (z > 30.0) {
        return x;
    }
    if (z < -30.0) {
        return width * std::exp(z);
    }
    return width * std::log1p(std::exp(z));
}

//==============================================================================
// CONSTITUTIVE LAW
//==============================================================================
double SmoothBlankevoort1991Ligament::calcSpringForceFromStrain(
    double strain) const {
    const double k = get_linear_stiffness();
    const double et = get_transition_strain();
    // Same convention as OpenSim's Blankevoort1991Ligament: the toe region
    // ends at e_t (F = k e^2 / (2 e_t)), then F = k (e - e_t / 2).
    if (!get_enable_smooth_transitions()) {
        if (strain <= 0.0) {
            return 0.0;
        } else if (strain < et) {
            return 0.5 * k * (strain * strain) / et;
        } else {
            return k * (strain - 0.5 * et);
        }
    }

    // Globally C-infinity, convex, strictly increasing identity:
    //   f_spring(e) = (k / (2 * et)) * [ softplus_w(e)^2 - softplus_w(e - et)^2 ]
    // Matches Blankevoort (1991) asymptotically in slack, toe, and linear regimes.
    const double w = get_strain_smoothing_width();
    const double s0 = smoothPositive(strain, w);
    const double s1 = smoothPositive(strain - et, w);
    return 0.5 * (k / et) * (s0 * s0 - s1 * s1);
}

double SmoothBlankevoort1991Ligament::calcDampingForceFromStrainAndRate(
    double strain, double strainRate) const {
    const double c = get_damping_coefficient();
    if (c == 0.0) {
        return 0.0;
    }
    if (!get_enable_smooth_transitions()) {
        // Matches opensim-jam / OpenSim Blankevoort1991Ligament: damping acts
        // only while taut AND lengthening, phased in over 0 <= strain <= 0.01.
        if (strain <= 0.0 || strainRate <= 0.0) {
            return 0.0;
        }
        const double x = std::min(strain / 0.01, 1.0);
        const double step = x * x * x * (10.0 - 15.0 * x + 6.0 * x * x);
        return c * strainRate * step;
    }
    // Smooth counterpart: tanh gate on strain, softplus on strain rate, so the
    // damping force is >= 0 and (to within the smoothing widths) only acts
    // while the ligament is taut and lengthening.
    const double gate = smoothStep(strain, get_strain_smoothing_width());
    return c * gate *
           smoothPositive(strainRate, get_strain_rate_smoothing_width());
}

double SmoothBlankevoort1991Ligament::calcTotalForceFromStrainAndRate(
    double strain, double strainRate) const {
    // Both terms are non-negative by construction, so no clamp or extra gate
    // is needed (and none biases the small-strain force).
    return calcSpringForceFromStrain(strain) +
           calcDampingForceFromStrainAndRate(strain, strainRate);
}

//==============================================================================
// OUTPUT GETTERS
//==============================================================================
double SmoothBlankevoort1991Ligament::getLength(const SimTK::State& s) const {
    return getPath().getLength(s);
}

double SmoothBlankevoort1991Ligament::getLengtheningSpeed(
    const SimTK::State& s) const {
    return getPath().getLengtheningSpeed(s);
}

double SmoothBlankevoort1991Ligament::getStrain(const SimTK::State& s) const {
    const double L0 = get_slack_length();
    return (getLength(s) - L0) / L0;
}

double SmoothBlankevoort1991Ligament::getStrainRate(
    const SimTK::State& s) const {
    return getLengtheningSpeed(s) / get_slack_length();
}

double SmoothBlankevoort1991Ligament::getSpringForce(
    const SimTK::State& s) const {
    if (!isCacheVariableValid(s, "spring_force")) {
        setCacheVariableValue<double>(
            s, "spring_force", calcSpringForceFromStrain(getStrain(s)));
    }
    return getCacheVariableValue<double>(s, "spring_force");
}

double SmoothBlankevoort1991Ligament::getDampingForce(
    const SimTK::State& s) const {
    if (!isCacheVariableValid(s, "damping_force")) {
        setCacheVariableValue<double>(s, "damping_force",
            calcDampingForceFromStrainAndRate(getStrain(s), getStrainRate(s)));
    }
    return getCacheVariableValue<double>(s, "damping_force");
}

double SmoothBlankevoort1991Ligament::getTotalForce(
    const SimTK::State& s) const {
    if (!isCacheVariableValid(s, "total_force")) {
        setCacheVariableValue<double>(s, "total_force",
            calcTotalForceFromStrainAndRate(getStrain(s), getStrainRate(s)));
    }
    return getCacheVariableValue<double>(s, "total_force");
}

//==============================================================================
// FORCE PRODUCTION (OpenSim 4.6 ForceProducer API)
//==============================================================================
void SmoothBlankevoort1991Ligament::implProduceForces(
    const SimTK::State& s, ForceConsumer& forceConsumer) const {
    const double tension = getTotalForce(s);
    if (tension > 0.0) {
        getPath().produceForces(s, tension, forceConsumer);
    }
}

//==============================================================================
// REPORTING
//==============================================================================
OpenSim::Array<std::string>
SmoothBlankevoort1991Ligament::getRecordLabels() const {
    OpenSim::Array<std::string> labels("", 3);
    labels[0] = getName() + ".total_force";
    labels[1] = getName() + ".strain";
    labels[2] = getName() + ".length";
    return labels;
}

OpenSim::Array<double> SmoothBlankevoort1991Ligament::getRecordValues(
    const SimTK::State& s) const {
    OpenSim::Array<double> values(0.0, 3);
    values[0] = getTotalForce(s);
    values[1] = getStrain(s);
    values[2] = getLength(s);
    return values;
}
