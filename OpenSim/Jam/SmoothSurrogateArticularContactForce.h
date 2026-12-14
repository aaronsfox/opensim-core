#ifndef OPENSIM_SMOOTH_SURROGATE_ARTICULAR_CONTACT_FORCE_H_
#define OPENSIM_SMOOTH_SURROGATE_ARTICULAR_CONTACT_FORCE_H_

#include "osimJamDLL.h"
#include <OpenSim/Simulation/Model/Force.h>
#include <OpenSim/Simulation/Model/PhysicalFrame.h>
#include <array>
#include <iosfwd>
#include <string>
#include <vector>

namespace OpenSim {

/**
 * A C-infinity smooth articular contact force for OpenSim Moco, driven by a
 * compact feedforward neural network (tanh MLP) trained offline against
 * high-resolution Smith2018ArticularContactForce simulations.
 *
 * Given the 6-DOF relative pose [tx, ty, tz, rx, ry, rz] of `casting_frame`
 * expressed in `target_frame`, the surrogate evaluates:
 *   - 6-DOF contact wrench (F, M) applied equally and oppositely to both frames
 *   - Smooth scalar cartilage stress metrics (mean_pressure, smooth_max_pressure,
 *     contact_area, contact_force_magnitude) exposed as OpenSim Outputs for
 *     direct use in MocoOutputGoal / MocoOutputBoundConstraint.
 *
 * Design features for MocoCasADiSolver + IPOPT on Linux HPC:
 *   - Globally C-infinity smooth (tanh hidden layers, softplus non-negative
 *     pressure outputs, smooth viscous contact damping).
 *   - Zero heap allocations during computeForce() (stack buffers up to
 *     kMaxLayerWidth = 128).
 *   - 100% thread-safe: model weights are immutable after
 *     extendConnectToModel(), and all per-state evaluations live in
 *     SimTK::State cache variables.
 */
class OSIMJAM_API SmoothSurrogateArticularContactForce : public Force {
    OpenSim_DECLARE_CONCRETE_OBJECT(
        SmoothSurrogateArticularContactForce, Force);

public:
    static constexpr int kNumInputs = 6;
    static constexpr int kNumOutputs = 9;
    static constexpr int kMaxLayerWidth = 128;

    //==========================================================================
    // SOCKETS
    //==========================================================================
    OpenSim_DECLARE_SOCKET(target_frame, PhysicalFrame,
        "Reference (target) body frame, e.g., femur.");
    OpenSim_DECLARE_SOCKET(casting_frame, PhysicalFrame,
        "Opposing (casting) body frame, e.g., tibia or patella.");

    //==========================================================================
    // PROPERTIES
    //==========================================================================
    OpenSim_DECLARE_PROPERTY(surrogate_file, std::string,
        "Path to the JSON file containing trained MLP weights and "
        "standardization parameters exported from the Python training script. "
        "Relative paths are resolved against the model file's directory "
        "first, then the current working directory.");

    OpenSim_DECLARE_PROPERTY(damping_coefficient, double,
        "Smooth Hunt-Crossley-style viscous contact damping factor (s/m): the "
        "elastic wrench is scaled by softplus(1 + c * v), where v is the "
        "casting body's approach speed toward the target along the contact "
        "force direction (force increases while approaching). Default 0.05.");

    OpenSim_DECLARE_PROPERTY(pressure_smoothing_width, double,
        "Softplus smoothing width (Pa) enforcing non-negative pressure outputs. "
        "Default is 1.0e4 Pa (0.01 MPa).");

    OpenSim_DECLARE_PROPERTY(force_scale, double,
        "Optional scalar multiplier on the predicted contact wrench (default 1.0). "
        "Useful for homotopy/continuation in Moco.");

    //==========================================================================
    // OUTPUTS (directly usable in MocoOutputGoal / MocoOutputBoundConstraint)
    //==========================================================================
    OpenSim_DECLARE_OUTPUT(contact_force, SimTK::Vec3, getContactForce,
        SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(contact_moment, SimTK::Vec3, getContactMoment,
        SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(contact_force_magnitude, double,
        getContactForceMagnitude, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(mean_pressure, double, getMeanPressure,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(smooth_max_pressure, double, getSmoothMaxPressure,
        SimTK::Stage::Position);
    OpenSim_DECLARE_OUTPUT(contact_area, double, getContactArea,
        SimTK::Stage::Position);

#ifndef SWIG
    //==========================================================================
    // INTERNAL WEIGHT STRUCTURES (immutable after finalization)
    //==========================================================================
    struct DenseLayer {
        int in_dim = 0;
        int out_dim = 0;
        std::vector<double> weights; // row-major [out_dim * in_dim]
        std::vector<double> bias;    // [out_dim]
        bool use_tanh = true;
    };

    struct EvaluationResult {
        SimTK::Vec3 force_in_target{0.0};
        SimTK::Vec3 moment_in_target{0.0};
        double mean_pressure = 0.0;
        double smooth_max_pressure = 0.0;
        double contact_area = 0.0;
    };
#endif

    //==========================================================================
    // CONSTRUCTORS
    //==========================================================================
    SmoothSurrogateArticularContactForce();
    SmoothSurrogateArticularContactForce(const std::string& name,
        const PhysicalFrame& targetFrame, const PhysicalFrame& castingFrame,
        const std::string& surrogateFile);

    //==========================================================================
    // OUTPUT GETTERS
    //==========================================================================
    SimTK::Vec3 getContactForce(const SimTK::State& s) const;
    SimTK::Vec3 getContactMoment(const SimTK::State& s) const;
    double getContactForceMagnitude(const SimTK::State& s) const;
    double getMeanPressure(const SimTK::State& s) const;
    double getSmoothMaxPressure(const SimTK::State& s) const;
    double getContactArea(const SimTK::State& s) const;

#ifndef SWIG
    // Pure math helper for unit testing
    EvaluationResult evaluateSurrogatePose(
        const SimTK::Vec<kNumInputs>& relPose) const;
#endif

    OpenSim::Array<std::string> getRecordLabels() const override;
    OpenSim::Array<double> getRecordValues(const SimTK::State& s) const override;

protected:
    void extendFinalizeFromProperties() override;
    void extendConnectToModel(Model& model) override;
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;
    void computeForce(const SimTK::State& s,
        SimTK::Vector_<SimTK::SpatialVec>& bodyForces,
        SimTK::Vector& generalizedForces) const override;

private:
    void constructProperties();
    void loadSurrogateFromFile(const std::string& filepath);
    std::string resolveSurrogatePath(const Model& model) const;
    const EvaluationResult& getCachedElasticResult(const SimTK::State& s) const;
    SimTK::SpatialVec getCachedDampedWrench(const SimTK::State& s) const;
    static double smoothPositive(double x, double width);

    std::array<double, kNumInputs> _xMean{};
    std::array<double, kNumInputs> _xStd{};
    std::array<double, kNumOutputs> _yMean{};
    std::array<double, kNumOutputs> _yStd{};
#ifndef SWIG
    std::vector<DenseLayer> _layers;
#endif
    bool _isLoaded = false;
};

#ifndef SWIG
OSIMJAM_API std::ostream& operator<<(std::ostream& os,
    const SmoothSurrogateArticularContactForce::EvaluationResult& res);
#endif

} // namespace OpenSim

#endif // OPENSIM_SMOOTH_SURROGATE_ARTICULAR_CONTACT_FORCE_H_
