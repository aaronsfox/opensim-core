#include "SmoothSurrogateArticularContactForce.h"

#include <OpenSim/Common/Exception.h>
#include <OpenSim/Simulation/Model/Model.h>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>

using namespace OpenSim;

namespace {

std::vector<double> parseJsonNumberArray(
    const std::string& content, const std::string& key) {
    const std::string token = "\"" + key + "\"";
    auto pos = content.find(token);
    OPENSIM_THROW_IF(pos == std::string::npos, Exception,
        "Missing key '" + key + "' in surrogate JSON file.");
    auto lb = content.find('[', pos);
    auto rb = content.find(']', lb);
    OPENSIM_THROW_IF(lb == std::string::npos || rb == std::string::npos,
        Exception, "Malformed array for key '" + key + "'.");

    std::vector<double> values;
    std::stringstream ss(content.substr(lb + 1, rb - lb - 1));
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            values.push_back(std::stod(item));
        }
    }
    return values;
}

int parseJsonInt(const std::string& content, const std::string& key) {
    const std::string token = "\"" + key + "\"";
    auto pos = content.find(token);
    OPENSIM_THROW_IF(pos == std::string::npos, Exception,
        "Missing integer key '" + key + "' in surrogate JSON file.");
    auto colon = content.find(':', pos);
    return std::stoi(content.substr(colon + 1));
}

} // namespace

//==============================================================================
// CONSTRUCTORS
//==============================================================================
SmoothSurrogateArticularContactForce::SmoothSurrogateArticularContactForce() {
    constructProperties();
}

SmoothSurrogateArticularContactForce::SmoothSurrogateArticularContactForce(
    const std::string& name, const PhysicalFrame& targetFrame,
    const PhysicalFrame& castingFrame, const std::string& surrogateFile)
    : SmoothSurrogateArticularContactForce() {
    setName(name);
    connectSocket_target_frame(targetFrame);
    connectSocket_casting_frame(castingFrame);
    set_surrogate_file(surrogateFile);
}

void SmoothSurrogateArticularContactForce::constructProperties() {
    constructProperty_surrogate_file("");
    constructProperty_damping_coefficient(0.05);
    constructProperty_pressure_smoothing_width(1.0e4);
    constructProperty_force_scale(1.0);
}

//==============================================================================
// LIFECYCLE & WEIGHT LOADING
//==============================================================================
void SmoothSurrogateArticularContactForce::extendFinalizeFromProperties() {
    Super::extendFinalizeFromProperties();

    OPENSIM_THROW_IF_FRMOBJ(get_damping_coefficient() < 0.0,
        InvalidPropertyValue, getProperty_damping_coefficient().getName(),
        "damping_coefficient must be non-negative.");
    OPENSIM_THROW_IF_FRMOBJ(get_pressure_smoothing_width() <= 0.0,
        InvalidPropertyValue, getProperty_pressure_smoothing_width().getName(),
        "pressure_smoothing_width must be strictly positive.");

    // Weights are loaded in extendConnectToModel(), where the model file's
    // directory is known and relative surrogate_file paths can be resolved.
    _isLoaded = false;
    _layers.clear();
}

void SmoothSurrogateArticularContactForce::extendConnectToModel(Model& model) {
    Super::extendConnectToModel(model);
    if (get_surrogate_file().empty()) {
        _isLoaded = false;
        _layers.clear();
        return;
    }
    loadSurrogateFromFile(resolveSurrogatePath(model));
}

std::string SmoothSurrogateArticularContactForce::resolveSurrogatePath(
    const Model& model) const {
    namespace fs = std::filesystem;
    const fs::path file(get_surrogate_file());
    if (file.is_absolute()) {
        return file.string();
    }
    // Relative paths: model file directory first (like mesh geometry), then
    // the current working directory.
    const std::string& modelFile = model.getInputFileName();
    if (!modelFile.empty() && modelFile != "Unassigned") {
        const fs::path candidate = fs::path(modelFile).parent_path() / file;
        if (fs::exists(candidate)) {
            return candidate.string();
        }
    }
    return file.string();
}

void SmoothSurrogateArticularContactForce::loadSurrogateFromFile(
    const std::string& filepath) {
    std::ifstream ifs(filepath);
    OPENSIM_THROW_IF_FRMOBJ(!ifs.is_open(), Exception,
        "Unable to open surrogate_file: " + filepath);

    std::stringstream buffer;
    buffer << ifs.rdbuf();
    const std::string json = buffer.str();

    auto xMean = parseJsonNumberArray(json, "x_mean");
    auto xStd = parseJsonNumberArray(json, "x_std");
    auto yMean = parseJsonNumberArray(json, "y_mean");
    auto yStd = parseJsonNumberArray(json, "y_std");

    OPENSIM_THROW_IF_FRMOBJ(
        xMean.size() != kNumInputs || xStd.size() != kNumInputs, Exception,
        "Surrogate x_mean/x_std must have length 6.");
    OPENSIM_THROW_IF_FRMOBJ(
        yMean.size() != kNumOutputs || yStd.size() != kNumOutputs, Exception,
        "Surrogate y_mean/y_std must have length 9.");

    for (int i = 0; i < kNumInputs; ++i) {
        OPENSIM_THROW_IF_FRMOBJ(xStd[i] <= 0.0, Exception,
            "Surrogate x_std entries must be strictly positive.");
        _xMean[i] = xMean[i];
        _xStd[i] = xStd[i];
    }
    for (int i = 0; i < kNumOutputs; ++i) {
        _yMean[i] = yMean[i];
        _yStd[i] = yStd[i];
    }

    const int numLayers = parseJsonInt(json, "num_layers");
    _layers.clear();
    _layers.reserve(numLayers);

    for (int l = 0; l < numLayers; ++l) {
        const std::string prefix = "layer_" + std::to_string(l) + "_";
        DenseLayer layer;
        layer.in_dim = parseJsonInt(json, prefix + "in");
        layer.out_dim = parseJsonInt(json, prefix + "out");
        layer.use_tanh = (parseJsonInt(json, prefix + "tanh") != 0);
        layer.weights = parseJsonNumberArray(json, prefix + "W");
        layer.bias = parseJsonNumberArray(json, prefix + "b");

        OPENSIM_THROW_IF_FRMOBJ(
            layer.in_dim > kMaxLayerWidth || layer.out_dim > kMaxLayerWidth,
            Exception, "Surrogate layer width exceeds kMaxLayerWidth (128).");
        OPENSIM_THROW_IF_FRMOBJ(
            static_cast<int>(layer.weights.size()) !=
                layer.in_dim * layer.out_dim,
            Exception, "Weight matrix size mismatch in layer " +
                std::to_string(l));
        OPENSIM_THROW_IF_FRMOBJ(
            static_cast<int>(layer.bias.size()) != layer.out_dim, Exception,
            "Bias vector size mismatch in layer " + std::to_string(l));

        _layers.push_back(std::move(layer));
    }

    // Layer chaining: 6 inputs -> ... -> 9 outputs, each layer consuming the
    // previous layer's outputs. Otherwise the forward pass would read stale
    // buffer entries.
    OPENSIM_THROW_IF_FRMOBJ(_layers.empty(), Exception,
        "Surrogate JSON must define at least one layer.");
    OPENSIM_THROW_IF_FRMOBJ(_layers.front().in_dim != kNumInputs, Exception,
        "First surrogate layer must have " + std::to_string(kNumInputs) +
            " inputs, got " + std::to_string(_layers.front().in_dim) + ".");
    OPENSIM_THROW_IF_FRMOBJ(_layers.back().out_dim != kNumOutputs, Exception,
        "Last surrogate layer must have " + std::to_string(kNumOutputs) +
            " outputs, got " + std::to_string(_layers.back().out_dim) + ".");
    for (size_t l = 1; l < _layers.size(); ++l) {
        OPENSIM_THROW_IF_FRMOBJ(
            _layers[l].in_dim != _layers[l - 1].out_dim, Exception,
            "Surrogate layer " + std::to_string(l) + " has in_dim " +
                std::to_string(_layers[l].in_dim) +
                " but the previous layer outputs " +
                std::to_string(_layers[l - 1].out_dim) + ".");
    }
    _isLoaded = true;
}

void SmoothSurrogateArticularContactForce::extendAddToSystem(
    SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);
    addCacheVariable<EvaluationResult>(
        "elastic_result", EvaluationResult{}, SimTK::Stage::Position);
    addCacheVariable<SimTK::SpatialVec>(
        "damped_wrench", SimTK::SpatialVec(SimTK::Vec3(0), SimTK::Vec3(0)),
        SimTK::Stage::Velocity);
}

//==============================================================================
// SMOOTHING & FORWARD PASS (zero heap allocation, const / thread-safe)
//==============================================================================
double SmoothSurrogateArticularContactForce::smoothPositive(
    double x, double width) {
    const double z = x / width;
    if (z > 30.0) return x;
    if (z < -30.0) return width * std::exp(z);
    return width * std::log1p(std::exp(z));
}

SmoothSurrogateArticularContactForce::EvaluationResult
SmoothSurrogateArticularContactForce::evaluateSurrogatePose(
    const SimTK::Vec<kNumInputs>& relPose) const {
    EvaluationResult res;
    if (!_isLoaded || _layers.empty()) {
        return res;
    }

    std::array<double, kMaxLayerWidth> bufA{};
    std::array<double, kMaxLayerWidth> bufB{};

    for (int i = 0; i < kNumInputs; ++i) {
        bufA[i] = (relPose[i] - _xMean[i]) / _xStd[i];
    }

    double* inPtr = bufA.data();
    double* outPtr = bufB.data();

    for (const auto& layer : _layers) {
        for (int r = 0; r < layer.out_dim; ++r) {
            double acc = layer.bias[r];
            const double* wRow = &layer.weights[r * layer.in_dim];
            for (int c = 0; c < layer.in_dim; ++c) {
                acc += wRow[c] * inPtr[c];
            }
            outPtr[r] = layer.use_tanh ? std::tanh(acc) : acc;
        }
        std::swap(inPtr, outPtr);
    }

    std::array<double, kNumOutputs> y{};
    for (int i = 0; i < kNumOutputs; ++i) {
        y[i] = inPtr[i] * _yStd[i] + _yMean[i];
    }

    const double scale = get_force_scale();
    res.force_in_target = scale * SimTK::Vec3(y[0], y[1], y[2]);
    res.moment_in_target = scale * SimTK::Vec3(y[3], y[4], y[5]);

    const double pW = get_pressure_smoothing_width();
    res.mean_pressure = smoothPositive(y[6], pW);
    res.smooth_max_pressure = smoothPositive(y[7], pW);
    res.contact_area = smoothPositive(y[8], 1.0e-7);

    return res;
}

const SmoothSurrogateArticularContactForce::EvaluationResult&
SmoothSurrogateArticularContactForce::getCachedElasticResult(
    const SimTK::State& s) const {
    if (!isCacheVariableValid(s, "elastic_result")) {
        const auto& target = getConnectee<PhysicalFrame>("target_frame");
        const auto& casting = getConnectee<PhysicalFrame>("casting_frame");

        const SimTK::Transform X_TC = casting.findTransformBetween(s, target);
        const SimTK::Vec3& p = X_TC.p();
        const SimTK::Vec3 q = X_TC.R().convertRotationToBodyFixedXYZ();

        SimTK::Vec<kNumInputs> relPose;
        relPose[0] = p[0];
        relPose[1] = p[1];
        relPose[2] = p[2];
        relPose[3] = q[0];
        relPose[4] = q[1];
        relPose[5] = q[2];

        setCacheVariableValue<EvaluationResult>(
            s, "elastic_result", evaluateSurrogatePose(relPose));
    }
    return getCacheVariableValue<EvaluationResult>(s, "elastic_result");
}

SimTK::SpatialVec SmoothSurrogateArticularContactForce::getCachedDampedWrench(
    const SimTK::State& s) const {
    if (!isCacheVariableValid(s, "damped_wrench")) {
        const auto& res = getCachedElasticResult(s);
        const double c = get_damping_coefficient();

        SimTK::Vec3 F_T = res.force_in_target;
        SimTK::Vec3 M_T = res.moment_in_target;

        if (c > 0.0) {
            const auto& target = getConnectee<PhysicalFrame>("target_frame");
            const auto& casting = getConnectee<PhysicalFrame>("casting_frame");

            const SimTK::Transform& X_GT = target.getTransformInGround(s);
            const SimTK::Transform& X_GC = casting.getTransformInGround(s);
            const SimTK::SpatialVec& V_GT = target.getVelocityInGround(s);
            const SimTK::SpatialVec& V_GC = casting.getVelocityInGround(s);

            // Frame-indifferent relative linear velocity of casting origin
            // with respect to target frame (zero under rigid-body rotation).
            const SimTK::Vec3 v_rel_G =
                V_GC[1] - (V_GT[1] + SimTK::cross(V_GT[0], X_GC.p() - X_GT.p()));
            const SimTK::Vec3 v_T = X_GT.R().transpose() * v_rel_G;

            // F_T acts on the target and points away from the casting body,
            // so vProj > 0 means the casting body is approaching the target
            // (penetration rate > 0). Hunt-Crossley-style: force grows while
            // approaching and shrinks while separating.
            constexpr double eps = 1.0;
            const double fNorm = std::sqrt(F_T.normSqr() + eps * eps);
            const double vProj = SimTK::dot(v_T, F_T) / fNorm;
            const double dampFactor = smoothPositive(1.0 + c * vProj, 0.05);

            F_T *= dampFactor;
            M_T *= dampFactor;
        }

        setCacheVariableValue<SimTK::SpatialVec>(
            s, "damped_wrench", SimTK::SpatialVec(M_T, F_T));
    }
    return getCacheVariableValue<SimTK::SpatialVec>(s, "damped_wrench");
}

//==============================================================================
// OUTPUT GETTERS
//==============================================================================
SimTK::Vec3 SmoothSurrogateArticularContactForce::getContactForce(
    const SimTK::State& s) const {
    return getCachedDampedWrench(s)[1];
}

SimTK::Vec3 SmoothSurrogateArticularContactForce::getContactMoment(
    const SimTK::State& s) const {
    return getCachedDampedWrench(s)[0];
}

double SmoothSurrogateArticularContactForce::getContactForceMagnitude(
    const SimTK::State& s) const {
    const SimTK::Vec3 F = getContactForce(s);
    return std::sqrt(F.normSqr() + 1.0e-6);
}

double SmoothSurrogateArticularContactForce::getMeanPressure(
    const SimTK::State& s) const {
    return getCachedElasticResult(s).mean_pressure;
}

double SmoothSurrogateArticularContactForce::getSmoothMaxPressure(
    const SimTK::State& s) const {
    return getCachedElasticResult(s).smooth_max_pressure;
}

double SmoothSurrogateArticularContactForce::getContactArea(
    const SimTK::State& s) const {
    return getCachedElasticResult(s).contact_area;
}

//==============================================================================
// COMPUTE FORCE
//==============================================================================
void SmoothSurrogateArticularContactForce::computeForce(const SimTK::State& s,
    SimTK::Vector_<SimTK::SpatialVec>& bodyForces,
    SimTK::Vector& /*generalizedForces*/) const {
    if (!_isLoaded) {
        return;
    }

    const auto& target = getConnectee<PhysicalFrame>("target_frame");
    const auto& casting = getConnectee<PhysicalFrame>("casting_frame");

    const SimTK::SpatialVec wrench_T = getCachedDampedWrench(s);
    const SimTK::Transform& X_GT = target.getTransformInGround(s);

    const SimTK::Vec3 F_G = X_GT.R() * wrench_T[1];
    const SimTK::Vec3 M_G = X_GT.R() * wrench_T[0];

    applyForceToPoint(s, target, SimTK::Vec3(0), F_G, bodyForces);
    applyTorque(s, target, M_G, bodyForces);

    const SimTK::Vec3 p_targetOrigin_in_C =
        target.findStationLocationInAnotherFrame(s, SimTK::Vec3(0), casting);

    applyForceToPoint(s, casting, p_targetOrigin_in_C, -F_G, bodyForces);
    applyTorque(s, casting, -M_G, bodyForces);
}

//==============================================================================
// REPORTING
//==============================================================================
OpenSim::Array<std::string>
SmoothSurrogateArticularContactForce::getRecordLabels() const {
    OpenSim::Array<std::string> labels("", 6);
    labels[0] = getName() + ".force_x";
    labels[1] = getName() + ".force_y";
    labels[2] = getName() + ".force_z";
    labels[3] = getName() + ".mean_pressure";
    labels[4] = getName() + ".smooth_max_pressure";
    labels[5] = getName() + ".contact_area";
    return labels;
}

OpenSim::Array<double> SmoothSurrogateArticularContactForce::getRecordValues(
    const SimTK::State& s) const {
    const SimTK::Vec3 F = getContactForce(s);
    OpenSim::Array<double> values(0.0, 6);
    values[0] = F[0];
    values[1] = F[1];
    values[2] = F[2];
    values[3] = getMeanPressure(s);
    values[4] = getSmoothMaxPressure(s);
    values[5] = getContactArea(s);
    return values;
}

namespace OpenSim {

std::ostream& operator<<(std::ostream& os,
    const SmoothSurrogateArticularContactForce::EvaluationResult& res) {
    os << "EvaluationResult(F=" << res.force_in_target
       << ", M=" << res.moment_in_target
       << ", mean_p=" << res.mean_pressure
       << ", smooth_max_p=" << res.smooth_max_pressure
       << ", area=" << res.contact_area << ")";
    return os;
}

} // namespace OpenSim
