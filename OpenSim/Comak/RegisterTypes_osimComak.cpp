#include "RegisterTypes_osimComak.h"
#include "COMAKInverseKinematicsTool.h"
#include "COMAKSettings.h"
#include "COMAKSettingsSet.h"
#include "COMAKTool.h"
#include "ForsimTool.h"
#include "JointMechanicsSettings.h"
#include "JointMechanicsSettingsSet.h"
#include "JointMechanicsTool.h"

#include <OpenSim/Common/Logger.h>
#include <OpenSim/Common/Object.h>
#include <exception>

using namespace OpenSim;

static osimComakInstantiator instantiator;

OSIMCOMAK_API void RegisterTypes_osimComak() {
    try {
        Object::registerType(COMAKSecondaryCoordinate());
        Object::registerType(COMAKSecondaryCoordinateSet());
        Object::registerType(COMAKCostFunctionParameter());
        Object::registerType(COMAKCostFunctionParameterSet());
        Object::registerType(COMAKTool());
        Object::registerType(COMAKInverseKinematicsTool());
        Object::registerType(ForsimTool());
        Object::registerType(JointMechanicsFrameTransform());
        Object::registerType(JointMechanicsFrameTransformSet());
        Object::registerType(JointMechanicsTool());
    } catch (const std::exception& e) {
        log_error("Error registering OpenSim Comak types: {}", e.what());
    }
}

osimComakInstantiator::osimComakInstantiator() {
    registerDllClasses();
}

void osimComakInstantiator::registerDllClasses() {
    RegisterTypes_osimComak();
}
