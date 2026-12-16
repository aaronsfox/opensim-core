#include "RegisterTypes_osimJam.h"
#include "Smith2018ArticularContactForce.h"
#include "Smith2018SmoothArticularContactForce.h"
#include "Smith2018ContactMesh.h"
#include "SmoothBlankevoort1991Ligament.h"
#include "SmoothSurrogateArticularContactForce.h"

#include <OpenSim/Common/Logger.h>
#include <OpenSim/Common/Object.h>
#include <exception>

using namespace OpenSim;

static osimJamInstantiator instantiator;

OSIMJAM_API void RegisterTypes_osimJam() {
    try {
        Object::registerType(Smith2018ContactMesh());
        Object::registerType(Smith2018ArticularContactForce());
        Object::registerType(Smith2018SmoothArticularContactForce());
        Object::registerType(SmoothBlankevoort1991Ligament());
        Object::registerType(SmoothSurrogateArticularContactForce());
    } catch (const std::exception& e) {
        log_error("Error registering OpenSim Jam types: {}", e.what());
    }
}

osimJamInstantiator::osimJamInstantiator() {
    registerDllClasses();
}

void osimJamInstantiator::registerDllClasses() {
    RegisterTypes_osimJam();
}
