#ifndef OPENSIM_REGISTER_TYPES_OSIM_JAM_H_
#define OPENSIM_REGISTER_TYPES_OSIM_JAM_H_

#include "osimJamDLL.h"

extern "C" {
    OSIMJAM_API void RegisterTypes_osimJam();
}

class osimJamInstantiator {
public:
    osimJamInstantiator();
private:
    void registerDllClasses();
};

#endif // OPENSIM_REGISTER_TYPES_OSIM_JAM_H_
