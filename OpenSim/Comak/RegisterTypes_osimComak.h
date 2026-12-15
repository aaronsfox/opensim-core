#ifndef OPENSIM_REGISTER_TYPES_OSIM_COMAK_H_
#define OPENSIM_REGISTER_TYPES_OSIM_COMAK_H_

#include "osimComakDLL.h"

extern "C" {
    OSIMCOMAK_API void RegisterTypes_osimComak();
}

class osimComakInstantiator {
public:
    osimComakInstantiator();
private:
    void registerDllClasses();
};

#endif // OPENSIM_REGISTER_TYPES_OSIM_COMAK_H_
