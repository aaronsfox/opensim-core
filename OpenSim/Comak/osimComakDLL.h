#ifndef OPENSIM_OSIM_COMAK_DLL_H_
#define OPENSIM_OSIM_COMAK_DLL_H_
/* osimComak: COMAK tools ported from OpenSim-JAM
 * (https://github.com/opensim-jam-org/opensim-core, OpenSim/JAM, Apache-2.0,
 * author Colin Smith). */

// UNIX PLATFORM
#ifndef _WIN32

#define OSIMCOMAK_API

// WINDOWS PLATFORM
#else

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#ifdef OSIMCOMAK_EXPORTS
#define OSIMCOMAK_API __declspec(dllexport)
#else
#define OSIMCOMAK_API __declspec(dllimport)
#endif

#endif // PLATFORM

#endif // OPENSIM_OSIM_COMAK_DLL_H_
