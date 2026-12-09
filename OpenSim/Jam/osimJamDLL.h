#ifndef OPENSIM_OSIM_JAM_DLL_H_
#define OPENSIM_OSIM_JAM_DLL_H_

// UNIX PLATFORM
#ifndef _WIN32

#define OSIMJAM_API

// WINDOWS PLATFORM
#else

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#ifdef OSIMJAM_EXPORTS
#define OSIMJAM_API __declspec(dllexport)
#else
#define OSIMJAM_API __declspec(dllimport)
#endif

#endif // PLATFORM

#endif // OPENSIM_OSIM_JAM_DLL_H_
