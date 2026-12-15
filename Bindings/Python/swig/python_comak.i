%module(package="opensim", directors="1") comak
#pragma SWIG nowarn=822,451,503,516,325
#pragma SWIG nowarn=401

%{
#define SWIG_FILE_WITH_INIT
#include <Bindings/OpenSimHeaders_common.h>
#include <Bindings/OpenSimHeaders_simulation.h>
#include <Bindings/OpenSimHeaders_actuators.h>
#include <Bindings/OpenSimHeaders_analyses.h>
#include <Bindings/OpenSimHeaders_tools.h>
#include <Bindings/OpenSimHeaders_jam.h>
#include <Bindings/OpenSimHeaders_comak.h>

using namespace OpenSim;
using namespace SimTK;
%}

%include "python_preliminaries.i"

// Tell SWIG about the modules we depend on.
%import "python_tools.i"
%import "python_jam.i"

// Relay exceptions to the target language.
%include "exception.i"
// Delete any previous exception handlers.
%exception;
%exception {
    try {
        $action
    } catch (const std::exception& e) {
        std::string str("std::exception in '$fulldecl': ");
        std::string what(e.what());
        SWIG_exception_fail(SWIG_RuntimeError, (str + what).c_str());
    }
}

%include <Bindings/comak.i>
