%module(package="opensim", directors="1") jam
#pragma SWIG nowarn=822,451,503,516,325,401

%{
#define SWIG_FILE_WITH_INIT
#include <Bindings/OpenSimHeaders_common.h>
#include <Bindings/OpenSimHeaders_simulation.h>
#include <Bindings/OpenSimHeaders_jam.h>

using namespace OpenSim;
using namespace SimTK;
%}

%import "python_simulation.i"

%include <Bindings/jam.i>
