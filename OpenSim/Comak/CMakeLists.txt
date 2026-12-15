# osimComak: COMAK tools ported from OpenSim-JAM
# (opensim-jam-org/opensim-core, OpenSim/JAM; Apache-2.0, Colin Smith).
# Separate from osimJam because these tools need osimTools, and osimTools
# already links osimJam (folding them into osimJam would create a cycle).
# JointMechanicsTool writes .sto tables and .vtp files; its upstream HDF5
# output is not built (no HDF5 dependency).
file(GLOB INCLUDES *.h)
file(GLOB SOURCES *.cpp)

OpenSimAddLibrary(
    KIT Comak
    AUTHORS "Colin_Smith"
    LINKLIBS ${Simbody_LIBRARIES} osimTools osimJam
    INCLUDES ${INCLUDES}
    SOURCES ${SOURCES}
    )

if(BUILD_TESTING)
    add_subdirectory(Test)
endif()
