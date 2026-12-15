# osimComak: COMAK tools ported from OpenSim-JAM
# (opensim-jam-org/opensim-core, OpenSim/JAM; Apache-2.0, Colin Smith).
# Separate from osimJam because these tools need osimTools, and osimTools
# already links osimJam (folding them into osimJam would create a cycle).
# JointMechanicsTool is not ported yet: it needs HDF5 and the VTP adapter.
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
