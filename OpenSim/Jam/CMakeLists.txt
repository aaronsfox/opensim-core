file(GLOB INCLUDES *.h)
file(GLOB SOURCES *.cpp)

OpenSimAddLibrary(
    KIT Jam
    AUTHORS "OpenSim-JAM-Moco"
    LINKLIBS ${Simbody_LIBRARIES} osimSimulation
    INCLUDES ${INCLUDES}
    SOURCES ${SOURCES}
    )

if(BUILD_TESTING)
    add_subdirectory(Test)
endif()
