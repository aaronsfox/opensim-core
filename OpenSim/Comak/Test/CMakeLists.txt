# testComakWalking reproduces the OpenSim-JAM walking example. Its data come
# from opensim-jam-org/jam-resources via JAM_RESOURCES_DIR; without it only the
# settings round-trip part runs.
file(GLOB TEST_PROGS "test*.cpp")
OpenSimAddTests(
    TESTPROGRAMS ${TEST_PROGS}
    LINKLIBS osimComak osimJam osimTools
    )
