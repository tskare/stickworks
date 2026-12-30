# The unified drum shell Model (drum-kit ticket 06) and its Drum data: shell_data_gen, a host tool, turns the Mode tables in
# assets/mode_tables/shell_*/ into shell_data.cpp at build time. Included by CMakeLists.txt once drum_core exists.
add_executable(shell_data_gen tools/shell_data_gen/ShellDataGen.cpp src/dsp/DrumDataLoader.cpp)
target_include_directories(shell_data_gen PRIVATE src/dsp)
target_compile_options(shell_data_gen PRIVATE ${DRUM_WARNINGS})

set(SHELL_TABLES "${CMAKE_CURRENT_SOURCE_DIR}/assets/mode_tables")
set(SHELL_DATA_CPP "${CMAKE_CURRENT_BINARY_DIR}/shell_data.cpp")
file(GLOB shellInputs CONFIGURE_DEPENDS "${SHELL_TABLES}/shell_*/*.csv")
add_custom_command(
    OUTPUT "${SHELL_DATA_CPP}"
    COMMAND shell_data_gen "${SHELL_TABLES}" "${SHELL_DATA_CPP}"
    DEPENDS shell_data_gen ${shellInputs}
    COMMENT "Generating the shells' Drum data"
    VERBATIM)
target_sources(drum_core PRIVATE src/dsp/models/UnifiedShellModel.cpp "${SHELL_DATA_CPP}")
