# The hi-hat's Drum data: assets/mode_tables/hihat14/ (hihat.toml and the CSVs) -> hihat_data/*.cpp at build time.
# Editing any of them regenerates the data and relinks every host. Included from the top CMakeLists.txt; sets
# HIHAT_DATA_SOURCES (for drum_core) and HIHAT_HELD_OUT_SOURCE (for hihat_lab only).
add_executable(hihat_data_gen tools/hihat_data_gen/HiHatDataGen.cpp src/dsp/DrumDataLoader.cpp)
target_include_directories(hihat_data_gen PRIVATE src/dsp)
target_compile_options(hihat_data_gen PRIVATE ${DRUM_WARNINGS})

function(add_hihat_data hat closedTable functionName outputVariable)
    set(hatDir "${CMAKE_CURRENT_SOURCE_DIR}/assets/mode_tables/${hat}")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/hihat_data/${functionName}.cpp")
    add_custom_command(
        OUTPUT "${generated}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/hihat_data"
        COMMAND hihat_data_gen "${hatDir}" "${hatDir}/${closedTable}" ${functionName} "${generated}"
        DEPENDS hihat_data_gen "${hatDir}/hihat.toml" "${hatDir}/open_modes.csv" "${hatDir}/bottom_modes.csv"
                "${hatDir}/${closedTable}"
        COMMENT "Generating Drum data ${functionName}"
        VERBATIM)
    set(${outputVariable} "${generated}" PARENT_SCOPE)
endfunction()

add_hihat_data(hihat14 closed_modes.csv hihat14 HIHAT_DATA_SOURCES)
# The same hat with its closed table fitted on the soft Velocity layer instead, which scores DualTable on a hard layer
# that its table hasn't seen.
add_hihat_data(hihat14 closed_modes_vl1.csv hihat14HeldOut HIHAT_HELD_OUT_SOURCE)
