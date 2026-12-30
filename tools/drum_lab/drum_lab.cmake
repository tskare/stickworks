# drum_lab: the sound lab on the command line (DrumLab.cpp), and its checks. Zero JUCE. Included from the top
# CMakeLists.txt once drum_core exists.
set(DRUM_LAB_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(DRUM_LAB_SOURCES
    "${DRUM_LAB_DIR}/Compare.cpp"
    "${DRUM_LAB_DIR}/OfflineKit.cpp"  # dispatch_test compiles it too, to hold it to what the app plays
    "${DRUM_LAB_DIR}/Text.cpp")

add_executable(drum_lab "${DRUM_LAB_DIR}/DrumLab.cpp" ${DRUM_LAB_SOURCES} "${CMAKE_CURRENT_SOURCE_DIR}/src/KitPresets.cpp")
target_include_directories(drum_lab PRIVATE tests src)
target_link_libraries(drum_lab PRIVATE drum_core)
target_compile_options(drum_lab PRIVATE ${DRUM_WARNINGS})

# The checks of drum_lab and of DrumDataLoader. They run the program itself for its messages and exit codes, and read
# the committed Drum data.
add_executable(drum_lab_test tests/DrumLabTest.cpp ${DRUM_LAB_SOURCES} "${CMAKE_CURRENT_SOURCE_DIR}/src/KitPresets.cpp")
target_include_directories(drum_lab_test PRIVATE tests src "${DRUM_LAB_DIR}")
target_compile_definitions(drum_lab_test PRIVATE
    DRUM_LAB_PROGRAM="$<TARGET_FILE:drum_lab>"
    MODE_TABLES="${CMAKE_CURRENT_SOURCE_DIR}/assets/mode_tables")
target_link_libraries(drum_lab_test PRIVATE drum_core)
target_compile_options(drum_lab_test PRIVATE ${DRUM_WARNINGS})
add_dependencies(drum_lab_test drum_lab)
