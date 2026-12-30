cmake_minimum_required(VERSION 3.22)

# macOS 14+, Apple Silicon, classic Metal (PROJECT_SPEC.md §2, §3 rule 6). Both must be set before project().
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture")

project(stickworks VERSION 0.0.1 LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/CPM.cmake)

# No target sets -ffast-math: the CPU sanitizer and render_test's NaN/Inf checks rely on std::isfinite
# (spec §3 rule 4). Shaders get the Metal compiler's default fast math.
set(DRUM_WARNINGS -Wall -Wextra -Wshadow)

# ---------------------------------------------------------------------------------------------------------------
# Shaders: .metal -> .air -> drum_shaders.metallib -> embedded_metallib.cpp, all at build time (spec §2).
# Editing a .metal file rebuilds the metallib, regenerates the embedded bytes and relinks every host.
# ---------------------------------------------------------------------------------------------------------------
set(DRUM_SHADER_SOURCES
    src/metal/shaders/SineModel.metal
    src/metal/shaders/KeepBusy.metal
    src/metal/shaders/ModalCymbalModel.metal)
# Headers the shaders include: a change to one rebuilds every shader.
set(DRUM_SHADER_HEADERS
    src/metal/shaders/ModalCymbalShared.h)
list(TRANSFORM DRUM_SHADER_HEADERS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

set(DRUM_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(DRUM_AIR_FILES "")
foreach(shader IN LISTS DRUM_SHADER_SOURCES)
    get_filename_component(shaderName "${shader}" NAME_WE)
    set(air "${DRUM_SHADER_DIR}/${shaderName}.air")
    add_custom_command(
        OUTPUT "${air}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${DRUM_SHADER_DIR}"
        # MSL 3.1 is the macOS 14 language version; the min-version flag keeps the AIR loadable on macOS 14.
        COMMAND xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}
                -Wall -Werror -c "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" -o "${air}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" ${DRUM_SHADER_HEADERS}
        COMMENT "Compiling Metal shader ${shader}"
        VERBATIM)
    list(APPEND DRUM_AIR_FILES "${air}")
endforeach()

set(DRUM_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/drum_shaders.metallib")
add_custom_command(
    OUTPUT "${DRUM_METALLIB}"
    COMMAND xcrun -sdk macosx metallib ${DRUM_AIR_FILES} -o "${DRUM_METALLIB}"
    DEPENDS ${DRUM_AIR_FILES}
    COMMENT "Linking drum_shaders.metallib"
    VERBATIM)

set(DRUM_EMBEDDED_METALLIB_CPP "${CMAKE_CURRENT_BINARY_DIR}/embedded_metallib.cpp")
add_custom_command(
    OUTPUT "${DRUM_EMBEDDED_METALLIB_CPP}"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${DRUM_METALLIB} -DOUTPUT=${DRUM_EMBEDDED_METALLIB_CPP}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
    DEPENDS "${DRUM_METALLIB}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
    COMMENT "Embedding drum_shaders.metallib"
    VERBATIM)

# ---------------------------------------------------------------------------------------------------------------
# Drum data: assets/mode_tables/<drum>/ (drum.toml and the CSVs) -> drum_data_<drum>.cpp at build time (spec Phase 1,
# "Mode Data"). drum_data_gen is a host tool that shares src/dsp/Excitation.h with the Models, so the level it
# scales the tables to is the level they render at. Editing any of those files regenerates the tables and relinks
# every host.
# ---------------------------------------------------------------------------------------------------------------
add_executable(drum_data_gen tools/drum_data_gen/DrumDataGen.cpp src/dsp/DrumDataLoader.cpp)
target_include_directories(drum_data_gen PRIVATE src/dsp)
target_compile_options(drum_data_gen PRIVATE ${DRUM_WARNINGS})

set(DRUM_DATA_DRUMS crash_cc0 crash_dark_cc0 ride20 flat_ride_cc0)
set(DRUM_DATA_SOURCES "")
foreach(drumName IN LISTS DRUM_DATA_DRUMS)
    set(drumDir "${CMAKE_CURRENT_SOURCE_DIR}/assets/mode_tables/${drumName}")
    file(GLOB drumInputs CONFIGURE_DEPENDS "${drumDir}/drum.toml" "${drumDir}/*.csv")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/drum_data/drum_data_${drumName}.cpp")
    add_custom_command(
        OUTPUT "${generated}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/drum_data"
        COMMAND drum_data_gen "${drumDir}" "${generated}"
        DEPENDS drum_data_gen ${drumInputs}
        COMMENT "Generating Drum data ${drumName}"
        VERBATIM)
    list(APPEND DRUM_DATA_SOURCES "${generated}")
endforeach()

include(tools/hihat_data_gen/hihat_data.cmake)  # the hi-hat's Drum data, into HIHAT_DATA_SOURCES

# ---------------------------------------------------------------------------------------------------------------
# drum_core: zero-JUCE static library (Models, registry, Metal bridge, embedded shaders, Drum data).
# Hosts see only src/dsp (DrumModel.h, ModelRegistry.h); src/metal stays private so no host can include
# MetalBridge.h or any Metal type.
# ---------------------------------------------------------------------------------------------------------------
add_library(drum_core STATIC
    src/dsp/ModelRegistry.mm
    src/dsp/models/SineModel.mm
    src/dsp/MidiLoopPlayer.cpp
    src/dsp/models/Fdtd2dModel.cpp
    src/dsp/models/Dwm2dModel.cpp
    src/dsp/models/ParametricModalModel.cpp
    src/dsp/ModalBank.cpp
    src/dsp/ModalCymbal.cpp
    src/dsp/KitMixer.cpp
    src/dsp/DrumDataLoader.cpp
    src/dsp/KitMixBus.cpp
    src/dsp/KitRenderer.mm
    src/dsp/models/ModalCymbalCpuModel.cpp
    src/dsp/models/ModalCymbalSavModel.cpp
    src/dsp/models/ModalCymbalModel.mm
    src/dsp/models/CowbellModel.cpp
    src/dsp/models/Wg1dPercModel.cpp
    src/dsp/models/HiHatModel.cpp
    src/metal/MetalBridge.mm
    src/metal/GpuBatch.mm
    ${DRUM_EMBEDDED_METALLIB_CPP}
    ${HIHAT_DATA_SOURCES}
    ${DRUM_DATA_SOURCES})
target_include_directories(drum_core
    PUBLIC src/dsp
    PRIVATE src/metal)
target_compile_options(drum_core PRIVATE
    ${DRUM_WARNINGS}
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(drum_core PUBLIC
    "-framework Metal"
    "-framework Foundation")
if(APPLE)
    target_link_libraries(drum_core PUBLIC "-framework Accelerate")  # ModalBank.cpp: vForce
endif()
include(cmake/Shells.cmake)  # the shell Model and its Drum data
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/InternalDrums.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/InternalDrums.cmake")
endif()

# ---------------------------------------------------------------------------------------------------------------
# Zero-JUCE CLI tools
# ---------------------------------------------------------------------------------------------------------------
# A Model's own checks add one file here and one line in tests/checks/ModelChecks.inc, which has the recipe.
add_executable(render_test
    tests/RenderTest.cpp
    tests/checks/InterfaceChecks.cpp
    tests/checks/SineChecks.cpp
    tests/checks/AltPhysicsChecks.cpp
    # Shells
    tests/checks/ShellChecks.cpp
    # Hi-hats
    tests/checks/HiHatChecks.cpp
    # Cymbals
    tests/checks/ModalCymbalChecks.cpp
    tests/checks/ModalCymbalSavChecks.cpp
    tests/checks/CymbalSpotChecks.cpp
    # Aux percussion
    tests/checks/AuxPercussionChecks.cpp
    )
target_include_directories(render_test PRIVATE tests)
target_link_libraries(render_test PRIVATE drum_core)
target_compile_options(render_test PRIVATE ${DRUM_WARNINGS})

add_executable(bench tests/Bench.cpp)
target_link_libraries(bench PRIVATE drum_core)
target_compile_options(bench PRIVATE ${DRUM_WARNINGS})

# ModalBank's checks and, with --bench, its timings.
add_executable(modal_bank_test tests/ModalBankTest.cpp)
target_link_libraries(modal_bank_test PRIVATE drum_core)
target_compile_options(modal_bank_test PRIVATE ${DRUM_WARNINGS})

# The loop player's checks, and its patterns printed as grids.
add_executable(midi_loop_player_test tests/MidiLoopPlayerTest.cpp)
target_link_libraries(midi_loop_player_test PRIVATE drum_core)
target_compile_options(midi_loop_player_test PRIVATE ${DRUM_WARNINGS})

# The kit's mix bus and the snare's bleed: checks, timings (--bench) and the same loop dry, wet and in parts (--wav).
add_executable(kit_mix_bus_test tests/KitMixBusTest.cpp)
target_include_directories(kit_mix_bus_test PRIVATE tests)
target_link_libraries(kit_mix_bus_test PRIVATE drum_core)
target_compile_options(kit_mix_bus_test PRIVATE ${DRUM_WARNINGS})
# The kit's GPU Models in one command buffer per block, against each Model's own render().
add_executable(kit_render_test tests/KitRenderTest.cpp)
target_link_libraries(kit_render_test PRIVATE drum_core)
target_compile_options(kit_render_test PRIVATE ${DRUM_WARNINGS})

include(tools/hihat_lab/hihat_lab.cmake)
include(tools/drum_lab/drum_lab.cmake)  # drum_lab and drum_lab_test

# ---------------------------------------------------------------------------------------------------------------
# JUCE Standalone (the only target that sees JUCE), and the plug-ins if they are asked for.
# ---------------------------------------------------------------------------------------------------------------
CPMAddPackage(
    NAME JUCE
    GITHUB_REPOSITORY juce-framework/JUCE
    GIT_TAG 9.0.6
    OPTIONS "JUCE_BUILD_EXTRAS OFF" "JUCE_BUILD_EXAMPLES OFF")

# -DSTICKWORKS_BUILD_PLUGINS=ON builds the AU and the VST3 as well, into the build directory only: nothing is installed.
option(STICKWORKS_BUILD_PLUGINS "Also build AU and VST3 plugin targets" OFF)
set(STICKWORKS_FORMATS Standalone)
if(STICKWORKS_BUILD_PLUGINS)
    list(APPEND STICKWORKS_FORMATS AU VST3)
endif()

juce_add_plugin(Stickworks
    COMPANY_NAME "Stickworks"
    PLUGIN_MANUFACTURER_CODE Stkw
    PLUGIN_CODE Stw0
    BUNDLE_ID local.stickworks.Stickworks
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_MIDI_INPUT FALSE
    MICROPHONE_PERMISSION_ENABLED FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    FORMATS ${STICKWORKS_FORMATS}
    PRODUCT_NAME "Stickworks")

set(DRUM_EMBEDDED_BIBLIOGRAPHY_CPP "${CMAKE_CURRENT_BINARY_DIR}/embedded_bibliography.cpp")
add_custom_command(
    OUTPUT "${DRUM_EMBEDDED_BIBLIOGRAPHY_CPP}"
    COMMAND ${CMAKE_COMMAND}
            "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/docs/BIBLIOGRAPHY.md"
            "-DOUTPUT=${DRUM_EMBEDDED_BIBLIOGRAPHY_CPP}"
            -DSYMBOL=kBibliographyMarkdown
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/docs/BIBLIOGRAPHY.md"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake"
    COMMENT "Embedding docs/BIBLIOGRAPHY.md"
    VERBATIM)

target_sources(Stickworks PRIVATE
    src/BlockDispatcher.cpp
    src/DrumDataReload.cpp
    src/PluginProcessor.cpp
    src/PluginEditor.cpp
    src/KitFile.cpp
    src/KitPresets.cpp
    src/PluginProcessorKits.cpp
    "${DRUM_EMBEDDED_BIBLIOGRAPHY_CPP}"
    src/ui/BibliographyOverlay.cpp
    src/ui/DrumPropertiesPopover.cpp
    src/ui/HeaderBar.cpp
    src/ui/KitFileStrip.cpp
    src/ui/MasterMeter.cpp
    src/ui/MidiFileLoop.cpp
    src/ui/MixBusStrip.cpp
    src/ui/ModelMenu.cpp
    src/ui/ModifierControl.cpp
    src/ui/PadStrip.cpp
    src/ui/SlotInspectorPanel.cpp
    src/ui/SlotSelectorPanel.cpp
    src/ui/StatusLine.cpp
    src/ui/TransportBar.cpp
    src/ui/Widgets.cpp)
# Where "Reload TOML" finds the Drum data to read again: a developer's convenience, which the app runs without. The
# environment variable of the same name overrides it.
set(STICKWORKS_ASSETS_DIR "${CMAKE_SOURCE_DIR}/assets" CACHE PATH "The assets folder that the app's Reload TOML reads")
set_source_files_properties(src/DrumDataReload.cpp PROPERTIES
    COMPILE_DEFINITIONS "STICKWORKS_ASSETS_DIR=\"${STICKWORKS_ASSETS_DIR}\"")
target_include_directories(Stickworks PRIVATE src)  # src/ui includes the processor's headers from here
target_compile_definitions(Stickworks PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(Stickworks
    PRIVATE
        drum_core
        juce::juce_audio_utils
        juce::juce_audio_processors
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)

# dispatch_test: drives the Standalone's own processor and block dispatcher without an audio device or a window. It
# links the app's shared code, so it needs JUCE, unlike render_test and bench.
add_executable(dispatch_test tests/DispatchTest.cpp tests/KitProcessorChecks.cpp tests/KitPresetChecks.cpp
    tests/MixBusChecks.cpp tests/EditorChecks.cpp tests/DrumLabChecks.cpp "${DRUM_LAB_DIR}/OfflineKit.cpp")
# The app's JUCE headers and settings, without compiling the JUCE modules a second time.
target_include_directories(dispatch_test SYSTEM PRIVATE $<TARGET_PROPERTY:Stickworks,INCLUDE_DIRECTORIES>)
target_include_directories(dispatch_test PRIVATE src "${DRUM_LAB_DIR}")
target_compile_definitions(dispatch_test PRIVATE $<TARGET_PROPERTY:Stickworks,COMPILE_DEFINITIONS>)
target_compile_options(dispatch_test PRIVATE ${DRUM_WARNINGS})
# It compares samples exactly on purpose. (A source option, to come after JUCE's own -Wfloat-equal.)
set_source_files_properties(tests/DispatchTest.cpp tests/KitProcessorChecks.cpp tests/KitPresetChecks.cpp tests/MixBusChecks.cpp
    tests/EditorChecks.cpp tests/DrumLabChecks.cpp "${DRUM_LAB_DIR}/OfflineKit.cpp" PROPERTIES COMPILE_OPTIONS -Wno-float-equal)
target_sources(dispatch_test PRIVATE tests/GpuKitChecks.cpp)
set_source_files_properties(tests/GpuKitChecks.cpp PROPERTIES COMPILE_OPTIONS -Wno-float-equal)
target_link_libraries(dispatch_test PRIVATE Stickworks drum_core)
