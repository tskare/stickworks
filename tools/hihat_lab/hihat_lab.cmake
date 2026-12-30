# hihat_lab: scores the hi-hat's closed strategies against recordings and renders the A/B (see HiHatLab.cpp).
add_executable(hihat_lab tools/hihat_lab/HiHatLab.cpp tools/hihat_lab/PrototypeV2.cpp ${HIHAT_HELD_OUT_SOURCE})
target_include_directories(hihat_lab PRIVATE tests)
target_compile_options(hihat_lab PRIVATE ${DRUM_WARNINGS})
target_link_libraries(hihat_lab PRIVATE drum_core)
