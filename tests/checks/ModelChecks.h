#pragma once

// Declares render_test's check functions: one per line of ModelChecks.inc, which says how to add one.

#include "DrumModel.h"
#include "ModelRegistry.h"

#include <string>

namespace drum::test {

#define MODEL_CHECKS(id, function) void function(DrumModel& model, const ModelInfo& info, const std::string& wavPath);
#include "ModelChecks.inc"
#undef MODEL_CHECKS

// The checks that belong to no Model: DrumModel.h's parameters, the registry and the kit layout (InterfaceChecks.cpp).
void runInterfaceChecks();

} // namespace drum::test
