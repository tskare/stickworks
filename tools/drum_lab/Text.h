#pragma once

// How drum_lab reads what is typed: numbers, names, values of modifiers, and scores. Every mistake throws a UsageError
// whose message says what was wrong and what would be right. Zero JUCE.

#include "DrumModel.h"
#include "KitLayout.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace drum::lab {

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// "closed_strategy", "Closed Strategy" and "closedStrategy" are one name: letters and digits count, in either case.
std::string plainName(std::string_view name);
bool sameName(std::string_view a, std::string_view b);

// The whole text as a number, or nothing.
std::optional<double> parseNumber(std::string_view text);
// The same within [lo, hi], with its unit after it if it likes. `what` starts the message: "--bpm".
double numberIn(const std::string& what, std::string_view text, double lo, double hi, std::string_view unit = {});
bool onOrOff(const std::string& what, std::string_view text);
// Decibels, as "-6", "-6dB" or "-inf", to a linear gain of at most `most`.
float gainFromDb(const std::string& what, std::string_view text, float most);

// Sets the Model's modifier called `id` to `text`: a number in its range and its unit, on or off, or a choice's name.
void setModifier(const DrumModel& model, std::string_view modelId, std::array<float, kMaxModelMods>& mods,
                 std::string_view id, std::string_view text);
// A value of a modifier as list-models writes it: "0.35 s", "on", "DualTable".
std::string modifierText(const ParamSpec& spec, float norm);
// Its whole range: "0.1 .. 4 s", "on | off", "ClampModal | DualTable".
std::string rangeText(const ParamSpec& spec);

// The slot by its id ("cym_1") or its name ("Ride").
int slotNamed(std::string_view name);
std::string allSlots();

struct ScoreEvent {
    double seconds = 0.0;
    int slotIndex = -1;  // a kit's score only
    ModelEvent event;    // without its sampleOffset
};
// A score (the grammar is in `drum_lab help score`), in order of time; events at one time keep their order. With
// `isKit`, every event has a slot or a note; without, none may have. "@file" reads the text from there.
std::vector<ScoreEvent> parseScore(const std::string& text, bool isKit);

} // namespace drum::lab
