#include "Text.h"

#include "ModelRegistry.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace drum::lab {
namespace {

std::string trim(std::string_view s)
{
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string_view::npos ? std::string() : std::string(s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1));
}

std::string shortNumber(double value)
{
    const double rounded = std::round(1e5 * value) / 1e5;  // a float's 0.349999994, or 1e-6 for 0
    char text[40];
    std::snprintf(text, sizeof text, "%.6g", rounded == 0.0 ? 0.0 : rounded);
    return text;
}

std::string withUnit(const std::string& number, std::string_view unit)
{
    return unit.empty() ? number : number + " " + std::string(unit);
}

struct Named {
    const char* name;
    Articulation articulation;
};
constexpr Named kArticulations[] = {
    {"default", Articulation::Default}, {"center", Articulation::Center},     {"edge", Articulation::Edge},
    {"rimshot", Articulation::Rimshot}, {"cross_stick", Articulation::CrossStick}, {"bow", Articulation::Bow},
    {"bell", Articulation::Bell},       {"chick", Articulation::PedalChick},  {"splash", Articulation::PedalSplash},
    {"closed", Articulation::Closed},   {"open", Articulation::Open},
};

} // namespace

std::string plainName(std::string_view name)
{
    std::string plain;
    for (const char c : name)
        if (std::isalnum(static_cast<unsigned char>(c)) != 0)
            plain += char(std::tolower(static_cast<unsigned char>(c)));
    return plain;
}

bool sameName(std::string_view a, std::string_view b) { return !plainName(a).empty() && plainName(a) == plainName(b); }

std::optional<double> parseNumber(std::string_view text)
{
    const std::string s = trim(text);
    char* end = nullptr;
    const double value = std::strtod(s.c_str(), &end);
    if (s.empty() || *end != '\0' || !std::isfinite(value))
        return std::nullopt;
    return value;
}

double numberIn(const std::string& what, std::string_view text, double lo, double hi, std::string_view unit)
{
    std::string number = trim(text);
    if (!unit.empty() && number.size() > unit.size() && number.ends_with(unit))
        number.resize(number.size() - unit.size());
    const auto value = parseNumber(number);
    if (!value)
        throw UsageError(what + ": '" + std::string(text) + "' is not a number");
    // As floats, which the ranges are: 0.1 is in a range that starts at 0.1f.
    if (float(*value) < float(lo) || float(*value) > float(hi))
        throw UsageError(what + ": " + shortNumber(*value) + " is out of range (" + shortNumber(lo) + " to " +
                         withUnit(shortNumber(hi), unit) + ")");
    return *value;
}

bool onOrOff(const std::string& what, std::string_view text)
{
    const std::string s = plainName(text);
    if (s == "on" || s == "true" || s == "yes" || s == "1")
        return true;
    if (s == "off" || s == "false" || s == "no" || s == "0")
        return false;
    throw UsageError(what + ": '" + std::string(text) + "' is neither on nor off");
}

float gainFromDb(const std::string& what, std::string_view text, float most)
{
    if (sameName(text, "inf") || sameName(text, "infdb"))
        return 0.0f;
    const double mostDb = 20.0 * std::log10(double(most));
    std::string number = trim(text);
    if (number.size() > 2 && sameName(number.substr(number.size() - 2), "db"))
        number.resize(number.size() - 2);
    const double db = numberIn(what, number, -200.0, std::round(100.0 * mostDb) / 100.0, "dB");
    return std::min(most, float(std::pow(10.0, db / 20.0)));
}

// ---- Modifiers -------------------------------------------------------------------------------------------------------

std::string modifierText(const ParamSpec& spec, float norm)
{
    const float value = spec.fromNorm(norm);
    switch (spec.kind) {
    case ParamKind::Bool: return value >= 0.5f ? "on" : "off";
    case ParamKind::Choice: return int(value) < spec.choiceCount ? spec.choices[int(value)] : "?";
    case ParamKind::Float: break;
    }
    return withUnit(shortNumber(double(value)), spec.unit);
}

std::string rangeText(const ParamSpec& spec)
{
    std::string text;
    switch (spec.kind) {
    case ParamKind::Bool: return "off | on";
    case ParamKind::Choice:
        for (int i = 0; i < spec.choiceCount; ++i)
            text += std::string(i > 0 ? " | " : "") + spec.choices[i];
        return text;
    case ParamKind::Float: break;
    }
    return shortNumber(double(spec.minValue)) + " .. " + withUnit(shortNumber(double(spec.maxValue)), spec.unit);
}

void setModifier(const DrumModel& model, std::string_view modelId, std::array<float, kMaxModelMods>& mods,
                 std::string_view id, std::string_view text)
{
    const auto specs = model.paramSpecs();
    const auto found = std::find_if(specs.begin(), specs.end(), [&](const ParamSpec& s) { return sameName(s.id, id) || sameName(s.displayName, id); });
    if (found == specs.end()) {
        std::string known;
        for (const ParamSpec& s : specs)
            known += std::string(known.empty() ? "" : ", ") + s.id;
        throw UsageError(std::string(modelId) + " has no parameter '" + std::string(id) + "' (it has: " +
                         (known.empty() ? "none of its own" : known) + "; every slot has gain, tune and decay)");
    }
    const ParamSpec& spec = *found;
    const std::string what = std::string(modelId) + "." + spec.id;
    float value = 0.0f;
    switch (spec.kind) {
    case ParamKind::Bool: value = onOrOff(what, text) ? 1.0f : 0.0f; break;
    case ParamKind::Choice: {
        int choice = -1;
        for (int i = 0; i < spec.choiceCount; ++i)
            if (sameName(spec.choices[i], text))
                choice = i;
        if (const auto index = parseNumber(text); choice < 0 && index && *index == std::floor(*index) && *index >= 0.0 &&
                                                  *index < double(spec.choiceCount))
            choice = int(*index);
        if (choice < 0)
            throw UsageError(what + ": no choice '" + std::string(text) + "' (it has: " + rangeText(spec) + ")");
        value = float(choice);
        break;
    }
    case ParamKind::Float:
        value = float(numberIn(what, text, double(spec.minValue), double(spec.maxValue), spec.unit));
        break;
    }
    mods[std::size_t(found - specs.begin())] = spec.toNorm(value);
}

// ---- Slots -----------------------------------------------------------------------------------------------------------

std::string allSlots()
{
    std::string text;
    for (const KitSlotDef& def : kKitSlots)
        text += std::string(text.empty() ? "" : ", ") + def.id;
    return text;
}

int slotNamed(std::string_view name)
{
    for (const KitSlotDef& def : kKitSlots)
        if (sameName(def.id, name) || sameName(def.displayName, name))
            return def.index;
    throw UsageError("no slot '" + std::string(name) + "' (list-slots shows them: " + allSlots() + ")");
}

// ---- Scores -----------------------------------------------------------------------------------------------------------

namespace {

ScoreEvent parseEvent(const std::string& text, bool isKit)
{
    const auto fail = [&](const std::string& why) { throw UsageError("score event '" + text + "': " + why); };
    std::vector<std::string> parts;
    std::stringstream cells(text);
    for (std::string part; std::getline(cells, part, ':');)
        parts.push_back(trim(part));
    ScoreEvent e;
    e.event.velocity = 0.8f;  // the app's Strike Velocity
    const auto time = parts.empty() ? std::nullopt : parseNumber(parts[0]);
    if (!time || *time < 0.0)
        fail("it must start with a time in seconds, and ':' joins the rest to it, as in 0.5:vel=0.8:art=bell");
    e.seconds = *time;
    bool isStrike = true, hasPlace = false, hasArticulation = false;
    const char* strikeOnly = nullptr;
    const auto become = [&](ModelEventType type) {
        if (!isStrike)
            fail("one event can't be two things");
        isStrike = false;
        e.event.type = type;
    };
    for (std::size_t i = 1; i < parts.size(); ++i) {
        const auto eq = parts[i].find('=');
        const std::string key = plainName(parts[i].substr(0, eq));
        const std::string value = eq == std::string::npos ? std::string() : trim(parts[i].substr(eq + 1));
        if (eq == std::string::npos) {
            if (key == "choke")
                become(ModelEventType::Choke);
            else if (key == "release")
                become(ModelEventType::Release);
            else if (key != "strike")
                fail("'" + parts[i] + "' is neither strike, choke nor release, nor KEY=VALUE");
            continue;
        }
        const std::string what = "score event '" + text + "', " + parts[i].substr(0, eq);
        if (key == "vel" || key == "velocity") {
            e.event.velocity = float(numberIn(what, value, 0.0, 1.0));
            strikeOnly = "vel";
        } else if (key == "radius") {
            e.event.strikeRadius = float(numberIn(what, value, 0.0, 1.0));
            strikeOnly = "radius";
        } else if (key == "art" || key == "articulation") {
            const auto* const known = std::find_if(std::begin(kArticulations), std::end(kArticulations),
                                                   [&](const Named& n) { return sameName(n.name, value); });
            if (known == std::end(kArticulations)) {
                std::string names;
                for (const Named& n : kArticulations)
                    names += std::string(names.empty() ? "" : ", ") + n.name;
                fail("no articulation '" + value + "' (there are: " + names + ")");
            }
            e.event.articulation = known->articulation;
            hasArticulation = true;
            strikeOnly = "art";
        } else if (key == "pedal") {
            const float openness = float(numberIn(what, value, 0.0, 1.0));
            become(ModelEventType::Control);
            e.event.controlId = ControlId::PedalPosition;
            e.event.velocity = openness;
            if (isKit && !hasPlace) {
                e.slotIndex = kFirstHatSlot;  // there is one hi-hat, so it needn't be named
                hasPlace = true;
            }
        } else if (isKit && key == "slot") {
            e.slotIndex = slotNamed(value);
            hasPlace = true;
        } else if (isKit && key == "note") {
            const double note = numberIn(what, value, 0.0, 127.0);
            const MidiRoute route = routeMidiNote(std::uint8_t(note));
            if (note != std::floor(note) || route.slotIndex < 0)
                fail("MIDI note " + value + " plays nothing (list-slots shows the notes)");
            e.slotIndex = route.slotIndex;
            if (!hasArticulation)
                e.event.articulation = route.articulation;
            hasPlace = true;
        } else {
            fail("no key '" + key + "' here (there are: vel, art, radius, pedal" + (isKit ? ", slot, note)" : ")"));
        }
    }
    if (e.event.type == ModelEventType::Choke || e.event.type == ModelEventType::Release)
        e.event.velocity = 0.0f;
    if (!isStrike && strikeOnly != nullptr)
        fail(std::string(strikeOnly) + " belongs to a Strike");
    if (isKit && !hasPlace)
        fail("say what plays it: slot=SLOT or note=NUMBER");
    return e;
}

} // namespace

std::vector<ScoreEvent> parseScore(const std::string& argument, bool isKit)
{
    std::string text = argument;
    if (!argument.empty() && argument.front() == '@') {
        std::ifstream file(argument.substr(1));
        if (!file)
            throw UsageError("cannot open the score " + argument.substr(1));
        text.clear();
        for (std::string line; std::getline(file, line);)
            text += line.substr(0, line.find('#')) + "\n";
    }
    std::vector<ScoreEvent> events;
    for (std::size_t at = 0; at <= text.size();) {
        const auto end = std::min(text.find_first_of(",;\n", at), text.size());
        if (const std::string event = trim(std::string_view(text).substr(at, end - at)); !event.empty())
            events.push_back(parseEvent(event, isKit));
        at = end + 1;
    }
    if (events.empty())
        throw UsageError("the score has no events");
    std::stable_sort(events.begin(), events.end(), [](const ScoreEvent& a, const ScoreEvent& b) { return a.seconds < b.seconds; });
    return events;
}

} // namespace drum::lab
