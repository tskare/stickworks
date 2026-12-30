#include "KitFile.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>

namespace KitFile {
namespace {

constexpr const char* kRootTag = "DRUMKIT";
constexpr const char* kVersionKey = "version";
constexpr const char* kSlotTag = "SLOT";
constexpr const char* kModTag = "MOD";
constexpr const char* kParameterTag = "PARAM";
constexpr const char* kIdKey = "id";
constexpr const char* kModelKey = "model";
constexpr const char* kNoteKey = "midiNote";
constexpr const char* kIndexKey = "index";
constexpr const char* kValueKey = "value";
// Whether the loop runs isn't part of a kit.
constexpr const char* kLeftOut = "loopPlaying";

std::optional<double> number(const juce::String& text)
{
    const std::string s = text.trim().toStdString();
    char* end = nullptr;
    const double value = std::strtod(s.c_str(), &end);
    if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(value))
        return std::nullopt;
    return value;
}

std::optional<int> integer(const juce::String& text, int low, int high)
{
    const auto value = number(text);
    if (!value || *value < low || *value > high || std::floor(*value) != std::ceil(*value))
        return std::nullopt;
    return int(*value);
}

bool isId(const juce::String& text)
{
    return text.isNotEmpty() && text.length() <= 64 &&
           text.containsOnly("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.");
}

bool readSlot(const juce::XmlElement& saved, KitSetup::Slot& slot, juce::String& error)
{
    const juce::String id = saved.getStringAttribute(kIdKey);
    if (!isId(saved.getStringAttribute(kModelKey))) {
        error = "slot " + id + " has no proper Model";
        return false;
    }
    slot.modelId = saved.getStringAttribute(kModelKey).toStdString();
    if (saved.hasAttribute(kNoteKey)) {
        const auto note = integer(saved.getStringAttribute(kNoteKey), 0, 127);
        if (!note) {
            error = "slot " + id + " has no proper MIDI note";
            return false;
        }
        slot.midiNote = *note;
    }
    for (const auto* mod : saved.getChildWithTagNameIterator(kModTag)) {
        const auto index = integer(mod->getStringAttribute(kIndexKey), 0, int(drum::kMaxModelMods) - 1);
        const auto value = number(mod->getStringAttribute(kValueKey));
        // Out of its Model's range is no fault here: the Model may have another range by now, and ParamSpec clamps it.
        if (!index || !value || std::abs(*value) > 1e30 || !isId(mod->getStringAttribute(kIdKey)) ||
            slot.mods.size() == drum::kMaxModelMods) {
            error = "slot " + id + " has a modifier that makes no sense";
            return false;
        }
        slot.mods.push_back({*index, mod->getStringAttribute(kIdKey).toStdString(), float(*value)});
    }
    return true;
}

} // namespace

juce::String write(const KitSetup& setup)
{
    juce::XmlElement xml(kRootTag);
    xml.setAttribute(kVersionKey, kVersion);
    for (const drum::KitSlotDef& def : drum::kKitSlots) {
        const KitSetup::Slot& slot = setup.slots[std::size_t(def.index)];
        auto* saved = xml.createNewChildElement(kSlotTag);
        saved->setAttribute(kIdKey, def.id);
        saved->setAttribute(kModelKey, juce::String(slot.modelId));
        if (slot.midiNote >= 0)
            saved->setAttribute(kNoteKey, slot.midiNote);
        for (const KitSetup::Mod& mod : slot.mods) {
            auto* line = saved->createNewChildElement(kModTag);
            line->setAttribute(kIndexKey, mod.index);
            line->setAttribute(kIdKey, juce::String(mod.id));
            line->setAttribute(kValueKey, double(mod.value));
        }
    }
    for (const auto& [id, value] : setup.parameters)
        if (id != kLeftOut) {
            auto* saved = xml.createNewChildElement(kParameterTag);
            saved->setAttribute(kIdKey, id);
            saved->setAttribute(kValueKey, double(value));
        }
    juce::XmlElement::TextFormat format;
    format.newLineChars = "\n";
    return xml.toString(format);
}

std::optional<KitSetup> read(const juce::MemoryBlock& file, const juce::AudioProcessorValueTreeState& state,
                             juce::String& error)
{
    const auto fail = [&error](const juce::String& reason) {
        error = reason;
        return std::nullopt;
    };
    if (file.getSize() > kMaxBytes)
        return fail("it is far too big for a kit file");
    const auto* bytes = static_cast<const char*>(file.getData());
    const bool isText = file.getSize() > 0 && std::find(bytes, bytes + file.getSize(), '\0') == bytes + file.getSize() &&
                        juce::CharPointer_UTF8::isValidString(bytes, int(file.getSize()));
    const juce::String text = isText ? juce::String::fromUTF8(bytes, int(file.getSize())) : juce::String();
    if (!text.contains("<" + juce::String(kRootTag)))
        return fail("it isn't a kit file");
    // The parser takes a file that ends within a closing tag for a whole one, so look for the last tag first.
    const auto xml = text.trimEnd().endsWith("</" + juce::String(kRootTag) + ">") ? juce::parseXML(text) : nullptr;
    if (xml == nullptr)
        return fail("it is cut short or damaged");
    if (!xml->hasTagName(kRootTag))
        return fail("it isn't a kit file");
    const auto version = integer(xml->getStringAttribute(kVersionKey), 1, 1000000);
    if (!version)
        return fail("it doesn't say which version it has");
    if (*version > kVersion)
        return fail("it comes from a newer Stickworks (version " + juce::String(*version) + " of the format; this one knows " +
                    juce::String(kVersion) + ")");

    KitSetup setup;
    std::set<int> found;
    for (const auto* saved : xml->getChildWithTagNameIterator(kSlotTag)) {
        const juce::String id = saved->getStringAttribute(kIdKey);
        const auto def = std::find_if(drum::kKitSlots.begin(), drum::kKitSlots.end(),
                                      [&id](const drum::KitSlotDef& d) { return id == d.id; });
        if (def == drum::kKitSlots.end() || !found.insert(def->index).second)
            return fail("it has slots that a kit doesn't have");
        if (!readSlot(*saved, setup.slots[std::size_t(def->index)], error))
            return std::nullopt;
    }
    if (found.size() != setup.slots.size())
        return fail("some of its slots are missing");

    for (const auto* parameter : state.processor.getParameters())
        if (const auto* p = dynamic_cast<const juce::RangedAudioParameter*>(parameter); p != nullptr && p->paramID != kLeftOut)
            setup.parameters[p->paramID] = p->convertFrom0to1(p->getDefaultValue());
    for (const auto* saved : xml->getChildWithTagNameIterator(kParameterTag)) {
        const juce::String id = saved->getStringAttribute(kIdKey);
        const auto* parameter = state.getParameter(id);
        if (parameter == nullptr || id == kLeftOut || !saved->hasAttribute(kValueKey))
            continue;  // JUCE leaves the value out of a parameter that is at its default: it is not 0
        const auto& range = parameter->getNormalisableRange();
        const auto value = number(saved->getStringAttribute(kValueKey));
        const double rounding = 1e-4 * double(range.end - range.start);
        if (!value || *value < double(range.start) - rounding || *value > double(range.end) + rounding)
            return fail("its " + parameter->getName(64) + " is no value or out of range");
        setup.parameters[id] = std::clamp(float(*value), range.start, range.end);
    }
    error.clear();
    return setup;
}

} // namespace KitFile
