#include "KitPresets.h"

#include "ModelRegistry.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace {

// Kits that ought to sound unlike each other: the same Drums tuned, damped and struck for three styles, and then the
// other Models. Only the snare is the same in all of them, at its own defaults: the recorded drum's sound (the user's
// choice). The gains put each kit's Drums in balance with one another, and the kits at about one loudness.
std::vector<KitPreset> makePresets()
{
    std::vector<KitPreset> presets;

    presets.push_back({
        "rock",
        "Acoustic Rock",
        "Ported kick with a felt beater, crisp snare, open toms, two crashes and a ride.",
        {.overheadLevel = 0.45f, .roomLevel = 0.35f, .roomSize = 0.55f, .busCompAmount = 0.35f, .sympatheticBleed = 0.3f},
        {
            {.slotId = "shell_0", .modelId = "shell_kick", .gain = 1.5f, .tune = -1.0f,
             .mods = {{"beater", "Felt"}, {"muffling", 0.5}, {"pitch_dive", 0.6}, {"mic_blend", 0.5}, {"crack", 0.65}}},
            {.slotId = "shell_1", .modelId = "shell_snare", .gain = 2.0f},
            {.slotId = "shell_2", .modelId = "shell_tom_hi", .gain = 1.25f, .decay = 1.1f,
             .mods = {{"muffling", 0.4}, {"pitch_dive", 0.6}}},
            {.slotId = "shell_3", .modelId = "shell_tom_mid", .gain = 1.2f, .decay = 1.1f,
             .mods = {{"muffling", 0.4}, {"pitch_dive", 0.6}}},
            {.slotId = "shell_4", .modelId = "shell_tom_floor", .gain = 1.25f, .tune = -1.0f, .decay = 1.1f,
             .mods = {{"muffling", 0.4}, {"pitch_dive", 0.6}}},
            {.slotId = "hat_0", .modelId = "hihat_modal", .gain = 1.5f,
             .mods = {{"closedStrategy", "DualTable"}, {"tightness", 0.35}, {"stick", 0.4}, {"brightness", 0.55}}},
            {.slotId = "cym_0", .modelId = "modal_cymbal_cpu", .gain = 0.85f},
            {.slotId = "cym_1", .modelId = "modal_ride_cpu", .gain = 1.5f},
            {.slotId = "cym_2", .modelId = "modal_crash18_cpu", .gain = 0.8f},
            {.slotId = "aux_0", .modelId = "cowbell_modal", .gain = 0.5f, .mods = {{"strategy", "RockBell"}}},
        },
    });

    presets.push_back({
        "jazz",
        "Jazz Trio",
        "Small open kick with a wool beater, singing toms, crisp snare, dark hi-hat and crashes, and the ride in front.",
        {.overheadLevel = 0.65f, .roomLevel = 0.3f, .roomSize = 0.4f, .busCompAmount = 0.1f, .sympatheticBleed = 0.45f},
        {
            {.slotId = "shell_0", .modelId = "shell_kick", .tune = 5.0f, .decay = 1.7f,
             .mods = {{"beater", "Wool"}, {"muffling", 0.05}, {"position", 0.2}, {"pitch_dive", 0.25}, {"mic_blend", 1.0},
                      {"crack", 0.1}}},
            {.slotId = "shell_1", .modelId = "shell_snare", .gain = 1.7f},
            {.slotId = "shell_2", .modelId = "shell_tom_hi", .gain = 0.9f, .tune = 4.0f, .decay = 1.8f,
             .mods = {{"muffling", 0.05}, {"position", 0.2}, {"pitch_dive", 0.2}, {"resonant_body", 0.65}, {"crack", 0.2}}},
            {.slotId = "shell_3", .modelId = "shell_tom_mid", .gain = 0.85f, .tune = 4.0f, .decay = 1.8f,
             .mods = {{"muffling", 0.05}, {"position", 0.2}, {"pitch_dive", 0.2}, {"resonant_body", 0.65}, {"crack", 0.2}}},
            {.slotId = "shell_4", .modelId = "shell_tom_floor", .gain = 0.9f, .tune = 4.0f, .decay = 1.8f,
             .mods = {{"muffling", 0.05}, {"position", 0.2}, {"pitch_dive", 0.2}, {"resonant_body", 0.65}, {"crack", 0.2}}},
            {.slotId = "hat_0", .modelId = "hihat_modal", .gain = 1.5f, .tune = -1.5f,
             .mods = {{"closedStrategy", "DualTable"}, {"tightness", 0.2}, {"sizzle", 0.65}, {"stick", 0.1},
                      {"brightness", 0.2}, {"bark", 0.35}}},
            {.slotId = "cym_0", .modelId = "modal_crash18_cpu", .gain = 0.7f, .tune = -2.0f, .decay = 1.2f,
             .mods = {{"darkStartDb", 6.0}, {"bloomArrivalMs", 70.0}, {"bloomLevel", 0.6}}},
            {.slotId = "cym_1", .modelId = "modal_ride_cpu", .gain = 1.8f, .pan = 0.35f, .decay = 1.2f,
             .mods = {{"tickLevelDb", 2.0}}},
            {.slotId = "cym_2", .modelId = "modal_cymbal_cpu", .gain = 0.8f, .tune = -3.0f, .decay = 0.9f,
             .mods = {{"darkStartDb", 6.0}, {"bloomArrivalMs", 60.0}, {"bloomLevel", 0.5}}},
            {.slotId = "aux_0", .modelId = "wg1d_perc", .gain = 1.2f,
             .mods = {{"instrument", "Woodblock"}, {"hardness", 0.6}}},
        },
    });

    presets.push_back({
        "funk",
        "Funk Studio",
        "Dry and tight: muffled kick with a plastic beater, crisp snare, clamped hi-hat, short cymbals.",
        {.overheadLevel = 0.2f, .roomLevel = 0.15f, .roomSize = 0.1f, .busCompAmount = 0.6f, .sympatheticBleed = 0.1f},
        {
            {.slotId = "shell_0", .modelId = "shell_kick", .gain = 1.9f, .tune = 1.0f, .decay = 0.55f,
             .mods = {{"beater", "Plastic"}, {"muffling", 0.95}, {"pitch_dive", 0.45}, {"mic_blend", 0.15}, {"crack", 0.8}}},
            {.slotId = "shell_1", .modelId = "shell_snare", .gain = 1.6f},
            {.slotId = "shell_2", .modelId = "shell_tom_hi", .gain = 1.95f, .tune = 2.0f, .decay = 0.5f,
             .mods = {{"muffling", 0.9}, {"crack", 0.65}}},
            {.slotId = "shell_3", .modelId = "shell_tom_mid", .gain = 1.9f, .tune = 2.0f, .decay = 0.5f,
             .mods = {{"muffling", 0.9}, {"crack", 0.65}}},
            {.slotId = "shell_4", .modelId = "shell_tom_floor", .gain = 2.0f, .tune = 2.0f, .decay = 0.5f,
             .mods = {{"muffling", 0.9}, {"crack", 0.65}}},
            {.slotId = "hat_0", .modelId = "hihat_modal", .gain = 1.6f, .tune = 1.5f, .decay = 0.8f,
             .mods = {{"closedStrategy", "ClampModal"}, {"tightness", 0.85}, {"sizzle", 0.35}, {"stick", 0.35},
                      {"brightness", 0.75}, {"bark", 0.75}}},
            {.slotId = "cym_0", .modelId = "modal_cymbal_cpu", .gain = 0.8f, .tune = 3.0f, .decay = 0.35f,
             .mods = {{"bloomArrivalMs", 20.0}, {"bloomSustainS", 0.2}}},
            {.slotId = "cym_1", .modelId = "modal_ride_cpu", .gain = 1.2f, .tune = 1.0f, .decay = 0.5f,
             .mods = {{"tickLevelDb", 4.0}}},
            {.slotId = "cym_2", .modelId = "modal_crash18_cpu", .gain = 0.75f, .tune = 2.0f, .decay = 0.4f,
             .mods = {{"bloomArrivalMs", 25.0}, {"bloomSustainS", 0.25}}},
            {.slotId = "aux_0", .modelId = "cowbell_modal", .gain = 0.55f, .tune = 2.0f,
             .mods = {{"strategy", "ChaCha"}, {"position", 0.1}, {"hardness", 0.85}, {"clang", 0.6}}},
        },
    });

    presets.push_back({
        "lab",
        "Physics Lab",
        "The other Models, on the notes that the loops play: finite differences, waveguide meshes, Bilbao SAV coupling "
        "and laws of Modes around a modal snare.",
        {.overheadLevel = 0.0f, .roomLevel = 0.0f, .roomSize = 0.5f, .busCompAmount = 0.0f, .sympatheticBleed = 0.0f},
        {
            // A drumhead whose tension rises with the Strike.
            {.slotId = "shell_0", .modelId = "fdtd2d_surface", .gain = 2.0f,
             .mods = {{"tension", 52.0}, {"stiffness", 0.02}, {"strike_position", 0.05}, {"pickup_position", 0.15},
                      {"high_damping", 0.35}, {"rim", "Supported"}, {"beater_width", 0.16}, {"tension_rise", 0.7}}},
            {.slotId = "shell_1", .modelId = "shell_snare", .gain = 2.0f},
            // Three toms from three Models.
            {.slotId = "shell_2", .modelId = "dwm2d_mesh", .gain = 2.0f,
             .mods = {{"pitch", 190.0}, {"rim_reflection", -1.0}, {"mesh_lowpass", 0.12}, {"hardness", 0.6}}},
            {.slotId = "shell_3", .modelId = "modal_parametric", .gain = 1.8f,
             .mods = {{"strategy", "Bessel Membrane"}, {"pitch", 130.0}, {"mode_count", 128.0}, {"strike_position", 0.2},
                      {"ring_time", 1.2}}},
            {.slotId = "shell_4", .modelId = "dwm2d_mesh", .gain = 1.5f,
             .mods = {{"pitch", 78.0}, {"rim_reflection", -1.0}, {"mesh_lowpass", 0.08}, {"hardness", 0.45},
                      {"second_pickup", 0.5}}},
            {.slotId = "hat_0", .modelId = "hihat_modal", .gain = 1.4f,
             .mods = {{"closedStrategy", "MicroContact"}, {"tightness", 0.45}}},
            // A Bilbao SAV nonlinear crash with Berger tension shimmer, a square-plate ride, and a free-edged FDTD gong.
            {.slotId = "cym_0", .modelId = "modal_cymbal_sav", .gain = 0.75f,
             .mods = {{"darkStartDb", 4.0}, {"couplingDrive", 1.2}, {"bloomSpeed", 0.5}, {"tensionGlide", 0.30},
                      {"topology", "Balanced"}}},
            {.slotId = "cym_1", .modelId = "modal_parametric", .gain = 0.4f,
             .mods = {{"strategy", "Chladni Plate"}, {"mode_count", 256.0}, {"pitch", 600.0}, {"strike_position", 0.3},
                      {"decay_tilt", 0.5}, {"hardness", 1.0}, {"ring_time", 4.0}}},
            {.slotId = "cym_2", .modelId = "fdtd2d_surface", .gain = 0.6f,
             .mods = {{"tension", 30.0}, {"stiffness", 0.9}, {"strike_position", 0.7}, {"pickup_position", 0.8},
                      {"high_damping", 0.002}, {"rim", "Free"}, {"beater_width", 0.05}, {"tension_rise", 0.0}}},
            {.slotId = "aux_0", .modelId = "wg1d_perc", .gain = 0.5f, .mods = {{"instrument", "Agogo"}}},
        },
    });

    // Every slot's default Model at its own defaults, which is how the Models were fitted and judged.
    KitPreset fitted{"default", "Default Kit", "The kit the app starts with: every Model at its own defaults.", {}, {}};
    for (const drum::KitSlotDef& slot : drum::kKitSlots)
        if (!drum::ModelRegistry::isEmptyId(slot.defaultModelId))
            fitted.slots.push_back({.slotId = slot.id, .modelId = slot.defaultModelId});
    presets.push_back(std::move(fitted));
    return presets;
}

} // namespace

std::span<const KitPreset> builtInKitPresets()
{
    static const std::vector<KitPreset> presets = makePresets();
    return presets;
}

int findKitSlot(std::string_view slotId)
{
    for (const drum::KitSlotDef& slot : drum::kKitSlots)
        if (slotId == slot.id)
            return slot.index;
    return -1;
}

std::optional<float> KitPresetMod::toNorm(const drum::ParamSpec& spec) const
{
    if ((choice != nullptr) != (spec.kind == drum::ParamKind::Choice))
        return std::nullopt;
    if (choice != nullptr) {
        for (int i = 0; i < spec.choiceCount; ++i)
            if (std::string_view(choice) == spec.choices[i])
                return spec.toNorm(float(i));
        return std::nullopt;
    }
    const bool isSwitch = spec.kind == drum::ParamKind::Bool;
    const bool inRange = isSwitch ? value == 0.0f || value == 1.0f : value >= spec.minValue && value <= spec.maxValue;
    return inRange ? std::optional(spec.toNorm(value)) : std::nullopt;  // NaN is in no range
}

std::vector<std::string> kitPresetProblems(const KitPreset& preset)
{
    std::vector<std::string> problems;
    const auto within = [](float v, float low, float high) { return v >= low && v <= high; };
    const auto tell = [&](const std::string& where, const std::string& what) {
        problems.push_back(std::string(preset.id) + ", " + where + ": " + what);
    };
    for (const auto& level : {preset.bus.overheadLevel, preset.bus.roomLevel, preset.bus.roomSize, preset.bus.busCompAmount,
                              preset.bus.sympatheticBleed})
        if (level && !within(*level, 0.0f, 1.0f))
            tell("mix bus", "a level is outside 0 to 1");
    std::set<std::string> slots;
    for (const KitPresetSlot& slot : preset.slots) {
        if (findKitSlot(slot.slotId) < 0)
            tell(slot.slotId, "no such slot");
        if (!slots.insert(slot.slotId).second)
            tell(slot.slotId, "listed twice");
        // The ranges of the slots' parameters, which are fixed for good.
        if (!within(slot.gain, 0.0f, 2.0f) || !within(slot.pan.value_or(0.0f), -1.0f, 1.0f) ||
            !within(slot.tune, -12.0f, 12.0f) || !within(slot.decay, 0.25f, 4.0f))
            tell(slot.slotId, "its gain, pan, tune or decay is out of range");
        std::string error;
        const auto model = drum::ModelRegistry::create(slot.modelId, &error);
        if (!model) {
            tell(slot.slotId, error.empty() ? "an empty slot needs no line" : error);
            continue;
        }
        std::set<std::string> mods;
        for (const KitPresetMod& mod : slot.mods) {
            const std::string where = std::string(slot.slotId) + " " + slot.modelId + " " + mod.id;
            const int index = drum::findParam(model->paramSpecs(), mod.id);
            if (index < 0)
                tell(where, "no such modifier");
            else if (!mod.toNorm(model->paramSpecs()[std::size_t(index)]))
                tell(where, "a value it can't have");
            if (!mods.insert(mod.id).second)
                tell(where, "listed twice");
        }
    }
    return problems;
}
