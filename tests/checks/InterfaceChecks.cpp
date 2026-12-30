// Checks of the interfaces every Model and host shares: DrumModel.h's parameter mapping, the registry's empty id and
// lookups, and KitLayout.h's slots and MIDI routing. They take milliseconds, so every render_test run makes them.

#include "DrumModel.h"
#include "KitLayout.h"
#include "ModelRegistry.h"
#include "TestAudioUtils.h"
#include "checks/ModelChecks.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace drum::test {
namespace {

constexpr const char* kChoices[] = {"A", "B", "C", "D"};

const ParamSpec kLinear{.id = "linear", .minValue = -40.0f, .maxValue = 20.0f};
const ParamSpec kSkewed{.id = "skewed", .minValue = 5.0f, .maxValue = 150.0f, .skewCentre = 42.0f};
const ParamSpec kSwitch{.id = "switch", .kind = ParamKind::Bool, .defaultNorm = 1.0f};
const ParamSpec kChoice{.id = "choice", .kind = ParamKind::Choice, .defaultNorm = 0.0f, .choices = kChoices,
                        .choiceCount = int(std::size(kChoices))};

// A silent Model with one modifier of each kind.
class StubModel final : public DrumModel {
public:
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent>, const ModelParams&) override
    {
        std::fill_n(out, numSamples, 0.0f);
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
    std::span<const ParamSpec> paramSpecs() const override { return specs_; }

private:
    std::array<ParamSpec, 4> specs_{withDefault(kLinear, 0.0f), withDefault(kSkewed, 42.0f), kSwitch, kChoice};
};

void checkParameters()
{
    std::printf("\n-- parameters (DrumModel.h) --\n");
    for (const ParamSpec& spec : {kLinear, kSkewed}) {
        double worst = 0.0;
        bool rising = true;
        const double range = double(spec.maxValue) - double(spec.minValue);
        for (int i = 0; i <= 1000; ++i) {
            const auto v = float(double(spec.minValue) + range * i / 1000.0);
            worst = std::max(worst, std::fabs(double(spec.fromNorm(spec.toNorm(v))) - double(v)) / range);
            rising = rising && (i == 0 || spec.fromNorm(float(i) / 1000.0f) > spec.fromNorm(float(i - 1) / 1000.0f));
        }
        check(worst <= 1e-6 && rising && spec.fromNorm(0.0f) == spec.minValue && spec.fromNorm(1.0f) == spec.maxValue,
              std::string("a ") + spec.id + fmt(" range goes to normalized and back within %.1e of its width (<= 1e-6), "
                                                "rises all the way, and reaches both ends exactly", worst));
    }
    check(std::fabs(kSkewed.fromNorm(0.5f) - 42.0f) <= 1e-4f && std::fabs(kLinear.fromNorm(0.5f) + 10.0f) <= 1e-4f,
          fmt("normalized 0.5 is the skew's centre, or a linear range's middle: %.4f and %.4f (42 and -10)",
              double(kSkewed.fromNorm(0.5f)), double(kLinear.fromNorm(0.5f))));
    bool kinds = kSwitch.fromNorm(0.49f) == 0.0f && kSwitch.fromNorm(0.5f) == 1.0f && kSwitch.toNorm(1.0f) == 1.0f;
    for (int i = 0; i < kChoice.choiceCount; ++i)
        kinds = kinds && int(kChoice.fromNorm(kChoice.toNorm(float(i)))) == i;
    check(kinds, "a Bool switches at 0.5, and a Choice's indices survive the round trip");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check(kSkewed.fromNorm(-3.0f) == 5.0f && kSkewed.fromNorm(7.0f) == 150.0f && kSkewed.toNorm(1e9f) == 1.0f &&
              kSkewed.fromNorm(nan) == kSkewed.fromNorm(kSkewed.defaultNorm) &&
              kSkewed.toNorm(nan) == kSkewed.defaultNorm && kChoice.fromNorm(2.0f) == 3.0f,
          "values out of range are clamped, and one that isn't a number gives the default");

    const StubModel model;
    ModelParams params = defaultParamsFor(model);
    check(params.mods[0] == model.paramSpecs()[0].defaultNorm &&
              std::fabs(getParamById(model, params, "linear").value_or(1.0f)) <= 1e-5f &&
              getParamById(model, params, "switch") == 1.0f && params.mods[4] == 0.0f,
          "defaultParamsFor() sets every modifier the Model has to its default");
    const bool set = setParamById(model, params, "skewed", 21.0f) && setParamById(model, params, "choice", 2.0f);
    const ModelParams before = params;
    const bool refused = !setParamById(model, params, "skewd", 1.0f) && !setParamById(model, params, "skewed", nan) &&
                         params.mods == before.mods && !getParamById(model, params, "skewd").has_value();
    check(set && refused && std::fabs(getParamById(model, params, "skewed").value_or(0.0f) - 21.0f) <= 1e-4f &&
              getParamById(model, params, "choice") == 2.0f,
          "setParamById() and getParamById() go by name, and refuse an unknown one");
}

void checkEmptySlots()
{
    std::printf("\n-- the kit (ModelRegistry.h, KitLayout.h) --\n");
    std::string error = "left over";
    const auto model = ModelRegistry::create(ModelRegistry::kEmptyId, &error);
    check(model == nullptr && error.empty() && ModelRegistry::isEmptyId("none") && ModelRegistry::isEmptyId("") &&
              !ModelRegistry::isEmptyId("sine") && ModelRegistry::find("none") == nullptr,
          "create(\"none\") gives no Model and no error, and list() leaves it out");

    bool described = true;
    for (const ModelInfo& info : ModelRegistry::list())
        described = described && ModelRegistry::find(info.id) == &info && !info.displayName.empty() &&
                    !info.description.empty();
    check(described, "every registered Model has its own id, a name and a description");

    // Slots whose default Model isn't in this build start empty.
    bool fallback = true, unique = true;
    std::string populated;
    for (const KitSlotDef& slot : kKitSlots) {
        const std::string_view id = defaultModelFor(slot);
        const ModelInfo* info = ModelRegistry::find(id);
        fallback = fallback && (info != nullptr ? id == slot.defaultModelId && (info->category == slot.category ||
                                                                                info->category == SlotCategory::Any)
                                                : id == ModelRegistry::kEmptyId);
        if (info != nullptr)
            populated += std::string(" ") + slot.id + "=" + info->id;
        for (const KitSlotDef& other : kKitSlots)
            unique = unique && (&other == &slot || std::string_view(other.id) != slot.id);
    }
    check(fallback && unique && kKitSlots.size() == 25,
          "25 slots with ids of their own, each starting with a Model of its kind or empty:" + populated);
    check(defaultModelFor(kKitSlots[std::size_t(kFirstCymbalSlot)]) == "modal_cymbal_cpu",
          "cym_0 starts with modal_cymbal_cpu, so the kit sounds out of the box");

    struct Expected {
        int note;
        const char* slot;
        Articulation articulation;
    };
    using enum Articulation;
    const Expected table[] = {
        {35, "shell_0", Default}, {36, "shell_0", Default},    {37, "shell_1", CrossStick}, {38, "shell_1", Center},
        {40, "shell_1", Rimshot}, {41, "shell_4", Default},    {42, "hat_0", Closed},       {43, "shell_4", Default},
        {44, "hat_0", PedalChick}, {45, "shell_3", Default},   {46, "hat_0", Open},         {47, "shell_3", Default},
        {48, "shell_2", Default}, {49, "cym_0", Default},      {50, "shell_2", Default},    {51, "cym_1", Bow},
        {53, "cym_1", Bell},      {55, "cym_3", Default},      {56, "aux_0", Default},      {57, "cym_2", Default},
    };
    bool routed = true;
    int notes = 0;
    for (int note = 0; note < 256; ++note) {
        const MidiRoute route = routeMidiNote(uint8_t(note));
        const auto* e = std::find_if(std::begin(table), std::end(table), [&](const Expected& x) { return x.note == note; });
        if (e == std::end(table)) {
            routed = routed && route.slotIndex == -1;
        } else {
            routed = routed && route.slotIndex >= 0 && route.articulation == e->articulation &&
                     std::string_view(kKitSlots[std::size_t(route.slotIndex)].id) == e->slot;
            ++notes;
        }
    }
    check(routed && notes == int(std::size(table)),
          fmt("%.0f General MIDI drum notes reach their slot with their articulation, and no other note does",
              double(notes)));
}

} // namespace

void runInterfaceChecks()
{
    checkParameters();
    checkEmptySlots();
}

} // namespace drum::test
