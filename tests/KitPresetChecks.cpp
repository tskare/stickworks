// dispatch_test's checks of whole kits (.scratch/drum-kit/issues/14-presets-and-plugin-formats.md): the built-in
// presets, .drumkit files, MIDI Learn, and what is different in a plug-in.

#include "DispatchTest.h"

#include "KitFile.h"
#include "KitPresets.h"

#include <malloc/malloc.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <random>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define DRUM_COUNTS_FREED 1  // its malloc_zone_statistics() has everything ever allocated as still in use
#endif
#endif

namespace dispatch_test {
namespace {

using P = StickworksProcessor;
using Dispatch = P::Dispatch;
using Clock = std::chrono::steady_clock;

const Dispatch kBothSteps[] = {{1, 2}, {2, 2}};

std::string stepName(const Dispatch& d)
{
    return "Step " + std::to_string(d.step);
}

juce::MidiBuffer strike(int note, int sample = 0, int velocity = 100)
{
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(10, note, juce::uint8(velocity)), sample);
    return midi;
}

const KitPreset& preset(int index)
{
    return builtInKitPresets()[std::size_t(index)];
}

double msSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Everything a kit file could change: each slot's Model (by its revision too, so that not even an exchange for an equal
// one goes unseen) and its own error, and the whole saved state, with every parameter and MIDI note.
struct Everything {
    explicit Everything(P& p) : name(p.kitName()), learning(p.midiLearnSlot())
    {
        p.getStateInformation(state);
        for (int s = 0; s < drum::kTotalKitSlots; ++s)
            slots.emplace_back(p.modelRevision(s), p.modelError(s));
    }
    bool operator==(const Everything&) const = default;
    juce::MemoryBlock state;
    std::vector<std::pair<std::uint32_t, std::string>> slots;
    juce::String name;
    int learning;
};

std::map<juce::String, float> parameterValues(P& processor)
{
    std::map<juce::String, float> values;
    for (auto* p : processor.getParameters())
        if (const auto* withId = dynamic_cast<juce::AudioProcessorParameterWithID*>(p))
            values[withId->paramID] = processor.parameters().getRawParameterValue(withId->paramID)->load();
    return values;
}

// ---- Presets ----------------------------------------------------------------------------------------------------------------

void checkPresetData()
{
    std::vector<std::string> names;
    std::size_t values = 0;
    bool ok = builtInKitPresets().size() >= 4;
    for (const KitPreset& p : builtInKitPresets()) {
        for (const std::string& problem : kitPresetProblems(p)) {
            std::printf("       %s\n", problem.c_str());
            ok = false;
        }
        for (const KitPresetSlot& slot : p.slots)
            values += slot.mods.size();
        for (const char* text : {p.id, p.name}) {
            ok = ok && std::find(names.begin(), names.end(), text) == names.end();
            names.emplace_back(text);
        }
    }
    check(ok, "the " + std::to_string(builtInKitPresets().size()) + " built-in presets name only slots, Models and modifiers "
              "that there are, and give each of their " + std::to_string(values) + " modifiers a value it can have");

    // The same kit with one mistake each.
    using Slots = std::vector<KitPresetSlot>;
    const auto problems = [](Slots slots, KitPresetBus bus = {}) {
        return kitPresetProblems({"test", "Test", "", bus, std::move(slots)}).size();
    };
    const auto kick = [](std::vector<KitPresetMod> mods) {
        return Slots{{.slotId = "shell_0", .modelId = "shell_kick", .mods = std::move(mods)}};
    };
    check(problems(kick({{"beater", "Wool"}, {"muffling", 0.5}})) == 0 && problems(kick({{"beater", "Sponge"}})) == 1 &&
              problems(kick({{"beater", 0.5}})) == 1 && problems(kick({{"muffling", "Wool"}})) == 1 &&
              problems(kick({{"muffling", 1.5}})) == 1 && problems(kick({{"muffling", std::nanf("")}})) == 1 &&
              problems(kick({{"mufling", 0.5}})) == 1 && problems(kick({{"muffling", 0.5}, {"muffling", 0.6}})) == 1 &&
              problems({{.slotId = "shell_99", .modelId = "shell_kick"}}) == 1 &&
              problems({{.slotId = "shell_0", .modelId = "shell_kik"}}) == 1 &&
              problems({{.slotId = "shell_0", .modelId = "sine"}, {.slotId = "shell_0", .modelId = "sine"}}) == 1 &&
              problems({{.slotId = "shell_0", .modelId = "sine", .gain = 2.5f}}) == 1 &&
              problems({{.slotId = "shell_0", .modelId = "sine", .tune = 13.0f}}) == 1 &&
              problems(kick({}), {.roomSize = 1.5f}) == 1,
          "that check finds an unknown slot, Model, modifier and choice, anything out of range, and anything listed twice");
}

// Whether the processor has exactly this preset's kit. Prints what is different.
bool hasPreset(P& processor, const KitPreset& p, bool isPlaying)
{
    bool ok = true;
    const auto expect = [&](const juce::String& id, float wanted) {
        const float got = processor.parameters().getRawParameterValue(id)->load();
        if (std::fabs(got - wanted) > 1e-5f) {
            std::printf("       %s: %s is %g, not %g\n", p.id, id.toRawUTF8(), double(got), double(wanted));
            ok = false;
        }
    };
    const auto defaultOf = [&](const juce::String& id) {
        const auto* parameter = processor.parameters().getParameter(id);
        return parameter->convertFrom0to1(parameter->getDefaultValue());
    };
    for (const drum::KitSlotDef& def : drum::kKitSlots) {
        const auto line = std::find_if(p.slots.begin(), p.slots.end(),
                                       [&def](const KitPresetSlot& l) { return std::string_view(l.slotId) == def.id; });
        const bool listed = line != p.slots.end();
        const std::string_view wanted = listed ? std::string_view(line->modelId) : drum::ModelRegistry::kEmptyId;
        if (processor.requestedModelId(def.index) != wanted || (isPlaying && processor.activeModelId(def.index) != wanted)) {
            std::printf("       %s: %s has another Model\n", p.id, def.id);
            ok = false;
        }
        const auto id = [&def](const char* suffix) { return P::slotParamId(def.index, suffix); };
        expect(id("gain"), listed ? line->gain : 1.0f);
        expect(id("pan"), listed && line->pan ? *line->pan : defaultOf(id("pan")));
        expect(id("tune"), listed ? line->tune : 0.0f);
        expect(id("decay"), listed ? line->decay : 1.0f);
        expect(id("mute"), 0.0f);
        expect(id("solo"), 0.0f);
        const auto specs = processor.activeParamSpecs(def.index);
        for (std::size_t i = 0; i < specs.size(); ++i) {
            float norm = specs[i].defaultNorm;
            if (listed)
                for (const KitPresetMod& mod : line->mods)
                    if (std::string_view(mod.id) == specs[i].id)
                        norm = mod.toNorm(specs[i]).value_or(-1.0f);
            expect(P::slotModId(def.index, int(i)), norm);
        }
    }
    const std::pair<const char*, std::optional<float>> bus[] = {{P::kOverheadLevelId, p.bus.overheadLevel},
                                                                {P::kRoomLevelId, p.bus.roomLevel},
                                                                {P::kRoomSizeId, p.bus.roomSize},
                                                                {P::kBusCompAmountId, p.bus.busCompAmount},
                                                                {P::kSympatheticBleedId, p.bus.sympatheticBleed}};
    for (const auto& [id, level] : bus)
        expect(id, level.value_or(defaultOf(id)));
    return ok;
}

void checkPresetsLoad()
{
    struct HostSide final : juce::AudioProcessorListener {
        void audioProcessorParameterChanged(juce::AudioProcessor*, int, float) override {}
        void audioProcessorChanged(juce::AudioProcessor*, const ChangeDetails& details) override
        {
            changes += details.nonParameterStateChanged ? 1 : 0;
        }
        int changes = 0;
    };
    const int count = int(builtInKitPresets().size());
    for (const Dispatch& dispatch : kBothSteps) {
        Host host;
        host.start(dispatch);
        P& processor = host.processor;
        // What is the player's own.
        const std::pair<const char*, float> own[] = {{P::kMasterGainId, 0.4f}, {P::kVelocityId, 0.55f},
                                                     {P::kLoopPatternId, 3.0f}, {P::kLoopBpmId, 133.0f},
                                                     {P::kLoopSwingId, 0.25f},  {P::kDryBypassId, 1.0f}};
        for (const auto& [id, value] : own)
            host.set(id, value);
        processor.setSlotMidiNote(kSnare, 61);
        HostSide hostSide;
        processor.addListener(&hostSide);
        bool ok = processor.kitName().isEmpty() && !processor.kitEdited();
        int loads = 0;
        Stereo out;
        // Every preset after every other, over what the user has done to the last one.
        for (int from = 0; from < count; ++from)
            for (int to = 0; to < count; ++to)
                for (const int next : {from, to}) {
                    host.set(P::slotParamId(kKick, "mute"), 1.0f);
                    host.set(P::slotParamId(20, "solo"), 1.0f);
                    host.set(P::slotModId(kSnare, 2), 0.123f);
                    host.set(P::kRoomSizeId, 0.987f);
                    processor.selectModel(24, "sine");
                    ok = processor.loadKitPreset(next) && ok;
                    ++loads;
                    ok = host.run(3, out) && ok;
                    ok = hasPreset(processor, preset(next), true) && ok;
                    ok = ok && processor.kitName() == preset(next).name && !processor.kitEdited();
                }
        for (const auto& [id, value] : own)
            ok = ok && std::fabs(host.get(id) - value) < 1e-5f;
        ok = ok && processor.slotMidiNote(kSnare) == 61 && hostSide.changes >= loads;
        const Everything before(processor);
        ok = ok && !processor.loadKitPreset(-1) && !processor.loadKitPreset(count) && Everything(processor) == before;
        host.set(P::slotParamId(kKick, "tune"), 3.0f);
        ok = ok && processor.kitEdited();
        processor.loadKitPreset(0);
        ok = ok && !processor.kitEdited();
        processor.selectModel(kKick, "sine");
        ok = ok && processor.kitEdited();
        processor.removeListener(&hostSide);
        check(ok, stepName(dispatch) + ": each of the " + std::to_string(count) + " presets puts in all its Models and values "
                  "over any other's, and leaves the MIDI notes, master gain, Strike Velocity and loop alone");
    }

    // One that names a Model of another build.
    Host host;
    host.start({1, 2});
    host.processor.loadKitPreset({"test", "Test", "", {}, {{.slotId = "shell_0", .modelId = "no_such_model"},
                                                           {.slotId = "shell_1", .modelId = "shell_snare", .gain = 0.5f}}});
    Stereo out;
    host.run(2, out);
    const auto& p = host.processor;
    check(p.modelError(kKick).find("no_such_model") != std::string::npos && p.requestedModelId(kKick) == "no_such_model" &&
              p.activeModelId(kKick) == "none" && p.activeModelId(kSnare) == "shell_snare" && p.modelError(kSnare).empty() &&
              host.get(P::slotParamId(kSnare, "gain")) == 0.5f,
          "a preset's Model that this build lacks leaves its slot empty and says so, and the rest of the kit is there");
}

// ---- What a listener hears while a kit changes ------------------------------------------------------------------------------

// What is played while a kit changes: the kick once more, and a hand on all the cymbals.
juce::MidiBuffer playedDuring(int block)
{
    juce::MidiBuffer midi = block == 10 ? strike(36, 5) : juce::MidiBuffer();
    if (block == 20)
        midi.addEvent(juce::MidiMessage::channelPressureChange(10, 127), 3);
    return midi;
}

// Runs a callback on this thread at every single parameter change.
struct Interrupt final : juce::AudioProcessorListener {
    explicit Interrupt(Host& h) : host(h) { host.processor.addListener(this); }
    ~Interrupt() override { host.processor.removeListener(this); }
    void audioProcessorParameterChanged(juce::AudioProcessor*, int, float) override
    {
        ok = host.run(playedDuring(blocks++), out) && ok;
    }
    void audioProcessorChanged(juce::AudioProcessor*, const ChangeDetails&) override {}
    Host& host;
    Stereo out;
    int blocks = 0;
    bool ok = true;
};

const int kEveryPad[] = {36, 38, 48, 47, 43, 42, 49, 51, 57, 56};

juce::MidiBuffer strikeAll()
{
    juce::MidiBuffer midi;
    for (const int note : kEveryPad)
        midi.addEvent(juce::MidiMessage::noteOn(10, note, juce::uint8(100)), 0);
    return midi;
}

// Callbacks that come in the middle of the change play on as if there were none.
void checkWholeKitAtOnce()
{
    const juce::File file = juce::File::createTempFile("drumkit");
    juce::MemoryBlock state;
    {
        Host host;
        juce::String error;
        host.processor.loadKitPreset(2);
        host.processor.setSlotMidiNote(kKick, 60);
        host.processor.saveKitToFile(file, error);
        host.processor.getStateInformation(state);
    }
    const KitPreset quiet{"quiet", "Quiet", "", {}, {{.slotId = "shell_1", .modelId = "shell_snare"}}};
    const std::pair<const char*, std::function<void(P&)>> ways[] = {
        {"a preset", [](P& p) { p.loadKitPreset(2); }},
        {"a preset without a kick or cymbals", [&quiet](P& p) { p.loadKitPreset(quiet); }},
        {"a kit file", [&file](P& p) { juce::String error; p.loadKitFromFile(file, error); }},
        {"a saved state", [&state](P& p) { p.setStateInformation(state.getData(), int(state.getSize())); }}};
    for (const Dispatch& dispatch : kBothSteps)
        for (const auto& [way, change] : ways) {
            Stereo out[2];
            int during = 0;
            bool ok = true;
            for (const bool changes : {true, false}) {
                Host host;
                host.start(dispatch);
                host.processor.loadKitPreset(0);
                Stereo& o = out[changes ? 0 : 1];
                ok = host.run(3, o) && host.run(strikeAll(), o) && host.run(20, o) && ok;
                if (changes) {
                    Interrupt interrupt(host);
                    change(host.processor);
                    during = int(interrupt.out.left.size()) / host.blockSize;
                    o.left.insert(o.left.end(), interrupt.out.left.begin(), interrupt.out.left.end());
                    ok = ok && interrupt.ok;
                    // The next block to be rendered is all the new kit's.
                    ok = host.run(1 + (dispatch.step == 2 ? dispatch.latencyBlocks : 0), interrupt.out) && ok;
                    for (const drum::KitSlotDef& def : drum::kKitSlots)
                        ok = ok && host.processor.activeModelId(def.index) == host.processor.requestedModelId(def.index);
                } else
                    for (int b = 0; b < during; ++b)
                        ok = host.run(playedDuring(b), o) && ok;
            }
            // In Step 2 every callback plays a block that was asked for before, so this sees all but the last two.
            const bool same = out[0].left == out[1].left;
            const bool rings = std::any_of(out[1].left.end() - 256, out[1].left.end(), [](float v) { return v != 0.0f; });
            check(ok && same && during > 30 && rings,
                  stepName(dispatch) + ": " + way + " changes the whole kit at one block's start: " + std::to_string(during) +
                      " callbacks in the middle of it play on with the old one, bit for bit");
        }
    file.deleteFile();
}

// A Drum that has the same Model and settings in both kits.
void checkKeptDrums()
{
    const KitPresetSlot crash{.slotId = "cym_0", .modelId = "modal_cymbal_cpu", .gain = 0.8f, .mods = {{"bloomLevel", 0.5}}};
    const KitPreset one{"one", "One", "", {}, {crash, {.slotId = "shell_0", .modelId = "shell_kick"},
                                               {.slotId = "shell_1", .modelId = "shell_snare"}}};
    const KitPreset two{"two", "Two", "", {}, {crash, {.slotId = "shell_0", .modelId = "fdtd2d_surface"},
                                               {.slotId = "hat_0", .modelId = "hihat_modal"}}};
    for (const Dispatch& dispatch : kBothSteps) {
        Stereo out[2];
        bool ok = true;
        for (const bool changes : {false, true}) {
            Host host;
            host.start(dispatch);
            host.processor.loadKitPreset(one);
            Stereo& o = out[changes ? 1 : 0];
            ok = host.run(3, o) && host.run(strike(49, 7), o) && ok;
            for (int b = 0; b < 120; ++b) {
                if (changes && b % 10 == 5)
                    host.processor.loadKitPreset(b % 20 == 5 ? two : one);
                ok = host.run(1, o) && ok;
            }
        }
        check(ok && out[0] == out[1] && std::fabs(out[0].left.back()) > 0.0f,
              stepName(dispatch) + ": a Drum that keeps its Model and settings rings on through 12 changes of the kit around "
                                   "it, bit for bit");
    }
}

// The largest step between two samples when the kit changes under Drums that are ringing, against the largest one in
// the ringing before. The Drums that keep their Model get new settings, and the others fade out over a block.
void checkNoClicks()
{
    const int count = int(builtInKitPresets().size());
    const auto largestStep = [](const std::vector<float>& x, std::size_t from, std::size_t to) {
        float largest = 0.0f;
        for (std::size_t i = from; i < to; ++i)
            largest = std::max(largest, std::fabs(x[i] - x[i - 1]));
        return largest;
    };
    float worst = 0.0f;
    std::string where;
    bool ok = true;
    for (int from = 0; from < count; ++from)
        for (int to = 0; to < count; ++to) {
            if (from == to)
                continue;
            Host host;
            host.start({1, 2});
            host.processor.loadKitPreset(from);
            Stereo out;
            ok = host.run(3, out) && host.run(strikeAll(), out) && host.run(40, out) && ok;
            const std::size_t change = out.left.size();
            host.processor.loadKitPreset(to);
            ok = host.run(8, out) && ok;
            const float ratio = largestStep(out.left, change, out.left.size()) / largestStep(out.left, change - 4096, change);
            if (ratio > worst) {
                worst = ratio;
                where = std::string(preset(from).name) + " to " + preset(to).name;
            }
        }
    char text[200];
    std::snprintf(text, sizeof text, "a change between any two presets, 0.2 s into the ringing of all Drums, makes no larger "
                                     "step in the output than the ringing itself (at most %.2f of it: %s)",
                  double(worst), where.c_str());
    check(ok && worst < 1.5f, text);
}

// 200 changes at random under a loop that plays in real time, or as fast as a busy machine lets it: no callback comes
// before the worker is done with the last one.
void checkPresetStorm()
{
    const int count = int(builtInKitPresets().size());
    const auto inUse = [] {
        malloc_statistics_t stats{};
        malloc_zone_statistics(nullptr, &stats);
#if DRUM_COUNTS_FREED
        stats.size_in_use = 0;
#endif
        return double(stats.size_in_use) / 1e6;
    };
    for (const Dispatch& dispatch : kBothSteps) {
        Host host;
        host.start(dispatch);
        P& processor = host.processor;
        host.set(P::kLoopPatternId, 4.0f);
        host.set(P::kLoopPlayingId, 1.0f);
        std::atomic<bool> done{false}, bad{false};
        std::atomic<int> callbacks{0};
        std::atomic<float> peak{0.0f};
        double longest = 0.0;  // ms, in one processBlock()
        std::thread audio([&] {
            juce::AudioBuffer<float> buffer(2, host.blockSize);
            auto due = Clock::now();
            while (!done.load()) {
                juce::MidiBuffer midi;
                const auto start = Clock::now();
                processor.processBlock(buffer, midi);
                longest = std::max(longest, msSince(start));
                const float level = buffer.getMagnitude(0, host.blockSize);
                bad = bad || !std::isfinite(level) || level > 1.0f;
                peak = std::max(peak.load(), level);
                const int played = callbacks.fetch_add(1) + 1;
                bad = bad || (processor.dispatcher().isRunning() && !waitFor(processor.dispatcher(), std::uint64_t(played)));
                due += std::chrono::microseconds(5333);
                std::this_thread::sleep_until(due);
            }
        });
        std::mt19937 random(14);
        // Long enough for the last kit to be playing, and the one before to have faded out.
        const auto play = [&](int blocks) {
            const int until = callbacks.load() + blocks;
            while (callbacks.load() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        const auto settle = [&] {
            processor.loadKitPreset(0);
            play(12);
            processor.deleteRetiredModels();
            return inUse();
        };
        // Once through, so that whatever is made only once is there.
        for (int i = 0; i < count; ++i)
            processor.loadKitPreset(i), play(4);
        const double before = settle();
        std::vector<double> times;
        int last = 0;
        for (int n = 0; n < 200; ++n) {
            last = int(random() % unsigned(count));
            const auto start = Clock::now();
            processor.loadKitPreset(last);
            times.push_back(msSince(start));
            if (n % 10 == 0)
                processor.deleteRetiredModels();
            std::this_thread::sleep_for(std::chrono::microseconds(random() % 30000));
        }
        play(12);
        const bool whole = hasPreset(processor, preset(last), true);
        const double grown = settle() - before;
        done = true;
        audio.join();
        const auto status = processor.status();
        std::sort(times.begin(), times.end());
        char text[400];
        std::snprintf(text, sizeof text,
                      ": 200 random presets under a playing loop leave a whole kit, no NaN, no lost event and no leak (%d "
                      "callbacks, the longest %.2f ms; a preset takes %.1f ms, at most %.1f; memory %+.2f MB)",
                      callbacks.load(), longest, times[times.size() / 2], times.back(), grown);
        check(whole && !bad && peak > 0.01f && status.sanitized == 0 && status.droppedEvents == 0 &&
                  status.sizeMismatches == 0 && status.lateBlocks == 0 && status.droppedRequests == 0 &&
                  callbacks > 100 && host.get(P::kLoopPlayingId) == 1.0f && grown < 2.0,
              stepName(dispatch) + text);
    }
}

// ---- Files ------------------------------------------------------------------------------------------------------------------

// Any Model that needs no GPU, with any settings, in about half of the slots.
void scatterKit(P& processor, std::mt19937& random)
{
    std::vector<std::string> models{"none"};
    for (const auto& info : drum::ModelRegistry::list())
        if (!info.usesGpu)
            models.push_back(info.id);
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        processor.selectModel(s, random() % 2 == 0 ? "none" : models[random() % models.size()]);
        processor.setSlotMidiNote(s, random() % 3 == 0 ? int(random() % 128) : -1);
    }
    for (auto* p : processor.getParameters())
        p->setValueNotifyingHost(random() % 4 == 0 ? p->getDefaultValue() : float(random() % 1000003) / 1000002.0f);
}

juce::MemoryBlock bytesOf(const juce::String& text)
{
    return {text.toRawUTF8(), text.getNumBytesAsUTF8()};
}

void checkFileRoundTrip()
{
    const juce::File file = juce::File::createTempFile("drumkit"), again = juce::File::createTempFile("drumkit");
    std::mt19937 random(5);
    bool ok = true;
    int total = 0, inexact = 0;
    juce::int64 size = 0;
    for (int n = 0; n < 40; ++n) {
        Host one, other;
        juce::String error;
        scatterKit(one.processor, random);
        scatterKit(other.processor, random);
        one.set(P::kLoopPatternId, float(n % 5));  // the custom loop isn't in a kit
        one.processor.setDispatch({1, 2});
        other.processor.setDispatch({2, 3});
        other.set(P::kLoopPlayingId, float(n % 2));
        const auto wanted = parameterValues(one.processor);
        ok = one.processor.saveKitToFile(file, error) && error.isEmpty() && ok;
        ok = other.processor.loadKitFromFile(file, error) && error.isEmpty() && ok;
        for (const auto& [id, value] : parameterValues(other.processor))
            if (id == P::kLoopPlayingId)
                ok = ok && value == float(n % 2);
            else {
                ++total;
                inexact += value != wanted.at(id) ? 1 : 0;
            }
        for (int s = 0; s < drum::kTotalKitSlots; ++s)
            ok = ok && other.processor.requestedModelId(s) == one.processor.requestedModelId(s) &&
                 other.processor.slotMidiNote(s) == one.processor.slotMidiNote(s);
        ok = ok && other.processor.requestedDispatch() == Dispatch{2, 3};
        ok = ok && other.processor.kitName() == file.getFileName() && !other.processor.kitEdited();
        // Saved and loaded again, nothing moves any more.
        const auto loaded = parameterValues(other.processor);
        ok = other.processor.saveKitToFile(again, error) && other.processor.loadKitFromFile(again, error) && ok;
        ok = ok && parameterValues(other.processor) == loaded;
        size = std::max(size, file.getSize());
    }
    check(ok && inexact == 0,
          "40 kits of any Models, MIDI notes and settings come back from a file exactly, without the dispatch and without "
          "starting or stopping the loop (" + std::to_string(inexact) + " of " + std::to_string(total) +
              " values differ; up to " + std::to_string(size / 1000) + " kB)");

    // The file that was there must outlive a save that fails.
    Host host;
    juce::String error;
    const juce::String kept = file.loadFileAsString();
    const juce::File nowhere = file.getSiblingFile("no such folder").getChildFile("kit.drumkit");
    ok = !host.processor.saveKitToFile(nowhere, error) && error.isNotEmpty() && host.processor.kitName().isEmpty();
    ok = ok && !host.processor.loadKitFromFile(nowhere, error) && error.isNotEmpty();
    check(ok && file.loadFileAsString() == kept, "a kit that can't be written or opened says so");
    file.deleteFile();
    again.deleteFile();
}

// Loads `text` as a file into a kit that must not change, and returns the reason it was refused, or "" if it wasn't or
// if anything did change.
juce::String refusal(Host& host, const juce::MemoryBlock& data)
{
    static const juce::File file = juce::File::createTempFile("drumkit");
    file.replaceWithData(data.getData(), data.getSize());
    const Everything before(host.processor);
    juce::String error;
    const bool loaded = host.processor.loadKitFromFile(file, error);
    const bool same = Everything(host.processor) == before;
    file.deleteFile();
    if (!loaded && !same)
        std::printf("       a refused file changed the kit\n");
    return !loaded && same ? error : juce::String();
}

void checkBadFiles()
{
    Host host;
    host.start({1, 2});
    P& processor = host.processor;
    processor.loadKitPreset(1);
    processor.setSlotMidiNote(kSnare, 70);
    host.set(P::slotParamId(kCrash, "tune"), 1.25f);
    juce::String error;
    const juce::File file = juce::File::createTempFile("drumkit");
    processor.saveKitToFile(file, error);
    const juce::String good = file.loadFileAsString();
    // Any good file would change this one.
    processor.loadKitPreset(3);
    processor.startMidiLearn(kRide);

    // Cut short anywhere: at each of the first and last 300 bytes, and at every 211th in between.
    bool ok = true;
    int cuts = 0;
    const auto whole = bytesOf(good.trimEnd());
    const std::size_t lastPart = whole.getSize() - 300;
    for (std::size_t length = 0; length < whole.getSize();
         length = length < 300 || length >= lastPart ? length + 1 : std::min(length + 211, lastPart)) {
        ok = refusal(host, {whole.getData(), length}).isNotEmpty() && ok;
        ++cuts;
    }
    check(ok && whole.getSize() > 1000 && cuts > 600, "a kit file that is cut short, at any of " + std::to_string(cuts) +
                                " places, is refused with a reason, and changes nothing");

    // Damaged in one place.
    const auto with = [&good](const juce::String& from, const juce::String& to) {
        if (!good.contains(from))
            std::printf("       the test file has no %s\n", from.toRawUTF8());
        return bytesOf(good.contains(from) ? good.replaceFirstOccurrenceOf(from, to) : juce::String());
    };
    const juce::String slot = good.fromFirstOccurrenceOf("<SLOT", true, false).upToFirstOccurrenceOf("</SLOT>", true, false);
    const juce::String gain = good.fromFirstOccurrenceOf("<PARAM id=\"cym_0_gain\"", true, false)
                                  .upToFirstOccurrenceOf("/>", true, false);
    const juce::String mod = good.fromFirstOccurrenceOf("<MOD", true, false).upToFirstOccurrenceOf("/>", true, false);
    const auto gainOf = [&](const char* value) {
        return with(gain, "<PARAM id=\"cym_0_gain\" value=\"" + juce::String(value) + "\"/>");
    };
    const auto noteOf = [&](const char* value) { return with("midiNote=\"70\"", "midiNote=\"" + juce::String(value) + "\""); };
    juce::String deep = "<DRUMKIT version=\"1\">";
    for (int i = 0; i < 100000; ++i)
        deep << "<A>";
    juce::MemoryBlock state, noise(5000), huge = whole;
    processor.getStateInformation(state);
    std::mt19937 random(3);
    for (auto& byte : noise)
        byte = char(random());
    huge.setSize(std::size_t(3) << 20, true);
    std::fill(huge.begin() + std::ptrdiff_t(whole.getSize()), huge.end(), ' ');
    const std::pair<const char*, juce::MemoryBlock> files[] = {
        {"nothing", {}},
        {"noise", noise},
        {"a saved state", state},
        {"text", bytesOf("drum kit")},
        {"another XML", bytesOf("<SONG><DRUMKIT version=\"1\"></DRUMKIT></SONG>")},
        {"3 MB", huge},
        {"100000 nested tags", bytesOf(deep + "</DRUMKIT>")},
        {"an entity bomb", bytesOf("<!DOCTYPE d [<!ENTITY a \"aaaaaaaaaa\"><!ENTITY b \"&a;&a;&a;&a;&a;&a;&a;&a;\">"
                                   "<!ENTITY c \"&b;&b;&b;&b;&b;&b;&b;&b;\">]><DRUMKIT version=\"1\">&c;</DRUMKIT>")},
        {"a newer version", with("version=\"1\"", "version=\"2\"")},
        {"no version", with(" version=\"1\"", "")},
        {"version 0", with("version=\"1\"", "version=\"0\"")},
        {"version x", with("version=\"1\"", "version=\"x\"")},
        {"a missing slot", with(slot, "")},
        {"a slot twice", with(slot, slot + slot)},
        {"an unknown slot", with("SLOT id=\"shell_0\"", "SLOT id=\"shell_99\"")},
        {"a slot without a Model", with(" model=\"shell_kick\"", "")},
        {"a Model of odd letters", with("model=\"shell_kick\"", "model=\"../shell kick\"")},
        {"a Model of 1000 letters", with("model=\"shell_kick\"", "model=\"" + juce::String::repeatedString("m", 1000) + "\"")},
        {"note 128", noteOf("128")},
        {"note -1", noteOf("-1")},
        {"note 3.5", noteOf("3.5")},
        {"note x", noteOf("x")},
        {"an empty note", noteOf("")},
        {"note 1e300", noteOf("1e300")},
        {"a modifier 8", with(mod, "<MOD index=\"8\" id=\"beater\" value=\"1\"/>")},
        {"a modifier -1", with(mod, "<MOD index=\"-1\" id=\"beater\" value=\"1\"/>")},
        {"a modifier that is no number", with(mod, "<MOD index=\"0\" id=\"beater\" value=\"nan\"/>")},
        {"a modifier of 1e300", with(mod, "<MOD index=\"0\" id=\"beater\" value=\"1e300\"/>")},
        {"a modifier without a name", with(mod, "<MOD index=\"0\" value=\"1\"/>")},
        {"nine modifiers", with(mod, juce::String::repeatedString(mod, 9))},
        {"gain nan", gainOf("nan")},
        {"gain inf", gainOf("inf")},
        {"gain 1e300", gainOf("1e300")},
        {"gain 2.5", gainOf("2.5")},
        {"gain -0.1", gainOf("-0.1")},
        {"gain loud", gainOf("loud")},
        {"an empty gain", gainOf("")}};
    std::string accepted;
    for (const auto& [what, data] : files) {
        const juce::String reason = refusal(host, data);
        if (reason.isEmpty())
            accepted += std::string(accepted.empty() ? "" : ", ") + what;
    }
    if (!accepted.empty())
        std::printf("       not refused: %s\n", accepted.c_str());
    const juce::String newer = refusal(host, with("version=\"1\"", "version=\"2\""));
    check(accepted.empty() && newer.contains("newer") && refusal(host, gainOf("2.5")).contains("Gain"),
          "each of " + std::to_string(std::size(files)) + " files that are something else, damaged, out of range or newer is "
          "refused with a reason, and changes nothing");

    // One to four bytes changed at random. Either it is refused and changes nothing, or it is a kit.
    int refused = 0, loads = 0;
    ok = true;
    for (int n = 0; n < 600; ++n) {
        auto damaged = whole;
        for (unsigned i = 0; i <= random() % 4; ++i)
            damaged[int(random() % damaged.getSize())] = char(random() % 3 == 0 ? random() : 32 + random() % 95);
        file.replaceWithData(damaged.getData(), damaged.getSize());
        const Everything before(processor);
        if (processor.loadKitFromFile(file, error)) {
            ++loads;
            for (const auto& [id, value] : parameterValues(processor)) {
                const auto& range = processor.parameters().getParameter(id)->getNormalisableRange();
                ok = ok && value >= range.start && value <= range.end;
            }
            Stereo out;
            ok = host.run(strikeAll(), out) && host.run(3, out) && ok;
            processor.loadKitPreset(3);
        } else {
            ++refused;
            ok = ok && error.isNotEmpty() && Everything(processor) == before;
        }
    }
    check(ok && refused > 50 && loads > 50 && processor.status().sanitized == 0,
          "of 600 files with a few bytes changed at random, " + std::to_string(refused) +
              " are refused and change nothing, and the others are kits that play");
    file.deleteFile();
}

// Files that a careful reader takes, although something in them is unusual.
void checkOddFiles()
{
    const juce::File file = juce::File::createTempFile("drumkit");
    juce::String error;
    Host saver;
    saver.processor.loadKitPreset(0);
    saver.set(P::slotParamId(kCrash, "gain"), 0.5f);
    saver.set(P::slotParamId(kRide, "gain"), 0.5f);
    saver.set(P::kLoopBpmId, 97.0f);
    saver.processor.saveKitToFile(file, error);
    const juce::String good = file.loadFileAsString();
    const auto line = [&good](const juce::String& id) {
        return good.fromFirstOccurrenceOf("<PARAM id=\"" + id + "\"", true, false).upToFirstOccurrenceOf("/>", true, false);
    };
    const auto load = [&](Host& host, const juce::String& text) {
        file.replaceWithData(text.toRawUTF8(), text.getNumBytesAsUTF8());
        const bool ok = host.processor.loadKitFromFile(file, error);
        if (!ok)
            std::printf("       refused: %s\n", error.toRawUTF8());
        return ok;
    };

    // JUCE leaves the value out of a parameter that is at its default. The gains' is 1, not 0.
    Host host;
    host.set(P::slotParamId(kCrash, "gain"), 0.25f);
    host.set(P::slotParamId(kRide, "gain"), 0.25f);
    bool ok = load(host, good.replace(line("cym_0_gain"), "<PARAM id=\"cym_0_gain\"/>")
                             .replace(line("cym_1_gain"), "")
                             .replace(line("masterGain"), line("masterGain") + "<PARAM id=\"flux\" value=\"9\"/><NEW/>"
                                                                               "<PARAM id=\"loopPlaying\" value=\"1\"/>"));
    check(ok && host.get(P::slotParamId(kCrash, "gain")) == 1.0f && host.get(P::slotParamId(kRide, "gain")) == 1.0f &&
              host.get(P::kLoopPlayingId) == 0.0f,
          "a parameter that a kit file has without a value, or not at all, goes to its default; one that nobody knows is no "
          "matter, and none starts the loop");

    // A later Model may have moved a modifier, or changed its range: its name and unit still find it.
    const auto kickSpecs = saver.processor.activeParamSpecs(kKick);
    const int muffling = drum::findParam(kickSpecs, "muffling");
    const juce::String mod = "<MOD index=\"" + juce::String(muffling) + "\" id=\"muffling\"";
    const juce::String saved = good.fromFirstOccurrenceOf(mod, true, false).upToFirstOccurrenceOf("/>", true, false);
    ok = load(host, good.replaceFirstOccurrenceOf(saved, "<MOD index=\"7\" id=\"muffling\" value=\"0.7\"/>"));
    const float moved = host.get(P::slotModId(kKick, muffling));
    ok = load(host, good.replaceFirstOccurrenceOf(saved, "<MOD index=\"7\" id=\"plating\" value=\"0.7\"/>")) && ok;
    const auto& spec = kickSpecs[std::size_t(muffling)];
    // One beyond its range, of any kind, goes to the end of it.
    for (const char* value : {"5", "-5", "1e29", "-1e29"}) {
        juce::String text = good;
        for (const auto& s : kickSpecs) {
            const juce::String start = "id=\"" + juce::String(s.id) + "\" value=\"";
            const juce::String old =
                start + good.fromFirstOccurrenceOf(start, false, false).upToFirstOccurrenceOf("\"", true, false);
            text = text.replaceFirstOccurrenceOf(old, start + value + "\"");
        }
        ok = load(host, text) && ok;
        for (int i = 0; i < int(kickSpecs.size()); ++i) {
            const float norm = host.get(P::slotModId(kKick, i));
            ok = ok && norm >= 0.0f && norm <= 1.0f &&
                 norm == kickSpecs[std::size_t(i)].toNorm(juce::String(value).getFloatValue());
        }
    }
    ok = load(host, good.replaceFirstOccurrenceOf(saved, "<MOD index=\"7\" id=\"plating\" value=\"0.7\"/>")) && ok;
    check(ok && std::fabs(spec.fromNorm(moved) - 0.7f) < 1e-5f &&
              std::fabs(host.get(P::slotModId(kKick, muffling)) - spec.defaultNorm) < 1e-6f,
          "a modifier is found by its name and unit, wherever it was when the kit was saved; a new one is at its default, and "
          "one beyond its range at the end of it");

    // A Model that this build lacks. What it was, and its settings, are saved again with the kit.
    ok = load(host, good.replace("model=\"shell_kick\"", "model=\"shell_from_2030\""));
    ok = ok && host.processor.requestedModelId(kKick) == "shell_from_2030" && !host.processor.modelError(kKick).empty() &&
         host.processor.modelError(kSnare).empty() && host.processor.requestedModelId(kSnare) == "shell_snare";
    ok = ok && host.processor.saveKitToFile(file, error);
    const juce::String savedAgain = file.loadFileAsString();
    ok = ok && savedAgain.contains("model=\"shell_from_2030\"");
    ok = load(host, savedAgain.replace("shell_from_2030", "shell_kick")) && ok;
    bool same = host.processor.modelError(kKick).empty();
    for (int i = 0; i < int(kickSpecs.size()); ++i)
        same = same && host.get(P::slotModId(kKick, i)) == saver.get(P::slotModId(kKick, i));
    check(ok && same, "a kit file's Model that this build lacks leaves its slot empty and says so, and saving the kit again "
                      "loses neither it nor its settings");

    // The custom loop isn't in the file, and without one its pattern would be silence.
    saver.set(P::kLoopPatternId, float(drum::kCustomLoopPattern));
    saver.processor.saveKitToFile(file, error);
    host.set(P::kLoopPatternId, 2.0f);
    host.set(P::kLoopBpmId, 111.0f);
    ok = host.processor.loadKitFromFile(file, error) && host.get(P::kLoopPatternId) == 2.0f &&
         host.get(P::kLoopBpmId) == 111.0f;
    const drum::LoopEvent beat[] = {{0.0, 36, 1.0f, false, false}};
    ok = host.processor.loadCustomLoop(beat, 1.0, "beat") && ok;
    ok = host.processor.loadKitFromFile(file, error) && ok;
    check(ok && host.get(P::kLoopPatternId) == float(drum::kCustomLoopPattern) && host.get(P::kLoopBpmId) == 97.0f,
          "a kit file saved with a custom loop doesn't pick the custom pattern where no loop is loaded");
    file.deleteFile();
}

// ---- MIDI Learn -------------------------------------------------------------------------------------------------------------

// Writes down the sample and the Articulation of its Strikes.
struct StrikeLog final : drum::DrumModel {
    using Log = std::vector<std::pair<int, drum::Articulation>>;
    explicit StrikeLog(std::shared_ptr<Log> l) : log(std::move(l)) {}
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const drum::ModelEvent> events, const drum::ModelParams&) override
    {
        for (const auto& e : events)
            if (e.type == drum::ModelEventType::Strike)
                log->emplace_back(e.sampleOffset, e.articulation);
        std::fill_n(out, numSamples, 0.0f);
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
    std::shared_ptr<Log> log;
};

constexpr int kNoNote = 5;  // a slot that no note plays by default

struct LearningKit {
    Host host;
    std::map<int, std::shared_ptr<StrikeLog::Log>> logs;
    Stereo out;

    explicit LearningKit(Dispatch dispatch)
    {
        host.open({}, dispatch);
        for (const int s : {kKick, kSnare, kNoNote, kHat, kCrash, kCowbell}) {
            logs[s] = std::make_shared<StrikeLog::Log>();
            host.processor.installModel(s, "sine", std::make_unique<StrikeLog>(logs[s]));
        }
        host.run(1, out);
    }
    // Plays one note and returns the only slot it Struck, -1 if none, or -2 if several.
    int play(int note, int sample = 9)
    {
        for (auto& [s, log] : logs)
            log->clear();
        host.run(strike(note, sample), out);
        int struck = -1;
        for (auto& [s, log] : logs)
            if (!log->empty())
                struck = struck == -1 && log->size() == 1 && log->front().first == sample ? s : -2;
        return struck;
    }
};

void checkLearning()
{
    for (const Dispatch& dispatch : kBothSteps) {
        LearningKit kit(dispatch);
        P& p = kit.host.processor;
        bool ok = p.midiLearnSlot() == -1 && kit.play(64) == -1;

        // A note nobody has. It Strikes the slot at once, in its own place, and from then on.
        p.startMidiLearn(kSnare);
        ok = ok && p.midiLearnSlot() == kSnare && kit.play(64, 77) == kSnare;
        ok = ok && kit.logs[kSnare]->front().second == drum::Articulation::Center;
        p.applyLearnedNote();
        ok = ok && p.midiLearnSlot() == -1 && p.slotMidiNote(kSnare) == 64 && p.lastLearnedNote().slotIndex == kSnare &&
             p.lastLearnedNote().takenFrom == -1 && p.lastLearnedNote().count == 1;
        ok = ok && kit.play(64) == kSnare && kit.play(38) == -1 && kit.play(40) == kSnare;
        ok = ok && p.slotMidiNote(kNoNote) == -1;
        p.startMidiLearn(kNoNote);
        ok = ok && kit.play(66) == kNoNote && kit.logs[kNoNote]->front().second == drum::Articulation::Default;
        p.applyLearnedNote();
        ok = ok && p.slotMidiNote(kNoNote) == 66 && kit.play(66) == kNoNote;
        // Two notes in one block: the first is learned, the second is an ordinary one.
        p.startMidiLearn(kCrash);
        juce::MidiBuffer two = strike(65, 3);
        two.addEvent(juce::MidiMessage::noteOn(10, 36, juce::uint8(90)), 4);
        for (auto& [s, log] : kit.logs)
            log->clear();
        ok = kit.host.run(two, kit.out) && ok;
        p.applyLearnedNote();
        ok = ok && p.slotMidiNote(kCrash) == 65 && kit.logs[kCrash]->size() == 1 && kit.logs[kKick]->size() == 1;
        check(ok, stepName(dispatch) + ": the next note played becomes the learning slot's own, and Strikes it at once");

        // Not a note off, a controller, a pressure, or a loop's note.
        p.startMidiLearn(kCowbell);
        juce::MidiBuffer others;
        others.addEvent(juce::MidiMessage::noteOff(10, 70), 0);
        others.addEvent(juce::MidiMessage::noteOn(10, 71, juce::uint8(0)), 1);
        others.addEvent(juce::MidiMessage::controllerEvent(10, 4, 60), 2);
        others.addEvent(juce::MidiMessage::aftertouchChange(10, 72, 60), 3);
        others.addEvent(juce::MidiMessage::pitchWheel(10, 60), 4);
        ok = kit.host.run(others, kit.out);
        kit.host.set(P::kLoopPlayingId, 1.0f);
        ok = kit.host.run(100, kit.out) && ok;
        kit.host.set(P::kLoopPlayingId, 0.0f);
        ok = kit.host.run(2, kit.out) && ok;
        p.applyLearnedNote();
        ok = ok && p.midiLearnSlot() == kCowbell && p.lastLearnedNote().count == 3 && kit.logs[kKick]->size() > 1;
        // One slot at a time, and it can be called off at any moment, even after the note.
        p.startMidiLearn(kHat);
        ok = ok && p.midiLearnSlot() == kHat;
        p.startMidiLearn(-1);
        p.startMidiLearn(drum::kTotalKitSlots);
        ok = ok && p.midiLearnSlot() == kHat;
        p.cancelMidiLearn();
        ok = ok && p.midiLearnSlot() == -1 && kit.play(73) == -1;
        p.startMidiLearn(kHat);
        ok = ok && kit.play(73) == kHat;
        p.cancelMidiLearn();
        p.applyLearnedNote();
        ok = ok && kit.play(73) == -1 && p.lastLearnedNote().count == 3 &&
             p.slotMidiNote(kHat) == drum::kKitSlots[std::size_t(kHat)].defaultMidiNote;
        check(ok, stepName(dispatch) + ": only a note-on that is played teaches, one slot learns at a time, and it can be "
                                       "called off even after the note");

        // Notes that somebody has.
        const auto learn = [&](int s, int note) {
            p.startMidiLearn(s);
            const bool struck = kit.play(note) == s;
            p.applyLearnedNote();
            return struck && p.slotMidiNote(s) == note && p.midiNoteSlot(note) == s && kit.play(note) == s;
        };
        ok = learn(kCowbell, 36) && p.lastLearnedNote().takenFrom == kKick;  // the kick's default
        ok = ok && p.midiNoteSlot(p.slotMidiNote(kKick)) == kCowbell;
        ok = learn(kHat, 36) && p.lastLearnedNote().takenFrom == kCowbell && ok;  // and then the cowbell's own
        ok = ok && p.slotMidiNote(kCowbell) == 56 && kit.play(56) == kCowbell;
        ok = learn(kHat, 36) && p.lastLearnedNote().takenFrom == -1 && ok;  // the one it has already
        ok = learn(kKick, 36) && p.lastLearnedNote().takenFrom == kHat && ok;  // and back
        ok = ok && kit.play(42) == kHat;
        check(ok, stepName(dispatch) + ": a note that is learned leaves the slot it played, which goes back to its own "
                                       "default, and both can be told");

        // Loops go by the same notes. Learned ones are saved, in the state and in a file; a preset leaves them.
        ok = learn(kCrash, 38);
        for (auto& [s, log] : kit.logs)
            log->clear();
        kit.host.set(P::kLoopPatternId, 0.0f);
        kit.host.set(P::kLoopPlayingId, 1.0f);
        ok = kit.host.run(400, kit.out) && ok;
        kit.host.set(P::kLoopPlayingId, 0.0f);
        ok = ok && kit.logs[kCrash]->size() >= 2;  // the backbeat, which was the snare's
        juce::MemoryBlock state;
        p.getStateInformation(state);
        const juce::File file = juce::File::createTempFile("drumkit");
        juce::String error;
        ok = p.saveKitToFile(file, error) && ok;
        Host fromState, fromFile;
        fromState.processor.startMidiLearn(kRide);
        fromState.processor.setStateInformation(state.getData(), int(state.getSize()));
        fromFile.processor.startMidiLearn(kRide);
        ok = fromFile.processor.loadKitFromFile(file, error) && ok;
        file.deleteFile();
        for (Host* host : {&fromState, &fromFile})
            ok = ok && host->processor.slotMidiNote(kCrash) == 38 && host->processor.midiNoteSlot(38) == kCrash &&
                 host->processor.midiLearnSlot() == -1;
        p.startMidiLearn(kRide);
        p.loadKitPreset(1);
        ok = ok && p.slotMidiNote(kCrash) == 38 && p.midiLearnSlot() == kRide;
        check(ok, stepName(dispatch) + ": loops play the learned notes, a saved state and a kit file have them, and a preset "
                                       "keeps them");
    }

    // A learned snare pad plays "Center". The snare's own "Default" is the same Strike.
    Stereo out[2];
    for (int i = 0; i < 2; ++i) {
        Host host;
        host.open({{kSnare, "shell_snare"}}, {1, 2});
        host.processor.pushUiEvent(kSnare, {.type = drum::ModelEventType::Strike,
                                            .velocity = 0.7f,
                                            .articulation = i == 0 ? drum::Articulation::Default : drum::Articulation::Center});
        host.run(60, out[i]);
    }
    check(out[0] == out[1] && std::fabs(out[0].left[300]) > 0.0f,
          "a learned snare pad's Strike (Center) is the snare's Default one, bit for bit");
}

// Learning starts, is called off and is applied while notes pour in on another thread.
void checkLearningThreads()
{
    Host host;
    host.blockSize = 32;
    host.open({}, {1, 2});
    P& p = host.processor;
    std::atomic<bool> done{false};
    std::atomic<int> callbacks{0};
    std::thread audio([&] {
        juce::AudioBuffer<float> buffer(2, host.blockSize);
        for (int n = 0; !done.load(); ++n) {
            juce::MidiBuffer midi = strike(60 + n % 40, 1);
            p.processBlock(buffer, midi);
            callbacks.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(3));
        }
    });
    int learned = 0, calledOff = 0;
    bool ok = true;
    std::mt19937 random(9);
    for (int n = 0; n < 6000; ++n) {
        const int slot = int(random() % unsigned(drum::kTotalKitSlots)), before = p.lastLearnedNote().count;
        p.startMidiLearn(slot);
        if (n % 3 == 0)
            std::this_thread::sleep_for(std::chrono::microseconds(random() % 40));
        if (n % 2 == 0) {
            p.cancelMidiLearn();
            p.applyLearnedNote();
            ok = ok && p.lastLearnedNote().count == before && p.midiLearnSlot() == -1;
            ++calledOff;
        } else {
            p.applyLearnedNote();
            if (p.lastLearnedNote().count != before) {
                ++learned;
                const auto& note = p.lastLearnedNote();
                ok = ok && note.count == before + 1 && note.slotIndex == slot && note.midiNote >= 60 && note.midiNote < 100 &&
                     p.slotMidiNote(slot) == note.midiNote && p.midiNoteSlot(note.midiNote) == slot;
            }
        }
    }
    done = true;
    audio.join();
    check(ok && learned > 100, "learning that starts 6000 times under running callbacks gives the right slot its note " +
                                   std::to_string(learned) + " times, and none of " + std::to_string(calledOff) +
                                   " that were called off");
}

// ---- Plug-ins ---------------------------------------------------------------------------------------------------------------

void checkPlugIn()
{
    juce::MemoryBlock state;
    {
        Host standalone;
        standalone.processor.setDispatch({2, 3});
        standalone.processor.getStateInformation(state);
    }
    for (const auto type : {juce::AudioProcessor::wrapperType_AudioUnit, juce::AudioProcessor::wrapperType_VST3}) {
        juce::AudioProcessor::setTypeOfNextNewPlugin(type);
        Host host;
        juce::AudioProcessor::setTypeOfNextNewPlugin(juce::AudioProcessor::wrapperType_Undefined);
        P& p = host.processor;
        bool ok = p.isPlugIn() && p.requestedDispatch().step == 1;
        p.setStateInformation(state.getData(), int(state.getSize()));
        ok = ok && p.requestedDispatch().step == 1;
        host.start({2, 2});
        ok = ok && p.requestedDispatch().step == 1 && !p.dispatcher().isRunning() && p.getLatencySamples() == 0 &&
             !p.dispatchNeedsRestart();
        // A host's blocks: any size up to the one it announced.
        std::mt19937 random(2);
        float peak = 0.0f;
        for (int b = 0; b < 400; ++b) {
            juce::AudioBuffer<float> buffer(2, 1 + int(random() % unsigned(host.blockSize)));
            juce::MidiBuffer midi;
            if (b % 40 == 0)
                midi = strike(kEveryPad[std::size_t(b / 40)], buffer.getNumSamples() - 1);
            p.processBlock(buffer, midi);
            peak = std::max(peak, buffer.getMagnitude(0, buffer.getNumSamples()));
        }
        const auto status = p.status();
        check(ok && peak > 0.01f && status.sizeMismatches == 0 && status.lateBlocks == 0 && status.sanitized == 0,
              std::string(type == juce::AudioProcessor::wrapperType_VST3 ? "a VST3" : "an AU") +
                  " runs Step 1 with no latency, whatever a saved state asks for, and plays blocks of any size");
    }
    Host host;
    check(!host.processor.isPlugIn(), "the Standalone keeps its Step 2");

    // Two of them in one process, each on its own thread, as a host has them.
    const auto playAlone = [](int kit, Stereo& out) {
        Host one;
        one.start({1, 2});
        one.processor.loadKitPreset(kit);
        std::thread audio([&] {
            for (int b = 0; b < 200; ++b)
                one.run(b % 40 == 2 ? strikeAll() : juce::MidiBuffer(), out);
        });
        audio.join();
    };
    Stereo alone[2], together[2];
    playAlone(0, alone[0]);
    playAlone(3, alone[1]);
    {
        juce::AudioProcessor::setTypeOfNextNewPlugin(juce::AudioProcessor::wrapperType_VST3);
        Host hosts[2];
        juce::AudioProcessor::setTypeOfNextNewPlugin(juce::AudioProcessor::wrapperType_Undefined);
        std::vector<std::thread> threads;
        for (int i = 0; i < 2; ++i) {
            hosts[i].start({1, 2});
            hosts[i].processor.loadKitPreset(3 * i);
        }
        for (int i = 0; i < 2; ++i)
            threads.emplace_back([&, i] {
                for (int b = 0; b < 200; ++b)
                    hosts[i].run(b % 40 == 2 ? strikeAll() : juce::MidiBuffer(), together[i]);
            });
        for (auto& thread : threads)
            thread.join();
    }
    check(alone[0] == together[0] && alone[1] == together[1] && !(alone[0] == alone[1]),
          "two of them in one process play at the same time just as each does alone, bit for bit");
}

} // namespace

void checkPresets()
{
    checkPresetData();
    checkPresetsLoad();
    checkWholeKitAtOnce();
    checkKeptDrums();
    checkNoClicks();
    checkPresetStorm();
    checkFileRoundTrip();
    checkBadFiles();
    checkOddFiles();
    checkLearning();
    checkLearningThreads();
    checkPlugIn();
}

} // namespace dispatch_test
