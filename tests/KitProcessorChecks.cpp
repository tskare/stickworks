// dispatch_test's checks of the kit: what reaches each slot and when, what comes out, loops, swaps, saved state and
// allocations. Most use the Models below instead of real ones, because those can tell exactly what they were given and
// their sound can be told apart in the mix; they go in through StickworksProcessor::installModel().

#include "DispatchTest.h"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <random>

namespace dispatch_test {
namespace {

using drum::Articulation;
using drum::ControlId;
using drum::ModelEvent;
using drum::ModelEventType;
using Dispatch = StickworksProcessor::Dispatch;
using P = StickworksProcessor;

const Dispatch kBothSteps[] = {{1, 2}, {2, 2}};

std::string stepName(const Dispatch& d)
{
    return "Step " + std::to_string(d.step);
}

// ---- Models for testing --------------------------------------------------------------------------------------------------

// Plays the constant `level`, and writes down every event with its sample since prepare().
struct Probe final : drum::DrumModel {
    struct Heard {
        std::int64_t sample;
        ModelEvent event;
    };
    struct Log {
        std::vector<Heard> events;
        drum::ModelParams params;  // the last block's
    };

    explicit Probe(std::shared_ptr<Log> l, float outputLevel = 0.0f) : log(std::move(l)), level(outputLevel) {}
    void prepare(double, int) override { position = 0; }
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent> events, const drum::ModelParams& params) override
    {
        for (const ModelEvent& e : events)
            log->events.push_back({position + e.sampleOffset, e});
        log->params = params;
        position += numSamples;
        std::fill_n(out, numSamples, level);
    }
    double lastGpuTimeSeconds() const override { return 0.0; }

    std::shared_ptr<Log> log;
    float level;
    std::int64_t position = 0;
};

// A decaying pulse, exactly 0 once it is over. It says so with isIdle(), or keeps that to itself.
struct Pulse final : drum::DrumModel {
    Pulse(bool tells, std::shared_ptr<int> count) : tellsIdle(tells), renders(std::move(count)) {}
    void prepare(double, int) override { level = 0.0f; }
    void reset() override { level = 0.0f; }
    void render(float* out, int numSamples, std::span<const ModelEvent> events, const drum::ModelParams&) override
    {
        ++*renders;
        for (int i = 0; i < numSamples; ++i) {
            for (const ModelEvent& e : events)
                if (e.sampleOffset == i && e.type == ModelEventType::Strike)
                    level = e.velocity;
            out[i] = level;
            level = std::fabs(level) > 1e-3f ? level * -0.995f : 0.0f;
        }
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return tellsIdle && level == 0.0f; }

    bool tellsIdle;
    std::shared_ptr<int> renders;
    float level = 0.0f;
};

// Not a number, or infinite, on every third sample.
struct Broken final : drum::DrumModel {
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent>, const drum::ModelParams&) override
    {
        for (int i = 0; i < numSamples; ++i)
            out[i] = i % 3 != 0 ? 0.0f
                                : (i % 2 == 0 ? std::numeric_limits<float>::quiet_NaN()
                                              : -std::numeric_limits<float>::infinity());
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
};

// A parameter's value, which JUCE has rounded on its way to 0..1 and back.
bool near(float a, float b)
{
    return std::fabs(a - b) < 1e-6f;
}

juce::MemoryBlock save(Host& host)
{
    juce::MemoryBlock state;
    host.processor.getStateInformation(state);
    return state;
}

// ---- MIDI ------------------------------------------------------------------------------------------------------------------

struct Midi {
    juce::MidiBuffer buffer;
    Midi& note(int number, int sample, int velocity = 100)
    {
        buffer.addEvent(juce::MidiMessage::noteOn(10, number, juce::uint8(velocity)), sample);
        return *this;
    }
    Midi& controller(int number, int value, int sample)
    {
        buffer.addEvent(juce::MidiMessage::controllerEvent(10, number, value), sample);
        return *this;
    }
    Midi& polyPressure(int number, int value, int sample)
    {
        buffer.addEvent(juce::MidiMessage::aftertouchChange(10, number, value), sample);
        return *this;
    }
    Midi& channelPressure(int value, int sample)
    {
        buffer.addEvent(juce::MidiMessage::channelPressureChange(10, value), sample);
        return *this;
    }
};

// A Probe in each of these slots, and nothing in the others.
struct ProbedKit {
    Host host;
    std::array<std::shared_ptr<Probe::Log>, std::size_t(drum::kTotalKitSlots)> logs;
    Stereo out;

    ProbedKit(const std::vector<int>& slots, Dispatch dispatch)
    {
        host.open({}, dispatch);
        for (auto& log : logs)
            log = std::make_shared<Probe::Log>();
        for (int s : slots)
            install(s);
        // One block, for the slots to take their Models over; sample 0 of the checks is the next block's.
        host.run(1, out);
        clear();
    }
    void install(int s) { host.processor.installModel(s, "sine", std::make_unique<Probe>(logs[std::size_t(s)])); }
    void clear()
    {
        for (auto& log : logs)
            log->events.clear();
    }
    void run(const Midi& midi) { host.run(midi.buffer, out); }
    // The block the worker has just rendered is this callback's own, so its events are there already.
    std::vector<Probe::Heard>& heard(int slot) { return logs[std::size_t(slot)]->events; }
    // As text, to compare and to print: "type@sample in the last block:value".
    std::string last(int slot)
    {
        std::string text;
        const std::int64_t blockStart = std::int64_t(host.callbacks - 1) * host.blockSize;
        for (const auto& [sample, e] : heard(slot)) {
            const char* names[] = {"Strike", "Choke", "Control", "Release"};
            char line[64];
            std::snprintf(line, sizeof line, "%s%s@%lld", text.empty() ? "" : " ", names[int(e.type)],
                          static_cast<long long>(sample - blockStart));
            text += line;
            if (e.type == ModelEventType::Strike || e.type == ModelEventType::Control) {
                std::snprintf(line, sizeof line, ":%.4g", double(e.velocity));
                text += line;
            }
        }
        heard(slot).clear();
        return text;
    }
};

// Prints what came instead, when it isn't what was wanted.
bool same(const std::string& got, const std::string& wanted)
{
    if (got != wanted)
        std::printf("       got  '%s'\n       want '%s'\n", got.c_str(), wanted.c_str());
    return got == wanted;
}

std::vector<int> allSlots()
{
    std::vector<int> slots;
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        slots.push_back(s);
    return slots;
}

// ---- The kit: levels, routing, mixing --------------------------------------------------------------------------------------

void checkParameterIds()
{
    Host host;
    int found = 0;
    const std::pair<const char*, int> groups[] = {{"shell_", 10}, {"hat_", 1}, {"cym_", 10}, {"aux_", 4}};
    const char* suffixes[] = {"gain", "pan",  "tune", "decay", "mute", "solo", "mod0",
                              "mod1", "mod2", "mod3", "mod4",  "mod5", "mod6", "mod7"};
    int slot = 0;
    bool ok = true;
    for (const auto& [prefix, count] : groups)
        for (int i = 0; i < count; ++i, ++slot)
            for (const char* suffix : suffixes) {
                const juce::String id = juce::String(prefix) + juce::String(i) + "_" + suffix;
                ok = ok && P::slotParamId(slot, suffix) == id && host.processor.parameters().getParameter(id) != nullptr;
                ++found;
            }
    for (const char* id : {"masterGain", "strikeVelocity", "hatPedal", "overheadLevel", "roomLevel", "roomSize",
                           "busCompAmount", "dryBypass", "sympatheticBleed", "loopPlaying", "loopPattern", "loopBpm",
                           "loopSwing"}) {
        ok = ok && host.processor.parameters().getParameter(id) != nullptr;
        ++found;
    }
    check(ok && slot == drum::kTotalKitSlots && found == host.processor.getParameters().size() &&
              P::slotParamId(-1, "gain").isEmpty() && P::slotParamId(25, "gain").isEmpty() && P::slotModId(11, 3) == "cym_0_mod3",
          "every slot's 14 parameters and the 13 of the kit are there under their ids, " + std::to_string(found) +
              " in all, and no others");
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        const auto& def = drum::kKitSlots[std::size_t(s)];
        ok = ok && host.processor.requestedModelId(s) == drum::defaultModelFor(def) && host.processor.modelError(s).empty() &&
             near(host.get(P::slotParamId(s, "pan")), def.defaultPan);
        const auto specs = host.processor.activeParamSpecs(s);
        for (std::size_t i = 0; i < specs.size(); ++i)
            ok = ok && host.get(P::slotModId(s, int(i))) == specs[i].defaultNorm;
    }
    check(ok && host.processor.activeParamSpecs(kCrash).size() == 8,
          "the app starts with the default kit (what this build has of it), its pans, and every Model's own defaults");
}

// The level the single-cymbal app had, which the user's ear knows: its output was the Model's times the output gain.
void checkLevel()
{
    constexpr int blocks = 60;
    for (const char* id : {"modal_cymbal_cpu", "modal_cymbal"}) {
        const auto model = drum::ModelRegistry::create(id);
        if (!model) {
            check(false, std::string(id) + ": no such Model");
            continue;
        }
        Host host;
        bool ok = host.open({{kCrash, id}}, {1, 2});
        model->prepare(host.sampleRate, host.blockSize);
        auto params = drum::defaultParamsFor(*model);
        params.decay = host.get(P::slotParamId(kCrash, "decay"));
        std::vector<float> mono(std::size_t(blocks * host.blockSize));
        const ModelEvent strike{.type = ModelEventType::Strike, .sampleOffset = 100, .velocity = 1.0f};
        for (int b = 0; b < blocks; ++b)
            model->render(mono.data() + b * host.blockSize, host.blockSize,
                          b == 0 ? std::span<const ModelEvent>(&strike, 1) : std::span<const ModelEvent>(), params);
        float peak = 0.0f;
        for (float& v : mono) {
            v *= 0.25f;  // the default master gain
            peak = std::max(peak, std::fabs(v));
        }

        const auto play = [&](float pan, float gain) {
            host.set(P::slotParamId(kCrash, "pan"), pan);
            host.set(P::slotParamId(kCrash, "gain"), gain);
            host.start({1, 2});  // the Model starts afresh, and the gains don't ramp
            Stereo out;
            host.run(Midi().note(49, 100, 127).buffer, out);
            host.run(blocks - 1, out);
            return out;
        };
        const Stereo centre = play(0.0f, 1.0f);
        check(ok && peak > 0.05f && centre.left == mono && centre.right == mono,
              std::string(id) + ": centred, both channels are the Model's own output times the master gain, bit for bit");

        double worst = 0.0;
        bool silentSide = true;
        for (float pan : {-1.0f, -0.4f, 0.25f, 1.0f}) {
            const Stereo out = play(pan, 0.5f);
            for (std::size_t i = 0; i < mono.size(); ++i) {
                const double l = double(out.left[i]), r = double(out.right[i]), m = 0.5 * double(mono[i]);
                worst = std::max(worst, std::fabs(l * l + r * r - 2.0 * m * m));
                silentSide = silentSide && (pan != -1.0f || out.right[i] == 0.0f) && (pan != 1.0f || out.left[i] == 0.0f);
            }
        }
        char text[160];
        std::snprintf(text, sizeof text,
                      ": the pan keeps the power at every position (within %.1g) and is silent on the far side at the ends",
                      worst);
        check(worst < 1e-7 && silentSide, id + std::string(text));
    }

    // A mono output gets the mean of the two channels.
    Host host;
    host.open({}, {1, 2});
    host.processor.installModel(kKick, "sine", std::make_unique<Probe>(std::make_shared<Probe::Log>(), 0.5f));
    host.set(P::slotParamId(kKick, "pan"), 0.0f);
    host.processor.prepareToPlay(host.sampleRate, host.blockSize);
    juce::AudioBuffer<float> mono(1, host.blockSize);
    juce::MidiBuffer none;
    host.processor.processBlock(mono, none);
    check(mono.getSample(0, 0) == 0.125f && mono.getSample(0, host.blockSize - 1) == 0.125f,
          "a mono output plays a centred slot at the same level");
}

void checkRouting()
{
    // Written out here, not read from KitLayout.h: General MIDI's notes 36-57, by the ticket's table.
    struct Wanted {
        int note, slot;
        Articulation articulation;
    };
    const Wanted table[] = {
        {36, 0, Articulation::Default},     {37, 1, Articulation::CrossStick}, {38, 1, Articulation::Center},
        {39, -1, Articulation::Default},    {40, 1, Articulation::Rimshot},    {41, 4, Articulation::Default},
        {42, 10, Articulation::Closed},     {43, 4, Articulation::Default},    {44, 10, Articulation::PedalChick},
        {45, 3, Articulation::Default},     {46, 10, Articulation::Open},      {47, 3, Articulation::Default},
        {48, 2, Articulation::Default},     {49, 11, Articulation::Default},   {50, 2, Articulation::Default},
        {51, 12, Articulation::Bow},        {52, -1, Articulation::Default},   {53, 12, Articulation::Bell},
        {54, -1, Articulation::Default},    {55, 14, Articulation::Default},   {56, 21, Articulation::Default},
        {57, 13, Articulation::Default},
    };
    for (const Dispatch& dispatch : kBothSteps) {
        ProbedKit kit(allSlots(), dispatch);
        bool ok = true;
        for (const Wanted& w : table) {
            const int sample = (w.note * 37) % kit.host.blockSize;
            kit.clear();
            kit.run(Midi().note(w.note, sample, w.note + 40));
            for (int s = 0; s < drum::kTotalKitSlots; ++s) {
                const auto& heard = kit.heard(s);
                if (s != w.slot) {
                    ok = ok && heard.empty();
                    continue;
                }
                const std::int64_t at = std::int64_t(kit.host.callbacks - 1) * kit.host.blockSize + sample;
                ok = ok && heard.size() == 1 && heard[0].sample == at &&
                     heard[0].event.type == ModelEventType::Strike && heard[0].event.articulation == w.articulation &&
                     heard[0].event.velocity == float(w.note + 40) / 127.0f;
            }
        }
        check(ok, stepName(dispatch) + ": MIDI notes 36-57 each reach their one slot, at their sample, with their "
                                       "articulation and velocity");
    }

    // A note of the user's own takes the place of the slot's main one.
    ProbedKit kit(allSlots(), {1, 2});
    auto& processor = kit.host.processor;
    processor.setSlotMidiNote(kSnare, 60);
    processor.setSlotMidiNote(kCrash, 36);  // the kick's
    kit.run(Midi().note(60, 1).note(38, 2).note(37, 3).note(36, 4).note(49, 5).note(35, 6));
    const auto& snare = kit.heard(kSnare);
    const auto& crash = kit.heard(kCrash);
    const auto& kick = kit.heard(kKick);
    bool ok = snare.size() == 2 && snare[0].sample == 257 && snare[0].event.articulation == Articulation::Center &&
              snare[1].event.articulation == Articulation::CrossStick && crash.size() == 1 && crash[0].sample == 260 &&
              kick.size() == 1 && kick[0].sample == 262 && processor.slotMidiNote(kSnare) == 60 &&
              processor.slotMidiNote(kKick) == 36 && processor.slotMidiNote(5) == -1;
    kit.clear();
    processor.setSlotMidiNote(kSnare, -1);
    processor.setSlotMidiNote(kCrash, -1);
    kit.run(Midi().note(60, 1).note(38, 2).note(36, 3).note(49, 4));
    ok = ok && kit.heard(kSnare).size() == 1 && kit.heard(kKick).size() == 1 && kit.heard(kCrash).size() == 1;
    check(ok, "a slot's own MIDI note replaces its main one, taking it from any other slot, until it is reset");
}

void checkPedal()
{
    bool ok = P::opennessFromCc4(127) == 0.0f && P::opennessFromCc4(0) == 1.0f && P::opennessFromCc4(127, 127) == 0.0f &&
              P::opennessFromCc4(0, 0) == 1.0f;
    for (int v = 1; v < 128; ++v)
        ok = ok && P::opennessFromCc4(v) < P::opennessFromCc4(v - 1);
    check(ok, "CC4 0 is an open hi-hat (1) and 127 a closed one (0), steadily in between");

    for (const Dispatch& dispatch : kBothSteps) {
        const std::string step = stepName(dispatch) + ": ";
        {
            ProbedKit untouched({kHat}, dispatch);
            untouched.host.start(dispatch);  // freshly prepared
            untouched.clear();
            untouched.run(Midi());
            untouched.run(Midi().note(46, 9).note(42, 10).note(44, 11).controller(1, 99, 7));
            untouched.install(kHat);  // and new
            untouched.run(Midi());
            const auto& heard = untouched.heard(kHat);
            ok = heard.size() == 3 && heard[0].event.articulation == Articulation::Open &&
                 untouched.host.processor.hatPedalPosition() < 0.0f;
            for (const auto& h : heard)
                ok = ok && h.event.type == ModelEventType::Strike;
            check(ok, step + "until something moves the pedal the hi-hat hears of none, only its notes, a new one too");
        }
        ProbedKit kit({kHat, kCrash}, dispatch);
        auto& processor = kit.host.processor;
        kit.run(Midi().controller(4, 0, 10).note(42, 50, 127).controller(4, 127, 100).controller(4, 127, 120).controller(4, 64, 255));
        ok = same(kit.last(kHat), "Control@10:1 Strike@50:1 Control@100:0 Control@255:0.4961") &&
             kit.heard(kCrash).empty() && processor.hatPedalPosition() == P::opennessFromCc4(64);
        kit.run(Midi().controller(4, 32, 7).controller(36, 64, 7));
        ok = same(kit.last(kHat), "Control@7:0.748 Control@7:0.7461") && ok;
        kit.run(Midi().controller(1, 99, 7));
        ok = same(kit.last(kHat), "") && ok;
        check(ok, step + "CC4 (and CC36, its fine half) moves the hi-hat's pedal at its exact sample, between the Strikes, "
                         "and nothing else");

        // The parameter against CC4: whichever moved last.
        kit.host.set(P::kHatPedalId, 0.25f);
        kit.run(Midi());
        ok = same(kit.last(kHat), "Control@0:0.25");
        kit.run(Midi().controller(4, 0, 30));
        ok = same(kit.last(kHat), "Control@30:1") && ok;
        for (int b = 0; b < 5; ++b)
            kit.run(Midi());
        ok = same(kit.last(kHat), "") && processor.hatPedalPosition() == 1.0f && kit.host.get(P::kHatPedalId) == 0.25f && ok;
        check(ok, step + "a move of the pedal parameter counts from the next block, a CC4 after it wins, and the "
                         "parameter doesn't pull the pedal back");
        processor.setHatPedal(0.25f);  // where the parameter still is
        kit.run(Midi().controller(4, 127, 9));
        ok = same(kit.last(kHat), "Control@0:0.25 Control@9:0");
        processor.setHatPedal(0.75f);
        kit.run(Midi());
        ok = same(kit.last(kHat), "Control@0:0.75") && kit.host.get(P::kHatPedalId) == 0.75f && ok;
        check(ok, step + "setHatPedal() moves the pedal even back to the value its parameter never left");

        // A hi-hat that wasn't there when the pedal moved.
        kit.install(kHat);
        kit.host.run(Midi().controller(4, 127, 20).buffer, kit.out);
        ok = kit.heard(kHat).size() == 2 && kit.heard(kHat)[0].sample == 0 && kit.heard(kHat)[0].event.velocity == 0.75f &&
             kit.heard(kHat)[1].sample == 20 && kit.heard(kHat)[1].event.velocity == 0.0f;
        kit.clear();
        kit.host.start(dispatch);
        kit.run(Midi());
        ok = ok && kit.heard(kHat).size() == 1 && kit.heard(kHat)[0].event.type == ModelEventType::Control &&
             kit.heard(kHat)[0].event.velocity == 0.0f;
        check(ok, step + "a new hi-hat, and one just prepared, are first told where the pedal is");
    }
}

void checkChokes()
{
    for (const Dispatch& dispatch : kBothSteps) {
        const std::string step = stepName(dispatch) + ": ";
        ProbedKit kit({kSnare, kHat, kCrash, kRide}, dispatch);
        kit.run(Midi().note(49, 5, 127).polyPressure(49, 64, 10).polyPressure(49, 65, 40).polyPressure(49, 127, 41));
        bool ok = same(kit.last(kCrash), "Strike@5:1 Choke@40");
        kit.run(Midi().polyPressure(49, 90, 3).polyPressure(49, 0, 77).polyPressure(49, 0, 78));
        ok = same(kit.last(kCrash), "Release@77") && ok;
        kit.run(Midi().polyPressure(49, 127, 0).note(49, 100, 127).polyPressure(49, 127, 200));
        ok = same(kit.last(kCrash), "Choke@0 Strike@100:1 Choke@200") && ok;
        kit.run(Midi().polyPressure(53, 127, 12).polyPressure(39, 127, 13));  // the ride's bell, and nobody's note
        ok = same(kit.last(kRide), "Choke@12") && same(kit.last(kCrash), "") && same(kit.last(kSnare), "") && ok;
        check(ok, step + "poly aftertouch over 64 chokes its note's slot at its sample: once per grab, not per message, "
                         "and again after a Strike; letting go is a Release");

        kit.run(Midi().polyPressure(49, 0, 0).polyPressure(51, 0, 0));
        kit.clear();
        kit.run(Midi().channelPressure(100, 33));
        ok = same(kit.last(kCrash), "Choke@33") && same(kit.last(kRide), "Choke@33") && same(kit.last(kSnare), "") &&
             same(kit.last(kHat), "") && kit.host.processor.status().droppedEvents == 0;
        check(ok, step + "channel pressure chokes every cymbal there is, and no other Drum");
    }
}

void checkEventOrder()
{
    for (const Dispatch& dispatch : kBothSteps) {
        const std::string step = stepName(dispatch) + ": ";
        ProbedKit kit({kHat, kCrash}, dispatch);
        auto& processor = kit.host.processor;
        // The MIDI at sample 0 comes after the UI's; two events at one sample stay in order.
        processor.pushUiEvent(kCrash, {.type = ModelEventType::Strike, .sampleOffset = 99, .velocity = 0.5f});
        processor.pushUiEvent(kCrash, {.type = ModelEventType::Choke});
        processor.pushUiEvent(kCrash, {.type = ModelEventType::Strike, .velocity = 0.25f});
        kit.run(Midi().note(49, 0, 127).polyPressure(49, 127, 60).note(49, 60, 127).note(49, 255, 127));
        const bool ok = same(kit.last(kCrash), "Strike@0:0.5 Choke@0 Strike@0:0.25 Strike@0:1 Choke@60 Strike@60:1 Strike@255:1") &&
                        !processor.pushUiEvent(-1, {}) && !processor.pushUiEvent(drum::kTotalKitSlots, {});
        check(ok, step + "the UI's events come at sample 0 and before MIDI's there, and events at one sample keep their order");

        Midi many;
        for (int i = 0; i < 100; ++i)
            many.note(i % 2 != 0 ? 49 : 42, i, 127);
        kit.run(many);
        const std::size_t heard = kit.heard(kCrash).size() + kit.heard(kHat).size();
        check(heard == 64 && processor.status().droppedEvents == 36,
              step + "of 100 notes in one block, 64 play and 36 are counted as dropped");
    }
}

void checkMuteAndSolo()
{
    // Each slot plays its own power of two, so the sum tells which ones are in it.
    const int slots[] = {kKick, kSnare, kHat, kCrash, kCowbell};
    Host host;
    host.open({}, {1, 2});
    host.set(P::kMasterGainId, 1.0f);
    for (int i = 0; i < 5; ++i) {
        host.set(P::slotParamId(slots[i], "pan"), 0.0f);
        host.processor.installModel(slots[i], "sine",
                                    std::make_unique<Probe>(std::make_shared<Probe::Log>(), std::ldexp(1.0f, -2 - i)));
    }
    host.start({1, 2});
    Stereo out;
    const auto heard = [&] {
        host.run(2, out);  // the first ramps there
        std::string text;
        for (int i = 0; i < 5; ++i)
            text += (int(std::lround(out.left.back() * 64.0f)) >> (4 - i)) % 2 != 0 ? "x" : "-";
        const bool meters = [&] {
            bool agree = true;
            for (int i = 0; i < 5; ++i)
                agree = agree && (host.processor.slotPeak(slots[i]) == std::ldexp(1.0f, -2 - i)) == (text[std::size_t(i)] == 'x');
            return agree;
        }();
        return text + (out.left == out.right && meters ? "" : " (channels or meters disagree)");
    };
    const auto set = [&](int i, const char* what, bool on) { host.set(P::slotParamId(slots[i], what), on ? 1.0f : 0.0f); };
    bool ok = same(heard(), "xxxxx");
    set(1, "mute", true);
    ok = same(heard(), "x-xxx") && ok;
    set(3, "solo", true);
    ok = same(heard(), "---x-") && ok;
    set(1, "solo", true);
    set(4, "solo", true);
    ok = same(heard(), "---xx") && ok;  // slot 1 is muted as well: mute wins
    set(1, "mute", false);
    ok = same(heard(), "-x-xx") && ok;
    for (int i : {1, 3, 4})
        set(i, "solo", false);
    ok = same(heard(), "xxxxx") && ok;
    check(ok, "mute and solo pick the slots that are heard, mute wins over solo, and the meters show just those");

    // The ramps: from one block's gain to the next in equal steps.
    set(0, "mute", true);
    out = {};
    host.run(1, out);
    float worst = 0.0f;
    for (std::size_t i = 1; i < out.left.size(); ++i)
        worst = std::max(worst, std::fabs(out.left[i] - out.left[i - 1]));
    check(worst < 0.25f / float(host.blockSize) * 1.01f, "a mute ramps across the block, without a step");

    // A muted crash goes on ringing.
    Stereo reference, muted;
    for (Stereo* to : {&reference, &muted}) {
        Host crash;
        crash.open({{kCrash, "modal_cymbal_cpu"}}, {1, 2});
        crash.run(Midi().note(49, 3, 120).buffer, *to);
        for (int b = 1; b < 120; ++b) {
            if (to == &muted && (b == 20 || b == 60))
                crash.set(P::slotParamId(kCrash, "mute"), b == 20 ? 1.0f : 0.0f);
            crash.run(1, *to);
        }
    }
    const auto block = [](int b) { return std::ptrdiff_t(b * 256); };
    ok = std::equal(muted.left.begin(), muted.left.begin() + block(20), reference.left.begin()) &&
         std::all_of(muted.left.begin() + block(21), muted.left.begin() + block(60), [](float v) { return v == 0.0f; }) &&
         std::equal(muted.left.begin() + block(61), muted.left.end(), reference.left.begin() + block(61)) &&
         std::equal(muted.right.begin() + block(61), muted.right.end(), reference.right.begin() + block(61)) &&
         std::fabs(reference.left[std::size_t(block(61))]) > 0.0f;
    check(ok, "a crash unmuted while it rings sounds as if it had never been muted, bit for bit");
}

void checkParameters()
{
    for (const Dispatch& dispatch : kBothSteps) {
        ProbedKit kit(allSlots(), dispatch);
        const auto value = [](int s, int i) { return float(s * 8 + i + 1) / 256.0f; };
        for (int s = 0; s < drum::kTotalKitSlots; ++s) {
            kit.host.set(P::slotParamId(s, "tune"), float(s) - 12.0f);
            kit.host.set(P::slotParamId(s, "decay"), 0.25f + 0.1f * float(s));
            for (int i = 0; i < 8; ++i)
                kit.host.set(P::slotModId(s, i), value(s, i));
        }
        kit.run(Midi());
        bool ok = true;
        for (int s = 0; s < drum::kTotalKitSlots; ++s) {
            const drum::ModelParams& got = kit.logs[std::size_t(s)]->params;
            ok = ok && near(got.tuneSemitones, float(s) - 12.0f) && near(got.decay, 0.25f + 0.1f * float(s));
            for (int i = 0; i < 8; ++i)
                ok = ok && got.mods[std::size_t(i)] == value(s, i);
        }
        check(ok, stepName(dispatch) + ": each slot's tune, decay and eight modifiers reach its Model, and no other, in "
                                       "the next block");
    }
}

// Skipping an idle slot must be inaudible, also when its gain, pan and mute move meanwhile.
void checkIdleSlots()
{
    for (const Dispatch& dispatch : kBothSteps) {
        Stereo out[2];
        std::shared_ptr<int> renders[2];
        for (int tells = 0; tells < 2; ++tells) {
            Host host;
            host.open({}, dispatch);
            renders[tells] = std::make_shared<int>(0);
            host.processor.installModel(kSnare, "sine", std::make_unique<Pulse>(tells == 1, renders[tells]));
            host.processor.installModel(kCrash, "modal_cymbal_cpu", drum::ModelRegistry::create("modal_cymbal_cpu"));
            for (int b = 0; b < 200; ++b) {
                Midi midi;
                if (b == 2)
                    midi.note(38, 17).note(49, 30);
                if (b == 50)
                    host.set(P::slotParamId(kSnare, "gain"), 0.3f);
                if (b == 70 || b == 120)
                    midi.note(38, 200, 127);
                if (b == 120)
                    host.set(P::slotParamId(kSnare, "pan"), 0.8f);  // in the very block that wakes it
                if (b == 150 || b == 160)
                    host.set(P::slotParamId(kSnare, "mute"), b == 150 ? 1.0f : 0.0f);
                if (b == 160)
                    midi.note(38, 0, 127);
                host.run(midi.buffer, out[tells]);
            }
        }
        check(out[0] == out[1] && *renders[0] == 200 && *renders[1] < 60,
              stepName(dispatch) + ": skipping an idle slot changes nothing, bit for bit (" + std::to_string(*renders[1]) +
                  " of " + std::to_string(*renders[0]) + " blocks rendered)");
    }
}

void checkBrokenModel()
{
    Stereo out[2];
    std::uint64_t counted = 0;
    for (int broken = 0; broken < 2; ++broken) {
        Host host;
        host.open({{kCrash, "modal_cymbal_cpu"}}, {1, 2});
        if (broken == 1)
            host.processor.installModel(kKick, "sine", std::make_unique<Broken>());
        host.run(Midi().note(49, 3, 120).buffer, out[broken]);
        host.run(19, out[broken]);
        counted = host.processor.status().sanitized;
    }
    check(out[0] == out[1] && counted == 20 * 86,
          "a Model that returns NaN and Inf is silent there, each sample counted, and the other slots don't notice");
}

// ---- Step 1 against Step 2 -------------------------------------------------------------------------------------------------

// 1.6 s of five slots, on both the CPU and the GPU, with everything that can change in a block changing.
Stereo playKit(Host& host, Dispatch dispatch, int extraBlocks, bool& ok)
{
    ok = host.open({{kKick, "sine"}, {kHat, "sine"}, {kCrash, "modal_cymbal_cpu"}, {kRide, "modal_cymbal"},
                    {kCowbell, "modal_cymbal_cpu"}}, dispatch) && ok;
    host.set(P::slotParamId(kKick, "gain"), 0.4f);
    host.set(P::slotParamId(kHat, "gain"), 0.2f);
    Stereo out;
    std::array<bool, std::size_t(drum::kTotalKitSlots)> sounded{};
    const int blocks = 300;
    for (int b = 0; b < blocks + extraBlocks; ++b) {
        Midi midi;
        if (b < blocks) {
            if (b % 24 == 0)
                midi.note(36, b % 200, 60 + b % 60);
            if (b % 31 == 5)
                midi.note(42, 255 - b % 100, 80).controller(4, b % 128, 100);
            if (b % 60 == 7)
                midi.note(49, 11, 127).note(53, 11, 90).note(56, 200, 50);
            if (b % 60 == 45)
                midi.polyPressure(49, 127, 33);
            if (b == 80)
                midi.channelPressure(127, 128);
            if (b == 100)
                host.processor.pushUiEvent(kCowbell, {.type = ModelEventType::Strike, .velocity = 0.9f});
        }
        if (b == 40)
            host.set(P::slotParamId(kRide, "pan"), -0.9f);
        if (b == 70 || b == 90)
            host.set(P::slotParamId(kCrash, "mute"), b == 70 ? 1.0f : 0.0f);
        if (b == 110)
            host.set(P::slotModId(kCrash, 0), 0.9f);
        if (b == 130)
            host.set(P::slotParamId(kRide, "decay"), 0.5f);
        if (b == 150 || b == 170)
            host.set(P::slotParamId(kRide, "solo"), b == 150 ? 1.0f : 0.0f);
        if (b == 190)
            ok = host.processor.selectModel(kKick, "modal_cymbal_cpu") && ok;
        if (b == 210)
            ok = host.processor.selectModel(kCowbell, "none") && ok;
        if (b == 230)
            host.processor.setHatPedal(0.5f);
        if (b == 20 || b == 200)
            host.processor.pickLoopPattern(b == 20 ? 3 : 0);
        if (b == 20 || b == 240)
            host.set(P::kLoopPlayingId, b == 20 ? 1.0f : 0.0f);
        if (b == 250)
            ok = host.processor.selectModel(kRide, "modal_cymbal") && ok;
        ok = host.run(midi.buffer, out) && ok;
        for (std::size_t s = 0; s < sounded.size(); ++s)
            sounded[s] = sounded[s] || host.processor.slotPeak(int(s)) > 0.01f;
    }
    ok = ok && std::count(sounded.begin(), sounded.end(), true) == 5 && out.left != out.right;
    return out;
}

void checkBothSteps()
{
    bool ok = true;
    Host reference;
    const Stereo step1 = playKit(reference, {1, 2}, 0, ok);
    const auto s1 = reference.processor.status();
    check(ok && s1.sanitized == 0 && s1.droppedEvents == 0,
          "Step 1 plays five slots at once, on the CPU and the GPU, all of them heard");
    for (int k = 1; k <= 4; ++k) {
        ok = true;
        Host host;
        const Stereo step2 = playKit(host, {2, k}, k, ok);
        const auto delay = std::ptrdiff_t(k * host.blockSize);
        const auto delayed = [delay](const std::vector<float>& late, const std::vector<float>& early) {
            return late.size() == early.size() + std::size_t(delay) &&
                   std::all_of(late.begin(), late.begin() + delay, [](float v) { return v == 0.0f; }) &&
                   std::equal(early.begin(), early.end(), late.begin() + delay);
        };
        const auto s = host.processor.status();
        check(ok && delayed(step2.left, step1.left) && delayed(step2.right, step1.right) && s.lateBlocks == 0 &&
                  s.droppedEvents == 0,
              "Step 2 at K = " + std::to_string(k) + " is Step 1's stereo output K blocks later, bit for bit, with five "
                                                     "slots, a loop, swaps, mutes, solos and moving parameters");
    }
}

} // namespace

void checkKit()
{
    checkParameterIds();
    checkLevel();
    checkRouting();
    checkPedal();
    checkChokes();
    checkEventOrder();
    checkMuteAndSolo();
    checkParameters();
    checkIdleSlots();
    checkBrokenModel();
    checkBothSteps();
}

// ---- Loops ---------------------------------------------------------------------------------------------------------------------

namespace {

// Everything a playing loop does, against a MidiLoopPlayer of our own that is told the same.
void checkLoopPlays(const Dispatch& dispatch)
{
    constexpr int kBlock = 2048;
    ProbedKit kit(allSlots(), dispatch);
    kit.host.blockSize = kBlock;
    kit.host.start(dispatch);
    kit.clear();
    kit.host.processor.setSlotMidiNote(kCowbell, 36);  // takes the kick's note, in loops too
    drum::MidiLoopPlayer player;
    player.prepare(kit.host.sampleRate);

    std::array<std::string, std::size_t(drum::kTotalKitSlots)> wanted, got;
    float pedal = -1.0f;
    int notes = 0, restarts = 0;
    bool playing = false, ok = true;
    for (int b = 0; b < 1500; ++b) {
        if (b == 10 || b == 500 || b == 520 || b == 1400) {
            playing = b == 10 || b == 520;
            restarts += playing ? 1 : 0;
            kit.host.set(P::kLoopPlayingId, playing ? 1.0f : 0.0f);
            player.setPlaying(playing);
        }
        if (b == 300 || b == 700 || b == 1000) {
            const int pattern = b == 300 ? 1 : b == 700 ? 2 : 4;
            kit.host.processor.pickLoopPattern(pattern);
            const auto& p = drum::builtInLoopPatterns()[std::size_t(pattern)];
            ok = ok && kit.host.get(P::kLoopBpmId) == float(p.defaultBpm) && kit.host.get(P::kLoopSwingId) == float(p.defaultSwing);
            player.setPattern(pattern);
        }
        if (b == 900)
            kit.host.set(P::kLoopBpmId, 201.0f);
        player.setBpm(double(kit.host.get(P::kLoopBpmId)));
        player.setSwing(double(kit.host.get(P::kLoopSwingId)));

        const auto want = [&](int slot, const char* type, int sample, Articulation articulation, float value) {
            char line[80];
            std::snprintf(line, sizeof line, "%s %d @%d+%d %.9g; ", type, int(articulation), b, sample, double(value));
            wanted[std::size_t(slot)] += line;
        };
        std::array<drum::LoopOutEvent, 64> out;
        const int count = player.generateBlock(kBlock, out);
        for (int i = 0; i < count; ++i) {
            const auto& e = out[std::size_t(i)];
            if (e.isCc4) {
                if (e.velocity != pedal)
                    want(kHat, "Control", e.sampleOffset, Articulation::Default, e.velocity);
                pedal = e.velocity;
            } else if (e.midiNote == 36) {
                want(kCowbell, "Strike", e.sampleOffset, Articulation::Default, e.velocity);
                ++notes;
            } else if (e.midiNote != 56) {  // the cowbell's own, which it gave up for 36
                const auto route = drum::routeMidiNote(e.midiNote);
                want(route.slotIndex, "Strike", e.sampleOffset, route.articulation, e.velocity);
                ++notes;
            }
        }
        if (!playing && pedal != -1.0f) {
            want(kHat, "Control", 0, Articulation::Default, -1.0f);
            pedal = -1.0f;
        }

        kit.run(Midi());
        for (int s = 0; s < drum::kTotalKitSlots; ++s) {
            for (const auto& [sample, e] : kit.heard(s)) {
                char line[80];
                std::snprintf(line, sizeof line, "%s %d @%d+%d %.9g; ", e.type == ModelEventType::Strike ? "Strike" : "Control",
                              int(e.articulation), b, int(sample - std::int64_t(b) * kBlock), double(e.velocity));
                got[std::size_t(s)] += line;
            }
            kit.heard(s).clear();
        }
    }
    for (std::size_t s = 0; s < got.size(); ++s)
        if (got[s] != wanted[s]) {
            const auto at = std::size_t(std::mismatch(got[s].begin(), got[s].end(), wanted[s].begin(), wanted[s].end()).first -
                                        got[s].begin());
            std::printf("       slot %zu, got '%s', want '%s'\n", s, got[s].substr(at > 40 ? at - 40 : 0, 120).c_str(),
                        wanted[s].substr(at > 40 ? at - 40 : 0, 120).c_str());
            ok = false;
        }
    check(ok && notes > 300 && restarts == 2 && kit.host.processor.status().droppedEvents == 0,
          stepName(dispatch) + ": a loop starts, changes pattern, tempo and swing, stops and starts over by the "
                               "parameters, and its " + std::to_string(notes) +
              " notes and its pedal reach the slots at their samples, by the slots' own MIDI notes");
}

// Who has the pedal after a loop.
void checkLoopPedal(const Dispatch& dispatch)
{
    const std::string step = stepName(dispatch) + ": ";
    // Leaves the hi-hat wide open. At 60 BPM and 256 samples, a beat is 187.5 blocks.
    const drum::LoopEvent open[] = {{0.0, 0, 1.0f, true, false}, {0.0, 46, 0.8f, false, false}};
    enum class Pedal { Untouched, Cc4, Slider };
    const auto play = [&](Pedal user) {
        ProbedKit kit({kHat}, dispatch);
        auto& processor = kit.host.processor;
        bool ok = processor.loadCustomLoop(open, 4.0);
        processor.pickLoopPattern(drum::kCustomLoopPattern);
        kit.run(user == Pedal::Cc4 ? Midi().controller(4, 127, 20) : Midi());
        ok = same(kit.last(kHat), user == Pedal::Cc4 ? "Control@20:0" : "") && ok;
        kit.host.set(P::kLoopPlayingId, 1.0f);
        kit.run(Midi());
        ok = same(kit.last(kHat), "Control@0:1 Strike@0:0.8") && ok;
        if (user == Pedal::Cc4)
            kit.run(Midi().controller(4, 32, 5));
        if (user == Pedal::Slider)
            processor.setHatPedal(0.3f);
        kit.run(Midi());
        ok = same(kit.last(kHat), "") && processor.hatPedalPosition() == 1.0f && ok;  // the loop has it
        kit.host.set(P::kLoopPlayingId, 0.0f);
        kit.run(Midi().note(46, 50, 127));
        const char* handedBack[] = {"Control@0:0 Control@0:-1 Strike@50:1", "Control@0:0.748 Strike@50:1",
                                    "Control@0:0.3 Strike@50:1"};
        ok = same(kit.last(kHat), handedBack[int(user)]) && ok;
        kit.run(Midi().note(46, 50, 127));
        ok = same(kit.last(kHat), "Strike@50:1") && ok;
        kit.run(Midi().controller(4, 0, 50));
        return same(kit.last(kHat), "Control@50:1") && ok;
    };
    check(play(Pedal::Untouched), step + "a loop that stops shuts the hi-hat it left open and, if nobody has touched the "
                                         "pedal, takes the pedal away again, so note 46 is open as before");
    check(play(Pedal::Cc4), step + "after a loop, a CC4 pedal is back where the foot last put it, also during the loop");
    check(play(Pedal::Slider), step + "and a pedal slider where it was last set");

    // Every source at once.
    {
        ProbedKit all({kCrash}, dispatch);
        const drum::LoopEvent notes[] = {{0.0, 49, 0.125f, false, false}, {0.005, 49, 0.25f, false, false}};
        bool sorted = all.host.processor.loadCustomLoop(notes, 4.0);
        all.host.processor.pickLoopPattern(drum::kCustomLoopPattern);
        all.host.set(P::kLoopBpmId, 60.0f);  // the second note is 240 samples in
        all.host.set(P::kLoopPlayingId, 1.0f);
        all.host.processor.pushUiEvent(kCrash, {.type = ModelEventType::Strike, .velocity = 0.5f});
        all.run(Midi().note(49, 0, 127).polyPressure(49, 127, 100).note(49, 255, 127));
        sorted = same(all.last(kCrash),
                      "Strike@0:0.125 Strike@0:0.5 Strike@0:1 Choke@100 Strike@240:0.25 Strike@255:1") && sorted;
        check(sorted, step + "the loop's, the UI's and MIDI's events are played in the order of their samples");
    }

    // A loaded state: a slider nobody had touched is no pedal, whatever was going on before.
    ProbedKit kit({kHat}, dispatch);
    const auto untouched = save(kit.host);
    kit.host.set(P::kHatPedalId, 0.4f);
    kit.run(Midi());
    const auto slider = save(kit.host);
    bool ok = same(kit.last(kHat), "Control@0:0.4");
    kit.run(Midi().controller(4, 0, 9));
    kit.clear();
    kit.host.processor.setStateInformation(untouched.getData(), int(untouched.getSize()));
    kit.run(Midi());
    ok = same(kit.last(kHat), "Control@0:-1") && kit.host.processor.hatPedalPosition() < 0.0f && ok;
    kit.host.processor.setStateInformation(slider.getData(), int(slider.getSize()));
    kit.run(Midi());
    ok = same(kit.last(kHat), "Control@0:0.4") && ok;
    check(ok, step + "a loaded state puts the pedal where its slider was, or away if nobody had touched it");
}

void checkLoopSettings()
{
    Host host;
    auto* pattern = dynamic_cast<juce::AudioParameterChoice*>(host.processor.parameters().getParameter(P::kLoopPatternId));
    bool ok = pattern != nullptr && pattern->choices.size() == 6 && pattern->choices[2] == "Jazz Comping" &&
              pattern->choices[drum::kCustomLoopPattern] == "Custom" && host.get(P::kLoopPlayingId) == 0.0f &&
              host.get(P::kLoopBpmId) == 110.0f && host.get(P::kLoopSwingId) == 0.0f;
    host.processor.pickLoopPattern(2);
    ok = ok && host.get(P::kLoopPatternId) == 2.0f && host.get(P::kLoopBpmId) == 142.0f && host.get(P::kLoopSwingId) == 0.65f;
    host.processor.pickLoopPattern(drum::kCustomLoopPattern);
    host.processor.pickLoopPattern(6);
    host.processor.pickLoopPattern(-1);
    ok = ok && host.get(P::kLoopPatternId) == 5.0f && host.get(P::kLoopBpmId) == 142.0f && host.get(P::kLoopSwingId) == 0.65f;
    check(ok, "the loop parameter has the five patterns and Custom, and picking one brings its own tempo and swing (Custom "
              "has none)");

    host.processor.pickLoopPattern(3);
    host.set(P::kLoopBpmId, 87.0f);
    host.set(P::kLoopSwingId, 0.9f);
    host.set(P::kLoopPlayingId, 1.0f);
    const auto state = save(host);
    Host other;
    other.processor.setStateInformation(state.getData(), int(state.getSize()));
    Stereo out;
    other.start({1, 2});
    other.run(3, out);
    check(other.get(P::kLoopPatternId) == 3.0f && near(other.get(P::kLoopBpmId), 87.0f) &&
              near(other.get(P::kLoopSwingId), 0.9f),
          "a loaded state keeps its own tempo and swing, not its pattern's");
    const bool silent = other.get(P::kLoopPlayingId) == 0.0f;
    other.set(P::kLoopPlayingId, 1.0f);
    host.set(P::kLoopPlayingId, 0.0f);
    const auto stopped = save(host);
    other.processor.setStateInformation(stopped.getData(), int(stopped.getSize()));
    other.run(3, out);
    check(silent && other.get(P::kLoopPlayingId) == 1.0f && stopped == state,
          "a state saved while a loop runs doesn't start one when it is loaded, nor does loading one stop a loop");
}

// A loop's sound doesn't depend on how the time is cut into blocks. The GPU cymbal is on a slot of its own.
void checkLoopBlockSizes()
{
    for (const double sampleRate : {48000.0, 44100.0}) {
        const auto play = [&](int blockSize) {
            Host host;
            host.sampleRate = sampleRate;
            host.blockSize = blockSize;
            host.open({{kKick, "sine"}, {kSnare, "sine"}, {kHat, "modal_cymbal_cpu"}, {kCrash, "modal_cymbal_cpu"},
                       {kRide, "modal_cymbal"}}, {1, 2});
            host.processor.pickLoopPattern(4);  // the one that plays every slot
            host.set(P::kLoopBpmId, 240.0f);
            host.set(P::kLoopPlayingId, 1.0f);
            Stereo out;
            const auto samples = std::size_t(8.0 * sampleRate);  // the whole pattern
            host.run(int(samples) / blockSize + 1, out);
            out.left.resize(samples);
            out.right.resize(samples);
            return out;
        };
        const Stereo reference = play(512);
        float peak = 0.0f, worst = 0.0f;
        for (const int blockSize : {64, 73}) {
            const Stereo other = play(blockSize);
            for (std::size_t i = 0; i < reference.left.size(); ++i) {
                peak = std::max({peak, std::abs(reference.left[i]), std::abs(reference.right[i])});
                worst = std::max({worst, std::abs(reference.left[i] - other.left[i]),
                                  std::abs(reference.right[i] - other.right[i])});
            }
        }
        char numbers[80];
        std::snprintf(numbers, sizeof numbers, " (largest difference %.2g, peak %.2g)", double(worst), double(peak));
        check(worst <= 1e-4f && peak > 0.05f, "a loop on five slots sounds the same in blocks of 64, 73 and 512 samples at " +
                                                  std::to_string(int(sampleRate)) + " Hz" + numbers);
    }
}

// The message thread changes everything about the loop and the pedal while callbacks run on another. This is mostly for
// the thread sanitizer; what can be checked here is that the last word counts.
void checkLoopThreads(const Dispatch& dispatch)
{
    Host host;
    host.blockSize = 64;
    host.open({{kHat, "sine"}, {kCrash, "sine"}}, dispatch);
    auto& processor = host.processor;
    const auto untouched = save(host);
    std::atomic<bool> done{false};
    std::atomic<int> callbacks{0};
    std::thread audio([&] {
        juce::AudioBuffer<float> buffer(2, host.blockSize);
        while (!done.load()) {
            juce::MidiBuffer midi;
            if (callbacks.load() % 16 == 0)
                midi = Midi().controller(4, callbacks.load() % 128, 5).note(46, 6).buffer;
            processor.processBlock(buffer, midi);
            callbacks.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    });
    const drum::LoopEvent open[] = {{0.0, 0, 1.0f, true, false}, {0.0, 46, 0.8f, false, false}};
    bool loaded = true;
    float shown = 0.0f;
    for (int n = 0; n < 2000; ++n) {
        host.set(P::kLoopPlayingId, n % 5 < 3 ? 1.0f : 0.0f);
        if (n % 3 == 0)
            processor.pickLoopPattern(n % 6);
        if (n % 7 == 0)
            loaded = processor.loadCustomLoop(open, 0.25 + 0.25 * (n % 4)) && loaded;
        if (n % 11 == 0)
            processor.setHatPedal(float(n % 10) / 10.0f);
        if (n % 97 == 0)
            processor.setStateInformation(untouched.getData(), int(untouched.getSize()));
        shown = std::max(shown, processor.hatPedalPosition());
        if (n % 4 == 0)
            std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    done.store(true);
    audio.join();
    host.set(P::kLoopPlayingId, 0.0f);
    processor.setHatPedal(0.625f);
    juce::AudioBuffer<float> buffer(2, host.blockSize);
    juce::MidiBuffer none;
    processor.processBlock(buffer, none);
    const bool set = near(processor.hatPedalPosition(), 0.625f);
    processor.setStateInformation(untouched.getData(), int(untouched.getSize()));
    processor.processBlock(buffer, none);
    check(loaded && shown > 0.0f && callbacks.load() > 100 && set && processor.hatPedalPosition() < 0.0f,
          stepName(dispatch) + ": the loop, the pedal and the state change 2000 times under running callbacks, and the last "
                               "word on the pedal counts");
}

} // namespace

void checkLoops()
{
    checkLoopSettings();
    for (const Dispatch& dispatch : kBothSteps) {
        checkLoopPlays(dispatch);
        checkLoopPedal(dispatch);
        checkLoopThreads(dispatch);
    }
    checkLoopBlockSizes();
}

// ---- Swaps -------------------------------------------------------------------------------------------------------------------

namespace {

void checkSwapAmongOthers()
{
    for (const Dispatch& dispatch : kBothSteps) {
        const std::string step = stepName(dispatch) + ": ";
        // The swapped slot is muted, so any difference would be in the others.
        Stereo out[2];
        for (int swaps = 0; swaps < 2; ++swaps) {
            Host host;
            host.open({{kCrash, "modal_cymbal_cpu"}, {kRide, "modal_cymbal"}, {kCowbell, "sine"}}, dispatch);
            host.set(P::slotParamId(kCowbell, "mute"), 1.0f);
            host.run(Midi().note(49, 3, 120).note(51, 40, 100).note(56, 0, 127).buffer, out[swaps]);
            for (int b = 1; b < 100; ++b) {
                if (swaps == 1 && b % 10 == 0)
                    host.processor.selectModel(kCowbell, b % 20 == 0 ? "modal_cymbal_cpu" : b % 30 == 0 ? "none" : "sine");
                host.run(1, out[swaps]);
            }
        }
        check(out[0] == out[1] && std::fabs(out[0].left.back()) > 0.0f,
              step + "swapping one slot's Model leaves the others ringing as they were, bit for bit");

        // A ringing tone, taken away and replaced: no step in the output, and the new one has the block's events.
        Host host;
        host.open({{kCrash, "sine"}}, dispatch);
        host.set(P::slotParamId(kCrash, "pan"), 0.0f);
        Stereo tone;
        host.run(Midi().note(49, 0, 127).buffer, tone);
        host.run(9, tone);
        const float steady = 0.25f * float(2.0 * juce::MathConstants<double>::pi * 440.0 / host.sampleRate);
        const auto log = std::make_shared<Probe::Log>();
        host.processor.installModel(kCrash, "sine", std::make_unique<Probe>(log));
        host.run(Midi().note(49, 77, 127).buffer, tone);
        host.run(5, tone);
        float worst = 0.0f;
        for (std::size_t i = 1; i < tone.left.size(); ++i)
            worst = std::max(worst, std::fabs(tone.left[i] - tone.left[i - 1]));
        const bool gone = std::all_of(tone.left.end() - 256, tone.left.end(), [](float v) { return v == 0.0f; });
        const float peak = *std::max_element(tone.left.begin(), tone.left.end());
        check(worst < 1.1f * steady && peak > 0.24f && gone && log->events.size() == 1 && log->events[0].sample == 77,
              step + "the Model a swap takes away fades out over one block, without a click, while the new one plays");
    }
}

// Models that only want to hear their own modifiers. Several slots get new ones as fast as they can be made, while the
// callbacks run on another thread without waiting for anything.
struct OwnMods final : drum::DrumModel {
    static inline std::atomic<int> alive{0}, renders{0}, wrong{0};
    explicit OwnMods(int number)
    {
        ++alive;
        for (std::size_t i = 0; i < specs.size(); ++i)
            specs[i].defaultNorm = float((number * 8 + int(i)) % 997) / 997.0f;
    }
    ~OwnMods() override { --alive; }
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent>, const drum::ModelParams& params) override
    {
        ++renders;
        for (std::size_t i = 0; i < specs.size(); ++i)
            if (params.mods[i] != specs[i].defaultNorm) {
                ++wrong;
                break;
            }
        std::fill_n(out, numSamples, 0.0f);
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
    std::span<const drum::ParamSpec> paramSpecs() const override { return specs; }
    std::array<drum::ParamSpec, 8> specs{};
};

// A callback in the middle of a swap, when some of the parameters are the next Model's already.
void checkCallbackDuringSwap()
{
    struct Interrupt final : juce::AudioProcessorValueTreeState::Listener {
        explicit Interrupt(Host& h) : host(h) {}
        void parameterChanged(const juce::String&, float) override
        {
            host.run(1, out);
            ++callbacks;
        }
        Host& host;
        Stereo out;
        int callbacks = 0;
    };
    Host host;
    host.open({}, {1, 2});
    host.processor.installModel(kCrash, "sine", std::make_unique<OwnMods>(1));
    Interrupt interrupt(host);
    host.run(1, interrupt.out);
    OwnMods::renders = 0;
    OwnMods::wrong = 0;
    for (int i = 0; i < 8; ++i)
        host.processor.parameters().addParameterListener(P::slotModId(kCrash, i), &interrupt);
    host.processor.installModel(kCrash, "sine", std::make_unique<OwnMods>(2));
    for (int i = 0; i < 8; ++i)
        host.processor.parameters().removeParameterListener(P::slotModId(kCrash, i), &interrupt);
    host.run(1, interrupt.out);
    // The last block renders both, the old one fading out.
    check(interrupt.callbacks == 8 && OwnMods::renders == 10 && OwnMods::wrong == 0,
          "callbacks that come while a swap is changing the parameters still play the old Model with its own modifiers");
}

void checkSwapStorm()
{
    for (const Dispatch& dispatch : kBothSteps) {
        OwnMods::renders = 0;
        OwnMods::wrong = 0;
        constexpr int swaps = 4000;
        int adopted = 0;
        {
            Host host;
            host.blockSize = 32;
            host.open({}, dispatch);
            std::atomic<bool> done{false};
            std::thread callbacks([&] {
                juce::AudioBuffer<float> buffer(2, host.blockSize);
                while (!done.load()) {
                    juce::MidiBuffer midi;
                    host.processor.processBlock(buffer, midi);
                    std::this_thread::sleep_for(std::chrono::microseconds(5));
                }
            });
            const int slots[] = {kKick, kHat, kCrash};
            for (int n = 0; n < swaps; ++n) {
                const int slot = slots[n % 3];
                host.processor.installModel(slot, n % 7 == 0 ? "none" : "sine",
                                            n % 7 == 0 ? nullptr : std::make_unique<OwnMods>(n));
                if (n % 50 == 0)
                    host.processor.deleteRetiredModels();
                if (n % 4 == 0)
                    std::this_thread::sleep_for(std::chrono::microseconds(30));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            for (int slot : slots)
                adopted += host.processor.activeModelId(slot) == host.processor.requestedModelId(slot) ? 1 : 0;
            done.store(true);
            callbacks.join();
            host.processor.deleteRetiredModels();
            adopted += OwnMods::alive <= 3 ? 1 : 0;
        }
        check(OwnMods::wrong == 0 && OwnMods::renders > swaps / 10 && adopted == 4 && OwnMods::alive == 0,
              stepName(dispatch) + ": of " + std::to_string(swaps) +
                  " swaps in three slots under running callbacks, no Model ever got another's modifiers, the last ones "
                  "play, and none leaked (" + std::to_string(OwnMods::renders) + " renders, " +
                  std::to_string(OwnMods::wrong) + " wrong)");
    }
}

} // namespace

void checkSwaps()
{
    checkSwapAmongOthers();
    checkCallbackDuringSwap();
    checkSwapStorm();
}

// ---- Saved state ---------------------------------------------------------------------------------------------------------------

namespace {

void load(Host& host, const juce::String& xml)
{
    juce::MemoryBlock state;
    juce::AudioProcessor::copyXmlToBinary(*juce::parseXML(xml), state);
    host.processor.setStateInformation(state.getData(), int(state.getSize()));
}

void checkRoundTrip()
{
    std::mt19937 random(3);
    std::uniform_real_distribution<float> anywhere(0.0f, 1.0f);
    std::vector<std::string> ids{"none"};
    for (const auto& info : drum::ModelRegistry::list())
        ids.push_back(info.id);

    Host host;
    bool ok = true;
    for (int s = 0; s < drum::kTotalKitSlots; ++s) {
        ok = host.processor.selectModel(s, ids[(std::size_t(s) * 5 + 1) % ids.size()]) && ok;
        if (s % 3 == 0)
            host.processor.setSlotMidiNote(s, 60 + s);
    }
    for (auto* parameter : host.processor.getParameters())
        parameter->setValueNotifyingHost(anywhere(random));
    host.processor.setDispatch({1, 4});
    const juce::MemoryBlock state = save(host);

    Host other;
    other.processor.setSlotMidiNote(kSnare, 99);  // must go
    other.processor.setStateInformation(state.getData(), int(state.getSize()));
    int parameters = 0;
    for (auto* parameter : host.processor.getParameters()) {
        const juce::String id = dynamic_cast<juce::AudioProcessorParameterWithID&>(*parameter).paramID;
        if (id == P::kLoopPlayingId)
            continue;  // not saved: see checkLoopSettings()
        if (host.get(id) != other.get(id)) {
            std::printf("       %s: %.9g saved, %.9g restored\n", id.toRawUTF8(), double(host.get(id)), double(other.get(id)));
            ok = false;
        }
        ++parameters;
    }
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        ok = ok && host.processor.requestedModelId(s) == other.processor.requestedModelId(s) &&
             host.processor.slotMidiNote(s) == other.processor.slotMidiNote(s) && other.processor.modelError(s).empty() &&
             host.processor.activeParamSpecs(s).size() == other.processor.activeParamSpecs(s).size();
    check(ok && other.processor.requestedDispatch() == Dispatch{1, 4} && save(other) == state,
          "a state with random values comes back whole: " + std::to_string(parameters) +
              " parameters, 25 Models, the MIDI notes and the dispatch; saved again, it is the same bytes");

    // The restored Models play, with the restored modifiers rather than their defaults.
    other.start({1, 2});
    Stereo out;
    other.run(2, out);
    for (int s = 0; s < drum::kTotalKitSlots; ++s)
        ok = ok && other.processor.activeModelId(s) == host.processor.requestedModelId(s);
    check(ok, "the restored Models are the ones that play");

    // A state's modifiers aren't lost to the defaults of the Models that come with it.
    Stereo sounds[3];
    for (int i = 0; i < 3; ++i) {
        Host saved, restored;
        saved.open({{kCrash, "modal_cymbal_cpu"}, {kRide, "modal_cymbal"}}, {1, 2});
        if (i > 0) {
            saved.set(P::slotModId(kCrash, 0), 0.9f);
            saved.set(P::slotModId(kRide, 4), 0.2f);
            saved.set(P::slotParamId(kRide, "decay"), 2.0f);
        }
        const auto crash = save(saved);
        restored.open({{kCrash, "sine"}}, {1, 2});
        if (i == 2)
            restored.processor.setStateInformation(crash.getData(), int(crash.getSize()));
        Host& plays = i == 2 ? restored : saved;
        plays.run(Midi().note(49, 3, 120).note(51, 9, 120).buffer, sounds[i]);
        plays.run(60, sounds[i]);
    }
    check(sounds[1] == sounds[2] && sounds[0] != sounds[1],
          "a restored kit sounds like the one that was saved, bit for bit, modifiers included");

    // Loading over a running kit: what is the same goes on ringing.
    Stereo rings[2];
    for (int loads = 0; loads < 2; ++loads) {
        Host playing;
        playing.open({{kCrash, "modal_cymbal_cpu"}, {kRide, "modal_cymbal_cpu"}}, {2, 2});
        const juce::MemoryBlock before = save(playing);
        playing.processor.selectModel(kCowbell, "sine");
        playing.run(Midi().note(49, 3, 120).note(51, 9, 120).buffer, rings[loads]);
        playing.run(20, rings[loads]);
        if (loads == 1)
            playing.processor.setStateInformation(before.getData(), int(before.getSize()));
        playing.run(20, rings[loads]);
        ok = ok && playing.processor.activeModelId(kCowbell) == (loads == 1 ? "none" : "sine");
    }
    check(ok && rings[0] == rings[1], "loading a state while the kit plays swaps only the slots that differ");
}

void checkMissingModel()
{
    Host host;
    host.open({{kKick, "sine"}, {kCrash, "modal_cymbal_cpu"}, {kRide, "modal_cymbal_cpu"}}, {1, 2});
    host.set(P::slotModId(kKick, 2), 0.7f);
    const auto xml = juce::AudioProcessor::getXmlFromBinary(save(host).getData(), int(save(host).getSize()))
                         ->toString().replace("model=\"sine\"", "model=\"shell_of_the_future\"");
    Host other;
    load(other, xml);
    other.start({1, 2});
    Stereo out;
    other.run(Midi().note(36, 0).note(49, 0).buffer, out);
    auto& p = other.processor;
    const auto again = save(other);
    const bool kept = juce::AudioProcessor::getXmlFromBinary(again.getData(), int(again.getSize()))
                          ->toString().contains("model=\"shell_of_the_future\"");
    check(p.activeModelId(kKick) == "none" && p.slotPeak(kKick) == 0.0f && p.activeParamSpecs(kKick).empty() &&
              p.modelError(kKick).find("shell_of_the_future") != std::string::npos &&
              p.activeModelId(kCrash) == "modal_cymbal_cpu" && p.slotPeak(kCrash) > 0.0f && p.modelError(kCrash).empty() &&
              p.requestedModelId(kKick) == "shell_of_the_future" && other.get(P::slotModId(kKick, 2)) == 0.7f && kept,
          "a saved Model this build doesn't have leaves its slot empty, says so, and is still there when saved again");

    const bool refused = !p.selectModel(kCrash, "shell_of_the_future") && !p.selectModel(-1, "sine") && !p.selectModel(25, "sine");
    other.run(1, out);
    const bool playsOn = p.activeModelId(kCrash) == "modal_cymbal_cpu" && p.requestedModelId(kCrash) == "modal_cymbal_cpu" &&
                         !p.modelError(kCrash).empty();
    const bool emptied = p.selectModel(kCrash, "") && p.requestedModelId(kCrash) == "none" && p.modelError(kCrash).empty();
    check(refused && playsOn && emptied, "selecting a Model that doesn't exist keeps the one that plays");
}

// What the single-cymbal app wrote at commit 954dbb1, once untouched and once with every slider moved.
constexpr const char* kLegacyDefaults = R"(<Stickworks dispatchStep="2" dispatchLatencyBlocks="2">
  <PARAM id="bloom" value="1.0"/>
  <PARAM id="bloomArrivalMs" value="42.0"/>
  <PARAM id="bloomLevel" value="1.0"/>
  <PARAM id="bloomSpeed" value="0.9999999403953552"/>
  <PARAM id="bloomSpread" value="0.0"/>
  <PARAM id="bloomSustainS" value="0.449999988079071"/>
  <PARAM id="darkStartDb" value="3.0"/>
  <PARAM id="decay" value="0.9999999403953552"/>
  <PARAM id="outputGain" value="0.25"/>
  <PARAM id="strikeVelocity" value="0.7999999523162842"/>
  <PARAM id="tickLevelDb" value="5.960464477539062e-7"/>
</Stickworks>)";
constexpr const char* kLegacyMoved = R"(<Stickworks dispatchStep="1" dispatchLatencyBlocks="3">
  <PARAM id="bloom" value="0.0"/>
  <PARAM id="bloomArrivalMs" value="49.5"/>
  <PARAM id="bloomLevel" value="2.279999971389771"/>
  <PARAM id="bloomSpeed" value="1.829999923706055"/>
  <PARAM id="bloomSpread" value="0.8299999833106995"/>
  <PARAM id="bloomSustainS" value="0.699999988079071"/>
  <PARAM id="darkStartDb" value="4.900000095367432"/>
  <PARAM id="decay" value="0.429348886013031"/>
  <PARAM id="outputGain" value="0.1299999952316284"/>
  <PARAM id="strikeVelocity" value="0.199999988079071"/>
  <PARAM id="tickLevelDb" value="-19.60000038146973"/>
</Stickworks>)";

void checkLegacyState()
{
    Host host;
    host.open({{kSnare, "sine"}}, {1, 1});  // must go
    host.set(P::slotParamId(kSnare, "gain"), 1.7f);
    host.set(P::slotModId(kCrash, 0), 0.1f);
    host.processor.setSlotMidiNote(kSnare, 99);
    load(host, kLegacyDefaults);
    const auto atDefaults = [&host] {
        bool ok = true;
        for (int s = 0; s < drum::kTotalKitSlots; ++s) {
            const auto& def = drum::kKitSlots[std::size_t(s)];
            ok = ok && host.processor.requestedModelId(s) == drum::defaultModelFor(def) &&
                 host.get(P::slotParamId(s, "gain")) == 1.0f && near(host.get(P::slotParamId(s, "pan")), def.defaultPan) &&
                 host.processor.slotMidiNote(s) == (def.defaultMidiNote == drum::kNoMidiNote ? -1 : def.defaultMidiNote);
            if (s == kCrash)
                continue;
            const auto specs = host.processor.activeParamSpecs(s);
            for (std::size_t i = 0; i < specs.size(); ++i)
                ok = ok && host.get(P::slotModId(s, int(i))) == specs[i].defaultNorm;
        }
        return ok;
    };
    bool ok = atDefaults() && host.get(P::kMasterGainId) == 0.25f && host.processor.requestedDispatch() == Dispatch{2, 2};
    const auto specs = host.processor.activeParamSpecs(kCrash);
    for (std::size_t i = 0; i < specs.size(); ++i)
        ok = ok && host.get(P::slotModId(kCrash, int(i))) == specs[i].defaultNorm;
    check(ok && specs.size() == 8,
          "the single-cymbal app's untouched state gives the default kit, its crash at the Drum data's own values exactly");

    load(host, kLegacyMoved);
    const std::pair<const char*, float> moved[] = {
        {"tickLevelDb", -19.6f},   {"darkStartDb", 4.9f}, {"bloom", 0.0f},      {"bloomArrivalMs", 49.5f},
        {"bloomSustainS", 0.7f},   {"bloomSpeed", 1.83f}, {"bloomLevel", 2.28f}, {"bloomSpread", 0.83f}};
    ok = atDefaults() && near(host.get(P::kMasterGainId), 0.13f) && near(host.get(P::kVelocityId), 0.2f) &&
         near(host.get(P::slotParamId(kCrash, "decay")), 0.429348886f) &&
         host.processor.requestedDispatch() == Dispatch{1, 3};
    for (const auto& [id, value] : moved) {
        const int i = drum::findParam(specs, id);
        ok = ok && i >= 0 && std::fabs(specs[std::size_t(i)].fromNorm(host.get(P::slotModId(kCrash, i))) - value) < 1e-4f;
    }
    check(ok, "its moved sliders become the crash's modifiers and decay, the strike velocity and the master gain");
    {
        Host bare;
        load(bare, R"(<?xml version="1.0" encoding="UTF-8"?><Stickworks dispatchStep="2" dispatchLatencyBlocks="1">
  <PARAM id="outputGain" value="0.4"/><PARAM id="decay"/><PARAM id="strikeVelocity"/><PARAM id="bloom"/>
  <PARAM id="tickLevelDb" value="-9.0"/><PARAM id="bloomArrivalMs"/></Stickworks>)");
        const auto modifier = [&](const char* id) {
            const auto i = std::size_t(drum::findParam(specs, id));
            return std::pair{bare.get(P::slotModId(kCrash, int(i))), specs[i].defaultNorm};
        };
        const auto [bloom, bloomDefault] = modifier("bloom");
        const auto [arrival, arrivalDefault] = modifier("bloomArrivalMs");
        check(bloom == bloomDefault && bloom == 1.0f && arrival == arrivalDefault && near(bare.get(P::kMasterGainId), 0.4f) &&
                  near(bare.get(P::slotParamId(kCrash, "decay")), 1.0f) && near(bare.get(P::kVelocityId), 0.8f),
              "a setting it saved without a value was at its default, and is again: the Bloom stays on");
    }
    const auto state = save(host);
    Host again;
    again.processor.setStateInformation(state.getData(), int(state.getSize()));
    check(save(again) == state, "saved from there, it is an ordinary state of the kit");

    // Things that aren't states at all.
    const auto before = save(host);
    std::mt19937 random(5);
    std::vector<char> noise(4096);
    for (int round = 0; round < 50; ++round) {
        for (char& c : noise)
            c = char(random());
        host.processor.setStateInformation(noise.data(), int(noise.size()));
    }
    host.processor.setStateInformation(nullptr, 0);
    host.processor.setStateInformation(before.getData(), int(before.getSize()) / 2);
    load(host, "<SomethingElse/>");
    const bool unchanged = save(host) == before;
    load(host, R"(<Stickworks stateVersion="2"><KIT><SLOT id="cym_0" midiNote="999"/><SLOT/></KIT><PARAM id="cym_0_gain"/><PARAM/></Stickworks>)");
    load(host, "<Stickworks/>");
    check(unchanged && atDefaults(), "garbage is ignored, and a state with pieces missing loads as defaults");
}

} // namespace

void checkState()
{
    checkRoundTrip();
    checkMissingModel();
    checkLegacyState();
}

// ---- Allocations ----------------------------------------------------------------------------------------------------------------

} // namespace dispatch_test

// libmalloc calls this, if it is set, for every allocation and every free in the process: from operator new, from
// malloc(), and from system frameworks alike. (It is what Apple's malloc stack logging uses.)
extern "C" {
using MallocLogger = void(std::uint32_t type, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uint32_t);
extern MallocLogger* malloc_logger;
}

#if defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define DRUM_OWN_MALLOC 1  // a sanitizer's allocator doesn't call malloc_logger
#endif
#endif

namespace dispatch_test {
namespace {

std::atomic<pthread_t> watched[2];  // the callbacks' thread while it is in one, and the worker
std::atomic<int> mallocs{0};

[[maybe_unused]] void countMalloc(std::uint32_t, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                  std::uint32_t)
{
    const pthread_t self = pthread_self();
    if (watched[0].load() == self || watched[1].load() == self)
        mallocs.fetch_add(1);
}

// Tells which thread the worker is.
struct ThreadSpy final : drum::DrumModel {
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const ModelEvent>, const drum::ModelParams&) override
    {
        watched[1].store(pthread_self());
        std::fill_n(out, numSamples, 0.0f);
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
};

} // namespace

void checkAllocations()
{
#if DRUM_OWN_MALLOC
    std::printf("(allocations aren't checked under a sanitizer)\n");
#else
    malloc_logger = &countMalloc;
    watched[0].store(pthread_self());
    // Through volatile pointers, or the compiler leaves them out.
    int* volatile one = new int(1);
    void* volatile bytes = std::malloc(100);
    std::free(bytes);
    delete one;
    watched[0].store(nullptr);
    const int seen = mallocs.exchange(0);
    check(seen == 4, "the allocation counter sees new, malloc(), free() and delete on the thread it watches");

    // Every kind of event and change. In Step 1 the callback renders, so watching it is enough. GPU Models only in Step
    // 2: rendering one allocates inside Metal, on the worker, which is then not watched.
    for (int run = 0; run < 3; ++run) {
        const Dispatch dispatch{run == 0 ? 1 : 2, 2};
        const bool gpu = run == 2;
        Host host;
        host.open({{kKick, "modal_cymbal_cpu"}, {kHat, "modal_cymbal_cpu"}, {kCrash, "modal_cymbal_cpu"}}, dispatch);
        host.processor.selectModel(kSnare, "shell_snare");  // hears the kick
        host.set(P::kDryBypassId, 0.0f);
        if (gpu)
            host.processor.selectModel(kRide, "modal_cymbal");
        else if (run == 1)
            host.processor.installModel(kCowbell, "sine", std::make_unique<ThreadSpy>());
        const auto state = save(host);
        const juce::uint8 sysex[] = {0xf0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0xf7};
        juce::AudioBuffer<float> buffer(2, host.blockSize);
        watched[1].store(nullptr);
        mallocs.store(0);
        bool ok = true, watching = run != 1;
        for (int b = 0; b < 400; ++b) {
            Midi midi;
            if (b % 10 == 0)
                midi.note(36, 5).note(49, 60).note(46, 70).note(51, 71).note(39, 80).controller(4, b % 128, 90)
                    .controller(36, 3, 91).polyPressure(49, b % 128, 100).channelPressure(b % 128, 101);
            if (b % 50 == 7) {
                midi.buffer.addEvent(sysex, int(sizeof sysex), 11);
                for (int i = 0; i < 100; ++i)
                    midi.note(36, i);
            }
            if (b % 9 == 0)
                host.processor.pushUiEvent(kCrash, {.type = ModelEventType::Strike, .velocity = 0.5f});
            if (b % 13 == 0)
                host.set(P::slotParamId(kCrash, "pan"), float(b % 5) / 5.0f);
            if (b % 17 == 0)
                host.set(P::slotParamId(kKick, "mute"), float(b % 2));
            if (b % 19 == 0)
                host.set(P::kRoomSizeId, float(b % 4) / 3.0f);
            if (b % 60 == 45)
                host.set(b % 120 == 45 ? P::kRoomLevelId : P::kBusCompAmountId, b % 240 < 120 ? 0.0f : 1.0f);
            if (b % 100 == 75)
                host.set(P::kDryBypassId, b % 200 == 75 ? 1.0f : 0.0f);
            if (b % 30 == 3)
                host.processor.pickLoopPattern(b % 5);
            if (b % 70 == 10)
                host.set(P::kLoopPlayingId, b % 140 == 10 ? 1.0f : 0.0f);
            if (b % 40 == 20)
                host.processor.selectModel(kHat, b % 80 == 20 ? "none" : "modal_cymbal_cpu");
            if (b == 300)
                host.processor.setStateInformation(state.getData(), int(state.getSize()));
            if (b >= 320 && b % 16 == 0)
                host.processor.loadKitPreset(b / 16 % 5);
            if (b % 25 == 4)
                host.processor.startMidiLearn(kSnare);
            host.processor.applyLearnedNote();
            watched[0].store(pthread_self());
            host.processor.processBlock(buffer, midi.buffer);
            watched[0].store(nullptr);
            ++host.callbacks;
            watching = watching || watched[1].load() != nullptr;
            ok = (!host.processor.dispatcher().isRunning() || waitFor(host.processor.dispatcher(), host.callbacks)) && ok;
        }
        const int counted = mallocs.exchange(0);
        watched[1].store(nullptr);
        const char* names[] = {"Step 1: processBlock(), rendering included",
                               "Step 2: processBlock(), and the worker's rendering",
                               "Step 2: processBlock(), with a GPU Model on the worker"};
        check(ok && watching && counted == 0 && buffer.getMagnitude(0, host.blockSize) > 0.0f,
              std::string(names[run]) + ", allocates and frees nothing in 400 callbacks of notes, pedal, pressure, SysEx, "
                                        "overflow, loops, moving parameters, swaps, a loaded state, presets and MIDI Learn (" +
                  std::to_string(counted) + ")");
    }
    malloc_logger = nullptr;
#endif
}

} // namespace dispatch_test
