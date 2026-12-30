// dispatch_test's checks of the mix bus and the snare's bleed as the app has them: the parameters and what they start at,
// both steps, saved states, and the counters behind the bus. What the bus does to the sound is kit_mix_bus_test's.

#include "DispatchTest.h"

#include "KitMixBus.h"
#include "SympatheticBleed.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

namespace dispatch_test {
namespace {

using P = StickworksProcessor;
using Dispatch = P::Dispatch;

const std::vector<std::pair<int, std::string>> kSomeDrums{{kKick, "shell_kick"}, {kSnare, "shell_snare"}, {4, "shell_tom_floor"},
                                                          {kHat, "modal_cymbal_cpu"}, {kCrash, "modal_cymbal_cpu"}};
constexpr const char* kBusIds[] = {P::kOverheadLevelId, P::kRoomLevelId, P::kRoomSizeId, P::kBusCompAmountId,
                                   P::kDryBypassId, P::kSympatheticBleedId};

bool close(float a, float b) { return std::fabs(a - b) < 1e-6f; }

// Opens these Drums with the bus as a new processor has it.
bool openWet(Host& host, const std::vector<std::pair<int, std::string>>& models, Dispatch dispatch)
{
    const bool ok = host.open(models, dispatch);
    host.set(P::kDryBypassId, 0.0f);
    return ok;
}

bool busAtDefaults(Host& host)
{
    const drum::MixBusParams& d = drum::kDefaultMixBus;
    return close(host.get(P::kOverheadLevelId), d.overheadLevel) && close(host.get(P::kRoomLevelId), d.roomLevel) &&
           close(host.get(P::kRoomSizeId), d.roomSize) && close(host.get(P::kBusCompAmountId), d.busCompAmount) &&
           host.get(P::kDryBypassId) == 0.0f && close(host.get(P::kSympatheticBleedId), drum::kDefaultSympatheticBleed);
}

double difference(const Stereo& a, const Stereo& b)
{
    if (a.left.size() != b.left.size())
        return std::numeric_limits<double>::infinity();
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.left.size(); ++i)
        worst = std::max({worst, std::fabs(a.left[i] - b.left[i]), std::fabs(a.right[i] - b.right[i])});
    return double(worst);
}
double peakOf(const Stereo& x)
{
    return difference(x, {std::vector<float>(x.left.size(), 0.0f), std::vector<float>(x.right.size(), 0.0f)});
}

// A built-in loop.
Stereo playLoop(Host& host, int pattern, int blocks, bool& ok)
{
    Stereo out;
    host.processor.pickLoopPattern(pattern);
    host.set(P::kLoopPlayingId, 1.0f);
    ok = host.run(blocks, out) && ok;
    return out;
}

void checkParametersReachIt()
{
    Host fresh;
    check(busAtDefaults(fresh), "a new processor has the mix bus and the bleed at drum::kDefaultMixBus and kDefaultSympatheticBleed");

    // The direct sum: every part at 0. Dry Bypass must give the same with all of them up.
    bool ok = true;
    const auto play = [&](const std::vector<std::pair<const char*, float>>& settings) {
        Host host;
        ok = openWet(host, kSomeDrums, {1, 1}) && ok;
        for (const char* id : kBusIds)
            host.set(id, 0.0f);
        for (const auto& [id, value] : settings)
            host.set(id, value);
        host.start({1, 1});
        return playLoop(host, 0, 200, ok);
    };
    const Stereo direct = play({});
    const Stereo dry = play({{P::kOverheadLevelId, 1.0f}, {P::kRoomLevelId, 1.0f}, {P::kBusCompAmountId, 1.0f},
                             {P::kSympatheticBleedId, 1.0f}, {P::kDryBypassId, 1.0f}});
    check(ok && dry == direct && peakOf(direct) > 0.05,
          "Dry Bypass with everything else turned up is the direct sum of the slots, sample for sample");
    std::string missing;
    for (const char* id : {P::kOverheadLevelId, P::kRoomLevelId, P::kBusCompAmountId, P::kSympatheticBleedId})
        if (difference(play({{id, 1.0f}}), direct) < 1e-3)
            missing += std::string(" ") + id;
    if (difference(play({{P::kRoomLevelId, 1.0f}, {P::kRoomSizeId, 1.0f}}), play({{P::kRoomLevelId, 1.0f}})) < 1e-3)
        missing += " roomSize";
    check(ok && missing.empty(), "each of the bus's parameters is heard by itself" + (missing.empty() ? "" : ", but not" + missing));
}

void checkSteps()
{
    // Everything moves, on the GUI's side of the queue.
    const auto play = [](Dispatch dispatch, int extra, bool& ok) {
        Host host;
        ok = openWet(host, kSomeDrums, dispatch) && ok;
        host.processor.pickLoopPattern(4);
        host.set(P::kLoopBpmId, 200.0f);
        host.set(P::kLoopPlayingId, 1.0f);
        Stereo out;
        for (int b = 0; b < 600 + extra; ++b) {
            if (b % 50 == 20)
                host.set(P::kRoomSizeId, float(b % 7) / 6.0f);
            if (b % 60 == 30)
                host.set(P::kOverheadLevelId, float(b % 5) / 4.0f);
            if (b % 90 == 40)
                host.set(P::kRoomLevelId, b % 180 == 40 ? 0.0f : 0.6f);
            if (b % 110 == 50)
                host.set(P::kDryBypassId, b % 220 == 50 ? 1.0f : 0.0f);
            if (b % 70 == 60)
                host.set(P::kSympatheticBleedId, b % 140 == 60 ? 0.0f : 1.0f);
            ok = host.run(1, out) && ok;
        }
        ok = ok && host.processor.status().sanitized == 0 && host.processor.status().lateBlocks == 0;
        return out;
    };
    bool ok = true;
    const Stereo step1 = play({1, 1}, 0, ok);
    constexpr int k = 2;
    const Stereo step2 = play({2, k}, k, ok);
    const std::size_t delay = k * 256;
    const bool same = step2.left.size() == step1.left.size() + delay &&
                      std::equal(step1.left.begin(), step1.left.end(), step2.left.begin() + std::ptrdiff_t(delay)) &&
                      std::equal(step1.right.begin(), step1.right.end(), step2.right.begin() + std::ptrdiff_t(delay));
    check(ok && same && peakOf(step1) > 0.05,
          "Step 2 is Step 1 two blocks later, bit for bit, with the bus and the bleed on and moving under a loop");
}

void checkBlockSizes()
{
    // The hi-hat and the cymbals, whose own sound doesn't depend on the block size (KitMixBusTest.cpp has the shells).
    for (const double sampleRate : {48000.0, 44100.0}) {
        const auto play = [&](int blockSize) {
            Host host;
            host.sampleRate = sampleRate;
            host.blockSize = blockSize;
            openWet(host, {{kKick, "sine"}, {kSnare, "sine"}, {kHat, "modal_cymbal_cpu"}, {kCrash, "modal_cymbal_cpu"}}, {1, 2});
            host.processor.pickLoopPattern(4);
            host.set(P::kLoopBpmId, 240.0f);
            host.set(P::kLoopPlayingId, 1.0f);
            Stereo out;
            const auto samples = std::size_t(5.0 * sampleRate);
            host.run(int(samples) / blockSize + 1, out);
            out.left.resize(samples);
            out.right.resize(samples);
            return out;
        };
        const Stereo reference = play(512);
        const double worst = std::max(difference(play(64), reference), difference(play(73), reference));
        char numbers[80];
        std::snprintf(numbers, sizeof numbers, " (largest difference %.2g, peak %.2g)", worst, peakOf(reference));
        check(worst <= 1e-4 && peakOf(reference) > 0.05,
              "a loop through the bus at its defaults sounds the same in blocks of 64, 73 and 512 samples at " +
                  std::to_string(int(sampleRate)) + " Hz" + numbers);
    }
}

void checkBleedInTheApp()
{
    // The snare soloed, and only the kick struck.
    Host host;
    bool ok = openWet(host, {{kKick, "shell_kick"}, {kSnare, "shell_snare"}}, {2, 1});
    for (const char* id : kBusIds)
        host.set(id, 0.0f);
    host.set(P::slotParamId(kSnare, "solo"), 1.0f);
    Stereo ignored;
    ok = host.run(20, ignored) && ok;  // until the levels are where they go
    const auto heard = [&](float bleed) {
        host.set(P::kSympatheticBleedId, bleed);
        host.processor.pushUiEvent(kKick, {.type = drum::ModelEventType::Strike, .velocity = 1.0f});
        Stereo out;
        ok = host.run(60, out) && ok;
        const double peak = peakOf(out);
        ok = host.run(2000, ignored) && ok;  // until it is quiet
        return peak;
    };
    const double none = heard(0.0f), some = heard(drum::kDefaultSympatheticBleed), full = heard(1.0f);
    ok = host.processor.selectModel(kSnare, "sine") && ok;
    const double sine = heard(1.0f);
    ok = host.processor.selectModel(kSnare, "shell_snare") && ok;
    const double back = heard(1.0f);
    char numbers[100];
    std::snprintf(numbers, sizeof numbers, " (peaks 0, %.1e at the default, %.1e at 1)", some, full);
    check(ok && none == 0.0 && some > 1e-4 && full > 2.0 * some && sine == 0.0 && back > 0.5 * full,
          std::string("a kick rattles the snare in the app: not at 0, more at 1, not a Model that hears nothing, and again "
                      "when the snare is back") + numbers);
}

// Every third sample isn't a number.
struct Broken final : drum::DrumModel {
    void prepare(double, int) override {}
    void reset() override {}
    void render(float* out, int numSamples, std::span<const drum::ModelEvent>, const drum::ModelParams&) override
    {
        for (int i = 0; i < numSamples; ++i)
            out[i] = i % 3 == 0 ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
    }
    double lastGpuTimeSeconds() const override { return 0.0; }
};

void checkCounters()
{
    Stereo out[2];
    bool ok = true;
    std::uint64_t counted = 0;
    for (int broken = 0; broken < 2; ++broken) {
        Host host;
        ok = openWet(host, {{kSnare, "shell_snare"}, {kCrash, "modal_cymbal_cpu"}}, {1, 1}) && ok;
        if (broken == 1)
            host.processor.installModel(kKick, "sine", std::make_unique<Broken>());
        host.processor.pushUiEvent(kCrash, {.type = drum::ModelEventType::Strike, .velocity = 1.0f});
        ok = host.run(50, out[broken]) && ok;
        counted = host.processor.status().sanitized;
    }
    check(ok && out[0] == out[1] && counted == 50 * 86,
          "a Model that returns NaN is counted sample by sample with the bus on, and neither the room nor the snare gets any of it");

    // The limiter has the last word after the bus.
    Host loud;
    ok = openWet(loud, kSomeDrums, {1, 1});
    loud.set(P::kMasterGainId, 1.0f);
    for (const char* id : {P::kOverheadLevelId, P::kRoomLevelId, P::kSympatheticBleedId})
        loud.set(id, 1.0f);
    for (const auto& [slot, id] : kSomeDrums)
        loud.set(P::slotParamId(slot, "gain"), 2.0f);
    const Stereo y = playLoop(loud, 0, 400, ok);
    check(ok && peakOf(y) <= 1.0 && peakOf(y) > 0.5 && loud.processor.status().sanitized == 0,
          "with every level at its highest the output still stays within full scale");
}

juce::String xmlOf(Host& host)
{
    juce::MemoryBlock state;
    host.processor.getStateInformation(state);
    return juce::AudioProcessor::getXmlFromBinary(state.getData(), int(state.getSize()))->toString();
}
void load(Host& host, const juce::String& xml)
{
    juce::MemoryBlock state;
    juce::AudioProcessor::copyXmlToBinary(*juce::parseXML(xml), state);
    host.processor.setStateInformation(state.getData(), int(state.getSize()));
}

void checkStates()
{
    Host host;
    for (const char* id : kBusIds)
        host.set(id, 1.0f);
    // Before the bus did anything, its parameters were saved without a value, or with one that nobody had heard.
    load(host, R"(<Stickworks stateVersion="2"><KIT/><PARAM id="overheadLevel"/><PARAM id="roomLevel" value="0.0"/>
        <PARAM id="roomSize" value="0.5"/><PARAM id="busCompAmount" value="0.0"/><PARAM id="dryBypass" value="1.0"/>
        <PARAM id="sympatheticBleed" value="0.0"/><PARAM id="masterGain" value="0.4"/></Stickworks>)");
    const bool older = busAtDefaults(host) && close(host.get(P::kMasterGainId), 0.4f);
    for (const char* id : kBusIds)
        host.set(id, 1.0f);
    load(host, R"(<Stickworks dispatchStep="2" dispatchLatencyBlocks="2"><PARAM id="outputGain" value="0.3"/></Stickworks>)");
    check(older && busAtDefaults(host) && close(host.get(P::kMasterGainId), 0.3f),
          "a kit saved before the bus worked, and the single-cymbal app's, load with the bus at its defaults and keep the rest");

    // The toms' tuning sits where they once had the snare's wires. A state from then has them off, which would be the
    // bottom head as low as it goes; one from now means what it says. The snare's own are left alone in both.
    Host tuned;
    const auto toms = [&](int version) {
        load(tuned, "<Stickworks stateVersion=\"" + juce::String(version) + "\"><KIT><SLOT id=\"shell_1\" model=\"shell_snare\"/>"
                   "<SLOT id=\"shell_2\" model=\"shell_tom_hi\"/></KIT><PARAM id=\"shell_1_mod5\" value=\"0.25\"/>"
                   "<PARAM id=\"shell_2_mod2\" value=\"0.75\"/><PARAM id=\"shell_2_mod5\" value=\"0.0\"/>"
                   "<PARAM id=\"shell_2_mod6\" value=\"1.0\"/></Stickworks>");
        return close(tuned.get("shell_1_mod5"), 0.25f) && close(tuned.get("shell_2_mod2"), 0.75f);
    };
    const bool then = toms(3) && close(tuned.get("shell_2_mod5"), 0.5f) && close(tuned.get("shell_2_mod6"), 0.5f);
    const bool now = toms(4) && close(tuned.get("shell_2_mod5"), 0.0f) && close(tuned.get("shell_2_mod6"), 1.0f);
    check(then && now, "a kit saved when the toms still had wires loads with their tuning at its defaults, one from now as it was");

    // From now on what is saved is what was chosen, zeros too.
    const std::pair<const char*, float> chosen[] = {{P::kOverheadLevelId, 0.0f}, {P::kRoomLevelId, 0.75f},
                                                    {P::kRoomSizeId, 0.0f},      {P::kBusCompAmountId, 0.0f},
                                                    {P::kDryBypassId, 1.0f},     {P::kSympatheticBleedId, 0.0f}};
    for (const auto& [id, value] : chosen)
        host.set(id, value);
    const juce::String saved = xmlOf(host);
    Host other;
    load(other, saved);
    bool ok = saved.contains("stateVersion=\"4\"") && xmlOf(other) == saved;
    for (const auto& [id, value] : chosen)
        ok = ok && close(other.get(id), value);
    check(ok, "the bus's settings are saved and come back, a level at 0 and Dry Bypass included");
}

} // namespace

void checkMixBus()
{
    checkParametersReachIt();
    checkSteps();
    checkBlockSizes();
    checkBleedInTheApp();
    checkCounters();
    checkStates();
}

} // namespace dispatch_test
