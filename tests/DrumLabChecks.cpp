// dispatch_test's checks for ticket 12: that drum_lab's groove is what the app plays, to the last bit, and that the
// app's Reload TOML changes a slot's sound cleanly, or, on a broken file, not at all.

#include "KitPresets.h"
#include "DispatchTest.h"

#include "DrumDataLoader.h"
#include "OfflineKit.h"
#include "PluginEditor.h"
#include "ui/Widgets.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>

namespace dispatch_test {
namespace {

using P = StickworksProcessor;
using drum::lab::AppRange;
using drum::lab::OfflineKit;

// ---- groove --------------------------------------------------------------------------------------------------------------

struct SlotSetting {
    int slot;
    const char* suffix;  // gain, pan, tune, decay, mute, solo or mod0 .. mod7
    float value;
};

struct GrooveCase {
    std::string name;
    int pattern = 0;
    std::optional<float> bpm = {}, swing = {};
    double sampleRate = 48000.0;
    int blockSize = 256;
    std::vector<std::pair<int, std::string>> models = {};  // on top of the default kit
    std::vector<SlotSetting> settings = {};
    float masterGain = 0.25f;
    bool dryBypass = false;
    float mixBus = -1.0f;  // all the mix bus's levels; below 0: as they are
};

void apply(OfflineKit& kit, const SlotSetting& s)
{
    drum::SlotBlockParams& p = kit.slot(s.slot);
    const std::string suffix = s.suffix;
    if (suffix == "gain")
        p.gain = drum::lab::kSlotGainRange.stored(s.value);
    else if (suffix == "pan")
        p.pan = drum::lab::kPanRange.stored(s.value);
    else if (suffix == "tune")
        p.tuneSemitones = drum::lab::kTuneRange.stored(s.value);
    else if (suffix == "decay")
        p.decay = drum::lab::kDecayRange.stored(s.value);
    else if (suffix == "mute")
        p.mute = s.value >= 0.5f;
    else if (suffix == "solo")
        p.solo = s.value >= 0.5f;
    else
        p.mods[std::size_t(suffix.back() - '0')] = s.value;
}

// Plays the case in the app's processor and in drum_lab's kit: about a bar, stopped, and then the tail. How many
// samples differ, or -1 if something went wrong. The loop ends with a block, since that is when the app can stop it.
std::int64_t differences(const GrooveCase& c, int& strikes, double& peak)
{
    const auto patterns = drum::builtInLoopPatterns();
    const float bpm = c.bpm.value_or(float(patterns[std::size_t(c.pattern)].defaultBpm));
    const float swing = c.swing.value_or(float(patterns[std::size_t(c.pattern)].defaultSwing));
    const int loopBlocks = int(std::ceil(4.5 * 60.0 / double(bpm) * c.sampleRate / c.blockSize));
    const int tailBlocks = int(1.5 * c.sampleRate / c.blockSize);

    Host host;
    host.sampleRate = c.sampleRate;
    host.blockSize = c.blockSize;
    bool ok = true;
    for (const auto& [slot, id] : c.models)
        ok = host.processor.selectModel(slot, id) && ok;
    host.set(P::kMasterGainId, c.masterGain);
    host.set(P::kDryBypassId, c.dryBypass ? 1.0f : 0.0f);
    if (c.mixBus >= 0.0f)
        for (const auto& parameter : drum::lab::kKitParameters)
            if (juce::String(parameter.id) != P::kMasterGainId)
                host.set(parameter.id, c.mixBus);
    for (const SlotSetting& s : c.settings)
        host.set(P::slotParamId(s.slot, s.suffix), s.value);
    host.processor.pickLoopPattern(c.pattern);
    if (c.bpm)
        host.set(P::kLoopBpmId, *c.bpm);
    if (c.swing)
        host.set(P::kLoopSwingId, *c.swing);
    host.start({1, 2});
    Stereo app;
    host.set(P::kLoopPlayingId, 1.0f);
    ok = host.run(loopBlocks, app) && ok;
    host.set(P::kLoopPlayingId, 0.0f);
    ok = host.run(tailBlocks, app) && ok;

    OfflineKit kit(c.sampleRate, c.blockSize);
    std::string error;
    ok = kit.setDefaultKit(&error) && ok;
    for (const auto& [slot, id] : c.models)
        ok = kit.setModel(slot, id, &error) && ok;
    kit.snapshot().masterGain = drum::lab::kUnitRange.stored(c.masterGain);
    kit.snapshot().dryBypass = c.dryBypass;
    if (c.mixBus >= 0.0f)
        for (const auto& parameter : drum::lab::kKitParameters)
            if (juce::String(parameter.id) != P::kMasterGainId)
                kit.snapshot().*parameter.value = drum::lab::kUnitRange.stored(c.mixBus);
    for (const SlotSetting& s : c.settings)
        apply(kit, s);
    const drum::lab::KitTake take =
        kit.playLoop(c.pattern, drum::lab::kBpmRange.stored(bpm), drum::lab::kUnitRange.stored(swing),
                     std::int64_t(loopBlocks) * c.blockSize, std::int64_t(tailBlocks) * c.blockSize);
    if (!ok || take.left.size() != app.left.size() || take.right.size() != app.right.size()) {
        std::printf("       %s: %s\n", c.name.c_str(), error.c_str());
        return -1;
    }
    std::int64_t different = 0;
    for (std::size_t n = 0; n < app.left.size(); ++n)
        different += (take.left[n] != app.left[n] ? 1 : 0) + (take.right[n] != app.right[n] ? 1 : 0);
    for (const int count : take.strikes)
        strikes += count;
    for (const float y : take.left)
        peak = std::max(peak, double(std::fabs(y)));
    return different;
}

// The app's parameters against what drum_lab has of them: their values when nobody has touched them, and after being
// set to anything at all.
void checkParameters()
{
    Host host;
    OfflineKit kit(48000.0, 256);
    std::string error;
    bool ok = kit.setDefaultKit(&error);
    const drum::KitBlockSnapshot& s = kit.snapshot();
    const auto same = [&](const juce::String& id, float value) {
        if (host.get(id) != value) {
            std::printf("       %s: %.9g in the app, %.9g in drum_lab\n", id.toRawUTF8(), double(host.get(id)), double(value));
            ok = false;
        }
    };
    for (const auto& parameter : drum::lab::kKitParameters)
        same(parameter.id, s.*parameter.value);
    same(P::kDryBypassId, s.dryBypass ? 1.0f : 0.0f);
    for (const drum::KitSlotDef& def : drum::kKitSlots) {
        const auto id = [&](const char* suffix) { return P::slotParamId(def.index, suffix); };
        const drum::SlotBlockParams& slot = s.slots[std::size_t(def.index)];
        same(id("gain"), slot.gain);
        same(id("pan"), slot.pan);
        same(id("tune"), slot.tuneSemitones);
        same(id("decay"), slot.decay);
        same(id("mute"), slot.mute ? 1.0f : 0.0f);
        same(id("solo"), slot.solo ? 1.0f : 0.0f);
        ok = kit.modelId(def.index) == host.processor.requestedModelId(def.index) && ok;
        for (std::size_t i = 0; i < host.processor.activeParamSpecs(def.index).size(); ++i)
            same(P::slotModId(def.index, int(i)), slot.mods[i]);
    }
    check(ok, "groove starts from the app's own kit: every slot's Model, and every parameter's default");

    const struct {
        juce::String id;
        AppRange range;
    } ranges[] = {{P::kMasterGainId, drum::lab::kUnitRange},          {P::kLoopBpmId, drum::lab::kBpmRange},
                  {P::kLoopSwingId, drum::lab::kUnitRange},           {P::slotParamId(kRide, "gain"), drum::lab::kSlotGainRange},
                  {P::slotParamId(kRide, "pan"), drum::lab::kPanRange}, {P::slotParamId(kRide, "tune"), drum::lab::kTuneRange},
                  {P::slotParamId(kRide, "decay"), drum::lab::kDecayRange}};
    std::mt19937 random(12);
    ok = true;
    int tried = 0;
    for (const auto& [id, range] : ranges)
        for (int i = 0; i < 2000; ++i, ++tried) {
            const float value = i == 0 ? range.lo : i == 1 ? range.hi : std::uniform_real_distribution<float>(range.lo, range.hi)(random);
            host.set(id, value);
            if (host.get(id) != range.stored(value)) {
                if (ok)
                    std::printf("       %s set to %.9g: %.9g in the app, %.9g in drum_lab\n", id.toRawUTF8(), double(value),
                                double(host.get(id)), double(range.stored(value)));
                ok = false;
            }
        }
    check(ok, std::to_string(tried) + " values set in the app come back as drum_lab rounds them, to the last bit");
}

} // namespace

void checkGroove()
{
    std::printf("\ndrum_lab groove against the app (Step 1):\n");
    checkParameters();

    std::vector<GrooveCase> cases;
    const auto patterns = drum::builtInLoopPatterns();
    for (int p = 0; p < int(patterns.size()); ++p)
        cases.push_back({std::string("the default kit playing ") + patterns[std::size_t(p)].id, p});
    cases.push_back({"44.1 kHz in blocks of 512, at 97.3 bpm with swing", 2, 97.3f, 0.41f, 44100.0, 512});
    cases.push_back({"blocks of 64 at 211.7 bpm", 0, 211.7f, 0.0f, 48000.0, 64});
    // The ticket's own command line.
    cases.push_back({"jazz_comping with the ride and hi-hat chosen", 2, 142.0f, {}, 48000.0, 256,
                     {{kRide, "modal_ride_cpu"}, {kHat, "hihat_modal"}}});
    cases.push_back({"a GPU Model in the kit", 2, {}, {}, 48000.0, 256, {{kRide, "modal_ride"}}});
    cases.push_back({"every kind of parameter moved, and driven into the limiter", 0, 133.0f, 0.3f, 48000.0, 256,
                     {{kCowbell, "none"}, {kSnare, "modal_parametric"}},
                     {{kKick, "gain", 1.7f}, {kKick, "tune", -3.7f}, {kSnare, "mod2", 0.21f}, {kSnare, "decay", 0.6f},
                      {kHat, "mod1", 0.83f}, {kHat, "pan", 0.33f}, {kCrash, "decay", 1.9f}, {kRide, "mute", 1.0f}},
                     1.0f});
    cases.push_back({"one slot on solo, and the mix bus bypassed", 1, {}, {}, 48000.0, 256, {}, {{kHat, "solo", 1.0f}}, 0.25f, true, 0.6f});
    cases.push_back({"the mix bus turned up", 0, {}, {}, 48000.0, 256, {}, {}, 0.25f, false, 0.6f});
    // Bars that end inside a block: the app can only stop with the next one, but up to there the two are the same.
    {
        Host host;
        host.processor.pickLoopPattern(2);
        host.start({1, 2});
        host.set(P::kLoopPlayingId, 1.0f);
        const std::int64_t end = drum::lab::sampleOfBeat(16.0, host.get(P::kLoopBpmId), 48000.0);
        Stereo app;
        const bool ran = host.run(int(end / 256) + 1, app);
        OfflineKit kit(48000.0, 256);
        std::string error;
        const bool built = kit.setDefaultKit(&error);
        const auto take = kit.playLoop(2, host.get(P::kLoopBpmId), host.get(P::kLoopSwingId), end, 0);
        check(ran && built && end % 256 != 0 && std::equal(take.left.begin(), take.left.end(), app.left.begin()) &&
                  std::equal(take.right.begin(), take.right.end(), app.right.begin()),
              "four bars at 142 bpm, which end in the middle of a block, are the app's up to their last sample");
    }
    for (const GrooveCase& c : cases) {
        int strikes = 0;
        double peak = 0.0;
        const std::int64_t different = differences(c, strikes, peak);
        char text[200];
        std::snprintf(text, sizeof text, "%s: %d Strikes, peak %.3f, stopped and rung out: %lld samples differ", c.name.c_str(),
                      strikes, peak, static_cast<long long>(different));
        check(different == 0 && strikes > 3 && peak > 0.01, text);
    }
}

// ---- reload --------------------------------------------------------------------------------------------------------------

namespace {

namespace fs = std::filesystem;

// A copy of the assets that Reload TOML reads, for as long as this lives.
class ScratchAssets {
public:
    ScratchAssets()
    {
        Host host;
        const fs::path original = host.processor.drumDataFolder(kCrash);  // the source tree's
        root_ = fs::temp_directory_path() / ("stickworks_reload_" + std::to_string(std::random_device{}()));
        fs::create_directories(root_ / "mode_tables");
        std::error_code error;
        fs::copy(original, folder(), error);
        ok = !error && !original.empty();
        toml_ = read();
        setenv("STICKWORKS_ASSETS_DIR", root_.c_str(), 1);
    }
    ~ScratchAssets()
    {
        unsetenv("STICKWORKS_ASSETS_DIR");
        std::error_code ignored;
        fs::remove_all(root_, ignored);
    }
    ScratchAssets(const ScratchAssets&) = delete;
    ScratchAssets& operator=(const ScratchAssets&) = delete;

    fs::path folder() const { return root_ / "mode_tables" / "crash_cc0"; }
    // drum.toml as it was, but with `from` replaced.
    void edit(const std::string& from = "", const std::string& to = "")
    {
        std::string text = toml_;
        if (!from.empty()) {
            const auto at = text.find(from);
            ok = ok && at != std::string::npos;
            if (at != std::string::npos)
                text.replace(at, from.size(), to);
        }
        std::ofstream(folder() / "drum.toml") << text;
    }
    bool ok = false;

private:
    std::string read() const
    {
        std::ostringstream text;
        text << std::ifstream(folder() / "drum.toml").rdbuf();
        return text.str();
    }
    fs::path root_;
    std::string toml_;
};

constexpr const char* kStage = "\ntau_stage_s = 0.042";
constexpr const char* kSlowStage = "\ntau_stage_s = 0.120";
constexpr int kArrival = 3, kSustain = 4;  // modal_cymbal_cpu's modifiers

juce::MidiBuffer crash(int velocity = 110)
{
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(10, 49, juce::uint8(velocity)), 0);
    return midi;
}

juce::Component* findById(juce::Component& parent, const juce::String& id)
{
    for (auto* child : parent.getChildren()) {
        if (child->getComponentID() == id)
            return child;
        if (auto* found = findById(*child, id))
            return found;
    }
    return nullptr;
}

double largestStep(const std::vector<float>& y, std::size_t begin, std::size_t end)
{
    double step = 0.0;
    for (std::size_t n = std::max<std::size_t>(begin, 1); n < std::min(end, y.size()); ++n)
        step = std::max(step, std::fabs(double(y[n]) - double(y[n - 1])));
    return step;
}

// The sound: what a reload changes, and what it leaves alone.
void checkReloadedSound(ScratchAssets& assets)
{
    const P::Dispatch step1{1, 2};
    const auto play = [&](Host& host) {
        Stereo out;
        host.run(40, out);  // the old Model's fade
        out = {};
        host.run(crash(), out);
        host.run(180, out);
        return out;
    };
    Host builtIn, same, slower;
    bool ok = assets.ok && builtIn.open({{kCrash, "modal_cymbal_cpu"}}, step1) &&
              same.open({{kCrash, "modal_cymbal_cpu"}}, step1) && slower.open({{kCrash, "modal_cymbal_cpu"}}, step1);
    assets.edit();
    ok = same.processor.reloadSlotDrumData(kCrash) && ok;
    const Stereo reference = play(builtIn);
    check(ok && play(same) == reference, "reloading files that nobody has edited gives the same sound, to the last bit");

    // The ticket's own example.
    slower.set(P::slotModId(kCrash, kSustain), 0.9f);
    slower.set(P::slotParamId(kCrash, "decay"), 1.5f);
    const float decay = slower.get(P::slotParamId(kCrash, "decay"));
    assets.edit(kStage, kSlowStage);
    ok = slower.processor.reloadSlotDrumData(kCrash) && assets.ok;
    const auto specs = slower.processor.activeParamSpecs(kCrash);
    const float arrival = slower.get(P::slotModId(kCrash, kArrival));
    check(ok && std::fabs(specs[kArrival].fromNorm(arrival) - 120.0f) < 0.01f && arrival == specs[kArrival].defaultNorm &&
              slower.get(P::slotModId(kCrash, kSustain)) == 0.9f && slower.get(P::slotParamId(kCrash, "decay")) == decay &&
              slower.processor.modelError(kCrash).empty() && !slower.processor.drumDataNote(kCrash).empty(),
          "tau_stage_s = 0.120 in drum.toml moves the Bloom arrival to 120 ms, and leaves what the user has set");

    slower.set(P::slotModId(kCrash, kSustain), specs[kSustain].defaultNorm);
    slower.set(P::slotParamId(kCrash, "decay"), 1.0f);
    const Stereo edited = play(slower);
    OfflineKit kit(48000.0, 256);
    std::string error;
    const auto loaded = drum::loadDrumData(assets.folder().string(), &error);
    ok = loaded && kit.setModel(kCrash, "modal_cymbal_cpu", &error, drum::drumDataOf(loaded));
    kit.snapshot().dryBypass = true;  // as Host::open() has it
    // The same 40 blocks of silence first, so that both Strikes come at the same place.
    const drum::lab::TimedKitEvent strike{40 * 256, {kCrash, {.velocity = 110.0f / 127.0f, .articulation = drum::routeMidiNote(49).articulation}}};
    drum::lab::KitTake take = kit.playEvents({&strike, 1}, 221 * 256);
    take.left.erase(take.left.begin(), take.left.begin() + 40 * 256);
    check(ok && !(edited == reference) && take.left == edited.left,
          "the app then plays what drum_lab plays with --drum-data on the same folder, to the last bit, and not the old sound");
}

// A file with a mistake in it.
void checkFailedReload(ScratchAssets& assets)
{
    const struct {
        const char* what;
        const char* from;
        const char* to;
        const char* says;
    } mistakes[] = {{"a value that is no number", kStage, "\ntau_stage_s = fast", "tau_stage_s"},
                    {"a missing value", kStage, "", "tau_stage_s"},
                    {"half a line", kStage, "\ntau_stage_s", "drum.toml:"},
                    {"no Mode left", "mode_table_cut_db = 6.0", "mode_table_cut_db = -1000.0", "mode_table.csv: no Mode"}};
    for (const P::Dispatch& dispatch : {P::Dispatch{1, 2}, P::Dispatch{2, 2}}) {
        Host quiet, reloading;
        bool ok = quiet.open({{kCrash, "modal_cymbal_cpu"}}, dispatch) && reloading.open({{kCrash, "modal_cymbal_cpu"}}, dispatch);
        juce::MemoryBlock before, after;
        reloading.processor.getStateInformation(before);
        const auto revision = reloading.processor.modelRevision(kCrash);
        Stereo expected, heard;
        ok = quiet.run(crash(), expected) && reloading.run(crash(), heard) && ok;
        std::string errors;
        for (const auto& m : mistakes) {
            assets.edit(m.from, m.to);
            const bool failed = !reloading.processor.reloadSlotDrumData(kCrash);
            const std::string error = reloading.processor.modelError(kCrash);
            const bool named = failed && error.starts_with("not reloaded: ") && error.find(m.says) != std::string::npos;
            if (!named)
                std::printf("       %s: '%s'\n", m.what, error.c_str());
            ok = ok && named;
            if (dispatch.step == 1)
                errors += "\n         " + error;
            ok = quiet.run(20, expected) && reloading.run(20, heard) && ok;
        }
        reloading.processor.getStateInformation(after);
        ok = ok && assets.ok && heard == expected && before == after && reloading.processor.modelRevision(kCrash) == revision;
        check(ok, "Step " + std::to_string(dispatch.step) + ": a reload that fails changes no sample of what is ringing, no parameter "
                  "and no Model, only the slot's error" + (errors.empty() ? "" : ":" + errors));

        assets.edit();
        check(reloading.processor.reloadSlotDrumData(kCrash) && reloading.processor.modelError(kCrash).empty(),
              "Step " + std::to_string(dispatch.step) + ": mended, it reloads, and the error goes");
    }

    Host host;
    host.open({{kCrash, "modal_cymbal_cpu"}, {kKick, "shell_kick"}}, {1, 2});
    fs::rename(assets.folder(), assets.folder().string() + "_away");
    bool ok = !host.processor.reloadSlotDrumData(kCrash) && host.processor.modelError(kCrash).find("drum.toml") != std::string::npos;
    std::printf("       without the folder: '%s'\n", host.processor.modelError(kCrash).c_str());
    fs::rename(assets.folder().string() + "_away", assets.folder());
    ok = !host.processor.reloadSlotDrumData(kKick) && host.processor.drumDataFolder(kKick).empty() && ok;
    ok = !host.processor.reloadSlotDrumData(kRide) && !host.processor.reloadSlotDrumData(-1) && ok;
    check(ok, "without the folder, the file or a Model of that kind there is an error, and nothing else");

    // The default kit has the same crash Model, so its slot is kept as it is, but for the old complaint.
    const auto presets = builtInKitPresets();
    const auto fitted = std::find_if(presets.begin(), presets.end(), [](const KitPreset& p) { return std::string_view(p.id) == "default"; });
    const auto revision = host.processor.modelRevision(kCrash);
    ok = fitted != presets.end() && !host.processor.modelError(kCrash).empty();
    ok = ok && host.processor.loadKitPreset(int(fitted - presets.begin())) && host.processor.modelRevision(kCrash) == revision;
    check(ok && host.processor.modelError(kCrash).empty(), "a kit that keeps the slot's Model clears a failed reload's error");
}

// Reloads while the crash rings and another thread runs the callbacks: under AddressSanitizer this is where a Model that
// outlived its Drum data would show.
void checkReloadWhilePlaying(ScratchAssets& assets)
{
    for (const P::Dispatch& dispatch : {P::Dispatch{1, 2}, P::Dispatch{2, 2}})
        for (const char* model : {"modal_cymbal_cpu", "modal_cymbal"}) {
            Host host;
            bool ok = host.open({{kCrash, model}}, dispatch);
            const std::string what = "Step " + std::to_string(dispatch.step) + ", " + model;

            // One reload in a ring, block by block.
            Stereo out;
            ok = host.run(crash(127), out) && host.run(80, out) && ok;
            assets.edit(kStage, kSlowStage);
            const std::size_t reloaded = out.left.size();
            const auto t0 = std::chrono::steady_clock::now();
            ok = host.processor.reloadSlotDrumData(kCrash) && ok;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ok = host.run(40, out) && ok;
            const double ringing = largestStep(out.left, reloaded - 40 * 256, reloaded);
            const double fading = largestStep(out.left, reloaded, out.left.size());
            char text[240];
            std::snprintf(text, sizeof text, "%s: a reload in the middle of a ring makes no step above the ring's own (%.4f, ring %.4f); it "
                          "took %.0f ms", what.c_str(), fading, ringing, ms);
            check(ok && ringing > 0.0 && fading <= ringing, text);

            std::atomic<bool> stop{false};
            std::atomic<int> blocks{0};
            bool finite = true;
            std::thread callbacks([&] {
                juce::AudioBuffer<float> buffer(2, host.blockSize);
                for (int b = 0; !stop.load(); ++b) {
                    juce::MidiBuffer midi = b % 50 == 0 ? crash() : juce::MidiBuffer();
                    host.processor.processBlock(buffer, midi);
                    for (int n = 0; n < host.blockSize; ++n)
                        finite = finite && std::isfinite(buffer.getSample(0, n)) && std::fabs(buffer.getSample(0, n)) <= 1.0f;
                    ++blocks;
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
                }
            });
            for (int i = 0; i < 12; ++i) {
                assets.edit(i % 2 == 0 ? kStage : "", i % 2 == 0 ? kSlowStage : "");
                ok = host.processor.reloadSlotDrumData(kCrash) && ok;
                host.processor.deleteRetiredModels();
                if (i % 3 == 0)
                    std::this_thread::sleep_for(std::chrono::milliseconds(8));
            }
            stop = true;
            callbacks.join();
            host.processor.deleteRetiredModels();
            check(ok && assets.ok && finite && host.processor.status().sanitized == 0 && blocks > 20,
                  what + ": 12 more while another thread played " + std::to_string(blocks.load()) + " blocks: every sample finite");
        }
}

// The button.
void checkReloadButton(ScratchAssets& assets)
{
    Host host;
    host.start({1, 2});
    std::unique_ptr<StickworksEditor> editor(dynamic_cast<StickworksEditor*>(host.processor.createEditorAndMakeActive()));
    editor->setVisible(true);
    auto* const button = dynamic_cast<juce::TextButton*>(findById(*editor, "reload"));
    auto* const errors = dynamic_cast<juce::Label*>(findById(*editor, "status_errors"));
    bool ok = button != nullptr && errors != nullptr;
    int with = 0, without = 0;
    if (ok)
        for (const auto& info : drum::ModelRegistry::list()) {
            host.processor.selectModel(kRide, info.id);
            editor->selectSlot(kRide);
            editor->refresh();
            ok = button->isVisible() == !info.drumData.empty() && ok;
            ++(button->isVisible() ? with : without);
        }
    host.processor.selectModel(kRide, "none");
    editor->refresh();
    ok = ok && !button->isVisible();
    check(ok && with >= 4 && without >= 4, "Reload TOML shows for the " + std::to_string(with) + " Models built from Drum data, and not for the " +
                                               std::to_string(without) + " others or an empty slot");
    if (ok) {
        host.processor.selectModel(kCrash, "modal_cymbal_cpu");
        editor->selectSlot(kCrash);
        editor->refresh();
        assets.edit(kStage, "\ntau_stage_s = fast");
        const auto revision = host.processor.modelRevision(kCrash);
        button->onClick();
        editor->refresh();
        const juce::String text = errors->getText();
        const bool said = text.startsWith(ui::slotTitle(kCrash) + ": not reloaded: drum.toml:") && host.processor.modelRevision(kCrash) == revision;
        std::printf("       '%s'\n", text.toRawUTF8());
        assets.edit(kStage, kSlowStage);
        button->onClick();
        editor->refresh();
        ok = said && errors->getText().isEmpty() && host.processor.modelRevision(kCrash) != revision &&
             button->getTooltip().contains(juce::String(assets.folder().string()));
        // The heading then says so, at the smallest size of the window too.
        editor->setSize(960, 600);
        auto& heading = dynamic_cast<juce::Label&>(*findById(*editor, "modifiers"));
        const auto room = heading.getBorderSize().subtractedFrom(heading.getLocalBounds());
        ok = ok && heading.getText().startsWith("Modifiers (drum.toml read at ") &&
             juce::GlyphArrangement::getStringWidth(heading.getFont(), heading.getText()) <= float(room.getWidth());
    }
    check(ok, "clicked on a broken file it says so in the status line, and on a mended one it reloads and that goes");
    host.processor.editorBeingDeleted(editor.get());
}

} // namespace

void checkReload()
{
    std::printf("\nReload TOML:\n");
    ScratchAssets assets;
    checkReloadedSound(assets);
    checkFailedReload(assets);
    checkReloadWhilePlaying(assets);
    checkReloadButton(assets);
}

} // namespace dispatch_test
