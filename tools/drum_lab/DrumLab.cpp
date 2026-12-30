// drum_lab: the sound lab on the command line (.scratch/drum-kit/issues/12-science-cli-and-hot-reload.md). It renders
// one Model or the whole kit to a WAV, and measures a render against a recording. Zero JUCE, zero Metal headers.
//
// `drum_lab help` says how to use it, and `drum_lab help render` and so on give the details; the texts are below. The
// parts: Text (what is typed), OfflineKit (the kit as the app plays it) and Compare (the measures). Exit codes: 0 when
// it worked, 1 when a file or a Model failed, 2 for a mistake in the command.

#include "Compare.h"
#include "DrumDataLoader.h"
#include "OfflineKit.h"
#include "TestAudioUtils.h"
#include "Text.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace drum;
using namespace drum::lab;

constexpr double kMostSeconds = 1200.0;  // which still fits a WAV, whatever the sample rate

// ---- Help ------------------------------------------------------------------------------------------------------------

constexpr const char* kHelp = R"(drum_lab - render and measure drum sounds from the command line

  drum_lab render   one Model playing a score, to a mono WAV
  drum_lab groove   the whole kit playing a pattern or a score, to a stereo WAV, as the app plays it
  drum_lab compare  a render measured against a reference recording

  drum_lab list-models [MODEL]   the Models, with their parameters
  drum_lab list-slots            the kit's slots, their default Models and MIDI notes
  drum_lab list-patterns         the built-in patterns
  drum_lab list-presets          the built-in kit presets

  drum_lab help render | groove | compare | score

Try:
  drum_lab render --model hihat_modal --param closedStrategy=DualTable --score 0.05:vel=1 --out hat.wav
  drum_lab compare --render hat.wav --ref recording.wav
  drum_lab groove --pattern jazz_comping --out jazz.wav

Exit code: 0 it worked, 1 a file or a Model failed, 2 a mistake in the command.
)";

constexpr const char* kRenderHelp = R"(drum_lab render --model MODEL --out FILE.wav [options]

Renders one Model at its own level, before any slot or master gain, to a 24-bit mono WAV.

  --model MODEL      which one (list-models)
  --score SCORE      what it plays (help score); by default one Strike at 0.05 s, velocity 0.8
  --param ID=VALUE   sets a parameter; repeat it for more. ID is one of the Model's own (list-models MODEL), or
                       tune   semitones, -12 to 12
                       decay  times every Mode's decay time, 0.25 to 4
                       gain   dB, up to +6; anything but 0 changes the level of the file
                     A value may carry its unit (42ms), a choice is given by its name.
  --drum-data DIR    plays the Drum data in this folder (drum.toml and its CSVs) instead of what the app was built
                     with, so that an edit can be heard without a build. For a Model that list-models shows with Drum
                     data.
  --tail SECONDS     how long to go on after the last event; 4 by default
  --rate HZ          48000 by default
  --block SAMPLES    the block size, 256 by default
  --out FILE.wav

A sweep is a loop in the shell:
  for a in 20 40 80; do
    drum_lab render --model modal_cymbal_cpu --param bloomArrivalMs=$a --out arrival_$a.wav
  done
)";

constexpr const char* kGrooveHelp = R"(drum_lab groove --pattern PATTERN | --score SCORE --out FILE.wav [options]

Plays the whole kit to a 24-bit stereo WAV: the app's default kit and settings, master gain and limiter included,
sample for sample as the app plays them at this rate and block size.

  --pattern PATTERN       a built-in pattern (list-patterns)
    --bars N              bars of four beats; by default the pattern once through
    --bpm BPM             40 to 240; by default the pattern's own
    --swing AMOUNT        0 straight to 1 triplets; by default the pattern's own
  --score SCORE           or your own (help score); its events say which slot or MIDI note they play
  --preset PRESET         a built-in kit preset (list-presets); --slot and --param override on top of it
  --slot SLOT=MODEL       puts a Model in a slot, or none; repeat it for more (list-slots, list-models)
  --param SLOT.ID=VALUE   sets a slot's parameter; repeat it for more. ID is one of its Model's own, or
                            gain (dB, up to +6), pan (-1 left to 1 right), tune (semitones), decay (times),
                            mute (on, off), solo (on, off)
  --param ID=VALUE        sets one of the whole kit's: masterGain (dB), overheadLevel, roomLevel, roomSize,
                          busCompAmount, sympatheticBleed (0 to 1), dryBypass (on, off)
  --drum-data SLOT=DIR    plays the slot's Model on the Drum data in this folder, as in render
  --tail SECONDS          how long to go on after the last bar or event; 3 by default
  --rate HZ               48000 by default
  --block SAMPLES         the block size, 256 by default
  --out FILE.wav

SLOT is an id or a name: cym_1 and ride are the same one.
  drum_lab groove --pattern jazz_comping --bars 8 --slot ride=modal_ride --param ride.gain=-3 --out jazz.wav
)";

constexpr const char* kCompareHelp = R"(drum_lab compare --render FILE.wav --ref FILE.wav [options]

Measures one Strike in each file and prints both and their difference, render minus reference.

  --render-at SECONDS   start looking for the render's Strike here, to pick one of several
  --ref-at SECONDS      the same for the reference
  --seconds SECONDS     how much to measure after the onset, whatever comes; by default 3 s, but only up to the next
                        Strike or the end of the shorter file

How: time runs from each file's own onset, the first sample above 5% of the peak of the 0.4 s after it. Files are
analysed at their own sample rates; stereo counts as the mean energy of its channels. The energies in time windows and
bands are shares of each file's own total, so a difference in level shows only in the peak and the RMS. Bands are in
the 20 Hz - 20 kHz spectrum of the whole part measured. T60 is 60 dB of the straight line through the backward-integrated
decay from -5 dB to -35 dB, or less far in both files if either doesn't fall that far.

Between files at different sample rates the peak and the crests can be up to half a dB off, since a peak may fall between
two samples; the energies stay within 0.25 dB.

Files: WAV, 16-, 24- or 32-bit PCM or 32-bit float, mono or not. For a FLAC:
  afconvert -f WAVE -d LEI24 in.flac out.wav
)";

constexpr const char* kScoreHelp = R"(A score is a list of events, separated by commas, semicolons or line breaks. Each is a time in seconds, with the rest
joined to it by colons:

  0.05:vel=0.3            a Strike; its velocity is 0 to 1, 0.8 if left out
  0.6:vel=0.7:art=bell    how it lands: default, center, edge, rimshot, cross_stick, bow, bell, chick, splash,
                          closed, open (a Model plays one it doesn't know as its ordinary Strike)
  0.6:radius=0.9          where: 0 center or bell, 1 edge
  1.2:choke               a hand on the Drum until the next Strike
  1.5:release             the hand lets go
  0.0:pedal=1             moves the hi-hat's pedal: 0 closed, 1 open

In groove an event also says what plays it, by slot or by MIDI note (list-slots); a note brings its own articulation:

  0.5:slot=ride:art=bow   0.5:note=51

  drum_lab render --model hihat_modal --score "0:pedal=1, 0.05:vel=1, 0.4:pedal=0" --out bark.wav

--score @FILE reads it from a file, where # starts a comment.
)";

// ---- Options -----------------------------------------------------------------------------------------------------------

struct OptionSpec {
    const char* name;  // "--model"
    bool repeats = false;
};

class Options {
public:
    Options(const std::string& command, const std::vector<std::string>& arguments, std::initializer_list<OptionSpec> specs)
        : command_(command)
    {
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const std::string& argument = arguments[i];
            const auto eq = argument.find('=');
            const std::string name = argument.substr(0, eq);
            const auto spec = std::find_if(specs.begin(), specs.end(), [&](const OptionSpec& s) { return name == s.name; });
            if (spec == specs.end()) {
                std::string known;
                for (const OptionSpec& s : specs)
                    known += std::string(known.empty() ? "" : ", ") + s.name;
                throw UsageError(command + " has no option '" + argument + "' (it has: " + known + ")");
            }
            if (!spec->repeats && has(name.c_str()))
                throw UsageError(name + " is given twice");
            if (eq == std::string::npos && i + 1 >= arguments.size())
                throw UsageError(name + " needs a value");
            given_.emplace_back(name, eq != std::string::npos ? argument.substr(eq + 1) : arguments[++i]);
        }
    }

    bool has(const char* name) const { return find(name) != nullptr; }
    std::string text(const char* name) const
    {
        const std::string* const value = find(name);
        if (value == nullptr)
            throw UsageError(command_ + " needs " + name);
        if (value->empty())
            throw UsageError(std::string(name) + " is empty");
        return *value;
    }
    double number(const char* name, double fallback, double lo, double hi) const
    {
        return has(name) ? numberIn(name, text(name), lo, hi) : fallback;
    }
    int wholeNumber(const char* name, int fallback, int lo, int hi) const
    {
        const double value = number(name, fallback, lo, hi);
        if (value != std::floor(value))
            throw UsageError(std::string(name) + ": " + text(name) + " is not a whole number");
        return int(value);
    }
    // Every KEY=VALUE given to a repeated option.
    std::vector<std::pair<std::string, std::string>> pairs(const char* name, const char* form) const
    {
        std::vector<std::pair<std::string, std::string>> result;
        for (const auto& [given, value] : given_)
            if (given == name) {
                const auto eq = value.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 == value.size())
                    throw UsageError(std::string(name) + " '" + value + "': it has the form " + form);
                result.emplace_back(value.substr(0, eq), value.substr(eq + 1));
            }
        return result;
    }

private:
    const std::string* find(const char* name) const
    {
        for (const auto& [given, value] : given_)
            if (given == name)
                return &value;
        return nullptr;
    }
    std::string command_;
    std::vector<std::pair<std::string, std::string>> given_;
};

// ---- What the commands share -------------------------------------------------------------------------------------------

std::string knownModel(const std::string& id)
{
    for (const ModelInfo& info : ModelRegistry::list())
        if (sameName(info.id, id))
            return info.id;
    std::string known;
    for (const ModelInfo& info : ModelRegistry::list())
        known += (known.empty() ? "" : ", ") + info.id;
    throw UsageError("no Model '" + id + "' (there are: " + known + ")");
}

std::shared_ptr<const DrumData> drumDataFrom(const std::string& folder, const std::string& modelId)
{
    const ModelInfo* const info = ModelRegistry::find(modelId);
    if (info == nullptr || info->drumData.empty())
        throw UsageError("--drum-data: " + modelId + " isn't built from a drum.toml (list-models shows which Models are)");
    std::string error;
    const auto loaded = loadDrumData(folder, &error);
    if (!loaded)
        throw std::runtime_error(error);
    std::printf("Drum data: %s from %s, %zu Modes and %zu of the wash\n", loaded->view().name, folder.c_str(),
                loaded->view().modes.size(), loaded->view().wash.size());
    return drumDataOf(loaded);
}

void save(const std::string& path, const std::vector<std::vector<float>>& channels, int sampleRate)
{
    errno = 0;
    if (!test::writeWav24(path, channels, sampleRate))
        throw std::runtime_error("cannot write " + path + (errno != 0 ? std::string(": ") + std::strerror(errno) : ""));
    std::printf("Wrote %s (%.2f s, %d Hz, 24-bit %s)\n", path.c_str(), double(channels[0].size()) / sampleRate, sampleRate,
                channels.size() == 1 ? "mono" : "stereo");
}

std::string dbText(double amplitude)
{
    return amplitude > 0.0 ? test::fmt("%.1f", 2.0 * test::db(amplitude)) : "-inf";
}

struct Timing {
    int sampleRate;
    int blockSize;
    double tail;
};

Timing timingFrom(const Options& options, double tail)
{
    return {options.wholeNumber("--rate", 48000, 8000, 384000), options.wholeNumber("--block", 256, 1, 8192),
            options.number("--tail", tail, 0.0, 600.0)};
}

void checkLength(double seconds)
{
    if (!(seconds > 0.0))
        throw UsageError("there is nothing to render: give it some --tail");
    if (seconds > kMostSeconds)
        throw UsageError(test::fmt("that would be %.0f s long; 20 minutes are the most", seconds));
}

// ---- Commands ----------------------------------------------------------------------------------------------------------

const char* categoryName(SlotCategory category)
{
    switch (category) {
    case SlotCategory::Any: return "any slot";
    case SlotCategory::Shell: return "shell";
    case SlotCategory::HiHat: return "hi-hat";
    case SlotCategory::Cymbal: return "cymbal";
    case SlotCategory::Aux: return "aux";
    }
    return "";
}

int listModels(const std::vector<std::string>& arguments)
{
    if (arguments.size() > 1)
        throw UsageError("list-models takes one Model at most");
    const std::string only = arguments.empty() ? std::string() : knownModel(arguments[0]);
    for (const ModelInfo& info : ModelRegistry::list()) {
        if (!only.empty() && info.id != only)
            continue;
        std::printf("%s  -  %s  (%s, %s%s)\n    %s\n", info.id.c_str(), info.displayName.c_str(), categoryName(info.category),
                    info.usesGpu ? "GPU" : "CPU", info.drumData.empty() ? "" : (", Drum data " + info.drumData).c_str(),
                    info.description.c_str());
        std::string error;
        const auto model = ModelRegistry::create(info.id, &error);
        if (!model) {
            std::printf("    can't be built here: %s\n\n", error.c_str());
            continue;
        }
        for (const ParamSpec& spec : model->paramSpecs()) {
            std::printf("    %-16s %s, default %s\n", spec.id, rangeText(spec).c_str(),
                        modifierText(spec, spec.defaultNorm).c_str());
            if (!only.empty())
                std::printf("    %-16s   %s: %s\n", "", spec.displayName, spec.tooltip);
        }
        std::printf("\n");
    }
    if (only.empty())
        std::printf("Every Model also has gain, tune and decay. `drum_lab list-models MODEL` explains one's parameters.\n");
    return 0;
}

int listSlots(const std::vector<std::string>& arguments)
{
    if (!arguments.empty())
        throw UsageError("list-slots takes no arguments");
    std::printf("%-8s  %-10s  %-18s  %6s  %s\n", "slot", "name", "default Model", "pan", "MIDI notes");
    for (const KitSlotDef& def : kKitSlots) {
        std::string notes;
        for (int note = 0; note < 128; ++note)
            if (routeMidiNote(std::uint8_t(note)).slotIndex == def.index)
                notes += (notes.empty() ? "" : ", ") + std::to_string(note);
        std::printf("%-8s  %-10s  %-18s  %6.2f  %s\n", def.id, def.displayName, std::string(defaultModelFor(def)).c_str(),
                    double(def.defaultPan), notes.empty() ? "-" : notes.c_str());
    }
    return 0;
}

int listPatterns(const std::vector<std::string>& arguments)
{
    if (!arguments.empty())
        throw UsageError("list-patterns takes no arguments");
    std::printf("%-14s  %-26s  %5s  %5s  %5s\n", "pattern", "name", "bars", "bpm", "swing");
    for (const LoopPattern& p : builtInLoopPatterns())
        std::printf("%-14s  %-26s  %5g  %5g  %5g\n", p.id, p.displayName, p.lengthBeats / 4.0, p.defaultBpm, p.defaultSwing);
    return 0;
}

int listPresets(const std::vector<std::string>& arguments)
{
    if (!arguments.empty())
        throw UsageError("list-presets takes no arguments");
    std::printf("%-10s  %-16s  %s\n", "preset", "name", "description");
    for (const KitPreset& p : builtInKitPresets())
        std::printf("%-10s  %-16s  %s\n", p.id, p.name, p.description);
    return 0;
}

int render(const std::vector<std::string>& arguments)
{
    const Options options("render", arguments,
                          {{"--model"}, {"--score"}, {"--param", true}, {"--drum-data"}, {"--tail"}, {"--rate"}, {"--block"}, {"--out"}});
    const std::string id = knownModel(options.text("--model")), out = options.text("--out");
    const Timing timing = timingFrom(options, 4.0);
    const auto score = parseScore(options.has("--score") ? options.text("--score") : "0.05", false);
    const double seconds = score.back().seconds + timing.tail;
    checkLength(seconds);

    std::string error;
    const auto model = options.has("--drum-data")
                           ? ModelRegistry::createWithDrumData(id, drumDataFrom(options.text("--drum-data"), id), &error)
                           : ModelRegistry::create(id, &error);
    if (!model)
        throw std::runtime_error(id + ": " + error);

    ModelParams params = defaultParamsFor(*model);
    float gain = 1.0f;
    for (const auto& [name, value] : options.pairs("--param", "ID=VALUE, as in decay=1.5")) {
        if (sameName(name, "gain"))
            gain = gainFromDb("gain", value, kSlotGainRange.hi);
        else if (sameName(name, "tune"))
            params.tuneSemitones = kTuneRange.stored(float(numberIn("tune", value, -12.0, 12.0)));
        else if (sameName(name, "decay"))
            params.decay = kDecayRange.stored(float(numberIn("decay", value, 0.25, 4.0)));
        else
            setModifier(*model, id, params.mods, name, value);
    }

    std::vector<ModelEvent> events;
    int strikes = 0;
    for (const ScoreEvent& e : score) {
        events.push_back(e.event);
        events.back().sampleOffset = test::seconds(e.seconds, timing.sampleRate);
        strikes += e.event.type == ModelEventType::Strike ? 1 : 0;
    }
    const int total = std::max(events.back().sampleOffset + 1, test::seconds(seconds, timing.sampleRate));
    std::vector<float> y = test::render(*model, timing.sampleRate, timing.blockSize, timing.blockSize, total, events, params);

    std::printf("%s (%s), %d Strike%s\n", id.c_str(), ModelRegistry::find(id)->displayName.c_str(), strikes, strikes == 1 ? "" : "s");
    const auto specs = model->paramSpecs();
    for (std::size_t i = 0; i < specs.size(); ++i)
        std::printf("  %-16s %s%s\n", specs[i].id, modifierText(specs[i], params.mods[i]).c_str(),
                    params.mods[i] == specs[i].defaultNorm ? "" : "  (set)");
    const std::size_t broken = test::countNonFinite(y);
    if (broken > 0)
        std::fprintf(stderr, "drum_lab: warning: %zu samples are NaN or Inf; the file has silence there\n", broken);
    for (float& s : y)
        s = std::isfinite(s) ? s * gain : 0.0f;
    const double peak = test::maxAbs(y, 0, total);
    std::printf("Peak %s dBFS, RMS %s dBFS\n", dbText(peak).c_str(), dbText(test::rms(y, 0, total)).c_str());
    if (peak > 1.0)
        std::fprintf(stderr, "drum_lab: warning: it peaks above full scale, so the file is clipped; --param gain=%.0f would do\n",
                     std::floor(-2.0 * test::db(peak / double(gain))));
    save(out, {std::move(y)}, timing.sampleRate);
    return broken > 0 ? 1 : 0;
}

// One --param of groove.
void setKitParameter(OfflineKit& kit, const std::string& name, const std::string& value)
{
    const auto dot = name.find('.');
    if (dot == std::string::npos) {
        if (sameName(name, "dryBypass")) {
            kit.snapshot().dryBypass = onOrOff(name, value);
            return;
        }
        std::string known;
        for (const KitParameter& p : kKitParameters) {
            if (sameName(name, p.id)) {
                const bool isGain = p.value == &KitBlockSnapshot::masterGain;
                kit.snapshot().*p.value =
                    kUnitRange.stored(isGain ? gainFromDb(p.id, value, 1.0f) : float(numberIn(p.id, value, 0.0, 1.0)));
                return;
            }
            known += std::string(p.id) + ", ";
        }
        throw UsageError("--param '" + name + "': the whole kit has " + known + "dryBypass; a slot's parameter is SLOT.ID, as in ride.gain");
    }
    const int index = slotNamed(name.substr(0, dot));
    const std::string id = name.substr(dot + 1), what = std::string(kKitSlots[std::size_t(index)].id) + "." + id;
    SlotBlockParams& slot = kit.slot(index);
    if (sameName(id, "gain"))
        slot.gain = kSlotGainRange.stored(gainFromDb(what, value, kSlotGainRange.hi));
    else if (sameName(id, "pan"))
        slot.pan = kPanRange.stored(float(numberIn(what, value, -1.0, 1.0)));
    else if (sameName(id, "tune"))
        slot.tuneSemitones = kTuneRange.stored(float(numberIn(what, value, -12.0, 12.0)));
    else if (sameName(id, "decay"))
        slot.decay = kDecayRange.stored(float(numberIn(what, value, 0.25, 4.0)));
    else if (sameName(id, "mute"))
        slot.mute = onOrOff(what, value);
    else if (sameName(id, "solo"))
        slot.solo = onOrOff(what, value);
    else if (kit.model(index) == nullptr)
        throw UsageError("--param " + what + ": that slot is empty; --slot puts a Model in it");
    else
        setModifier(*kit.model(index), kit.modelId(index), slot.mods, id, value);
}

int groove(const std::vector<std::string>& arguments)
{
    const Options options("groove", arguments,
                          {{"--pattern"}, {"--bars"}, {"--bpm"}, {"--swing"}, {"--score"}, {"--preset"}, {"--slot", true},
                           {"--param", true}, {"--drum-data", true}, {"--tail"}, {"--rate"}, {"--block"}, {"--out"}});
    const std::string out = options.text("--out");
    const Timing timing = timingFrom(options, 3.0);
    if (options.has("--pattern") == options.has("--score"))
        throw UsageError("groove plays either a --pattern or a --score");

    OfflineKit kit(timing.sampleRate, timing.blockSize);
    std::string error;
    if (options.has("--preset")) {
        const std::string wanted = options.text("--preset");
        const auto presets = builtInKitPresets();
        const auto found = std::find_if(presets.begin(), presets.end(), [&](const KitPreset& p) { return sameName(p.id, wanted); });
        if (found == presets.end()) {
            std::string known;
            for (const KitPreset& p : presets)
                known += std::string(known.empty() ? "" : ", ") + p.id;
            throw UsageError("no preset '" + wanted + "' (there are: " + known + ")");
        }
        if (!kit.setPreset(*found, &error))
            throw std::runtime_error(error);
    } else if (!kit.setDefaultKit(&error)) {
        throw std::runtime_error(error);
    }
    for (const auto& [slot, model] : options.pairs("--slot", "SLOT=MODEL, as in ride=modal_ride")) {
        const int index = slotNamed(slot);
        const std::string id = ModelRegistry::isEmptyId(model) ? model : knownModel(model);
        if (!kit.setModel(index, id, &error))
            throw std::runtime_error(id + ": " + error);
    }
    for (const auto& [slot, folder] : options.pairs("--drum-data", "SLOT=DIR, as in ride=assets/mode_tables/ride20")) {
        const int index = slotNamed(slot);
        const std::string id = kit.modelId(index);
        if (!kit.setModel(index, id, &error, drumDataFrom(folder, id)))
            throw std::runtime_error(id + ": " + error);
    }
    for (const auto& [name, value] : options.pairs("--param", "SLOT.ID=VALUE or ID=VALUE, as in ride.gain=-3"))
        setKitParameter(kit, name, value);

    const double rate = timing.sampleRate;
    const std::int64_t tail = std::llround(timing.tail * rate);
    KitTake take;
    if (options.has("--pattern")) {
        const std::string wanted = options.text("--pattern");
        const auto patterns = builtInLoopPatterns();
        const auto found = std::find_if(patterns.begin(), patterns.end(), [&](const LoopPattern& p) { return sameName(p.id, wanted); });
        if (found == patterns.end()) {
            std::string known;
            for (const LoopPattern& p : patterns)
                known += std::string(known.empty() ? "" : ", ") + p.id;
            throw UsageError("no pattern '" + wanted + "' (there are: " + known + ")");
        }
        const float bpm = kBpmRange.stored(float(options.number("--bpm", found->defaultBpm, MidiLoopPlayer::kMinBpm, MidiLoopPlayer::kMaxBpm)));
        const float swing = kUnitRange.stored(float(options.number("--swing", found->defaultSwing, 0.0, 1.0)));
        const int bars = options.wholeNumber("--bars", int(std::ceil(found->lengthBeats / 4.0)), 1, 10000);
        checkLength(bars * 4.0 * 60.0 / double(bpm) + timing.tail);
        take = kit.playLoop(int(found - patterns.begin()), bpm, swing, sampleOfBeat(4.0 * bars, bpm, rate), tail);
        std::printf("%s, %d bar%s at %.4g bpm, swing %.2g\n", found->displayName, bars, bars == 1 ? "" : "s", double(bpm), double(swing));
    } else {
        for (const char* name : {"--bars", "--bpm", "--swing"})
            if (options.has(name))
                throw UsageError(std::string(name) + " goes with a --pattern: a score's times are in seconds");
        const auto score = parseScore(options.text("--score"), true);
        checkLength(score.back().seconds + timing.tail);
        std::vector<TimedKitEvent> events;
        for (const ScoreEvent& e : score) {
            if (kit.model(e.slotIndex) == nullptr)
                std::fprintf(stderr, "drum_lab: warning: nothing plays the event at %g s: %s is empty\n", e.seconds,
                             kKitSlots[std::size_t(e.slotIndex)].id);
            events.push_back({std::llround(e.seconds * rate), {e.slotIndex, e.event}});
        }
        take = kit.playEvents(events, events.back().sample + std::max<std::int64_t>(1, tail));
        std::printf("A score of %zu event%s\n", score.size(), score.size() == 1 ? "" : "s");
    }

    std::printf("  %-8s  %-10s  %-20s  %7s  %s\n", "slot", "name", "Model", "Strikes", "peak, dB");
    for (const KitSlotDef& def : kKitSlots)
        if (const auto i = std::size_t(def.index); take.strikes[i] > 0 || take.peak[i] > 0.0f)
            std::printf("  %-8s  %-10s  %-20s  %7d  %s\n", def.id, def.displayName, kit.modelId(def.index).c_str(),
                        take.strikes[i], dbText(double(take.peak[i])).c_str());
    const int total = int(take.left.size());
    const double left = test::rms(take.left, 0, total), right = test::rms(take.right, 0, total);
    std::printf("Mix: peak %s dBFS, RMS %s dBFS, after a master gain of %s dB\n",
                dbText(std::max(test::maxAbs(take.left, 0, total), test::maxAbs(take.right, 0, total))).c_str(),
                dbText(std::sqrt(0.5 * (left * left + right * right))).c_str(), dbText(double(kit.snapshot().masterGain)).c_str());
    const auto warn = [](std::uint64_t count, const char* what) {
        if (count > 0)
            std::fprintf(stderr, "drum_lab: warning: %llu %s\n", static_cast<unsigned long long>(count), what);
    };
    warn(take.output.limited, "samples went through the limiter: turn masterGain down for a clean level");
    warn(take.droppedEvents, "events were dropped: more than 128 in one block");
    warn(take.sanitized + take.output.sanitized, "samples were NaN or Inf, and are silence in the file");
    save(out, {std::move(take.left), std::move(take.right)}, timing.sampleRate);
    return take.sanitized + take.output.sanitized > 0 ? 1 : 0;
}

int compare(const std::vector<std::string>& arguments)
{
    const Options options("compare", arguments, {{"--render"}, {"--ref"}, {"--render-at"}, {"--ref-at"}, {"--seconds"}});
    const std::string paths[] = {options.text("--render"), options.text("--ref")};
    const CompareOptions wanted{options.number("--render-at", 0.0, 0.0, kMostSeconds), options.number("--ref-at", 0.0, 0.0, kMostSeconds),
                                options.has("--seconds") ? options.number("--seconds", 0.0, 0.01, 600.0) : 0.0};
    test::Wav sounds[2];
    std::string error;
    for (std::size_t i = 0; i < 2; ++i) {
        auto wav = test::readWav(paths[i], &error);
        if (!wav)
            throw std::runtime_error(error);
        sounds[i] = std::move(*wav);
    }
    const auto comparison = compareSounds(sounds[0], sounds[1], wanted, &error);
    if (!comparison)
        throw std::runtime_error(error);
    printComparison(*comparison, paths[0], paths[1], stdout);
    return 0;
}

int help(const std::vector<std::string>& arguments, FILE* out)
{
    const std::string topic = arguments.empty() ? std::string() : arguments[0];
    const std::pair<const char*, const char*> texts[] = {{"", kHelp}, {"render", kRenderHelp}, {"groove", kGrooveHelp},
                                                         {"compare", kCompareHelp}, {"score", kScoreHelp}};
    for (const auto& [name, text] : texts)
        if (topic == name) {
            std::fputs(text, out);
            return 0;
        }
    throw UsageError("no help on '" + topic + "' (there is: render, groove, compare, score)");
}

int run(const std::vector<std::string>& arguments)
{
    if (arguments.empty()) {
        help({}, stderr);
        return 2;
    }
    const std::string& command = arguments[0];
    const std::vector<std::string> rest(arguments.begin() + 1, arguments.end());
    const auto isHelp = [](const std::string& s) { return s == "help" || s == "--help" || s == "-h"; };
    if (isHelp(command))
        return help(rest, stdout);
    const std::pair<const char*, int (*)(const std::vector<std::string>&)> commands[] = {
        {"render", &render}, {"groove", &groove}, {"compare", &compare},
        {"list-models", &listModels}, {"list-slots", &listSlots}, {"list-patterns", &listPatterns}, {"list-presets", &listPresets}};
    for (const auto& [name, call] : commands)
        if (command == name) {
            if (std::any_of(rest.begin(), rest.end(), [](const std::string& s) { return s == "--help" || s == "-h"; }))
                return help(command.starts_with("list") ? std::vector<std::string>{} : std::vector{command}, stdout);
            return call(rest);
        }
    throw UsageError("no command '" + command + "' (there are: render, groove, compare, list-models, list-slots, list-patterns, list-presets, help)");
}

} // namespace

int main(int argc, char** argv)
{
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    try {
        return run(arguments);
    } catch (const UsageError& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "drum_lab: %s\n", e.what());
        const std::string topic = !arguments.empty() && (arguments[0] == "render" || arguments[0] == "groove" || arguments[0] == "compare")
                                      ? " " + arguments[0]
                                      : "";
        std::fprintf(stderr, "`drum_lab help%s` shows how it is used.\n", topic.c_str());
        return 2;
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "drum_lab: %s\n", e.what());
        return 1;
    }
}
