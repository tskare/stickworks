#include "DrumDataLoader.h"

#include "Excitation.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace drum {
namespace {

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

std::string trim(const std::string& s)
{
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos)
        return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool parseNumber(const std::string& text, double& out)
{
    if (text.empty())
        return false;
    char* end = nullptr;
    out = std::strtod(text.c_str(), &end);
    return end != nullptr && *end == '\0' && std::isfinite(out);
}

// Minimal TOML subset: numbers, strings, and single-line numeric arrays inside [tables].
struct TomlValue {
    enum class Kind { Number, String, Array } kind = Kind::Number;
    int line = 0;
    double number = 0.0;
    std::string text;
    std::vector<double> array;
};

class Toml {
public:
    explicit Toml(const std::string& path) : path_(path)
    {
        std::ifstream in(path);
        if (!in)
            fail("cannot open " + path);
        std::string line, table;
        int lineNo = 0;
        while (std::getline(in, line)) {
            ++lineNo;
            const std::string where = at(lineNo);
            line = trim(stripComment(line, where));
            if (line.empty())
                continue;
            if (line.front() == '[') {
                if (line.size() < 3 || line.back() != ']' || line[1] == '[')
                    fail(where + "unsupported table header: " + line);
                table = trim(line.substr(1, line.size() - 2));
                continue;
            }
            const auto eq = line.find('=');
            if (eq == std::string::npos)
                fail(where + "expected key = value");
            const std::string key = trim(line.substr(0, eq));
            const std::string raw = trim(line.substr(eq + 1));
            if (key.empty() || key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
                                   std::string::npos)
                fail(where + "unsupported key: " + key);
            if (raw.empty())
                fail(where + key + " has no value");
            TomlValue value = parseValue(raw, where + key + ": ");
            value.line = lineNo;
            const std::string full = table.empty() ? key : table + "." + key;
            if (const auto [first, isNew] = values_.emplace(full, std::move(value)); !isNew)
                fail(where + full + " was already given on line " + std::to_string(first->second.line));
        }
    }

    bool has(const std::string& key) const { return values_.count(key) != 0; }

    [[noreturn]] void reject(const std::string& key, const std::string& problem) const
    {
        const auto it = values_.find(key);
        fail((it != values_.end() ? at(it->second.line) : path_ + ": ") + key + " " + problem);
    }

    double number(const std::string& key) const
    {
        const TomlValue& v = get(key);
        if (v.kind != TomlValue::Kind::Number)
            reject(key, "must be a number");
        return v.number;
    }

    std::string string(const std::string& key) const
    {
        const TomlValue& v = get(key);
        if (v.kind != TomlValue::Kind::String)
            reject(key, "must be a string");
        return v.text;
    }

    std::vector<double> array(const std::string& key) const
    {
        const TomlValue& v = get(key);
        if (v.kind != TomlValue::Kind::Array)
            reject(key, "must be an array of numbers");
        return v.array;
    }

    template <typename Ok>
    double number(const std::string& key, Ok&& ok, const char* rule) const
    {
        const double value = number(key);
        if (!ok(value))
            reject(key, rule);
        return value;
    }
    double positive(const std::string& key) const
    {
        return number(key, [](double x) { return x > 0.0; }, "must be above 0");
    }
    double nonNegative(const std::string& key) const
    {
        return number(key, [](double x) { return x >= 0.0; }, "must not be negative");
    }

private:
    std::string at(int line) const { return path_ + ":" + std::to_string(line) + ": "; }

    const TomlValue& get(const std::string& key) const
    {
        const auto it = values_.find(key);
        if (it == values_.end())
            fail(path_ + ": " + key + " is missing");
        return it->second;
    }

    static std::string stripComment(const std::string& line, const std::string& where)
    {
        bool inString = false;
        for (std::size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '\\')
                fail(where + "escapes are not supported");
            if (line[i] == '"')
                inString = !inString;
            else if (line[i] == '#' && !inString)
                return line.substr(0, i);
        }
        if (inString)
            fail(where + "unterminated string");
        return line;
    }

    static TomlValue parseValue(const std::string& raw, const std::string& where)
    {
        TomlValue v;
        if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
            v.kind = TomlValue::Kind::String;
            v.text = raw.substr(1, raw.size() - 2);
            return v;
        }
        if (raw.front() == '[') {
            if (raw.back() != ']')
                fail(where + "arrays must be on one line");
            v.kind = TomlValue::Kind::Array;
            std::stringstream items(raw.substr(1, raw.size() - 2));
            std::string item;
            while (std::getline(items, item, ',')) {
                double x = 0.0;
                if (!parseNumber(trim(item), x))
                    fail(where + "not a number in array: '" + trim(item) + "'");
                v.array.push_back(x);
            }
            return v;
        }
        if (!parseNumber(raw, v.number))
            fail(where + "'" + raw + "' is neither a number, a \"string\" nor an [array, of, numbers]");
        return v;
    }

    std::string path_;
    std::map<std::string, TomlValue> values_;
};

struct Row {
    ModeRow mode;
    double enterDb = 0.0;
};

std::vector<Row> readTable(const std::string& path, bool needEnterDb)
{
    std::ifstream in(path);
    if (!in)
        fail("cannot open " + path);
    std::vector<std::string> header;
    std::vector<Row> rows;
    std::string line;
    int lineNo = 0;
    int cFreq = -1, cDecay = -1, cLevel = -1, cPhase = -1, cEnter = -1;
    while (std::getline(in, line)) {
        ++lineNo;
        if (line.empty() || line[0] == '#')
            continue;
        std::vector<std::string> cells;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ','))
            cells.push_back(trim(cell));
        if (header.empty()) {
            header = cells;
            for (int i = 0; i < int(header.size()); ++i) {
                const std::string& h = header[std::size_t(i)];
                if (h == "freq_hz") cFreq = i;
                else if (h == "decay_per_s") cDecay = i;
                else if (h == "level") cLevel = i;
                else if (h == "phase_rad") cPhase = i;
                else if (h == "enter_db") cEnter = i;
            }
            if (cFreq < 0 || cDecay < 0 || cLevel < 0 || cPhase < 0 || (needEnterDb && cEnter < 0))
                fail(path + ": header lacks freq_hz, decay_per_s, level, phase_rad" +
                     std::string(needEnterDb ? " or enter_db" : ""));
            continue;
        }
        const std::string where = path + ":" + std::to_string(lineNo) + ": ";
        auto col = [&](int c, const char* name) {
            double x = 0.0;
            if (c >= int(cells.size()) || !parseNumber(cells[std::size_t(c)], x))
                fail(where + "bad or missing " + name);
            return x;
        };
        Row r;
        r.mode.freqHz = col(cFreq, "freq_hz");
        r.mode.decayPerSecond = col(cDecay, "decay_per_s");
        r.mode.level = col(cLevel, "level");
        r.mode.phaseRad = col(cPhase, "phase_rad");
        if (needEnterDb)
            r.enterDb = col(cEnter, "enter_db");
        if (!(r.mode.freqHz > 0.0) || r.mode.decayPerSecond < 0.0 || r.mode.level < 0.0)
            fail(where + "frequency must be positive, decay and level non-negative");
        rows.push_back(r);
    }
    if (header.empty())
        fail(path + ": no header row");
    return rows;
}

// Sum of 0.5 * level^2 decay integrals over [t0, t1] for modes in [flo, fhi).
double analyticBandEnergy(const std::vector<ModeRow>& modes, double flo, double fhi, double t0 = 0.25,
                          double t1 = 1.0)
{
    double e = 0.0;
    for (const auto& m : modes) {
        if (m.freqHz >= flo && m.freqHz < fhi) {
            const double s2 = 2.0 * std::max(m.decayPerSecond, 1e-4);
            e += 0.5 * m.level * m.level * (std::exp(-s2 * t0) - std::exp(-s2 * t1)) / s2;
        }
    }
    return std::max(e, 1e-30);
}

std::vector<double> shortArray(const Toml& toml, const std::string& key, std::size_t maxCount)
{
    auto v = toml.array(key);
    if (v.empty() || v.size() > maxCount)
        toml.reject(key, "needs 1 to " + std::to_string(maxCount) + " entries");
    return v;
}

template <std::size_t N>
void fixedArray(const Toml& toml, const std::string& key, std::array<double, N>& out, bool rising)
{
    const auto v = toml.array(key);
    if (v.size() != N)
        toml.reject(key, "needs " + std::to_string(N) + " entries");
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = v[i];
        if (rising && i > 0 && !(v[i] > v[i - 1]))
            toml.reject(key, "must rise from each entry to the next");
    }
}

ExcitationLaws readExcitationLaws(const Toml& toml)
{
    ExcitationLaws laws{};
    laws.darkDbMax = toml.number("excitation.dark_db_max");
    laws.darkAboveHz = toml.number("excitation.dark_above_hz");
    laws.darkA0 = toml.number("excitation.dark_a0");

    const auto crossover = toml.array("wash.crossover_hz");
    if (crossover.size() != 2 || !(crossover[0] < crossover[1]))
        toml.reject("wash.crossover_hz", "must be [lo, hi] with lo < hi");
    laws.washCrossoverLoHz = crossover[0];
    laws.washCrossoverHiHz = crossover[1];

    laws.washR1Db = toml.number("excitation.wash_r1_db");
    laws.washGamma = toml.number("excitation.wash_gamma");
    laws.washSatA = toml.positive("excitation.wash_sat_a");

    const auto strengths = shortArray(toml, "excitation.pairing_strength", kMaxPairs);
    const auto layers = toml.array("excitation.pairing_layer");
    laws.pairCount = strengths.size();
    if (layers.size() != laws.pairCount)
        toml.reject("excitation.pairing_layer", "needs as many entries as pairing_strength");
    for (std::size_t i = 0; i < laws.pairCount; ++i) {
        laws.pairingStrength[i] = strengths[i];
        laws.pairingLayer[i] = layers[i];
        if (i > 0 && !(strengths[i] > strengths[i - 1]))
            toml.reject("excitation.pairing_strength", "must rise from each entry to the next");
        if (i > 0 && !(layers[i] > layers[i - 1]))
            toml.reject("excitation.pairing_layer", "must rise from each entry to the next");
    }

    const auto layerRange = toml.array("excitation.velocity_layer_range");
    if (layerRange.size() != 2 || !(layerRange[0] < layerRange[1]))
        toml.reject("excitation.velocity_layer_range", "must be [lo, hi] with lo < hi");
    laws.velocityLayerLo = layerRange[0];
    laws.velocityLayerHi = layerRange[1];
    return laws;
}

TickLaws readTickLaws(const Toml& toml, std::size_t pairCount)
{
    TickLaws tick{};
    tick.lengthMs = toml.positive("tick.length_ms");
    tick.decayMs = toml.positive("tick.decay_ms");

    const auto edges = toml.array("tick.octave_edges_hz");
    const auto bandDb = shortArray(toml, "tick.octave_db", kMaxTickBands);
    tick.bandCount = bandDb.size();
    if (edges.size() != tick.bandCount + 1)
        toml.reject("tick.octave_edges_hz", "needs one more entry than octave_db");
    for (std::size_t i = 0; i < edges.size(); ++i) {
        tick.bandEdgesHz[i] = edges[i];
        if (i > 0 && !(edges[i] > edges[i - 1]))
            toml.reject("tick.octave_edges_hz", "must rise from each entry to the next");
    }
    for (std::size_t i = 0; i < tick.bandCount; ++i)
        tick.bandDb[i] = bandDb[i];

    const auto tickDb = toml.array("tick.level_db");
    if (tickDb.size() != pairCount)
        toml.reject("tick.level_db", "needs as many entries as excitation.pairing_strength");
    for (std::size_t i = 0; i < tickDb.size(); ++i)
        tick.levelDb[i] = tickDb[i];
    return tick;
}

BloomLaws readBloomLaws(const Toml& toml)
{
    BloomLaws bloom{};
    bloom.gammaMax = toml.nonNegative("bloom.gamma_max");
    bloom.eHalf = toml.positive("bloom.e_half");
    bloom.hillP = toml.positive("bloom.hill_p");
    fixedArray(toml, "bloom.drain_band_hz", bloom.drainBandHz, true);
    bloom.tauBathS = toml.positive("bloom.tau_bath_s");
    bloom.tauStageS = toml.positive("bloom.tau_stage_s");
    fixedArray(toml, "bloom.octave_edges_hz", bloom.octaveEdgesHz, true);
    fixedArray(toml, "bloom.stage_m", bloom.stageM, false);
    bloom.stageKnee = toml.positive("bloom.stage_knee");
    fixedArray(toml, "bloom.stage_gain", bloom.stageGain, false);
    bloom.noiseBwHz = toml.nonNegative("bloom.noise_bw_hz");
    bloom.driveCompress = toml.number(
        "bloom.drive_compress", [](double x) { return x >= 0.0 && x <= 1.0; }, "must be from 0 to 1");
    bloom.fillGain = toml.nonNegative("bloom.fill_gain");
    bloom.fillQ = toml.number("bloom.fill_q");
    bloom.fillCap = toml.positive("bloom.fill_cap");

    for (const char* key : {"bloom.drain_band_hz", "bloom.octave_edges_hz"})
        if (!(toml.array(key)[0] > 0.0))
            toml.reject(key, "must start above 0");
    for (std::size_t s = 0; s < kBloomStages; ++s) {
        if (!(bloom.stageM[s] >= 1.0))
            toml.reject("bloom.stage_m", "must be at least 1 in every entry");
        if (!(bloom.stageGain[s] >= 0.0))
            toml.reject("bloom.stage_gain", "must not be negative in any entry");
    }
    return bloom;
}

SpotLaw readSpot(const Toml& toml, const std::string& name, const TickLaws& tick)
{
    SpotLaw spot;
    const std::string table = "spot." + name + ".";
    if (!toml.has(table + "mode_hz"))
        return spot;
    const auto hz = shortArray(toml, table + "mode_hz", kMaxSpotPoints);
    const auto db = toml.array(table + "mode_db");
    spot.pointCount = hz.size();
    if (db.size() != hz.size())
        toml.reject(table + "mode_db", "needs as many entries as mode_hz");
    for (std::size_t i = 0; i < hz.size(); ++i) {
        spot.hz[i] = hz[i];
        spot.db[i] = db[i];
        if (!(hz[i] > 0.0) || (i > 0 && !(hz[i] > hz[i - 1])))
            toml.reject(table + "mode_hz", "must be above 0 and rise from each entry to the next");
    }
    spot.washDb = toml.number(table + "wash_db");
    spot.tickDb = toml.number(table + "tick_db");
    const auto bands = toml.array(table + "tick_octave_db");
    if (bands.size() != tick.bandCount)
        toml.reject(table + "tick_octave_db", "needs as many entries as tick.octave_db");
    std::copy(bands.begin(), bands.end(), spot.tickBandDb.begin());
    return spot;
}

// Peak scaling is always evaluated at 48 kHz so baked levels don't depend on device sample rate.
constexpr double kLevelQuotedAtHz = 48000.0;

// Linear modes-only peak |y| for peak normalization (no tick or Bloom).
double strikePeak(const DrumData& data, double velocity, double sampleRate, double seconds)
{
    namespace ex = excitation;
    const auto& laws = data.excitation;
    const double nyquist = 0.5 * sampleRate;
    double mainEnergy = 0.0, highEnergy = 0.0;
    for (const auto& m : data.modes) {
        if (m.freqHz >= nyquist)
            continue;
        mainEnergy += m.level * m.level;
        if (m.freqHz >= laws.darkAboveHz)
            highEnergy += m.level * m.level;
    }
    const double strength = ex::strengthForVelocity(laws, velocity);
    const auto gains = ex::strikeGains(laws, strength, laws.darkDbMax, mainEnergy, highEnergy);

    std::vector<std::complex<double>> z, pole;
    auto add = [&](const ModeRow& m, double gain) {
        if (m.freqHz >= nyquist)
            return;
        z.push_back(std::polar(gain * m.level, m.phaseRad));
        pole.push_back(std::exp(std::complex<double>(-m.decayPerSecond, 2.0 * std::numbers::pi * m.freqHz) /
                                sampleRate));
    };
    for (const auto& m : data.modes)
        add(m, ex::mainModeGain(gains, m.freqHz >= laws.darkAboveHz, ex::washLowWeight(laws, m.freqHz)));
    for (const auto& m : data.wash)
        add(m, gains.washGain);

    double peak = 0.0;
    const long total = std::lround(seconds * sampleRate);
    for (long n = 0; n < total; ++n) {
        double y = 0.0;
        for (std::size_t k = 0; k < z.size(); ++k) {
            y += z[k].real();
            z[k] *= pole[k];
        }
        peak = std::max(peak, std::fabs(y));
    }
    return peak;
}

} // namespace

LoadedDrumData::LoadedDrumData(const std::string& dir)
{
    const Toml toml(dir + "/drum.toml");
    name_ = toml.string("drum.name");
    if (name_.empty() || name_.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos ||
        (name_[0] >= '0' && name_[0] <= '9'))
        toml.reject("drum.name", "must be a lower-case C identifier");

    const double cutDb = toml.number("drum.mode_table_cut_db");
    report_.tableCutDb = cutDb;
    for (const Row& r : readTable(dir + "/mode_table.csv", true)) {
        if (r.enterDb < cutDb) {
            modes_.push_back(r.mode);
            ++report_.fittedModes;
        }
    }
    if (report_.fittedModes == 0)
        fail(dir + "/mode_table.csv: no Mode has enter_db below drum.mode_table_cut_db");
    if (std::ifstream(dir + "/missed_lines.csv")) {
        for (const Row& r : readTable(dir + "/missed_lines.csv", false)) {
            modes_.push_back(r.mode);
            ++report_.missedLines;
        }
    }
    for (const Row& r : readTable(dir + "/wash_table.csv", false))
        wash_.push_back(r.mode);
    if (wash_.empty())
        fail(dir + "/wash_table.csv: no Modes");
    if (std::ifstream(dir + "/bell_table.csv")) {
        const double bellCutDb = toml.number("spot.bell.table_cut_db");
        const double gain = std::pow(10.0, toml.number("spot.bell.table_db") / 20.0);
        for (const Row& r : readTable(dir + "/bell_table.csv", true)) {
            if (r.enterDb < bellCutDb) {
                bell_.push_back(r.mode);
                bell_.back().level *= gain;
            }
        }
    }

    for (const auto& m : modes_)
        report_.rawMainEnergy += m.level * m.level;

    // Match wash table to main table's 250 Hz - 1 kHz energy over [0.25, 1.0] s.
    const double washMatch =
        std::sqrt(analyticBandEnergy(modes_, 250.0, 1000.0) / analyticBandEnergy(wash_, 250.0, 1000.0));
    report_.washMatch = washMatch;
    for (auto& m : wash_)
        m.level *= washMatch;

    const ExcitationLaws laws = readExcitationLaws(toml);
    const TickLaws tick = readTickLaws(toml, laws.pairCount);
    const BloomLaws bloom = readBloomLaws(toml);
    const SpotLaw bow = readSpot(toml, "bow", tick);
    const SpotLaw bellSpot = readSpot(toml, "bell", tick);
    const SpotLaw edge = readSpot(toml, "edge", tick);
    if (!bell_.empty() && bellSpot.pointCount == 0)
        fail(dir + "/bell_table.csv needs a [spot.bell] in drum.toml");

    const double target = toml.number("drum.peak_target_dbfs");
    data_ = DrumData{name_.c_str(), modes_, wash_, bell_, laws, tick, bloom, bow, bellSpot, edge, target, 1.0};
    const double peak = strikePeak(data_, 1.0, kLevelQuotedAtHz, 0.5);
    report_.peakBeforeScale = peak;
    if (!(peak > 0.0) || !std::isfinite(peak))
        fail(dir + ": a full-velocity Strike of this Drum data is " + (peak > 0.0 ? "infinitely loud" : "silent"));
    const double scale = std::pow(10.0, target / 20.0) / peak;
    for (auto& m : modes_)
        m.level *= scale;
    for (auto& m : wash_)
        m.level *= scale;
    for (auto& m : bell_)
        m.level *= scale;
    data_.levelScale = scale;
}

std::shared_ptr<const LoadedDrumData> loadDrumData(const std::string& directory, std::string* errorOut)
{
    try {
        return std::make_shared<const LoadedDrumData>(directory);
    } catch (const std::exception& e) {
        if (errorOut != nullptr)
            *errorOut = e.what();
        return nullptr;
    }
}

std::shared_ptr<const DrumData> drumDataOf(std::shared_ptr<const LoadedDrumData> loaded)
{
    const DrumData* const view = loaded != nullptr ? &loaded->view() : nullptr;
    return {std::move(loaded), view};
}

std::vector<ModeRow> readModeTable(const std::string& path)
{
    std::vector<ModeRow> modes;
    for (const Row& r : readTable(path, false))
        modes.push_back(r.mode);
    return modes;
}

} // namespace drum
