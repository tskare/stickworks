// hihat_data_gen: turns a hi-hat's data (assets/mode_tables/<hat>/) into a C++ source that the build compiles into
// drum_core (drum-kit ticket 08; nothing loads from files at run time).
//
//   hihat_data_gen <hat dir> <closed table.csv> <function name> <output.cpp>
//
// It reads hihat.toml (flat: "key = number" and "key = [numbers]"), open_modes.csv, bottom_modes.csv and the closed
// table named on the command line, puts the kCoreModes rows with the highest level below kCoreTopHz first in the top's
// and the bottom's tables, and scales every level so that the top's core holds 0.5 * sum(level^2) = 1.

#include "DrumDataLoader.h"
#include "HiHatData.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using drum::ModeRow;
using drum::hihat::kBands;
using drum::hihat::kCoreModes;
using drum::hihat::kNoiseBands;

constexpr double kCoreTopHz = 1200.0;  // the rim contact works on the plates' large, slow motion

double number(const std::string& text, const std::string& where)
{
    const char* begin = text.c_str();
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    while (end != nullptr && (*end == ' ' || *end == '\t' || *end == '\r'))
        ++end;
    if (end == begin || end == nullptr || *end != '\0' || !std::isfinite(value))
        throw std::runtime_error(where + ": not a number: '" + text + "'");
    return value;
}

std::vector<double> numbers(const std::string& text, const std::string& where)
{
    std::vector<double> values;
    std::stringstream cells(text);
    for (std::string cell; std::getline(cells, cell, ',');)
        values.push_back(number(cell, where));
    return values;
}

std::string trim(const std::string& s)
{
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

std::map<std::string, std::vector<double>> readLaws(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::map<std::string, std::vector<double>> laws;
    int lineNumber = 0;
    for (std::string line; std::getline(in, line);) {
        const std::string where = path + ":" + std::to_string(++lineNumber);
        line = trim(line.substr(0, line.find('#')));
        if (line.empty())
            continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos)
            throw std::runtime_error(where + ": expected key = value");
        const std::string key = trim(line.substr(0, eq));
        std::string value = trim(line.substr(eq + 1));
        const bool list = value.size() >= 2 && value.front() == '[' && value.back() == ']';
        if (list)
            value = value.substr(1, value.size() - 2);
        const std::vector<double> parsed = numbers(value, where);
        if (!list && parsed.size() != 1)
            throw std::runtime_error(where + ": expected one number, or a list in brackets");
        if (!laws.emplace(key, parsed).second)
            throw std::runtime_error(where + ": " + key + " is given twice");
    }
    return laws;
}

std::vector<ModeRow> readTable(const std::string& path)
{
    std::vector<ModeRow> rows = drum::readModeTable(path);
    if (rows.empty())
        throw std::runtime_error(path + ": no Modes");
    for (const ModeRow& r : rows)
        if (!(r.decayPerSecond > 0.0))
            throw std::runtime_error(path + ": the Mode at " + std::to_string(r.freqHz) + " Hz has no decay");
    return rows;
}

// Moves the core rows to the front, each part ascending in frequency.
void coreFirst(std::vector<ModeRow>& rows, const std::string& what)
{
    const auto low =
        std::stable_partition(rows.begin(), rows.end(), [](const ModeRow& r) { return r.freqHz < kCoreTopHz; });
    if (std::size_t(low - rows.begin()) < kCoreModes)
        throw std::runtime_error(what + ": too few Modes under the core's limit");
    std::stable_sort(rows.begin(), low, [](const ModeRow& a, const ModeRow& b) { return a.level > b.level; });
    const auto byFrequency = [](const ModeRow& a, const ModeRow& b) { return a.freqHz < b.freqHz; };
    std::sort(rows.begin(), rows.begin() + std::ptrdiff_t(kCoreModes), byFrequency);
    std::sort(rows.begin() + std::ptrdiff_t(kCoreModes), rows.end(), byFrequency);
}

void writeTable(FILE* out, const char* name, const std::vector<ModeRow>& rows, double scale)
{
    std::fprintf(out, "constexpr ModeRow %s[] = {\n", name);
    for (const ModeRow& r : rows)
        std::fprintf(out, "    {%.17g, %.17g, %.17g, %.17g},\n", r.freqHz, r.decayPerSecond, r.level * scale,
                     r.phaseRad);
    std::fprintf(out, "};\n");
}

void run(const std::string& dir, const std::string& closedPath, const std::string& function, const std::string& outPath)
{
    auto laws = readLaws(dir + "/hihat.toml");
    std::vector<ModeRow> top = readTable(dir + "/open_modes.csv"), bottom = readTable(dir + "/bottom_modes.csv");
    const std::vector<ModeRow> closed = readTable(closedPath);
    coreFirst(top, "open_modes.csv");
    coreFirst(bottom, "bottom_modes.csv");
    double energy = 0.0;
    for (std::size_t i = 0; i < kCoreModes; ++i)
        energy += 0.5 * top[i].level * top[i].level;
    const double scale = 1.0 / std::sqrt(energy);
    // The closed table's Strike carries the open one's energy, whatever the level of the recording it was fitted on.
    const auto ringEnergy = [](const std::vector<ModeRow>& rows) {
        double sum = 0.0;
        for (const ModeRow& r : rows)
            sum += 0.25 * r.level * r.level / r.decayPerSecond;
        return sum;
    };
    const double closedScale = scale * std::sqrt(ringEnergy(top) / ringEnergy(closed));
    std::printf("%s: closed table raised by %.1f dB to the open one's energy\n", function.c_str(),
                20.0 * std::log10(closedScale / scale));

    FILE* out = std::fopen(outPath.c_str(), "w");
    if (out == nullptr)
        throw std::runtime_error("cannot write " + outPath);
    std::fprintf(out, "// Generated by tools/hihat_data_gen from %s: don't edit.\n#include \"HiHatData.h\"\n\n"
                      "namespace drum::hihat {\nnamespace {\n", dir.c_str());
    writeTable(out, "kTop", top, scale);
    writeTable(out, "kBottom", bottom, scale);
    writeTable(out, "kClosed", closed, closedScale);
    std::fprintf(out, "constexpr HiHatData kData{\n    \"%s\", kTop, kBottom, kClosed,\n    {\n", function.c_str());
    const auto take = [&](const char* name, std::size_t count) {
        const auto found = laws.find(name);
        if (found == laws.end() || found->second.size() != count)
            throw std::runtime_error(std::string("hihat.toml: ") + name + " is missing, or not " +
                                     std::to_string(count) + " number(s)");
        const std::vector<double> value = found->second;
        laws.erase(found);
        return value;
    };
#define X(name) std::fprintf(out, "        .%s = %.17g,\n", #name, take(#name, 1)[0]);
    DRUM_HIHAT_SCALAR_LAWS(X)
#undef X
    const auto list = [&](const char* name, std::size_t count) {
        std::fprintf(out, "        .%s = {{", name);
        for (const double v : take(name, count))
            std::fprintf(out, "%.17g, ", v);
        std::fprintf(out, "}},\n");
    };
#define X(name) list(#name, kBands);
    DRUM_HIHAT_BAND_LAWS(X)
#undef X
#define X(name) list(#name, kNoiseBands);
    DRUM_HIHAT_NOISE_LAWS(X)
#undef X
    if (!laws.empty())
        throw std::runtime_error("hihat.toml: no such law: " + laws.begin()->first);
    std::fprintf(out, "    }};\n} // namespace\nconst HiHatData& %s() { return kData; }\n} // namespace drum::hihat\n",
                 function.c_str());
    if (std::fclose(out) != 0)
        throw std::runtime_error("cannot write " + outPath);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::fprintf(stderr, "usage: hihat_data_gen <hat dir> <closed table.csv> <function name> <output.cpp>\n");
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3], argv[4]);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "hihat_data_gen: %s\n", error.what());
        std::remove(argv[4]);
        return 1;
    }
    return 0;
}
