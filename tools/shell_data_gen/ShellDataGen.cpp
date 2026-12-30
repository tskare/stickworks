// shell_data_gen: turns the shells' Mode tables (assets/mode_tables/shell_*/) into the C++ source behind
// src/dsp/ShellData.h, at build time.
//
//   shell_data_gen <assets/mode_tables> <output.cpp>
//
// The heads. Each head is the sequence of a round membrane's Modes (m, n), as the research prototypes had it
// (.scratch/drum-shells/prototypes/06-shells-and-snare/, which the user rated): frequencies in the ratio of the Bessel
// zeros, lowered a little by the air, and each m > 0 split in two by the lugs' uneven tension (R. Worland, J. Acoust.
// Soc. Am. 127 (2010) 525-533; docs/BIBLIOGRAPHY.md). A batter head then takes from its Drum's
// recording what the fitted tables say reliably: the frequency of every Mode with a row within kMatch of it, below the
// ceiling up to which (m, n) labels are unambiguous (.scratch/drum-shells/research/03, 2.3). Only the ratio to the
// recorded (0,1) Mode is used, because the Drums here are tuned like the prototypes, not like the recorded kit. The
// tables' levels and decays are not used for the heads: neighbouring rows repeat them, and they disagree with the
// waveforms by a factor of up to two (ticket 06).
//
// The snare's heads are fitted Mode by Mode (the snare's third round): shell_snare/head_modes.csv holds the batter's Modes
// up to 1.4 kHz with their own decays and levels, and what the wires shake out of the resonant head. The sequence above
// goes on from there.
//
// The mid tom has no recording. It is halfway between the high and the floor tom: each Mode's ratio is the geometric
// mean of theirs.
//
// The hoop. shell_snare/hoop_modes.csv row for row, phases included.

#include "DrumDataLoader.h"
#include "ShellData.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using drum::shells::HeadMode;
using drum::shells::TableMode;

struct Root {
    int m, n;
    double j;
};
// The first 40 zeros of the Bessel functions, in order.
constexpr Root kRoots[] = {
    {0, 1, 2.4048},  {1, 1, 3.8317},  {2, 1, 5.1356},  {0, 2, 5.5201},  {3, 1, 6.3802},  {1, 2, 7.0156},
    {4, 1, 7.5883},  {2, 2, 8.4172},  {0, 3, 8.6537},  {5, 1, 8.7715},  {3, 2, 9.7610},  {6, 1, 9.9361},
    {1, 3, 10.1735}, {4, 2, 11.0647}, {7, 1, 11.0864}, {2, 3, 11.6198}, {0, 4, 11.7915}, {8, 1, 12.2251},
    {5, 2, 12.3386}, {3, 3, 13.0152}, {1, 4, 13.3237}, {9, 1, 13.3543}, {6, 2, 13.5893}, {4, 3, 14.3725},
    {10, 1, 14.4755}, {2, 4, 14.7960}, {7, 2, 14.8213}, {0, 5, 14.9309}, {11, 1, 15.5898}, {5, 3, 15.7002},
    {8, 2, 16.0378}, {3, 4, 16.2235}, {1, 5, 16.4706}, {12, 1, 16.6983}, {6, 3, 17.0038}, {9, 2, 17.2412},
    {4, 4, 17.6160}, {13, 1, 17.8014}, {2, 5, 17.9598}, {0, 6, 18.0711}};

constexpr double kMatch = 0.04;
constexpr double kFittedTo = 6.25;          // times the snare's note: where its fitted Modes end
constexpr double kBeyondLevel = 1.557;   // the Modes above them, from the same fit
constexpr double kSnareResonantHz = 275.0;  // the snare's resonant head in UnifiedShellModel.cpp's Preset

struct Drum {
    const char* name;
    std::vector<const char*> tables;
    double recordedF01;  // the (0,1) Mode's row in those tables, Hz
    double ceilingHz;
    std::size_t batter, resonant;  // Modes per head
    double lugSplit;
    std::uint32_t seed;  // the prototype's: the lugs' angles and splits are its draws
};

// The prototypes' generator, so that the draws are theirs.
struct XorShift {
    std::uint32_t s;
    double next()
    {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return double(s >> 8) / 16777216.0;
    }
};

std::vector<TableMode> readTable(const std::string& path)
{
    std::vector<TableMode> modes;
    for (const drum::ModeRow& row : drum::readModeTable(path)) {
        if (!(row.decayPerSecond > 0.0))
            throw std::runtime_error(path + ": the Mode at " + std::to_string(row.freqHz) + " Hz has no decay");
        modes.push_back({row.freqHz, row.decayPerSecond, row.level, row.phaseRad});
    }
    if (modes.empty())
        throw std::runtime_error(path + ": no Modes");
    return modes;
}

std::vector<HeadMode> membrane(std::size_t count, double lugSplit, XorShift& random)
{
    std::vector<HeadMode> modes;
    for (const Root& root : kRoots) {
        const double ideal = root.j / kRoots[0].j;
        const double air = modes.empty() ? 1.0 : 0.93 + 0.07 * std::min(1.0, ideal / 4.0);
        const double angle = random.next() * std::numbers::pi;
        modes.push_back({root.m, root.n, false, root.j, ideal * air, angle});
        if (root.m > 0 && modes.size() < count) {
            const double split = 1.0 + lugSplit * (0.6 + 0.8 * random.next());
            modes.push_back({root.m, root.n, true, root.j, ideal * air * split, angle});
        }
        if (modes.size() >= count)
            break;
    }
    return modes;
}

// shell_snare/head_modes.csv: head,m,n,second,freq_hz,angle_rad,decay_per_s,level,wires. The batter's first row is its note.
struct FittedHeads {
    std::vector<HeadMode> batter, wired;
};
FittedHeads readFittedHeads(const std::string& path, double resonantHz)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot read " + path);
    FittedHeads heads;
    double noteHz = 0.0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("head,", 0) == 0)
            continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream fields(line);
        std::string head;
        HeadMode mode;
        double hz = 0.0;
        fields >> head >> mode.m >> mode.n >> mode.second >> hz >> mode.angle >> mode.decay >> mode.level >> mode.levelWired >> mode.wires;
        const auto root = std::find_if(std::begin(kRoots), std::end(kRoots),
                                       [&](const Root& r) { return r.m == mode.m && r.n == mode.n; });
        if (!fields || !(hz > 0.0) || !(mode.decay > 0.0) || root == std::end(kRoots) || (head != "batter" && head != "resonant"))
            throw std::runtime_error(path + ": cannot use the row \"" + line + "\"");
        mode.root = root->j;
        if (noteHz == 0.0)
            noteHz = hz;
        mode.ratio = hz / (head == "batter" ? noteHz : resonantHz);
        (head == "batter" ? heads.batter : heads.wired).push_back(mode);
    }
    if (heads.batter.empty())
        throw std::runtime_error(path + ": no Modes");
    return heads;
}

// Gives each Mode the frequency of its nearest unused row. Returns how many found one.
int takeRecordedFrequencies(std::vector<HeadMode>& modes, const std::vector<TableMode>& rows, const Drum& drum)
{
    std::vector<bool> used(rows.size(), false);
    int matched = 0;
    for (std::size_t i = 1; i < modes.size(); ++i) {  // the (0,1) Mode is the reference
        const double expected = modes[i].ratio * drum.recordedF01;
        if (expected > drum.ceilingHz)
            continue;
        std::size_t best = rows.size();
        double nearest = kMatch * expected;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const double distance = std::fabs(rows[r].freqHz - expected);
            if (!used[r] && distance < nearest) {
                nearest = distance;
                best = r;
            }
        }
        if (best == rows.size())
            continue;
        used[best] = true;
        modes[i].ratio = rows[best].freqHz / drum.recordedF01;
        ++matched;
    }
    return matched;
}

void writeHead(std::ofstream& out, const std::string& name, const std::vector<HeadMode>& modes)
{
    char line[160];
    out << "constexpr HeadMode " << name << "[] = {\n";
    for (const HeadMode& m : modes) {
        std::snprintf(line, sizeof(line), "    {%d, %d, %s, %.4f, %.7f, %.7f, %.6g, %.6g, %.6g, %.6g},\n", m.m, m.n,
                      m.second ? "true" : "false", m.root, m.ratio, m.angle, m.decay, m.level, m.levelWired, m.wires);
        out << line;
    }
    out << "};\n";
}

void writeDrum(std::ofstream& out, const std::string& name, const std::vector<HeadMode>& batter,
               const std::vector<HeadMode>& resonant)
{
    writeHead(out, name + "Batter", batter);
    writeHead(out, name + "Resonant", resonant);
    out << "constexpr ShellData " << name << "Data{" << name << "Batter, " << name << "Resonant};\n\n";
}

std::vector<HeadMode> between(const std::vector<HeadMode>& a, const std::vector<HeadMode>& b)
{
    std::vector<HeadMode> modes = a;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        if (a[i].m != b[i].m || a[i].n != b[i].n || a[i].second != b[i].second)
            throw std::runtime_error("the high and the floor tom don't list the same Modes");
        modes[i].ratio = std::sqrt(a[i].ratio * b[i].ratio);
    }
    return modes;
}

void run(const std::string& assets, const std::string& output)
{
    const Drum drums[] = {
        {"kick", {"shell_kick/kick_modes.csv"}, 83.43458, 550.0, 44, 28, 0.008, 303},
        {"snare",
         {"shell_snare/snare_center_modes.csv", "shell_snare/snare_offcenter_modes.csv"},
         226.0115, 1800.0, 64, 44, 0.011, 8080},
        {"tomHigh", {"shell_tom_hi/htom_modes.csv"}, 180.1817, 1200.0, 56, 40, 0.008, 101},
        {"tomFloor", {"shell_tom_low/ltom_modes.csv"}, 121.0751, 700.0, 56, 40, 0.008, 202}};

    std::ofstream out(output);
    if (!out)
        throw std::runtime_error("cannot write " + output);
    out << "// Generated by tools/shell_data_gen from assets/mode_tables/shell_*/. Don't edit.\n\n#include \"ShellData.h\"\n\n"
           "namespace drum::shells {\nnamespace {\n\n";
    std::vector<HeadMode> high[2], low[2];
    for (const Drum& drum : drums) {
        std::vector<TableMode> rows;
        for (const char* table : drum.tables) {
            const std::vector<TableMode> more = readTable(assets + "/" + table);
            rows.insert(rows.end(), more.begin(), more.end());
        }
        XorShift random{drum.seed};
        std::vector<HeadMode> batter = membrane(drum.batter, drum.lugSplit, random);
        std::vector<HeadMode> resonant = membrane(drum.resonant, drum.lugSplit, random);
        const int matched = takeRecordedFrequencies(batter, rows, drum);
        if (std::string(drum.name) == "snare") {
            const FittedHeads fitted = readFittedHeads(assets + "/shell_snare/head_modes.csv", kSnareResonantHz);
            std::vector<HeadMode> all = fitted.batter;
            for (HeadMode mode : batter)
                if (mode.ratio > kFittedTo) {
                    mode.level = mode.levelWired = kBeyondLevel;
                    all.push_back(mode);
                }
            batter = all;
            resonant.insert(resonant.end(), fitted.wired.begin(), fitted.wired.end());
        }
        out << "// " << matched << " of " << batter.size() << " batter Modes at the recording's frequencies.\n";
        writeDrum(out, drum.name, batter, resonant);
        if (std::string(drum.name) == "tomHigh")
            high[0] = batter, high[1] = resonant;
        if (std::string(drum.name) == "tomFloor")
            low[0] = batter, low[1] = resonant;
    }
    writeDrum(out, "tomMid", between(high[0], low[0]), between(high[1], low[1]));

    char line[120];
    out << "constexpr TableMode hoop[] = {\n";
    for (const TableMode& m : readTable(assets + "/shell_snare/hoop_modes.csv")) {
        std::snprintf(line, sizeof(line), "    {%.7g, %.7g, %.7g, %.7g},\n", m.freqHz, m.decayPerSecond, m.level,
                      m.phaseRad);
        out << line;
    }
    out << "};\n\n} // namespace\n\n";
    for (const char* name : {"kick", "snare", "tomHigh", "tomMid", "tomFloor"})
        out << "const ShellData& " << name << "() { return " << name << "Data; }\n";
    out << "std::span<const TableMode> snareHoop() { return hoop; }\n\n} // namespace drum::shells\n";
    out.close();
    if (!out)
        throw std::runtime_error("cannot write " + output);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: shell_data_gen <assets/mode_tables> <output.cpp>\n");
        return 2;
    }
    try {
        run(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "shell_data_gen: %s\n", e.what());
        return 1;
    }
    return 0;
}
