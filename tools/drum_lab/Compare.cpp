#include "Compare.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <utility>

namespace drum::lab {
namespace {

constexpr double kMostSeconds = 3.0;
constexpr double kLeastSeconds = 0.01;
constexpr double kSilenceDb = -120.0;  // a share of the energy below this counts as none
constexpr double kNoiseMargin = 4.0;   // 6 dB

double shareDb(double part, double whole)
{
    return whole > 0.0 ? std::max(kSilenceDb, test::db(part / whole)) : kSilenceDb;
}

// ---- One sound -------------------------------------------------------------------------------------------------------

struct Sound {
    double rate = 0.0;
    std::vector<std::vector<float>> channels;  // each without its offset
    std::vector<float> loudest;                // the largest |sample| of any channel
    std::vector<double> powerSum;              // powerSum[n]: the channels' mean power, summed over [0, n)
    int onset = 0;
    int next = -1;                             // the next Strike; -1 if none was found
    bool clipped = false;
    int noiseBegin = 0, noiseEnd = 0;          // a stretch of nothing but noise; empty if none was found

    int length() const { return int(loudest.size()); }
    int at(double seconds) const { return onset + test::seconds(seconds, rate); }
    // In seconds times full scale squared, so that sounds at different rates compare.
    double energy(int begin, int end) const
    {
        begin = std::clamp(begin, 0, length());
        end = std::clamp(end, begin, length());
        return (powerSum[std::size_t(end)] - powerSum[std::size_t(begin)]) / rate;
    }
    double meanPower(int begin, int end) const { return end > begin ? energy(begin, end) * rate / double(end - begin) : 0.0; }
    double noisePower() const { return meanPower(noiseBegin, noiseEnd); }
};

// The next Strike after `onset`: see the top of Compare.h.
int nextStrike(const Sound& s)
{
    const int hop = std::max(1, test::seconds(0.005, s.rate));
    std::vector<double> level;
    for (int begin = s.onset; begin + hop <= s.length(); begin += hop)
        level.push_back(s.meanPower(begin, begin + hop));
    if (level.empty())
        return -1;
    const double loudest = *std::max_element(level.begin(), level.end());
    for (std::size_t i = 11; i < level.size(); ++i) {
        // A Strike may start late in the frame before, so that one doesn't count as "before".
        const double before = *std::max_element(level.begin() + std::ptrdiff_t(i - 11), level.begin() + std::ptrdiff_t(i - 1));
        if (level[i] > 10.0 * before && level[i] > 1e-3 * loudest)
            return s.onset + int(i - 1) * hop;
    }
    return -1;
}

// The noise is what a sound is once it has stopped falling: its last 0.1 s, if that is within 1 dB of the same a quarter
// of the sound earlier (0.1 to 1 s) and 30 dB under its loudest. Failing that, what comes before the onset, if there are
// 50 ms of it.
void findNoise(Sound& s, bool startsAtTop)
{
    const int tenth = test::seconds(0.1, s.rate), end = s.length();
    const int lag = std::clamp((end - s.onset) / 4, tenth, test::seconds(1.0, s.rate));
    if (end - tenth - lag >= s.onset) {
        const double last = s.meanPower(end - tenth, end), earlier = s.meanPower(end - tenth - lag, end - lag);
        double loudest = 0.0;
        for (int n = s.onset; n + tenth / 10 <= end; n += tenth / 10)
            loudest = std::max(loudest, s.meanPower(n, n + tenth / 10));
        if (last > 0.0 && std::fabs(test::db(last / earlier)) < 1.0 && last < 1e-3 * loudest) {
            s.noiseBegin = end - tenth;
            s.noiseEnd = end;
            return;
        }
    }
    const int before = s.onset - test::seconds(0.005, s.rate);
    if (startsAtTop && before >= test::seconds(0.05, s.rate) && s.meanPower(0, before) > 0.0)
        s.noiseEnd = before;
}

std::optional<Sound> listen(const test::Wav& wav, double from, const std::string& name, std::string* errorOut)
{
    const auto fail = [&](const std::string& reason) -> std::optional<Sound> {
        if (errorOut != nullptr)
            *errorOut = "the " + name + " " + reason;
        return std::nullopt;
    };
    Sound s;
    s.rate = wav.sampleRate;
    s.channels = wav.channels;
    const std::size_t frames = wav.frames();
    if (frames == 0)
        return fail("is empty");
    s.loudest.assign(frames, 0.0f);
    std::vector<double> power(frames, 0.0);
    for (auto& y : s.channels) {
        for (std::size_t n = 1; n < frames; ++n)
            s.clipped = s.clipped || (std::min(std::fabs(y[n - 1]), std::fabs(y[n])) >= 0.9999f && y[n - 1] * y[n] > 0.0f);
        const double offset = std::accumulate(y.begin(), y.end(), 0.0) / double(frames);
        for (std::size_t n = 0; n < frames; ++n) {
            y[n] = float(double(y[n]) - offset);
            if (!std::isfinite(y[n]))
                return fail("has a sample that is not a number");
            s.loudest[n] = std::max(s.loudest[n], std::fabs(y[n]));
            power[n] += double(y[n]) * double(y[n]) / double(s.channels.size());
        }
    }
    s.powerSum.assign(frames + 1, 0.0);
    std::partial_sum(power.begin(), power.end(), s.powerSum.begin() + 1);

    const int begin = test::seconds(from, s.rate);
    if (begin >= s.length())
        return fail("is only " + test::fmt("%.3f", double(s.length()) / s.rate) + " s long");
    const double peak = test::maxAbs(s.loudest, begin, s.length());
    if (!(peak > 1e-6))
        return fail(from > 0.0 ? "is silent from there on" : "is silent");
    // The first sound near the loudest, then that one's own onset, in case it is a soft one.
    int first = begin;
    while (double(s.loudest[std::size_t(first)]) <= 0.05 * peak)
        ++first;
    s.onset = test::onsetFrom(s.loudest, std::max(begin, first - test::seconds(0.02, s.rate)), s.rate);
    s.next = nextStrike(s);
    findNoise(s, from <= 0.0);
    return s;
}

SoundInfo describe(const Sound& s)
{
    SoundInfo info;
    info.sampleRate = s.rate;
    info.channels = int(s.channels.size());
    info.seconds = double(s.length()) / s.rate;
    info.onset = double(s.onset) / s.rate;
    info.clipped = s.clipped;
    if (s.next >= 0)
        info.nextStrike = double(s.next) / s.rate;
    if (s.noisePower() > 0.0)
        info.noiseDbfs = test::db(s.noisePower());
    return info;
}

// ---- Bands -----------------------------------------------------------------------------------------------------------

constexpr double kLowestHz = 20.0, kHighestHz = 20000.0;

// The spectra of samples [begin, end) of every channel, without a window: a Strike's start is not to be faded in. It
// begins a little ahead of the onset instead, and the last 5% (50 ms at most) fades out where a fade is wanted.
struct Spectra {
    std::vector<test::Spectrum> channels;
    double rate = 0.0;

    Spectra(const Sound& s, int begin, int end, bool fadeOut) : rate(s.rate)
    {
        begin = std::max(0, begin);
        end = std::min(end, s.length());
        const int fade = fadeOut ? std::min((end - begin) / 20, test::seconds(0.05, rate)) : 0;
        for (const auto& y : s.channels) {
            std::vector<float> part(y.begin() + begin, y.begin() + end);
            for (int n = 0; n < fade; ++n)
                part[part.size() - 1 - std::size_t(n)] *=
                    float(0.5 - 0.5 * std::cos(std::numbers::pi * (n + 0.5) / double(fade)));
            channels.push_back(test::powerSpectrum(part, 0, int(part.size()), rate, false));
        }
    }
    // Sound::energy() of the band alone (Parseval).
    double energy(double lo, double hi) const
    {
        double sum = 0.0;
        for (const auto& c : channels)
            sum += 2.0 * test::bandEnergy(c, lo, hi) / double(c.fftSize);
        return sum / double(channels.size()) / rate;
    }
    double centroid(double lo, double hi) const
    {
        double weighted = 0.0, total = 0.0;
        for (const auto& c : channels) {
            const double e = test::bandEnergy(c, lo, hi);
            weighted += e * test::centroidHz(c, lo, hi);
            total += e;
        }
        return total > 0.0 ? weighted / total : 0.0;
    }
};

// ---- T60 -------------------------------------------------------------------------------------------------------------

// The decay curve by backward integration (M. R. Schroeder, JASA 37 (1965) 409-412): at each moment, the energy still to
// come. Where the sound sinks to within 10 dB of its noise, or the file or the next Strike ends it, the curve stops, and
// the rest of the energy is added as the exponential that the last third is falling by; left out, it would bend the end
// of the curve down. (That the end and the noise need such care: A. Lundeby et al., Acustica 81 (1995) 344-355.)
struct DecayCurve {
    std::vector<double> db;  // re all the energy from the onset, one per millisecond
    double rangeDb = 0.0;    // how far down it can be read
};

DecayCurve decayCurve(const Sound& s)
{
    const int end = s.next >= 0 ? s.next : s.length();
    const double floor = 10.0 * s.noisePower();
    const auto levelAt = [&](double t) { return s.meanPower(s.at(t) - test::seconds(0.01, s.rate), s.at(t) + test::seconds(0.01, s.rate)); };
    int steps = 0;  // of a millisecond
    while (s.at(0.001 * (steps + 1)) <= end)
        ++steps;
    for (int i = 20; i < steps; ++i)
        if (levelAt(0.001 * i) <= floor) {
            steps = i;
            break;
        }
    if (steps < 30)
        return {};

    // The last third's fall, by least squares over the logs of 10 pieces.
    const int from = s.at(0.001 * (steps - steps / 3)), to = s.at(0.001 * steps);
    double st = 0.0, sy = 0.0, stt = 0.0, sty = 0.0;
    constexpr int pieces = 10;
    for (int i = 0; i < pieces; ++i) {
        const double t = (i + 0.5) / pieces;
        const double power = s.meanPower(from + (to - from) * i / pieces, from + (to - from) * (i + 1) / pieces);
        if (!(power > 0.0))
            return {};
        const double y = std::log(power);
        st += t, sy += y, stt += t * t, sty += t * y;
    }
    const double slope = (pieces * sty - st * sy) / (pieces * stt - st * st);
    const double perSecond = -slope * s.rate / double(to - from);
    if (!(perSecond > 0.0))
        return {};  // it doesn't fall
    const double endPower = std::exp((sy - slope * st) / pieces + slope);
    const double rest = endPower / perSecond;

    DecayCurve curve;
    const double whole = s.energy(s.onset, to) + rest;
    for (int i = 0; i <= steps; ++i)
        curve.db.push_back(test::db((s.energy(s.at(0.001 * i), to) + rest) / whole));
    curve.rangeDb = -curve.db.back() - 3.0;  // the end is mostly the estimated rest
    return curve;
}

constexpr double kFitFromDb = 5.0, kFitToDb = 35.0, kLeastFitDb = 10.0;

// 60 dB of the straight line through the curve from -5 dB to -`toDb`.
std::optional<double> t60Ms(const DecayCurve& curve, double toDb)
{
    double n = 0.0, st = 0.0, sy = 0.0, stt = 0.0, sty = 0.0;
    for (std::size_t i = 0; i < curve.db.size(); ++i) {
        const double y = curve.db[i];
        if (y > -kFitFromDb || y < -toDb)
            continue;
        const double t = double(i);
        n += 1.0, st += t, sy += y, stt += t * t, sty += t * y;
    }
    const double denominator = n * stt - st * st;
    if (n < 5.0 || !(denominator > 0.0))
        return std::nullopt;
    const double slope = (n * sty - st * sy) / denominator;
    return slope < 0.0 ? std::optional<double>(-60.0 / slope) : std::nullopt;
}

// ---- The table --------------------------------------------------------------------------------------------------------

// "Energy 2 - 10 ms", "Energy 0.25 - 1 s".
std::string windowName(double from, double to)
{
    char text[48];
    if (from < 0.25)
        std::snprintf(text, sizeof text, "Energy %g - %.4g ms", 1000.0 * from, 1000.0 * to);
    else
        std::snprintf(text, sizeof text, "Energy %g - %.3g s", from, to);
    return text;
}

double crestDb(const Sound& s, int begin, int end)
{
    const double peak = test::maxAbs(s.loudest, begin, std::min(end, s.length())), power = s.meanPower(begin, end);
    return power > 0.0 ? test::db(peak * peak / power) : 0.0;
}

} // namespace

std::optional<Comparison> compareSounds(const test::Wav& renderWav, const test::Wav& referenceWav,
                                        const CompareOptions& options, std::string* errorOut)
{
    const auto a = listen(renderWav, options.renderAt, "render", errorOut);
    const auto b = a ? listen(referenceWav, options.referenceAt, "reference", errorOut) : std::nullopt;
    if (!a || !b)
        return std::nullopt;

    Comparison result;
    result.render = describe(*a);
    result.reference = describe(*b);
    double seconds = options.seconds > 0.0 ? options.seconds : kMostSeconds;
    for (const Sound* s : {&*a, &*b}) {
        seconds = std::min(seconds, double(s->length() - s->onset) / s->rate);
        if (options.seconds <= 0.0 && s->next >= 0 && double(s->next - s->onset) / s->rate < seconds) {
            seconds = double(s->next - s->onset) / s->rate;
            result.cutByNextStrike = true;
        }
    }
    if (seconds < kLeastSeconds) {
        if (errorOut != nullptr)
            *errorOut = "less than 10 ms of sound is left to compare after the onset";
        return std::nullopt;
    }
    result.seconds = seconds;

    using Kind = CompareRow::Kind;
    auto& rows = result.rows;
    const auto both = [&](std::string name, Kind kind, auto&& measure) -> CompareRow& {
        rows.push_back({std::move(name), kind, measure(*a), measure(*b)});
        return rows.back();
    };
    const auto end = [&](const Sound& s) { return s.at(seconds); };

    // Levels.
    const auto peakDb = [&](const Sound& s) { return 2.0 * test::db(test::maxAbs(s.loudest, s.onset, std::min(end(s), s.length()))); };
    both("Peak (dBFS)", Kind::Level, [&](const Sound& s) { return peakDb(s); });
    both("RMS (dBFS)", Kind::Level, [&](const Sound& s) { return test::db(s.meanPower(s.onset, end(s))); });
    both("Crest (dB)", Kind::Level, [&](const Sound& s) { return crestDb(s, s.onset, end(s)); });
    for (const auto& [from, to] : {std::pair{0.0, 0.005}, std::pair{0.005, 0.020}}) {
        const std::string name = to < 0.01 ? "Crest, 0-5 ms (dB)" : "Crest, 5-20 ms (dB)";
        if (to <= seconds)
            both(name, Kind::Level, [&](const Sound& s) { return crestDb(s, s.at(from), s.at(to)); });
        else
            rows.push_back({name, Kind::Level, std::nullopt, std::nullopt});
    }

    // Each window's share of the energy.
    constexpr double times[] = {0.0, 0.002, 0.010, 0.050, 0.250, 1.0, 3.0};
    for (std::size_t i = 0; i + 1 < std::size(times); ++i) {
        const double from = times[i], to = std::min(times[i + 1], seconds);
        if (to <= from) {
            rows.push_back({windowName(from, times[i + 1]), Kind::Window, std::nullopt, std::nullopt});
            continue;
        }
        both(windowName(from, to), Kind::Window,
             [&](const Sound& s) { return shareDb(s.energy(s.at(from), s.at(to)), s.energy(s.onset, end(s))); })
            .noisy = [&] {
            for (const Sound* s : {&*a, &*b})
                if (s->meanPower(s->at(from), s->at(to)) < kNoiseMargin * s->noisePower())
                    return true;
            return false;
        }();
    }

    // Each band's.
    const double top = std::min(kHighestHz, 0.5 * std::min(a->rate, b->rate));
    std::vector<Spectra> whole, noise;
    for (const Sound* s : {&*a, &*b}) {
        whole.emplace_back(*s, s->onset - test::seconds(0.001, s->rate), end(*s), true);
        noise.emplace_back(*s, s->noiseBegin, std::max(s->noiseEnd, s->noiseBegin + 1), false);
    }
    const auto bandNoise = [&](std::size_t i, double lo, double hi) {
        const Sound& s = i == 0 ? *a : *b;
        const int length = s.noiseEnd - s.noiseBegin;
        return length > 0 ? noise[i].energy(lo, hi) * seconds * s.rate / double(length) : 0.0;
    };
    constexpr std::pair<double, double> bands[] = {{kLowestHz, 250.0}, {250.0, 500.0},   {500.0, 1000.0}, {1000.0, 2000.0},
                                                   {2000.0, 4000.0},   {4000.0, 8000.0}, {8000.0, 16000.0}};
    constexpr const char* bandNames[] = {"Band under 250 Hz", "Band 250 - 500 Hz", "Band 500 Hz - 1 kHz", "Band 1 - 2 kHz",
                                         "Band 2 - 4 kHz",    "Band 4 - 8 kHz",    "Band 8 - 16 kHz"};
    for (std::size_t i = 0; i < std::size(bands); ++i) {
        const auto [lo, hi] = bands[i];
        CompareRow row{bandNames[i], Kind::Band, std::nullopt, std::nullopt};
        if (hi <= top) {
            row.render = shareDb(whole[0].energy(lo, hi), whole[0].energy(kLowestHz, top));
            row.reference = shareDb(whole[1].energy(lo, hi), whole[1].energy(kLowestHz, top));
            for (const std::size_t w : {0u, 1u})
                row.noisy = row.noisy || whole[w].energy(lo, hi) < kNoiseMargin * bandNoise(w, lo, hi);
        }
        rows.push_back(std::move(row));
    }
    rows.push_back({"Spectral centroid (Hz)", Kind::Hz, whole[0].centroid(kLowestHz, top), whole[1].centroid(kLowestHz, top)});

    // T60, read over the same range in both.
    const DecayCurve decays[] = {decayCurve(*a), decayCurve(*b)};
    double fitTo = kFitToDb;
    for (const DecayCurve& curve : decays)
        if (curve.rangeDb >= kFitFromDb + kLeastFitDb)
            fitTo = std::min(fitTo, std::floor(curve.rangeDb));
    const auto t60 = [&](const DecayCurve& curve) {
        return curve.rangeDb >= kFitFromDb + kLeastFitDb ? t60Ms(curve, fitTo) : std::nullopt;
    };
    char name[64];
    std::snprintf(name, sizeof name, "T60, from -5 to -%.0f dB (ms)", fitTo);
    rows.push_back({name, Kind::Ms, t60(decays[0]), t60(decays[1])});

    for (const Kind kind : {Kind::Window, Kind::Band}) {
        double sum = 0.0, count = 0.0;
        for (const CompareRow& row : rows)
            if (const auto d = row.difference(); row.kind == kind && d && !row.noisy) {
                sum += std::fabs(*d);
                count += 1.0;
            }
        if (count > 0.0)
            (kind == Kind::Window ? result.meanWindowMiss : result.meanBandMiss) = sum / count;
    }
    return result;
}

void printComparison(const Comparison& c, const std::string& renderName, const std::string& referenceName, FILE* out)
{
    const auto describeLine = [out](const char* role, const std::string& name, const SoundInfo& s) {
        std::fprintf(out, "%-10s %s\n%-10s %.2f s, %.0f Hz, %d channel%s; onset at %.4f s", role, name.c_str(), "", s.seconds,
                     s.sampleRate, s.channels, s.channels == 1 ? "" : "s", s.onset);
        if (s.nextStrike)
            std::fprintf(out, ", next Strike at %.3f s", *s.nextStrike);
        if (s.noiseDbfs)
            std::fprintf(out, ", noise floor %.0f dBFS", *s.noiseDbfs);
        if (s.clipped)
            std::fprintf(out, ", CLIPPED at full scale");
        std::fprintf(out, "\n");
    };
    describeLine("render:", renderName, c.render);
    describeLine("reference:", referenceName, c.reference);
    std::fprintf(out, "Measured from each onset for %.3f s%s.\n\n", c.seconds,
                 c.cutByNextStrike ? ", up to the next Strike" : "");

    std::fprintf(out, "| %-28s | %9s | %9s | %15s |\n", "Measure", "render", "reference", "difference");
    std::fprintf(out, "|:%s|%s:|%s:|%s:|\n", std::string(29, '-').c_str(), std::string(10, '-').c_str(),
                 std::string(10, '-').c_str(), std::string(16, '-').c_str());
    bool anyNoisy = false, anyMissing = false;
    for (const CompareRow& row : c.rows) {
        const bool isDb = row.kind != CompareRow::Kind::Hz && row.kind != CompareRow::Kind::Ms;
        const auto value = [isDb](const std::optional<double>& v) -> std::string {
            if (!v)
                return "n/a";
            const double rounded = isDb ? std::round(10.0 * *v) / 10.0 : std::round(*v);
            return test::fmt(isDb ? "%.1f" : "%.0f", rounded == 0.0 ? 0.0 : rounded);  // never "-0.0"
        };
        std::string difference = "n/a";
        if (const auto d = row.difference()) {
            const double rounded = isDb ? std::round(10.0 * *d) / 10.0 : std::round(*d);
            difference = test::fmt(rounded == 0.0 ? (isDb ? "%.1f" : "%.0f") : (isDb ? "%+.1f" : "%+.0f"),
                                   rounded == 0.0 ? 0.0 : rounded);
            if (!isDb && *row.reference > 0.0) {
                const double percent = std::round(100.0 * *d / *row.reference);
                difference += percent == 0.0 ? " (0%)" : test::fmt(" (%+.0f%%)", percent);
            }
            if (row.noisy)
                difference += " ~";
        }
        anyNoisy = anyNoisy || row.noisy;
        anyMissing = anyMissing || !row.difference();
        std::fprintf(out, "| %-28s | %9s | %9s | %15s |\n", row.name.c_str(), value(row.render).c_str(),
                     value(row.reference).c_str(), difference.c_str());
    }
    std::fprintf(out, "\n");
    const auto mean = [](const std::optional<double>& v) { return v ? test::fmt("%.1f dB", *v) : std::string("n/a"); };
    std::fprintf(out, "Mean |difference|: %s over the time windows, %s over the bands.\n", mean(c.meanWindowMiss).c_str(),
                 mean(c.meanBandMiss).c_str());
    std::fprintf(out, "Energy and Band rows are shares of each sound's own total, in dB, so a level difference shows only "
                      "in Peak and RMS.\n");
    if (anyNoisy)
        std::fprintf(out, "~ within 6 dB of a sound's noise floor: not a difference between the Drums. Left out of the "
                          "means.\n");
    if (anyMissing)
        std::fprintf(out, "n/a: past the part measured, above a file's frequency range, or a fall too short to give a "
                          "T60.\n");
}

} // namespace drum::lab
