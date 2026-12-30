#pragma once

// What the offline test and listening tools share: running a Model over a timeline of events, measuring the result, and
// writing it to a WAV file or reading one back. Zero JUCE, zero Metal, header-only: include it from any CLI tool that links drum_core.
//
// check() counts failures in one counter for the whole program, whatever file it is called from: a test's main() ends
// with `return drum::test::failures() == 0 ? 0 : 1`.

#include "DrumModel.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace drum::test {

// ---- Reporting -------------------------------------------------------------------------------------------------------

inline int& failures()
{
    static int count = 0;
    return count;
}

inline void check(bool ok, const std::string& what)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
        ++failures();
}

// A measurement worth seeing that isn't a gate.
inline void report(const std::string& what)
{
    std::printf("[INFO] %s\n", what.c_str());
}

inline std::string fmt(const char* format, double a, double b = 0.0, double c = 0.0)
{
    char text[256];
    std::snprintf(text, sizeof(text), format, a, b, c);
    return text;
}

// ---- Rendering -------------------------------------------------------------------------------------------------------

inline ModelEvent strike(int sample, float velocity) { return {ModelEventType::Strike, sample, velocity}; }
inline ModelEvent choke(int sample) { return {ModelEventType::Choke, sample, 0.0f}; }

// Sets a modifier by name to a physical value; a name the Model doesn't have fails the run.
inline void set(const DrumModel& model, ModelParams& params, const char* id, float physicalValue)
{
    if (!setParamById(model, params, id, physicalValue))
        check(false, std::string("the Model has a modifier \"") + id + "\"");
}

// Renders `total` samples in host blocks of `blockSize`, on from whatever state the Model is in: no prepare(), no
// reset(). `events` carry absolute sample indices; each block gets those that fall inside it, rebased, in list order.
// paramsAt(start) gives the ModelParams of the block that starts at that sample.
template <typename ParamsAt>
std::vector<float> renderBlocks(DrumModel& model, int blockSize, int total, const std::vector<ModelEvent>& events,
                                ParamsAt&& paramsAt)
{
    std::vector<float> y(std::size_t(total), 0.0f);
    std::vector<ModelEvent> blockEvents;
    blockEvents.reserve(events.size());
    for (int start = 0; start < total; start += blockSize) {
        const int n = std::min(blockSize, total - start);
        blockEvents.clear();
        for (ModelEvent e : events) {
            if (e.sampleOffset >= start && e.sampleOffset < start + n) {
                e.sampleOffset -= start;
                blockEvents.push_back(e);
            }
        }
        const ModelParams params = paramsAt(start);
        model.render(y.data() + start, n, blockEvents, params);
    }
    return y;
}

// The same after prepare(sampleRate, maxBlockSize) and reset(), with one set of parameters.
inline std::vector<float> render(DrumModel& model, double sampleRate, int maxBlockSize, int blockSize, int total,
                                 const std::vector<ModelEvent>& events, const ModelParams& params)
{
    model.prepare(sampleRate, maxBlockSize);
    model.reset();
    return renderBlocks(model, blockSize, total, events, [&](int) { return params; });
}

// With the Model's default sound.
inline std::vector<float> render(DrumModel& model, double sampleRate, int maxBlockSize, int blockSize, int total,
                                 const std::vector<ModelEvent>& events)
{
    return render(model, sampleRate, maxBlockSize, blockSize, total, events, defaultParamsFor(model));
}

// As render(), but from sample `switchAt` on (at the first block that starts there or later) `after` replaces
// `params`: a slider moved, or the Bloom switched, while the cymbal rings.
inline std::vector<float> renderSwitching(DrumModel& model, double sampleRate, int blockSize, int total,
                                          const std::vector<ModelEvent>& events, const ModelParams& params,
                                          int switchAt, const ModelParams& after)
{
    model.prepare(sampleRate, blockSize);
    model.reset();
    return renderBlocks(model, blockSize, total, events,
                        [&](int start) { return start >= switchAt ? after : params; });
}

// ---- Measuring -------------------------------------------------------------------------------------------------------

inline int seconds(double t, double sampleRate) { return int(std::lround(t * sampleRate)); }

inline std::size_t countNonFinite(const std::vector<float>& y)
{
    return std::size_t(std::count_if(y.begin(), y.end(), [](float s) { return !std::isfinite(s); }));
}

// Sample ranges are half-open: [begin, end).
inline double maxAbs(const std::vector<float>& y, int begin, int end)
{
    double m = 0.0;
    for (int n = begin; n < end; ++n)
        m = std::max(m, double(std::fabs(y[std::size_t(n)])));
    return m;
}

inline double rms(const std::vector<float>& y, int begin, int end)
{
    double sum = 0.0;
    for (int n = begin; n < end; ++n)
        sum += double(y[std::size_t(n)]) * double(y[std::size_t(n)]);
    return end > begin ? std::sqrt(sum / double(end - begin)) : 0.0;
}

inline double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b, int begin, int end)
{
    double m = 0.0;
    for (int n = begin; n < end; ++n)
        m = std::max(m, std::fabs(double(a[std::size_t(n)]) - double(b[std::size_t(n)])));
    return m;
}

// Largest sample-to-sample step, a direct measure of clicks.
inline double maxStep(const std::vector<float>& y, int begin, int end)
{
    double m = 0.0;
    for (int n = std::max(begin, 1); n < end; ++n)
        m = std::max(m, std::fabs(double(y[std::size_t(n)]) - double(y[std::size_t(n - 1)])));
    return m;
}

// Dominant frequency in [loHz, hiHz], searched in stepHz steps with a Hann-windowed Goertzel over [begin, end).
inline double dominantFrequency(const std::vector<float>& y, int begin, int end, double sampleRate, double loHz = 300.0,
                         double hiHz = 600.0, double stepHz = 0.25)
{
    const int length = end - begin;
    std::vector<double> windowed(static_cast<std::size_t>(length));
    for (int i = 0; i < length; ++i) {
        const double w = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / double(length - 1));
        windowed[std::size_t(i)] = w * double(y[std::size_t(begin + i)]);
    }
    double bestHz = 0.0;
    double bestPower = -1.0;
    const int steps = int(std::lround((hiHz - loHz) / stepHz));
    for (int k = 0; k <= steps; ++k) {
        const double hz = loHz + k * stepHz;
        const double coeff = 2.0 * std::cos(2.0 * std::numbers::pi * hz / sampleRate);
        double s1 = 0.0;
        double s2 = 0.0;
        for (double x : windowed) {
            const double s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        const double power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        if (power > bestPower) {
            bestPower = power;
            bestHz = hz;
        }
    }
    return bestHz;
}

// Power spectrum of y[begin, end), Hann-windowed (or not) and zero-padded to a power of two.
struct Spectrum {
    std::vector<double> power;  // bins 0 .. fftSize/2
    double binHz = 0.0;
    std::size_t fftSize = 0;
};

inline Spectrum powerSpectrum(const std::vector<float>& y, int begin, int end, double sampleRate, bool hann = true)
{
    const int length = end - begin;
    std::size_t size = 1;
    while (size < std::size_t(length))
        size <<= 1;
    std::vector<std::complex<double>> x(size);
    for (int i = 0; i < length; ++i) {
        const double w = hann ? 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / double(length - 1)) : 1.0;
        x[std::size_t(i)] = w * double(y[std::size_t(begin + i)]);
    }
    // Iterative radix-2 FFT.
    for (std::size_t i = 1, j = 0; i < size; ++i) {
        std::size_t bit = size >> 1;
        for (; (j & bit) != 0; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(x[i], x[j]);
    }
    for (std::size_t len = 2; len <= size; len <<= 1) {
        const std::complex<double> step = std::polar(1.0, -2.0 * std::numbers::pi / double(len));
        for (std::size_t i = 0; i < size; i += len) {
            std::complex<double> w = 1.0;
            for (std::size_t k = 0; k < len / 2; ++k) {
                const auto u = x[i + k];
                const auto v = x[i + k + len / 2] * w;
                x[i + k] = u + v;
                x[i + k + len / 2] = u - v;
                w *= step;
            }
        }
    }
    Spectrum s;
    s.fftSize = size;
    s.binHz = sampleRate / double(size);
    s.power.resize(size / 2 + 1);
    for (std::size_t k = 0; k <= size / 2; ++k)
        s.power[k] = std::norm(x[k]);
    return s;
}

inline double bandEnergy(const Spectrum& s, double loHz, double hiHz)
{
    double e = 0.0;
    for (std::size_t k = 1; k < s.power.size(); ++k) {
        const double hz = double(k) * s.binHz;
        if (hz >= loHz && hz <= hiHz)
            e += s.power[k];
    }
    return e;
}

inline double centroidHz(const Spectrum& s, double loHz, double hiHz)
{
    double num = 0.0, den = 0.0;
    for (std::size_t k = 1; k < s.power.size(); ++k) {
        const double hz = double(k) * s.binHz;
        if (hz >= loHz && hz <= hiHz) {
            num += hz * s.power[k];
            den += s.power[k];
        }
    }
    return den > 0.0 ? num / den : 0.0;
}

inline double peakHz(const Spectrum& s, double loHz, double hiHz)
{
    double best = -1.0, bestHz = 0.0;
    for (std::size_t k = 1; k < s.power.size(); ++k) {
        const double hz = double(k) * s.binHz;
        if (hz >= loHz && hz <= hiHz && s.power[k] > best) {
            best = s.power[k];
            bestHz = hz;
        }
    }
    return bestHz;
}

// Where a sound starts, in a recording and a render alike: the first sample from `begin` on that passes 5% (-26 dB) of
// the peak of the 0.4 s from there.
inline int onsetFrom(const std::vector<float>& y, int begin, double sampleRate)
{
    const double threshold = 0.05 * maxAbs(y, begin, std::min(int(y.size()), begin + seconds(0.4, sampleRate)));
    int n = begin;
    while (n < int(y.size()) && std::fabs(y[std::size_t(n)]) <= threshold)
        ++n;
    return n;
}

inline double db(double ratio) { return 10.0 * std::log10(std::max(ratio, 1e-300)); }

inline int firstNonZero(const std::vector<float>& y)
{
    for (std::size_t n = 0; n < y.size(); ++n)
        if (y[n] != 0.0f)
            return int(n);
    return -1;
}

// ---- WAV -------------------------------------------------------------------------------------------------------------

// Minimal 24-bit PCM WAV writer: one vector per channel, all of one length. Samples past full scale are clipped.
inline bool writeWav24(const std::string& path, const std::vector<std::vector<float>>& channels, int sampleRate)
{
    const std::size_t frames = channels.empty() ? 0 : channels.front().size();
    for (const auto& channel : channels)
        if (channel.size() != frames)
            return false;
    FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr)
        return false;
    const uint32_t frameBytes = uint32_t(3 * channels.size());
    const uint32_t dataBytes = uint32_t(frames) * frameBytes;
    const uint32_t pad = dataBytes & 1u;
    auto put = [file](uint32_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) {
            const auto byte = static_cast<unsigned char>((value >> (8 * i)) & 0xffu);
            std::fputc(byte, file);
        }
    };
    std::fwrite("RIFF", 1, 4, file);
    put(36 + dataBytes + pad, 4);
    std::fwrite("WAVEfmt ", 1, 8, file);
    put(16, 4);                                // fmt chunk size
    put(1, 2);                                 // PCM
    put(uint32_t(channels.size()), 2);
    put(uint32_t(sampleRate), 4);
    put(uint32_t(sampleRate) * frameBytes, 4); // byte rate
    put(frameBytes, 2);                        // block align
    put(24, 2);                                // bits per sample
    std::fwrite("data", 1, 4, file);
    put(dataBytes, 4);
    for (std::size_t n = 0; n < frames; ++n)
        for (const auto& channel : channels) {
            const double s = double(channel[n]);
            const double clamped = std::clamp(std::isfinite(s) ? s : 0.0, -1.0, 1.0);
            const auto value = static_cast<int32_t>(std::lround(clamped * 8388607.0));
            put(static_cast<uint32_t>(value), 3);
        }
    if (pad != 0)
        std::fputc(0, file);
    const bool ok = std::ferror(file) == 0;
    return std::fclose(file) == 0 && ok;
}

// Mono.
inline bool writeWav24(const std::string& path, const std::vector<float>& y, int sampleRate)
{
    return writeWav24(path, std::vector<std::vector<float>>{y}, sampleRate);
}

struct Wav {
    double sampleRate = 0.0;
    std::vector<std::vector<float>> channels;  // all of one length
    std::size_t frames() const { return channels.empty() ? 0 : channels.front().size(); }
};

// A WAV of 16-, 24- or 32-bit PCM or 32-bit float samples, with any number of channels. Nothing on failure, with the
// reason in *errorOut.
inline std::optional<Wav> readWav(const std::string& path, std::string* errorOut = nullptr)
{
    const auto fail = [&](const std::string& reason) -> std::optional<Wav> {
        if (errorOut != nullptr)
            *errorOut = path + ": " + reason;
        return std::nullopt;
    };
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return fail("cannot open");
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto u16 = [&](std::size_t at) { return std::uint32_t(bytes[at]) | std::uint32_t(bytes[at + 1]) << 8; };
    const auto u32 = [&](std::size_t at) { return u16(at) | u16(at + 2) << 16; };
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
        return fail("not a WAV file");
    Wav wav;
    std::size_t channels = 0, width = 0;
    bool isFloat = false;
    for (std::size_t at = 12; at + 8 <= bytes.size();) {
        const std::size_t size = std::min<std::size_t>(u32(at + 4), bytes.size() - at - 8);
        const std::size_t body = at + 8;
        if (std::memcmp(bytes.data() + at, "fmt ", 4) == 0 && size >= 16) {
            std::uint32_t format = u16(body);
            if (format == 0xfffe && size >= 26)  // WAVE_FORMAT_EXTENSIBLE: the real one starts the sub-format's GUID
                format = u16(body + 24);
            channels = u16(body + 2);
            wav.sampleRate = double(u32(body + 4));
            const std::uint32_t bits = u16(body + 14);
            width = bits / 8;
            isFloat = format == 3;
            const bool known = (format == 1 && (bits == 16 || bits == 24 || bits == 32)) || (isFloat && bits == 32);
            if (!known || channels == 0 || !(wav.sampleRate > 0.0))
                return fail("neither 16-, 24- or 32-bit PCM nor 32-bit float (format " + std::to_string(format) + ", " +
                            std::to_string(bits) + " bits, " + std::to_string(channels) + " channels)");
        } else if (std::memcmp(bytes.data() + at, "data", 4) == 0) {
            if (channels == 0)
                return fail("its data comes before its format");
            const std::size_t frames = size / (channels * width);
            wav.channels.assign(channels, std::vector<float>(frames));
            for (std::size_t n = 0; n < frames; ++n)
                for (std::size_t c = 0; c < channels; ++c) {
                    std::uint32_t word = 0;
                    for (std::size_t b = 0; b < width; ++b)
                        word |= std::uint32_t(bytes[body + (n * channels + c) * width + b]) << (8 * (4 - width + b));
                    wav.channels[c][n] =
                        isFloat ? std::bit_cast<float>(word) : float(double(std::int32_t(word)) / 2147483648.0);
                }
            return wav;
        }
        at = body + size + (size & 1u);
    }
    return fail("no audio in it");
}

} // namespace drum::test
