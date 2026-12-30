#include "ModalCymbal.h"

#include <cassert>
#include <numbers>

namespace drum::cymbal {

double drainWeight(const BloomLaws& laws, double f)
{
    const auto& e = laws.drainBandHz;
    if (f <= e[0] || f >= e[3])
        return 0.0;
    if (f < e[1])
        return 0.5 * (1.0 - std::cos(std::numbers::pi * (f - e[0]) / (e[1] - e[0])));
    if (f > e[2])
        return 0.5 * (1.0 + std::cos(std::numbers::pi * (f - e[2]) / (e[3] - e[2])));
    return 1.0;
}

int stageOf(const BloomLaws& laws, double f)
{
    int stage = 1;
    for (std::size_t s = 0; s < kStages; ++s)
        if (f >= laws.octaveEdgesHz[s])
            stage = int(s) + 2;
    return stage;
}

double stageCurve(double x, double m, double knee)
{
    if (x <= 1e-18)
        return 0.0;
    if (std::abs(m - 1.0) < 1e-6)
        return x;
    const double xdm = std::pow(x, m - 1.0);
    return x * (xdm * (1.0 + knee)) / (xdm + knee);
}

const SpotLaw* spotLaw(const DrumData& data, std::size_t spot)
{
    const SpotLaw* laws[kSpots] = {nullptr, &data.bowSpot, &data.bellSpot, &data.edgeSpot};
    const SpotLaw* law = spot < kSpots ? laws[spot] : nullptr;
    return law != nullptr && law->pointCount > 0 ? law : nullptr;
}

double spotDb(const SpotLaw& law, double f)
{
    if (f <= law.hz[0])
        return law.db[0];
    for (std::size_t i = 1; i < law.pointCount; ++i)
        if (f < law.hz[i])
            return law.db[i - 1] + (law.db[i] - law.db[i - 1]) * std::log(f / law.hz[i - 1]) /
                                       std::log(law.hz[i] / law.hz[i - 1]);
    return law.db[law.pointCount - 1];
}

namespace {

// Early-terminating version of ex::bandPassImpulseEnergy() called on the audio thread when Tune changes.
double fillImpulseEnergy(ex::Biquad hp, ex::Biquad lp)
{
    hp.z1 = hp.z2 = lp.z1 = lp.z2 = 0.0;
    double energy = 0.0;
    double x = 1.0;
    for (int n = 0; n < 8192; ++n) {
        const double y = lp.process(hp.process(x));
        energy += y * y;
        x = 0.0;
        if (std::abs(hp.z1) + std::abs(hp.z2) + std::abs(lp.z1) + std::abs(lp.z2) < 1e-13)
            break;
    }
    return std::max(energy, 1e-30);
}

} // namespace

void Bank::build(const DrumData& data, double rate)
{
    sampleRate = rate;
    const auto& laws = data.excitation;
    const auto& bloom = data.bloom;
    modes.clear();
    row.clear();
    std::vector<ModeRow> placed;  // the table rows in bank order

    // Lays out one range: the rows of a table that belong in it, then padding.
    const auto addRange = [&](std::span<const ModeRow> table, std::size_t firstRow, auto belongs) {
        ModeRange range{modes.size(), modes.size()};
        for (std::size_t i = 0; i < table.size(); ++i) {
            if (!belongs(table[i]))
                continue;
            modes.push_back({table[i].freqHz, table[i].decayPerSecond});
            row.push_back(std::uint32_t(firstRow + i));
            placed.push_back(table[i]);
        }
        while (modes.size() % ModalBank::kSimdStride != 0) {
            modes.push_back({});
            row.push_back(kPadding);
            placed.push_back({});
        }
        range.end = modes.size();
        return range;
    };
    const auto inStage = [&bloom](int stage) {
        return [&bloom, stage](const ModeRow& m) { return stageOf(bloom, m.freqHz) == stage; };
    };
    const auto all = [](const ModeRow&) { return true; };
    stage1 = addRange(data.modes, 0, inStage(1));
    for (std::size_t s = 0; s < kStages; ++s)
        stages[s] = addRange(data.modes, 0, inStage(int(s) + 2));
    driven = {stages.front().begin, stages.back().end};
    wash = addRange(data.wash, data.modes.size(), all);
    bell = addRange(data.bell, data.modes.size() + data.wash.size(), all);

    for (auto* v : {&unitR, &unitI, &drainW})
        v->assign(size(), 0.0f);
    for (auto* v : {&washLow, &ringWeight, &stageLevel, &driveLevel})
        v->assign(size(), 0.0);
    for (auto* v : {&high, &isWash, &sounds})
        v->assign(size(), 0);
    for (auto& v : spotGain)
        v.assign(size(), 0.0f);
    tableMainEnergy = 0.0;
    tableHighEnergy = 0.0;
    std::vector<std::size_t> ringModes;  // the Modes the tick's reference counts, for its cross terms
    for (std::size_t k = 0; k < size(); ++k) {
        if (row[k] == kPadding)
            continue;
        const ModeRow& m = placed[k];
        const bool isMain = k < wash.begin;
        const bool isBell = k >= bell.begin;
        unitR[k] = float(m.level * std::cos(m.phaseRad));
        unitI[k] = float(m.level * std::sin(m.phaseRad));
        isWash[k] = !isMain && !isBell ? 1 : 0;
        high[k] = isWash[k] == 0 && m.freqHz >= laws.darkAboveHz ? 1 : 0;
        washLow[k] = isMain ? ex::washLowWeight(laws, m.freqHz) : 0.0;
        drainW[k] = float(drainWeight(bloom, m.freqHz));
        if (isMain) {
            tableMainEnergy += m.level * m.level;
            if (high[k] != 0)
                tableHighEnergy += m.level * m.level;
        }
        if (k >= driven.begin && k < driven.end)
            stageLevel[k] = m.level;
        for (std::size_t spot = 0; spot < kSpots; ++spot) {
            const SpotLaw* law = spotLaw(data, spot);
            if (isBell)
                spotGain[spot][k] = law == &data.bellSpot ? 1.0f : 0.0f;
            else if (law == nullptr)
                spotGain[spot][k] = 1.0f;
            else
                spotGain[spot][k] =
                    float(std::pow(10.0, (isMain ? spotDb(*law, m.freqHz) : law->washDb) / 20.0));
        }
        if (m.freqHz >= ex::kTickRingLoHz && m.freqHz < 0.5 * rate) {
            ringWeight[k] = m.level * m.level * ex::tickRingPairWeight(m.freqHz, m.decayPerSecond, m.phaseRad,
                                                                       m.freqHz, m.decayPerSecond, m.phaseRad);
            ringModes.push_back(k);
        }
    }
    for (std::size_t s = 0; s < kStages; ++s) {
        double power = 0.0;
        for (std::size_t k = stages[s].begin; k < stages[s].end; ++k)
            power += 0.5 * stageLevel[k] * stageLevel[k];
        stageRms[s] = std::sqrt(power);
    }

    // The driven Modes' noise: a one-pole complex resonator at each Mode's frequency, noiseBwHz wide, with unit
    // stationary power (Prototype 33's 60 Hz narrowband forcing). ModalBank runs it.
    noisePole = bloom.noiseBwHz > 0.0 ? std::exp(-std::numbers::pi * bloom.noiseBwHz * (1.0 / rate)) : 0.0;

    // The tick reference's cross terms: every pair of counted Modes closer than kTickRingPairHz.
    std::sort(ringModes.begin(), ringModes.end(),
              [&placed](std::size_t a, std::size_t b) { return placed[a].freqHz < placed[b].freqHz; });
    ringPairs.clear();
    for (std::size_t a = 0; a < ringModes.size(); ++a) {
        const ModeRow& lower = placed[ringModes[a]];
        for (std::size_t b = a + 1;
             b < ringModes.size() && placed[ringModes[b]].freqHz - lower.freqHz < ex::kTickRingPairHz; ++b) {
            const ModeRow& upper = placed[ringModes[b]];
            const double w = 2.0 * lower.level * upper.level *
                             ex::tickRingPairWeight(lower.freqHz, lower.decayPerSecond, lower.phaseRad,
                                                    upper.freqHz, upper.decayPerSecond, upper.phaseRad);
            ringPairs.push_back({std::uint32_t(ringModes[a]), std::uint32_t(ringModes[b]), w});
        }
    }

    spread_ = 0.0;
    setTuning(1.0, bloom);
}

void Bank::addTo(ModalBank& target, const BloomLaws& bloom) const
{
    target.prepare({.sampleRate = sampleRate, .enableNoise = true, .noiseBandwidthHz = bloom.noiseBwHz});
    [[maybe_unused]] const ModeRange added = target.addModes(modes);
    assert(added.begin == 0 && added.end == size());
    for (std::size_t k = 0; k < size(); ++k)
        if (row[k] != kPadding)
            target.setNoiseSeed(k, modeNoiseSeed(row[k]));
}

void Bank::setTuning(double ratio, const BloomLaws& bloom)
{
    tuning = ratio;
    mainEnergy = 0.0;
    highEnergy = 0.0;
    for (std::size_t k = 0; k < size(); ++k) {
        const double f = modes[k].freqHz * ratio;  // muted exactly where ModalBank::setTuning() mutes
        sounds[k] = f > 0.0 && f < 0.5 * sampleRate ? 1 : 0;
        if (sounds[k] != 0 && k < wash.begin) {
            const double power = double(unitR[k]) * double(unitR[k]) + double(unitI[k]) * double(unitI[k]);
            mainEnergy += power;
            if (high[k] != 0)
                highEnergy += power;
        }
    }
    setSpread(spread_);

    // The fill: each stage's octave band-pass at unit RMS for white noise.
    for (std::size_t s = 0; s < kStages; ++s) {
        const double lo = bloom.octaveEdgesHz[s] * ratio;
        const double hi = ex::bandPassTopHz(lo, bloom.octaveEdgesHz[s + 1] * ratio, sampleRate);
        fillOn[s] = hi > 0.0;
        fillDesignHp[s] = fillOn[s] ? ex::Biquad::highPass(lo, sampleRate) : ex::Biquad{};
        fillDesignLp[s] = fillOn[s] ? ex::Biquad::lowPass(hi, sampleRate) : ex::Biquad{};
        fillNorm[s] = fillOn[s] ? 1.0 / std::sqrt(fillImpulseEnergy(fillDesignHp[s], fillDesignLp[s])) : 0.0;
    }
}

void Bank::setSpread(double value)
{
    spread_ = std::clamp(value, 0.0, 1.0);
    for (std::size_t s = 0; s < kStages; ++s) {
        double power = 0.0, spreadPower = 0.0;
        if (spread_ > 0.0) {
            for (std::size_t k = stages[s].begin; k < stages[s].end; ++k) {
                if (!(stageLevel[k] > 0.0))
                    continue;
                power += stageLevel[k] * stageLevel[k];
                spreadPower += std::pow(stageLevel[k], 2.0 * (1.0 - spread_));
            }
        }
        const double keep = spreadPower > 0.0 ? std::sqrt(power / spreadPower) : 1.0;
        for (std::size_t k = stages[s].begin; k < stages[s].end; ++k) {
            if (sounds[k] == 0 || !(stageLevel[k] > 0.0))
                driveLevel[k] = 0.0;
            else if (spread_ > 0.0)
                driveLevel[k] = std::pow(stageLevel[k], 1.0 - spread_) * keep;
            else
                driveLevel[k] = stageLevel[k];
        }
    }
}

double Bank::modeGains(const ex::StrikeGains& gains, std::size_t spot, std::vector<float>& gainsOut) const
{
    gainsOut.resize(size());
    const std::vector<float>& share = spotGain[spot];
    double ringPower = 0.0;
    for (std::size_t k = 0; k < size(); ++k) {
        const double g = isWash[k] != 0 ? gains.washGain : ex::mainModeGain(gains, high[k] != 0, washLow[k]);
        gainsOut[k] = float(g * double(share[k]));
        ringPower += double(gainsOut[k]) * double(gainsOut[k]) * ringWeight[k];
    }
    for (const RingPair& pair : ringPairs)
        ringPower += double(gainsOut[pair.j]) * double(gainsOut[pair.k]) * pair.weight;
    return ringPower;
}

float Bank::driveFactor(std::size_t k, float decayScale) const
{
    const double dt = 1.0 / sampleRate;
    const double r = std::exp(-modes[k].decayPerSecond / double(decayScale) * dt);
    const double fd = std::sqrt(std::max(0.0, (1.0 - r * r) * (1.0 - r * noisePole) / (1.0 + r * noisePole)));
    return float(driveLevel[k] * fd);
}

void BloomReferences::prepare(const DrumData& data, const Bank& bank, double sampleRate)
{
    data_ = &data;
    bank_ = &bank;
    sampleRate_ = sampleRate;
    appliedDarkDb_ = -1.0;
    appliedTauStage_ = appliedTauBath_ = -1.0;

    const auto& laws = data.excitation;
    const auto& bloom = data.bloom;
    const auto gains = ex::strikeGains(laws, 1.0, laws.darkDbMax, bank.tableMainEnergy, bank.tableHighEnergy);
    std::vector<double> energy, decay, drain;
    double total = 0.0;
    for (const auto& m : data.modes) {
        if (stageOf(bloom, m.freqHz) != 1)
            continue;
        const double g = ex::mainModeGain(gains, false, ex::washLowWeight(laws, m.freqHz)) * m.level;
        energy.push_back(0.5 * g * g);
        decay.push_back(m.decayPerSecond);
        drain.push_back(drainWeight(bloom, m.freqHz));
        total += energy.back();
    }
    const double blockSeconds = kControlBlock / sampleRate_;
    const std::size_t blocks = std::size_t(std::ceil(kReferenceSeconds / blockSeconds));
    referencePower_.assign(blocks, 0.0);
    if (!(total > 0.0))
        return;
    for (double& e : energy)
        e /= total;
    const double halfP = std::pow(bloom.eHalf, bloom.hillP);
    for (std::size_t b = 0; b < blocks; ++b) {
        double e1 = 0.0;
        for (double e : energy)
            e1 += e;
        const double ep = std::pow(std::max(e1, 0.0), bloom.hillP);
        const double gamma = bloom.gammaMax * ep / (ep + halfP);
        referencePower_[b] = 2.0 * gamma * e1;
        for (std::size_t i = 0; i < energy.size(); ++i)
            energy[i] *= std::exp(-2.0 * (decay[i] + drain[i] * gamma) * blockSeconds);
    }
}

void BloomReferences::setDark(double darkDbValue)
{
    if (darkDbValue == appliedDarkDb_)
        return;
    appliedDarkDb_ = darkDbValue;
    const auto& laws = data_->excitation;
    const auto gains = ex::strikeGains(laws, 1.0, darkDbValue, bank_->tableMainEnergy, bank_->tableHighEnergy);
    double e1 = 0.0;
    for (const auto& m : data_->modes) {
        if (stageOf(data_->bloom, m.freqHz) != 1)
            continue;
        const double g = ex::mainModeGain(gains, false, ex::washLowWeight(laws, m.freqHz)) * m.level;
        e1 += 0.5 * g * g;
    }
    stage1Reference_ = std::max(e1, 1e-30);
}

void BloomReferences::setTimes(double tauStage, double tauBath)
{
    if (tauStage == appliedTauStage_ && tauBath == appliedTauBath_)
        return;
    appliedTauStage_ = tauStage;
    appliedTauBath_ = tauBath;
    const double blockSeconds = kControlBlock / sampleRate_;
    const double bathKeep = std::exp(-blockSeconds / tauBath);
    const double stageKeep = std::exp(-blockSeconds / tauStage);
    double bath = 0.0;
    std::array<double, kStages> held{};
    for (auto& p : stagePeak_)
        p = 1e-12;
    for (double power : referencePower_) {
        bath = bath * bathKeep + power * tauBath * (1.0 - bathKeep);
        double flow = bath / tauBath;
        for (std::size_t s = 0; s < kStages; ++s) {
            held[s] = held[s] * stageKeep + flow * tauStage * (1.0 - stageKeep);
            flow = held[s] / tauStage;
            stagePeak_[s] = std::max(stagePeak_[s], flow);
        }
    }
}

// Expand default slider ranges if a drum's drum.toml default lies outside them.
CymbalMods::CymbalMods(const DrumData& data) : data_(data)
{
    const auto spec = [](ParamSpec s, double drumDataValue) {
        const auto v = float(drumDataValue);
        s.minValue = std::min(s.minValue, v);
        s.maxValue = std::max(s.maxValue, v);
        return withDefault(s, v);
    };
    specs_[kModTickLevel] = spec({.id = "tickLevelDb",
                                  .displayName = "Tick level",
                                  .minValue = -40.0f,
                                  .maxValue = 20.0f,
                                  .unit = "dB",
                                  .tooltip = "The stick tick's level against the Drum data's. At the bottom: no tick."},
                                 0.0);
    specs_[kModDarkStart] = spec({.id = "darkStartDb",
                                  .displayName = "Dark start",
                                  .minValue = 0.0f,
                                  .maxValue = 12.0f,
                                  .unit = "dB",
                                  .tooltip = "How far the high Modes fall at the hardest Strike."},
                                 data.excitation.darkDbMax);
    specs_[kModBloomOn] = spec({.id = "bloom",
                                .displayName = "Bloom",
                                .kind = ParamKind::Bool,
                                .tooltip = "Off: the linear cymbal of Phase 1. Switching empties the Bloom."},
                               1.0);
    specs_[kModBloomArrival] = spec({.id = "bloomArrivalMs",
                                     .displayName = "Bloom arrival",
                                     .minValue = 5.0f,
                                     .maxValue = 150.0f,
                                     .skewCentre = 42.0f,
                                     .unit = "ms",
                                     .tooltip = "Each of the four stages' time constant."},
                                    1e3 * data.bloom.tauStageS);
    specs_[kModBloomSustain] = spec({.id = "bloomSustainS",
                                     .displayName = "Bloom sustain",
                                     .minValue = 0.05f,
                                     .maxValue = 2.0f,
                                     .skewCentre = 0.45f,
                                     .unit = "s",
                                     .tooltip = "The bath's time constant."},
                                    data.bloom.tauBathS);
    specs_[kModBloomSpeed] = spec({.id = "bloomSpeed",
                                   .displayName = "Bloom speed",
                                   .minValue = 0.25f,
                                   .maxValue = 4.0f,
                                   .skewCentre = 1.0f,
                                   .unit = "x",
                                   .tooltip = "Divides both time constants."},
                                  1.0);
    specs_[kModBloomLevel] =
        spec({.id = "bloomLevel",
              .displayName = "Bloom level",
              .minValue = 0.0f,
              .maxValue = 3.0f,
              .unit = "x",
              .tooltip = "Multiplies the four stages' gains, for the driven Modes and the fill."},
             1.0);
    specs_[kModBloomSpread] =
        spec({.id = "bloomSpread",
              .displayName = "Bloom spread",
              .tooltip = "Moves each octave's Bloom from its few loud Modes to the rest. 0: by each Mode's own level. "
                         "Higher settings leave the late tail a little louder."},
             data.bloom.driveCompress);
}

double CymbalMods::value(const ModelParams& params, std::size_t mod, double drumDataValue, double unit) const
{
    const float norm = params.mods[mod];
    if (norm == specs_[mod].defaultNorm || !std::isfinite(norm))
        return drumDataValue;
    return unit * double(specs_[mod].fromNorm(norm));
}

float CymbalMods::tickLevelDb(const ModelParams& params) const
{
    const auto level = float(value(params, kModTickLevel, 0.0));
    return level <= specs_[kModTickLevel].minValue ? kTickOffDb : level;
}

double CymbalMods::darkDb(const ModelParams& params) const
{
    return value(params, kModDarkStart, data_.excitation.darkDbMax);
}

BloomSettings CymbalMods::bloom(const ModelParams& params) const
{
    const double speed = value(params, kModBloomSpeed, 1.0);
    BloomSettings s;
    s.on = value(params, kModBloomOn, 1.0) >= 0.5;
    s.tauStage = std::max(1e-4, value(params, kModBloomArrival, data_.bloom.tauStageS, 1e-3) / speed);
    s.tauBath = std::max(1e-3, value(params, kModBloomSustain, data_.bloom.tauBathS) / speed);
    s.level = value(params, kModBloomLevel, 1.0);
    s.spread = value(params, kModBloomSpread, data_.bloom.driveCompress);
    s.darkDb = darkDb(params);
    return s;
}

CascadeRates cascadeRates(double tauStage, double tauBath, double chokeRate, double blockSeconds)
{
    CascadeRates r;
    r.bathRate = 1.0 / tauBath + 2.0 * chokeRate;
    r.bathKeep = std::exp(-r.bathRate * blockSeconds);
    r.stageRate = 1.0 / tauStage + 2.0 * chokeRate;
    r.stageKeep = std::exp(-r.stageRate * blockSeconds);
    return r;
}

double cascadeTick(const BloomLaws& bloom, const Bank& bank, const BloomReferences& refs, double bloomLevel,
                   double e1, const CascadeRates& rates, Cascade& state, CascadeOutput& out)
{
    const double ep = std::pow(std::max(e1, 0.0), bloom.hillP);
    const double gamma = bloom.gammaMax * ep / (ep + std::pow(bloom.eHalf, bloom.hillP));
    const double power = 2.0 * gamma * e1;

    state.bath = state.bath * rates.bathKeep + (power / rates.bathRate) * (1.0 - rates.bathKeep);
    double flow = state.bath / refs.tauBath();
    for (std::size_t s = 0; s < kStages; ++s) {
        state.held[s] = state.held[s] * rates.stageKeep + (flow / rates.stageRate) * (1.0 - rates.stageKeep);
        flow = state.held[s] / refs.tauStage();
        const double curved = stageCurve(flow / refs.stagePeak()[s], bloom.stageM[s], bloom.stageKnee);
        const double gain = bloom.stageGain[s] * bloomLevel;
        out.drive[s] = float(gain * std::sqrt(curved));
        const double boostRaw = std::pow(curved, bloom.fillQ);
        const double boost = bloom.fillCap * boostRaw / (bloom.fillCap + std::max(0.0, boostRaw - 1.0));
        out.fillAmp[s] =
            bank.fillOn[s] ? float(bloom.fillGain * gain * bank.stageRms[s] * std::sqrt(curved) * boost) : 0.0f;
    }
    return gamma;
}

int sleepUntilStrike(float* out, int pos, int numSamples, std::span<const ModelEvent> events, std::size_t& next)
{
    while (next < events.size() && events[next].type != ModelEventType::Strike)
        ++next;
    const int until =
        next < events.size() ? std::max(pos, std::clamp(events[next].sampleOffset, 0, numSamples - 1)) : numSamples;
    std::fill(out + pos, out + until, 0.0f);
    return until;
}

void TickVoice::prepare(const DrumData& data, double sampleRate)
{
    for (std::size_t spot = 0; spot < kSpots; ++spot) {
        TickLaws laws = data.tick;
        if (const SpotLaw* law = spotLaw(data, spot))
            laws.bandDb = law->tickBandDb;
        shapers_[spot].prepare(laws, sampleRate);
    }
    const auto length = std::size_t(shapers_[0].length());
    scratch_.assign(length, 0.0f);
    std::size_t ringSize = 1;
    while (ringSize < length)
        ringSize <<= 1;
    ring_.assign(ringSize, 0.0f);
    mask_ = ringSize - 1;
    reset();
}

void TickVoice::reset()
{
    std::fill(ring_.begin(), ring_.end(), 0.0f);
    pos_ = 0;
    strikeCount_ = 0;
}

void TickVoice::strike(const DrumData& data, double strength, double ringPower, std::size_t spot, float tickLevelDb)
{
    const std::uint32_t seed = ++strikeCount_;
    if (tickLevelDb > kTickOffDb && ringPower > 0.0) {
        const SpotLaw* law = spotLaw(data, spot);
        const double db = ex::tickLevelDb(data.excitation, data.tick, strength) + (law != nullptr ? law->tickDb : 0.0) +
                          double(tickLevelDb);
        const auto amplitude = float(std::sqrt(ringPower * std::pow(10.0, db / 10.0)));
        shapers_[spot].generate(seed, scratch_.data());
        for (std::size_t i = 0; i < scratch_.size(); ++i)
            ring_[(pos_ + i) & mask_] += amplitude * scratch_[i];
    }
}

void FillNoise::prepare(const Bank& bank)
{
    on_ = bank.fillOn;
    designHp_ = bank.fillDesignHp;
    designLp_ = bank.fillDesignLp;
    reset();
}

void FillNoise::retune(const Bank& bank)
{
    const auto carry = [](ex::Biquad design, const ex::Biquad& running) {
        design.z1 = running.z1;
        design.z2 = running.z2;
        return design;
    };
    on_ = bank.fillOn;
    designHp_ = bank.fillDesignHp;
    designLp_ = bank.fillDesignLp;
    for (std::size_t s = 0; s < kStages; ++s) {
        hp_[s] = carry(designHp_[s], hp_[s]);
        lp_[s] = carry(designLp_[s], lp_[s]);
    }
}

void FillNoise::reset()
{
    for (std::size_t s = 0; s < kStages; ++s) {
        state_[s] = 97531u + std::uint32_t(s + 2) * 31337u + 1u;
        hp_[s] = designHp_[s];
        lp_[s] = designLp_[s];
    }
}

} // namespace drum::cymbal
