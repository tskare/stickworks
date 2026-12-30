// Unified drum shell Model (kick, snare, toms) on ModalBank.
// Signal path: Strike force pulse -> batter head + air-cavity-coupled (0,1) normal modes + transit-delayed
// resonant head/port + stick click/whip + upper-mode noise bands + hoop modes (Rimshot/CrossStick) + SnareWires.
// Control-rate updates (pitch dive, mic-mix glide, sleep) run every kControl samples since reset().

#include "Excitation.h"
#include "ModalBank.h"
#include "ModalCymbal.h"
#include "ScopedFlushDenormals.h"
#include "ShellData.h"
#include "ShellModel.h"
#include "SnareWires.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace drum::models {
namespace {

using excitation::Biquad;
using shells::HeadMode;

constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr int kControl = 16;             // samples per control step
constexpr double kNoiseSeconds = 2.0833333e-5;  // the noise gains below are for one draw every this long
constexpr double kStrengthAtFull = 1.12;  // the prototypes' hardest ordinary Strike
constexpr double kOutermost = 0.92;      // Strike positions stop short of the hoop
constexpr double kEdge = 0.85f;           // where Edge, and a stick lying across the head, are

// ---- The Drums -------------------------------------------------------------------------------------------------------

// Both heads at one setting of the Head / Muffling modifier. In between, everything is interpolated on a log scale.
struct Skin {
    double batterHz, resonantHz;  // each head's (0,1) Mode before the cavity
    double decay, decayPerHz;     // 1/s: decay + decayPerHz * (f - f01)
    double muffling;              // the overtones' extra damping, a factor
    double portQ;
};

// One place for the mics.
struct Mix {
    double batter, resonant, port, click;
    double lowPassHz;  // 0 = none
    double bellHz, bellQ, bellDb;
};

// The Modes above the Drum data's, as noise in bands around 1.4, 2.8 and 5.6 kHz.
struct UpperModes {
    double level = 0.0;       // of the lowest band after a full Strike; 0 = none
    double perOctaveDb = 0.0;
    double decay = 30.0;      // 1/s, the lowest band's
    double decayOctaves = 0.0;  // how much faster each next one falls: by 2 to this
    double power = 1.8;         // of the Strike strength: hard Strikes are brighter
    bool steep = false;         // each band twice through its filter
};

struct Preset {
    const char* name;
    const shells::ShellData& (*data)();
    std::array<Skin, 3> skins;     // open, coated (the prototype's, and the default), pillow
    std::array<Mix, 5> mixes;      // at 0, 1/4, 1/2 (the prototype's), 3/4 and 1 of the mic blend
    // The cavity and the shell.
    double batterOffsetHz, resonantOffsetHz, cavityRate;  // rate: 1/s
    double transitSeconds;         // the pressure's way from head to head
    double portHz;                 // 0 = no port
    // The heads.
    double resonantDecay, resonantFirstDecay;  // factors on the skin's
    double firstPairDecay;         // the (1,1) Modes', without muffling
    double firstPairLevel, otherLevel, otherLevelSlope;  // at the mic, against the (0,1) Mode's 1.15
    double diveCents, diveScale, diveCap, diveSeconds;
    // The Strike.
    double forceHz, forceFloorHz, forceUnit, firstBoost;  // a negative unit: away from the mic
    double cutLoHz, cutSpanHz, cutPower, cutSoft, cutHard;  // the pulse's low-pass
    double airFirst, airRound, airFirstPair, airOther, airCut, airBlast;
    double rimshotHead, rimshotAir, rimshotRadius;
    double hoopTune;               // the hoop's size against the snare's; 0 = the Drum has none in play
    double hoopLevel;              // of a full cross-stick at the output
    double rimshotHoop;            // a rimshot's against it
    // The default sound.
    int beater;
    double position, angle, wires;
    double outputGain;             // a full-velocity Strike peaks at -6 dBFS
    // Shells v2; the kick has none of it.
    double overtoneTilt = 0.0;     // a Mode's level goes with its frequency over the (0,1) Mode's to this power
    double offCenter = 0.0;        // how far a stick aimed at the center lands from it
    double uneven = 0.0;           // how far the lugs pull a pair apart, on a Drum without the slider
    bool headTuning = false;       // has the Bottom Head and Tuning Evenness modifiers, in the place of the wires'
    double clickLevel = 1.0;
    UpperModes upper = {};
    double rimshotFirst = 1.0;     // how much of the batter's (0,1) Modes a rimshot sounds
    double crossStick = 1.0;       // all of a cross-stick, against its level as fitted
    // The snare's third round. A Strike's strength at velocity v is v^touchPower, less touchDb + touchBendDb v for each unit
    // short of full; the click grows with clickPower of it.
    double touchPower = 1.0, touchDb = 0.0, touchBendDb = 0.0;
    double clickPower = 1.0;
    double rimshotClick = 1.371, rimshotUpper = 1.0;  // a rimshot's crack and upper Modes, against a Strike's as hard
    double rimshotPower = 1.0, rimshotTop = 1.0;  // a rimshot is played as hard as a Strike at rimshotTop v^rimshotPower
    // The stick's crack: one short pulse, crackSeconds after it touches the head, through three bands. The recorded one is
    // the same waveform in every Strike, soft or hard, wires on or off; what follows it is noise, and `upper` has that.
    // No gains: every beater has the plain click.
    std::array<double, 3> whip = {}, whipHz = {1850.0, 4400.0, 8800.0};
    double crackSeconds = 1.25e-3;
    double contactSeconds = 1.05e-3, contactPower = 0.22;  // how long that stick is on the head; a harder one, shorter
    // Before that, the stick presses for pressSeconds: a mic hears a flat push of this level, against the note's first swing,
    // and then the crack and all of the head's Modes at once. Measured (snare-v4), whatever the cause.
    double press = 0.0, pressSeconds = 0.0;
    double lowCutHz = 0.0;            // the mic hears less below; 0 = none
    double dive = 0.5;                // the Pitch Dive modifier's default
    SnareWires::Law snareWires = {.hiss = {0.2282, 0.3715, 0.1415}, .hissDecay = 65, .aloftSeconds = 0.01079, .aloftPower = 0.1365,
                                  .landing = 1500, .throwPower = 1.018, .hissPower = 0.8226, .knockPower = 0.9605};
};

constexpr double kKickBell = 340.0;

constexpr Preset kKick{
    .name = "kick",
    .data = &shells::kick,
    .skins = {{{66.0, 70.0, 4.2, 0.016, 1.0, 4.4}, {56.0, 63.0, 7.8, 0.032, 2.6, 3.0}, {52.0, 60.0, 13.5, 0.055, 4.5, 2.0}}},
    // Kick Lab's mic positions: inside by the beater; (between); inside and port together; at the port; outside.
    .mixes = {{{0.92, 0.10, 0.42, 1.65, 14000.0, kKickBell, 1.1, -5.5},
               {0.86, 0.29, 0.76, 1.475, 13250.0, kKickBell, 1.1, -5.0},
               {0.80, 0.48, 1.10, 1.30, 12500.0, kKickBell, 1.1, -4.5},
               {0.65, 0.35, 1.35, 0.95, 9500.0, kKickBell, 1.1, -4.0},
               {0.35, 0.95, 0.95, 0.14, 1600.0, kKickBell, 1.1, -2.0}}},
    .batterOffsetHz = -1.8, .resonantOffsetHz = 3.9, .cavityRate = 67.2,
    .transitSeconds = 1.35e-3, .portHz = 47.0,
    .resonantDecay = 1.45,
    // The prototype's is 1.65, which rings 10% longer here than there; 2.2 matches its ring on the coated head.
    .resonantFirstDecay = 2.2, .firstPairDecay = 0.85,
    .firstPairLevel = 0.58, .otherLevel = 0.38, .otherLevelSlope = 0.22,
    .diveCents = 115.0, .diveScale = 0.95, .diveCap = 2.6, .diveSeconds = 1.38e-3,
    .forceHz = 220.0, .forceFloorHz = 50.0, .forceUnit = 2.0, .firstBoost = 2.2,
    .cutLoHz = 220.0, .cutSpanHz = 3800.0, .cutPower = 2.0, .cutSoft = 0.6, .cutHard = 0.5,
    .airFirst = 1.05, .airRound = 0.42, .airFirstPair = 0.30, .airOther = 0.10, .airCut = 0.8, .airBlast = 1.25,
    .rimshotHead = 1.0, .rimshotAir = 1.0, .rimshotRadius = 0.0,
    .hoopTune = 0.0, .hoopLevel = 0.0, .rimshotHoop = 0.0,
    .beater = 1, .position = 0.05, .angle = 0.0, .wires = 0.0,
    .outputGain = 0.0423};

constexpr Preset tom(const char* name, const shells::ShellData& (*data)(), const std::array<Skin, 3>& skins, double split,
                     double transit, double cents, double hoopTune, double outputGain)
{
    return {
        .name = name,
        .data = data,
        .skins = skins,
        .mixes = {{{1.00, 0.10, 0.0, 1.00, 18000.0, kKickBell, 1.1, 0.0},
                   {0.93, 0.27, 0.0, 0.93, 18000.0, kKickBell, 1.1, 0.0},
                   {0.85, 0.45, 0.0, 0.85, 18000.0, kKickBell, 1.1, 0.0},
                   {0.65, 0.80, 0.0, 0.50, 12000.0, kKickBell, 1.1, 0.0},
                   {0.40, 1.20, 0.0, 0.20, 7000.0, kKickBell, 1.1, 0.0}}},
        .batterOffsetHz = -0.30 * split, .resonantOffsetHz = 0.65 * split, .cavityRate = 134.4,
        .transitSeconds = transit, .portHz = 0.0,
        .resonantDecay = 1.12, .resonantFirstDecay = 1.35, .firstPairDecay = 0.85,
        .firstPairLevel = 0.6415, .otherLevel = 0.5041, .otherLevelSlope = 0.22,
        .diveCents = cents, .diveScale = 0.95, .diveCap = 2.6, .diveSeconds = 1.38e-3,
        .forceHz = 220.0, .forceFloorHz = 50.0, .forceUnit = 2.0, .firstBoost = 1.65,
        .cutLoHz = 600.0, .cutSpanHz = 3400.0, .cutPower = 2.0, .cutSoft = 0.6, .cutHard = 0.5,
        .airFirst = 1.05, .airRound = 0.42, .airFirstPair = 0.30, .airOther = 0.0937, .airCut = 0.8, .airBlast = 1.0,
        .rimshotHead = 1.45, .rimshotAir = 1.45, .rimshotRadius = 0.65,
        .hoopTune = hoopTune, .hoopLevel = 0.35, .rimshotHoop = 0.25,
        .beater = 0, .position = 0.05, .angle = 0.4, .wires = 0.0,
        .outputGain = outputGain,
        .overtoneTilt = 2.0, .offCenter = 0.383, .headTuning = true, .clickLevel = 1.6455,
        .upper = {.level = 2.5706, .perOctaveDb = -19.8738, .decay = 31.6921, .decayOctaves = 0.707}};
}

// A 12" high and a 16" floor tom, fitted together to the recorded ones (their dive is the recorded high tom's), and halfway
// between them a 14" mid tom, which has no recording: every number is the geometric mean of theirs. The hoops are the
// snare's, scaled by the diameters.
constexpr Preset kTomHigh =
    tom("tom_hi", &shells::tomHigh,
        {{{168.0, 176.0, 6.27, 0.00386, 1.0, 1.0}, {168.0, 176.0, 8.45, 0.00579, 1.35, 1.0}, {168.0, 176.0, 20.4, 0.0193, 3.6, 1.0}}},
        12.0, 0.70e-3, 24.1, 14.0 / 12.0, 0.1359);
constexpr Preset kTomMid =
    tom("tom_mid", &shells::tomMid,
        {{{132.2, 138.5, 4.77, 0.00344, 1.0, 1.0}, {132.2, 138.5, 6.35, 0.00517, 1.35, 1.0}, {132.2, 138.5, 16.6, 0.0174, 3.6, 1.0}}},
        10.4, 0.90e-3, 26.5, 1.0, 0.1030);
constexpr Preset kTomFloor =
    tom("tom_floor", &shells::tomFloor,
        {{{104.0, 109.0, 3.54, 0.00309, 1.0, 1.0}, {104.0, 109.0, 4.77, 0.00463, 1.35, 1.0}, {104.0, 109.0, 13.6, 0.0154, 3.6, 1.0}}},
        9.0, 1.15e-3, 29.1, 14.0 / 16.0, 0.0544);

// Fitted to the recorded drum at its real levels: 11 center layers of 36 with the wires on, 6 without, and 6 of 12 rimshots
// (.scratch/drum-kit/prototypes/snare-v4/). The other layers, and the off-center ones, were kept out of the fit.
constexpr Preset kSnare{
    .name = "snare",
    .data = &shells::snare,
    .skins = {{{229.2, 275.0, 13.07, 0.00477, 1.0, 1.0}, {229.2, 275.0, 18.73, 0.0070, 1.0, 1.0}, {229.2, 275.0, 38.3, 0.0191, 2.8, 1.0}}},
    .mixes = {{{1.15, 0.05, 0.0, 1.0, 0.0, 3400.0, 0.9, 3.0},
               {1.10, 0.15, 0.0, 1.0, 0.0, 3400.0, 0.9, 3.0},
               {1.05, 0.26, 0.0, 1.0, 0.0, 3400.0, 0.9, 3.0},
               {0.80, 0.60, 0.0, 0.7, 0.0, 3400.0, 0.9, 3.0},
               {0.45, 1.00, 0.0, 0.4, 0.0, 3400.0, 0.9, 3.0}}},
    .batterOffsetHz = -7.55, .resonantOffsetHz = 10.0, .cavityRate = 134.4,
    .transitSeconds = 0.41e-3, .portHz = 0.0,
    .resonantDecay = 0.7137, .resonantFirstDecay = 1.35, .firstPairDecay = 0.82,
    .firstPairLevel = 0.6563, .otherLevel = 0.5586, .otherLevelSlope = 0.16,
    .diveCents = 32.0, .diveScale = 1.1, .diveCap = 2.5, .diveSeconds = 1.03e-3,
    .forceHz = 215.0, .forceFloorHz = 60.0, .forceUnit = 2.4, .firstBoost = 1.638,
    .cutLoHz = 664.0, .cutSpanHz = 3764.0, .cutPower = 1.8, .cutSoft = 29.96, .cutHard = 1.019,
    .airFirst = 1.1, .airRound = 0.45, .airFirstPair = 0.22, .airOther = 0.01, .airCut = 0.85, .airBlast = 1.0895,
    .rimshotHead = 4.543, .rimshotAir = 2.96, .rimshotRadius = 0.3527,
    .hoopTune = 1.0, .hoopLevel = 0.617, .rimshotHoop = 1.744,
    .beater = 0, .position = 0.05, .angle = 0.6, .wires = 0.75,
    .outputGain = 0.08606,
    .overtoneTilt = 2.0, .offCenter = 0.141, .clickLevel = 1.035,
    .upper = {.level = 1.188, .perOctaveDb = -3.785, .decay = 16.05, .decayOctaves = 2.098, .power = 1.063, .steep = true},
    .rimshotFirst = 0.2206, .crossStick = 0.4217, .rimshotClick = 0.3146, .rimshotUpper = 2.257,
    .touchPower = 1.172, .touchDb = 1.527, .touchBendDb = 14.86, .clickPower = 2.6, .rimshotPower = 0.7778, .rimshotTop = 0.5,
    .whip = {6.208, -2.387, 1.064}, .whipHz = {1352, 5354, 8433}, .crackSeconds = 0.001197,
    .contactSeconds = 0.001467, .contactPower = 0.1293, .press = 1.799, .pressSeconds = 0.001135, .lowCutHz = 114, .dive = 0.15};

const Preset& presetFor(ShellKind kind)
{
    switch (kind) {
    case ShellKind::Kick: return kKick;
    case ShellKind::Snare: return kSnare;
    case ShellKind::TomHigh: return kTomHigh;
    case ShellKind::TomMid: return kTomMid;
    case ShellKind::TomFloor: return kTomFloor;
    }
    return kSnare;
}

// ---- What strikes them ------------------------------------------------------------------------------------------------

// The contact and its click. A contact's length is its whole width at strength 1; Hertz's law shortens a harder one.
struct Beater {
    double hardness;  // 0 .. 1
    double seconds;
    double click1Hz, click2Hz, clickQ1, clickQ2;
};
enum BeaterIndex { kStick, kFelt, kWood, kPlastic, kWool, kMallet, kBeaterCount };
constexpr const char* kBeaterNames[kBeaterCount] = {"Stick", "Felt", "Wood", "Plastic", "Wool", "Mallet"};
constexpr Beater kBeaters[kBeaterCount] = {{0.78, 2.1e-3, 2800.0, 6500.0, 1.2, 1.6},
                                           {0.48, 4.2e-3, 1400.0, 3100.0, 1.3, 1.8},
                                           {0.82, 2.3e-3, 2800.0, 4900.0, 1.3, 1.8},
                                           {0.98, 1.4e-3, 4200.0, 6800.0, 1.3, 1.8},
                                           {0.12, 7.5e-3, 350.0, 750.0, 1.3, 1.8},
                                           {0.30, 5.6e-3, 700.0, 1700.0, 1.3, 1.8}};
constexpr Beater kRimshotStick{0.95, 1.5e-3, 2100.0, 5400.0, 1.2, 1.6};
// The snare's stick (v3) has a contact of its own: a steep front, and a three-band crack.
constexpr double kWhipRimshotSeconds = 0.62, kWhipRimshotHardness = 1.10;  // times the stick's own contact
constexpr double kWhipQ[3] = {2.4, 2.6, 1.3};
constexpr double kPressEdge = 6.0;  // the push comes and goes in a sixth of its time
constexpr double kCrackWidth = 0.125e-3, kCrackLasts = 12e-3;  // s: its pulse, and until its bands have rung out

// A cross-stick: the stick lies on the head under the palm and its shoulder falls on the hoop. Its sound is the recorded
// hoop Modes; the palm keeps the head out of it.
constexpr double kPalmRate = 105.0;       // 1/s on the batter head, a quarter of it on the other
constexpr double kCrossStickHead = 0.10, kCrossStickAir = 0.12;
constexpr double kCrossStickClick = 0.12;

// ---- Filters ----------------------------------------------------------------------------------------------------------

// The other shapes of the "Audio EQ Cookbook" (see Excitation.h, whose Biquad has the low- and the high-pass).
double cookbookAngle(double hz, double sampleRate) { return kTwoPi * std::clamp(hz, 20.0, 0.45 * sampleRate) / sampleRate; }

Biquad bandPass(double hz, double q, double sampleRate)  // 0 dB at its peak
{
    const double w = cookbookAngle(hz, sampleRate), alpha = std::sin(w) / (2.0 * q), a0 = 1.0 + alpha;
    return {.b0 = alpha / a0, .b1 = 0.0, .b2 = -alpha / a0, .a1 = -2.0 * std::cos(w) / a0, .a2 = (1.0 - alpha) / a0};
}

Biquad bell(double hz, double q, double gainDb, double sampleRate)
{
    const double w = cookbookAngle(hz, sampleRate), alpha = std::sin(w) / (2.0 * q);
    const double a = std::pow(10.0, gainDb / 40.0), a0 = 1.0 + alpha / a;
    return {.b0 = (1.0 + alpha * a) / a0, .b1 = -2.0 * std::cos(w) / a0, .b2 = (1.0 - alpha * a) / a0,
            .a1 = -2.0 * std::cos(w) / a0, .a2 = (1.0 - alpha / a) / a0};
}

// New coefficients, the running state kept.
void retune(Biquad& filter, Biquad design)
{
    design.z1 = filter.z1;
    design.z2 = filter.z2;
    filter = design;
}

void scaleState(Biquad& filter, double gain)
{
    filter.z1 *= gain;
    filter.z2 *= gain;
}

// Uniform in [-1, 1), from ModalBank's generator.
struct Noise {
    std::uint32_t state = 1;
    double next()
    {
        state = state * ModalBank::kLcgMul + ModalBank::kLcgAdd;
        return double(std::int32_t(state ^ (state >> 16))) / 2147483648.0;
    }
};

double logMix(double a, double b, double t) { return a * std::pow(b / a, t); }

// ---- The Model -------------------------------------------------------------------------------------------------------

enum ModIndex { kBeaterMod, kMufflingMod, kPositionMod, kDiveMod, kBlendMod, kWiresMod, kTensionMod, kCrackMod,
                kBottomHeadMod = kWiresMod, kEvennessMod = kTensionMod };  // a Drum with headTuning

std::array<ParamSpec, kMaxModelMods> makeSpecs(const Preset& preset)
{
    const bool kick = preset.portHz > 0.0;
    std::array<ParamSpec, kMaxModelMods> specs{};
    specs[kBeaterMod] = withDefault({.id = "beater", .displayName = "Beater", .kind = ParamKind::Choice,
                                     .tooltip = "What strikes the Drum: how long it touches the head, and its click",
                                     .choices = kBeaterNames, .choiceCount = kBeaterCount},
                                    float(preset.beater));
    specs[kMufflingMod] = withDefault({.id = "muffling", .displayName = "Head / Muffling",
                                       .tooltip = "0 an open single-ply head, 0.5 a coated one, 1 a pillow or tape on it"},
                                      0.5f);
    specs[kPositionMod] = withDefault({.id = "position", .displayName = "Strike Position",
                                       .tooltip = "0 center, 1 edge. A Strike that says where it lands overrides it"},
                                      float(preset.position));
    specs[kDiveMod] = withDefault({.id = "pitch_dive", .displayName = "Pitch Dive",
                                   .tooltip = preset.dive == 0.5
                                                  ? "How far a hard Strike raises the pitch before it falls back: 0 not at all, 1 twice the default"
                                                  : "How far a hard Strike raises the pitch before it falls back: 0 not at all. The recorded "
                                                    "drum's hardly moves"},
                                  float(preset.dive));
    specs[kBlendMod] =
        kick ? withDefault({.id = "mic_blend", .displayName = "Port / Mic Blend",
                            .tooltip = "0 inside by the beater, 0.5 inside and port mics, 0.75 at the port, 1 outside"},
                           0.5f)
             : withDefault({.id = "resonant_body", .displayName = "Resonant Body",
                            .tooltip = "0 the mic over the batter head, 1 the mic under the resonant head"},
                           0.5f);
    if (preset.headTuning) {
        specs[kBottomHeadMod] = withDefault({.id = "bottom_head", .displayName = "Bottom Head", .unit = "st",
                                             .minValue = -6.0f, .maxValue = 6.0f,
                                             .tooltip = "The bottom head's tuning against the top one's; 0 as recorded. Lower, a second, "
                                                        "deeper note beats with the first; higher changes little"},
                                            0.0f);
        specs[kEvennessMod] = withDefault({.id = "evenness", .displayName = "Tuning Evenness",
                                           .tooltip = "1 every lug alike: a clear note. Lower, the head is out of tune with "
                                                      "itself, and growls"},
                                          0.5f);
    } else {
        specs[kWiresMod] = withDefault({.id = "snare_wires", .displayName = "Snare Wires",
                                        .tooltip = "The level of the snare wires; 0 takes them off the head"},
                                       float(preset.wires));
        specs[kTensionMod] = withDefault({.id = "wire_tension", .displayName = "Wire Tension",
                                          .tooltip = "0 loose and buzzing, 1 tight and crisp. Silent while Snare Wires is 0"},
                                         0.5f);
    }
    specs[kCrackMod] = withDefault({.id = "crack", .displayName = "Shell / Rim Crack",
                                    .tooltip = "The click of the attack, the bite of a loud head and the hoop's knock"},
                                   0.5f);
    return specs;
}

class UnifiedShellModel final : public DrumModel, public SympatheticInput {
public:
    explicit UnifiedShellModel(const Preset& preset) : preset_(preset), specs_(makeSpecs(preset)) {}

    std::span<const ParamSpec> paramSpecs() const override { return specs_; }
    double lastGpuTimeSeconds() const override { return 0.0; }
    bool isIdle() const override { return asleep_ && !lastStep_; }
    void setSympatheticInput(const float* mono) noexcept override { sympathetic_ = mono; }

    void prepare(double sampleRate, int maxBlockSize) override;
    void reset() override;
    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override;

private:
    // Where the bank's Modes come from: a head's Modes but for the (0,1), which the cavity ties to the other head's.
    struct Head {
        std::span<const HeadMode> modes;  // modes[0] is the (0,1)
        ModeRange range;                  // modes[1] on
        std::vector<ModeDef> defs;
        std::vector<double> level;        // of every Mode at the mic
        std::vector<double> force;        // of the Strike on every Mode
        std::vector<float> gain;          // the same for the bank, the range's Modes only
        double firstHz = 1.0, firstDecay = 1.0;
    };
    // The two (0,1) Modes' normal Modes. share[h][a]: how much of normal Mode a is in head h, for forces and mics alike.
    struct Cavity {
        double share[2][2] = {{1.0, 0.0}, {0.0, 1.0}};
        double weight[2][2] = {{1.0, 0.0}, {0.0, 1.0}};  // head h's part of Mode a's energy
    };
    struct Contact {
        bool on = false, whip = false;
        double elapsed = 0.0, length = 1.0;  // samples
        double air = 0.0;                    // the pressure sent to the other head
        double click = 0.0, thump = 0.0;
        double gain[3] = {};
        double crackLeft = 0.0;  // samples of the crack yet to come. Without one, the click follows the contact
    };
    using Signal = std::array<float, kControl>;

    std::size_t coreSlot(std::size_t n) const { return core_.begin + n * ModalBank::kSimdStride; }
    double value(const ModelParams& params, int mod) const { return double(specs_[std::size_t(mod)].fromNorm(params.mods[std::size_t(mod)])); }
    void apply(const ModelParams& params);
    void placeHeads(double muffling);
    void placeUpperModes(double muffling, double decay);
    void placeMix(double blend);
    void applyDamping();
    void strike(const ModelEvent& event);
    void handle(const ModelEvent& event);
    void controlStep();
    void fallAsleep();
    void renderSpan(float* out, int len);
    double shapeAt(std::size_t table, double radius) const;

    const Preset& preset_;
    const std::array<ParamSpec, kMaxModelMods> specs_;
    double sampleRate_ = 1.0;

    // ---- The bank: [normal Modes and port | batter | resonant | hoop | wires] ----
    ModalBank bank_;
    ModeRange low_, port_, core_, hoop_;
    Head batter_, resonant_;
    Cavity cavity_;
    std::vector<float> coreFromBatter_, coreFromAir_, coreToBatter_, coreToResonant_;
    std::vector<float> hoopR_, hoopI_, hoopTilt_, resonantFromWires_;
    std::vector<float> resonantFromKit_, coreFromKit_;
    double hoopLevel_ = 1.0;

    // Each batter Mode's J_m(root r) at kRadii radii.
    static constexpr std::size_t kRadii = 65;
    std::vector<float> shapes_;

    // ---- Control ----
    int control_ = 0;  // samples into the control step
    bool asleep_ = true;
    bool lastStep_ = false;  // it has fallen asleep, and the control step isn't over yet
    int silentSteps_ = 0;
    double muffling_ = -1.0, blend_ = -1.0, tension_ = -1.0, wired_ = 0.0, bottomHead_ = 0.0, uneven_ = 0.0, decay_ = -1.0;
    double position_ = 0.0, dive_ = 0.0, crack_ = 1.0;
    int beater_ = 0;
    double palm_ = 0.0;
    double energy_ = 0.0, energyShare_ = 1.0, bent_ = 1.0;
    enum GainIndex { kBatterGain, kResonantGain, kPortGain, kClickGain, kWiresGain, kGains };
    std::array<double, kGains> target_{}, gain_{}, slope_{};
    double glide_ = 1.0;

    // ---- Signals ----
    Contact contact_;
    cymbal::ChokeRamp choke_;
    bool choking_ = false;
    double choked_ = 1.0;  // the Choke's factor on what isn't a Mode
    std::vector<float> transit_;
    std::size_t transitAt_ = 0;
    int airborne_ = 0;     // samples until the delay line is empty
    Noise draws_;
    std::array<Biquad, 3> click_{}, upperBands_{}, upperSkirts_{};
    std::array<double, 3> upperTo_{}, upperNow_{}, upperFall_{};  // each band's envelope: it follows a falling target
    double upperRise_ = 1.0;
    bool upperOn_ = false;
    Noise upperNoise_;
    Biquad micHighPass_{}, micLowPass_{}, micBell_{}, kitHighPass_{};
    bool micLowPassOn_ = false;
    SnareWires snares_;
    double kitPower_ = 0.0;  // the kit's sound over the control step, squared and added up
    bool wiresOn_ = false, hoopOn_ = false;
    double whiteGain_ = 1.0, perSample_ = 1.0;
    const float* sympathetic_ = nullptr;
};

// ---- Building --------------------------------------------------------------------------------------------------------

constexpr double kFirstLevel = 1.15;
constexpr double kSnareLoss = 8.5;       // 1/s: what the wires take out of the resonant head
constexpr double kAwakeFrom = 1e-6;      // sympathetic sound under this doesn't wake the Drum
constexpr double kUpperHz = 1400.0;      // the lowest of the upper Modes' bands; the others an octave apart
constexpr double kKitPush = 1.3;         // the kit's sound on the wires themselves, as energy
constexpr double kKitThrowsHz = 170.0;   // but it takes acceleration to throw them: less below. A kick then sets them off as recorded
constexpr double kKitRate = 400.0;       // 1/s: how fast full-scale sound from the kit builds up the resonant (0,1) Mode

void UnifiedShellModel::prepare(double sampleRate, int)
{
    sampleRate_ = sampleRate;
    const shells::ShellData& data = preset_.data();
    const auto initHead = [](Head& head, std::span<const HeadMode> modes) {
        head = {.modes = modes};
        head.defs.assign(modes.size() - 1, {});
        head.level.assign(modes.size(), 1.0);
        head.force.assign(modes.size(), 0.0);
    };
    initHead(batter_, data.batter);
    initHead(resonant_, data.resonant);

    bank_.prepare({.sampleRate = sampleRate});
    // One Mode to a stride: each bends its pitch by its own share.
    const std::array<ModeDef, 1> one{};
    low_ = bank_.addModes(one);
    bank_.addModes(one);
    port_ = bank_.addModes(one);
    core_ = {low_.begin, port_.end};
    batter_.range = bank_.addModes(batter_.defs);
    resonant_.range = bank_.addModes(resonant_.defs);

    const auto table = shells::snareHoop();
    std::vector<ModeDef> defs;
    double power = 0.0;
    if (preset_.hoopTune > 0.0)
        for (const shells::TableMode& m : table) {
            defs.push_back({m.freqHz * preset_.hoopTune, m.decayPerSecond * preset_.hoopTune});
            power += m.level * m.level;
        }
    hoop_ = bank_.addModes(defs);
    hoopLevel_ = power > 0.0 ? 1.0 / std::sqrt(power) : 0.0;

    for (auto* a : {&batter_.gain, &resonant_.gain, &coreFromBatter_, &coreFromAir_, &coreToBatter_, &coreToResonant_,
                    &hoopR_, &hoopI_, &hoopTilt_, &resonantFromWires_, &resonantFromKit_, &coreFromKit_})
        *a = bank_.modeArray();
    for (std::size_t i = 0; i < hoop_.size() && i < table.size() && preset_.hoopTune > 0.0; ++i) {
        hoopR_[hoop_.begin + i] = float(hoopLevel_ * table[i].level * std::cos(table[i].phaseRad));
        hoopI_[hoop_.begin + i] = float(hoopLevel_ * table[i].level * std::sin(table[i].phaseRad));
    }

    shapes_.resize(batter_.modes.size() * kRadii);
    for (std::size_t i = 0; i < batter_.modes.size(); ++i)
        for (std::size_t r = 0; r < kRadii; ++r)
            shapes_[i * kRadii + r] =
                float(::jn(batter_.modes[i].m, batter_.modes[i].root * double(r) / double(kRadii - 1)));

    choke_.prepare(sampleRate);
    transit_.assign(std::size_t(std::max(1L, std::lround(preset_.transitSeconds * sampleRate))), 0.0f);
    kitHighPass_ = Biquad::highPass(kKitThrowsHz, sampleRate);
    if (preset_.lowCutHz > 0.0)
        micHighPass_ = Biquad::highPass(preset_.lowCutHz, sampleRate);

    for (std::size_t b = 0; b < 3; ++b)
        upperBands_[b] = upperSkirts_[b] = bandPass(kUpperHz * std::exp2(double(b)), 1.0, sampleRate);

    perSample_ = 1.0 / (sampleRate * kNoiseSeconds);
    whiteGain_ = std::sqrt(1.0 / perSample_);
    snares_.prepare(sampleRate, kControl, preset_.snareWires, whiteGain_,
                    {bandPass(1700.0, 0.7, sampleRate), bandPass(3800.0, 0.7, sampleRate), bandPass(8000.0, 0.7, sampleRate)},
                    Biquad::highPass(900.0, sampleRate), Biquad::lowPass(std::min(11189.0, 0.45 * sampleRate), sampleRate));
    const auto perSampleRate = [sampleRate](double seconds) { return 1.0 - std::exp(-1.0 / (seconds * sampleRate)); };
    upperRise_ = perSampleRate(0.4e-3);
    energyShare_ = 1.0 - std::exp(-double(kControl) / (preset_.diveSeconds * sampleRate));
    glide_ = 1.0 - std::exp(-double(kControl) / (5e-3 * sampleRate));

    muffling_ = blend_ = tension_ = decay_ = -1.0;
    reset();
}

void UnifiedShellModel::reset()
{
    control_ = 0;
    sympathetic_ = nullptr;
    draws_ = {0x51501337u};
    upperNoise_ = {0x2545f491u};
    contact_ = {};
    choke_.reset();
    choking_ = false;
    snares_.reset();
    kitPower_ = 0.0;
    fallAsleep();
}

// Everything that rings, to nothing. The generators run on.
void UnifiedShellModel::fallAsleep()
{
    bank_.reset();
    bent_ = 1.0;
    energy_ = 0.0;
    std::fill(transit_.begin(), transit_.end(), 0.0f);
    transitAt_ = 0;
    airborne_ = 0;
    choked_ = 1.0;
    choke_.end();
    choking_ = false;
    palm_ = 0.0;
    for (Biquad* filter : {&click_[0], &click_[1], &click_[2], &micHighPass_, &micLowPass_, &micBell_, &kitHighPass_, &upperBands_[0], &upperBands_[1],
                           &upperBands_[2], &upperSkirts_[0], &upperSkirts_[1], &upperSkirts_[2]})
        scaleState(*filter, 0.0);
    upperTo_.fill(0.0);
    upperNow_.fill(0.0);
    upperOn_ = false;
    snares_.settle();
    hoopOn_ = false;
    silentSteps_ = 0;
    asleep_ = true;
    lastStep_ = false;
    applyDamping();
}

// ---- Settings -----------------------------------------------------------------------------------------------------------

void UnifiedShellModel::apply(const ModelParams& params)
{
    beater_ = int(value(params, kBeaterMod));
    position_ = value(params, kPositionMod);
    dive_ = 2.0 * value(params, kDiveMod) * preset_.diveCents;
    crack_ = 2.0 * value(params, kCrackMod);
    const double muffling = value(params, kMufflingMod);
    const double bottomHead = preset_.headTuning ? value(params, kBottomHeadMod) : 0.0;
    // Halfway the lugs are about as uneven as a drummer in a hurry leaves them, at 0 three times as much.
    const double uneven = preset_.headTuning ? 0.05 * std::pow(2.0 - 2.0 * value(params, kEvennessMod), 1.585) : preset_.uneven;
    const double wires = preset_.headTuning ? 0.0 : value(params, kWiresMod);
    const double wired = std::clamp(4.0 * wires, 0.0, 1.0);
    const bool moved = muffling != muffling_;
    if (moved || bottomHead != bottomHead_ || uneven != uneven_ || wired != wired_) {
        wired_ = wired;
        bottomHead_ = bottomHead;
        uneven_ = uneven;
        placeHeads(muffling);
        muffling_ = muffling;
    }
    const double tune = std::exp2(double(std::isfinite(params.tuneSemitones) ? params.tuneSemitones : 0.0f) / 12.0);
    const double decay = std::isfinite(params.decay) ? std::clamp(double(params.decay), 0.01, 100.0) : 1.0;
    const double tension = preset_.headTuning ? 0.5 : value(params, kTensionMod);
    if (tension != tension_ || decay != decay_)
        snares_.setRing(decay * std::exp2(1.0 - 2.0 * tension));
    tension_ = tension;
    if (moved || decay != decay_) {
        placeUpperModes(muffling, decay);
        decay_ = decay;
    }
    // The wires aren't tuned with the heads.
    const ModeRange struck{core_.begin, hoop_.end};
    bank_.setTuning(struck, tune);
    bank_.setDecayScale(struck, decay);
    const double blend = value(params, kBlendMod);
    if (blend != blend_) {
        placeMix(blend);
        blend_ = blend;
    }
    target_[kWiresGain] = wires / 0.75;
    if (asleep_) {  // nothing to glide
        gain_ = target_;
        slope_.fill(0.0);
        wiresOn_ = wires > 0.0;
    }
}

// The heads' Modes at this muffling.
void UnifiedShellModel::placeHeads(double muffling)
{
    const std::size_t half = muffling < 0.5 ? 0 : 1;
    const Skin &a = preset_.skins[half], &b = preset_.skins[half + 1];
    const double t = 2.0 * muffling - double(half);
    const double decay = logMix(a.decay, b.decay, t), perHz = logMix(a.decayPerHz, b.decayPerHz, t);
    const double muffled = logMix(a.muffling, b.muffling, t);
    // Muffling reaches the first pair last: open, it rings longer than the rest.
    const double firstPair = 1.0 - (1.0 - preset_.firstPairDecay) * std::clamp((1.35 - muffled) / 0.35, 0.0, 1.0);

    const Skin& asRecorded = preset_.skins[1];
    const auto place = [&](Head& head, double hz, double offsetHz, double decays, double firstDecays) {
        for (std::size_t i = 0; i < head.modes.size(); ++i) {
            const HeadMode& m = head.modes[i];
            // Uneven lugs: the pair goes apart around where it was, each pair by its own share.
            const double apart = m.m > 0 ? 0.5 * uneven_ * (0.5 + m.angle / std::numbers::pi) : 0.0;
            const double f = hz * m.ratio * (m.second ? 1.0 + apart : 1.0 - apart);
            const bool pair = m.m == 1 && m.n == 1;
            double sigma = (decay + perHz * (f - hz)) * decays;
            if (m.decay > 0.0)  // as recorded; muffling changes it as much as the law
                sigma = m.decay * (decay + perHz * (f - hz)) / (asRecorded.decay + asRecorded.decayPerHz * (f - hz));
            if (i == 0) {
                head.firstHz = f + offsetHz;
                head.firstDecay = sigma * firstDecays;
                head.level[0] = kFirstLevel * m.level;
                continue;
            }
            sigma *= m.decay > 0.0 ? muffled / asRecorded.muffling : muffled * (pair ? firstPair : 1.0) * (m.second ? 1.04 : 1.0);
            head.defs[i - 1] = {f, sigma};
            head.level[i] = (pair ? preset_.firstPairLevel
                                  : preset_.otherLevel / (1.0 + preset_.otherLevelSlope * m.root / 2.4048)) *
                            (m.second ? 0.92 : 1.0) / std::sqrt(muffled) * std::lerp(m.level, m.levelWired, wired_);
        }
        bank_.setModes(head.range, head.defs);
    };
    place(batter_, logMix(a.batterHz, b.batterHz, t), preset_.batterOffsetHz, 1.0, 1.0);
    place(resonant_, logMix(a.resonantHz, b.resonantHz, t) * std::exp2(bottomHead_ / 12.0), preset_.resonantOffsetHz, preset_.resonantDecay,
          preset_.resonantFirstDecay);

    // The prototypes add k (z1 - z2) to one (0,1) Mode's Im z and take it from the other's, every sample. With
    // Re z_j = sqrt(w_j) q_j that is q'' = -K q, with K symmetric, so a rotation takes it apart.
    const double w1 = kTwoPi * batter_.firstHz, w2 = kTwoPi * resonant_.firstHz, k = preset_.cavityRate;
    const double k11 = w1 * (w1 + k), k22 = w2 * (w2 + k), k12 = -k * std::sqrt(w1 * w2);
    const double turn = 0.5 * std::atan2(2.0 * k12, k11 - k22);
    const double rotation[2][2] = {{-std::sin(turn), std::cos(turn)}, {std::cos(turn), std::sin(turn)}};  // [head][Mode]
    const double middle = 0.5 * (k11 + k22), reach = std::hypot(0.5 * (k11 - k22), k12);
    std::array<ModeDef, 2> normal;
    for (std::size_t n = 0; n < 2; ++n) {
        const double w = std::sqrt(n == 0 ? middle - reach : middle + reach);
        for (std::size_t h = 0; h < 2; ++h) {
            cavity_.share[h][n] = rotation[h][n] * std::sqrt((h == 0 ? w1 : w2) / w);
            cavity_.weight[h][n] = rotation[h][n] * rotation[h][n];
        }
        normal[n] = {w / kTwoPi, cavity_.weight[0][n] * batter_.firstDecay + cavity_.weight[1][n] * resonant_.firstDecay};
        const std::size_t at = coreSlot(n);
        bank_.setModes({at, at + ModalBank::kSimdStride}, {&normal[n], 1});
        coreToBatter_[at] = float(cavity_.share[0][n] * batter_.level[0]);
        coreToResonant_[at] = float(cavity_.share[1][n] * resonant_.level[0]);
    }
    const double portQ = logMix(a.portQ, b.portQ, t);
    const std::array<ModeDef, 1> port{{{preset_.portHz, std::numbers::pi * preset_.portHz / portQ}}};
    bank_.setModes(port_, port);
    applyDamping();

    for (std::size_t i = 1; i < resonant_.modes.size(); ++i)
        resonantFromWires_[resonant_.range.begin + i - 1] = float(resonant_.modes[i].wires / whiteGain_);
    for (std::size_t n = 0; n < 2; ++n)
        coreFromKit_[coreSlot(n)] = float(-kKitRate / sampleRate_ * cavity_.share[1][n]);
    for (std::size_t i = 1; i < std::min<std::size_t>(5, resonant_.modes.size()); ++i)
        resonantFromKit_[resonant_.range.begin + i - 1] =
            float(-kKitRate / sampleRate_ * 0.35 * resonant_.firstHz / resonant_.defs[i - 1].freqHz * resonant_.level[i]);
}

void UnifiedShellModel::placeUpperModes(double muffling, double decay)
{
    const std::size_t half = muffling < 0.5 ? 0 : 1;
    const double muffled = logMix(preset_.skins[half].muffling, preset_.skins[half + 1].muffling, 2.0 * muffling - double(half)) /
                           preset_.skins[1].muffling;
    for (std::size_t b = 0; b < upperFall_.size(); ++b)
        upperFall_[b] = std::exp(-preset_.upper.decay * std::exp2(preset_.upper.decayOctaves * double(b)) * muffled /
                                 (decay * sampleRate_));
}

void UnifiedShellModel::placeMix(double blend)
{
    const double at = 4.0 * blend;
    const std::size_t i = std::min<std::size_t>(3, std::size_t(at));
    const Mix &a = preset_.mixes[i], &b = preset_.mixes[i + 1];
    const double t = at - double(i);
    target_[kBatterGain] = std::lerp(a.batter, b.batter, t);
    target_[kResonantGain] = std::lerp(a.resonant, b.resonant, t);
    target_[kPortGain] = std::lerp(a.port, b.port, t);
    target_[kClickGain] = std::lerp(a.click, b.click, t);
    micLowPassOn_ = a.lowPassHz > 0.0;
    if (micLowPassOn_)
        retune(micLowPass_, Biquad::lowPass(std::min(logMix(a.lowPassHz, b.lowPassHz, t), 0.45 * sampleRate_), sampleRate_));
    retune(micBell_, bell(a.bellHz, a.bellQ, std::lerp(a.bellDb, b.bellDb, t), sampleRate_));
}

// The palm of a cross-stick on the batter head, and the wires on the other.
void UnifiedShellModel::applyDamping()
{
    const double onBatter = palm_, onResonant = 0.25 * onBatter + kSnareLoss * wired_;
    bank_.setDamping(batter_.range, float(onBatter));
    bank_.setDamping(resonant_.range, float(onResonant));
    for (std::size_t n = 0; n < 2; ++n) {
        const std::size_t at = coreSlot(n);
        bank_.setDamping({at, at + ModalBank::kSimdStride},
                         float(cavity_.weight[0][n] * onBatter + cavity_.weight[1][n] * onResonant));
    }
}

// ---- Events -------------------------------------------------------------------------------------------------------------

void UnifiedShellModel::handle(const ModelEvent& event)
{
    if (event.type == ModelEventType::Strike) {
        strike(event);
    } else if (event.type == ModelEventType::Choke) {
        choke_.start();
        choking_ = true;
    }
}

double UnifiedShellModel::shapeAt(std::size_t mode, double radius) const
{
    const double at = radius * double(kRadii - 1);
    const std::size_t r = std::min(kRadii - 2, std::size_t(at));
    const float* table = &shapes_[mode * kRadii + r];
    return std::lerp(double(table[0]), double(table[1]), at - double(r));
}

void UnifiedShellModel::strike(const ModelEvent& event)
{
    // The Choke ends here. What it has quietened and isn't a Mode stays as quiet as it is.
    if (choking_) {
        for (Biquad& filter : click_)
            scaleState(filter, choked_);
        snares_.scale(choked_);
        for (float& pressure : transit_)
            pressure *= float(choked_);
        for (std::size_t b = 0; b < upperBands_.size(); ++b) {
            scaleState(upperBands_[b], choked_);
            scaleState(upperSkirts_[b], choked_);
            upperTo_[b] *= choked_;
            upperNow_[b] *= choked_;
        }
        choked_ = 1.0;
        choke_.end();
        choking_ = false;
    }
    const double velocity = std::isfinite(event.velocity) ? std::clamp(double(event.velocity), 0.0, 1.0) : 0.0;
    if (velocity <= 0.0)
        return;
    asleep_ = false;
    silentSteps_ = 0;

    const bool hoop = preset_.hoopTune > 0.0;
    const bool rimshot = hoop && event.articulation == Articulation::Rimshot;
    const double touch = rimshot && preset_.rimshotPower != 1.0 ? preset_.rimshotTop * std::pow(velocity, preset_.rimshotPower) : velocity;
    const double amount = preset_.touchDb == 0.0
                              ? touch
                              : std::pow(touch, preset_.touchPower) *
                                    std::pow(10.0, (preset_.touchDb + preset_.touchBendDb * touch) * (touch - 1.0) / 20.0);
    const double strength = kStrengthAtFull * amount;
    const bool crossStick = hoop && event.articulation == Articulation::CrossStick;
    double radius = std::isfinite(event.strikeRadius) && event.strikeRadius > 0.0f ? double(event.strikeRadius) : position_;
    if (event.articulation == Articulation::Edge)
        radius = std::max(radius, kEdge);
    // From offCenter at the center to kOutermost at kOutermost.
    const double miss = preset_.offCenter / kOutermost;
    radius = std::hypot(radius * std::sqrt(1.0 - miss * miss), preset_.offCenter);
    if (rimshot)
        radius = preset_.rimshotRadius;
    if (crossStick)
        radius = kEdge;
    radius = std::clamp(radius, 0.0, kOutermost);
    const double angle = preset_.angle + 0.3 * draws_.next();  // no two Strikes land on the same spot

    const int beater = std::clamp(beater_, 0, int(kBeaterCount) - 1);
    const bool whip = preset_.pressSeconds > 0.0 && (beater == kStick || rimshot || crossStick);
    const Beater& on = rimshot ? kRimshotStick : (crossStick ? kBeaters[kStick] : kBeaters[beater]);
    const double hardness = whip && rimshot ? kWhipRimshotHardness : on.hardness;
    double seconds = whip ? (rimshot ? kWhipRimshotSeconds : 1.0) * preset_.contactSeconds : on.seconds;
    seconds = std::max(whip ? 0.15e-3 : 0.5e-3, seconds * std::pow(std::max(0.15, strength), whip ? -preset_.contactPower : -0.20));

    double headScale = 1.0;
    double airScale = 1.0;
    double clickScale = 1.0;
    if (rimshot) {
        headScale = preset_.rimshotHead;
        airScale = preset_.rimshotAir;
        clickScale = whip ? preset_.rimshotClick : 1.5;
    } else if (crossStick) {
        headScale = kCrossStickHead * preset_.crossStick;
        airScale = kCrossStickAir * preset_.crossStick;
        clickScale = kCrossStickClick * preset_.crossStick;
    }

    contact_ = {.on = true, .whip = whip, .length = seconds * sampleRate_};
    contact_.air = strength * airScale * preset_.airBlast;
    const double click = strength * clickScale * crack_;
    contact_.click = click * (whip ? 1.0 : whiteGain_) * preset_.clickLevel;
    if (whip) {
        contact_.click *= std::pow(amount, preset_.clickPower - 1.0);
        contact_.thump = -std::copysign(preset_.press, preset_.forceUnit) * headScale * strength * (rimshot ? 0.0 : 1.0);
        for (std::size_t b = 0; b < 3; ++b) {
            contact_.gain[b] = preset_.whip[b];
            retune(click_[b], bandPass(preset_.whipHz[b], kWhipQ[b], sampleRate_));
        }
        contact_.crackLeft = kCrackLasts * sampleRate_;
        contact_.elapsed = -preset_.pressSeconds * sampleRate_;
    } else {
        contact_.thump = 0.22 * (0.65 - 0.25 * hardness) * click;
        contact_.gain[0] = 0.45 + 0.85 * hardness;
        contact_.gain[1] = 1.35 * hardness * hardness;
        contact_.gain[2] = 0.0;
        retune(click_[0], bandPass(on.click1Hz, on.clickQ1, sampleRate_));
        retune(click_[1], bandPass(on.click2Hz, on.clickQ2, sampleRate_));
    }

    // ---- The upper Modes ----
    if (preset_.upper.level > 0.0 && !crossStick) {
        const double hit = headScale * kStrengthAtFull * std::pow(amount, preset_.upper.power) * (0.4 + 0.6 * crack_) * preset_.upper.level * (rimshot ? preset_.rimshotUpper : 1.0);
        for (std::size_t b = 0; b < upperTo_.size(); ++b)
            upperTo_[b] = std::hypot(upperTo_[b], hit * std::pow(10.0, preset_.upper.perOctaveDb * double(b) / 20.0));
        upperOn_ = true;
    }

    // ---- Its force on each Mode ----
    const double hard = preset_.portHz > 0.0 ? hardness * hardness : hardness;
    const double cut = (preset_.cutLoHz + preset_.cutSpanHz * hard) * (preset_.cutSoft + preset_.cutHard * strength);
    const double unit = headScale * strength * preset_.forceUnit / contact_.length;
    const auto rolledOff = [&](double hz, double cutHz) {
        const double x = hz / cutHz;
        const double tilt = preset_.overtoneTilt > 0.0 ? std::pow(std::max(1.0, hz / batter_.firstHz), preset_.overtoneTilt) : 1.0;
        return tilt * preset_.forceHz / std::max(preset_.forceFloorHz, hz) /
               std::sqrt(1.0 + (preset_.cutPower == 2.0 ? x * x : std::pow(x, preset_.cutPower)));
    };
    for (std::size_t i = 0; i < batter_.modes.size(); ++i) {
        const HeadMode& m = batter_.modes[i];
        const double hz = i == 0 ? batter_.firstHz : batter_.defs[i - 1].freqHz;
        const double turn = double(m.m) * (angle - m.angle);
        const double around = m.m == 0 ? 1.0 : m.second ? std::sin(turn) : std::cos(turn);
        batter_.force[i] = unit * (i == 0 ? preset_.firstBoost : 1.0) * (rimshot && m.m == 0 && m.n == 1 ? preset_.rimshotFirst : 1.0) *
                           shapeAt(i, radius) * around * rolledOff(hz, cut);
    }
    for (std::size_t i = 0; i < resonant_.modes.size(); ++i) {
        const HeadMode& m = resonant_.modes[i];
        const double hz = i == 0 ? resonant_.firstHz : resonant_.defs[i - 1].freqHz;
        double air = preset_.airOther;
        if (i == 0)
            air = preset_.airFirst;
        else if (m.m == 0)
            air = preset_.airRound;
        else if (m.m == 1 && m.n == 1)
            air = preset_.airFirstPair;
        resonant_.force[i] = unit * air * rolledOff(hz, cut * preset_.airCut);
    }
    // Fold per-mode mic levels into input force gains (negative Im z pushes Re z positive) so pickups are plain sums.
    const auto fillHeadGains = [](Head& head) {
        for (std::size_t i = 1; i < head.modes.size(); ++i)
            head.gain[head.range.begin + i - 1] = float(-head.force[i] * head.level[i]);
    };
    fillHeadGains(batter_);
    fillHeadGains(resonant_);
    for (std::size_t n = 0; n < 2; ++n) {
        const std::size_t at = coreSlot(n);
        coreFromBatter_[at] = float(-batter_.force[0] * cavity_.share[0][n]);
        coreFromAir_[at] = float(-resonant_.force[0] * cavity_.share[1][n]);
    }
    coreFromAir_[port_.begin] = float(-2.2 / contact_.length);

    const double palm = crossStick ? kPalmRate : 0.0;
    if (palm != palm_) {
        palm_ = palm;
        applyDamping();
    }

    // ---- The hoop ----
    if (rimshot || crossStick) {
        // Softer Strikes are duller; at full strength the table is the recording's.
        const double bright = 9000.0 * strength / kStrengthAtFull;
        for (std::size_t i = 0; i < hoop_.size(); ++i) {
            const double x = double(bank_.angles()[hoop_.begin + i]) * sampleRate_ / kTwoPi;
            const double full = 1.0 + (x / 9000.0) * (x / 9000.0);
            hoopTilt_[hoop_.begin + i] =
                float(std::sqrt(full / (1.0 + (x / bright) * (x / bright))) * (1.0 + 0.1 * draws_.next()));
        }
        const double level = strength * (rimshot ? preset_.rimshotHoop : preset_.crossStick) * (0.4 + 0.6 * crack_) * preset_.hoopLevel / preset_.outputGain;
        bank_.exciteModes(hoopR_, hoopI_, float(level), hoop_, hoopTilt_);
        hoopOn_ = true;
    }
}

// ---- Rendering ---------------------------------------------------------------------------------------------------------

void UnifiedShellModel::controlStep()
{
    // The dive: the energy of the batter head's lowest six Modes, smoothed, tightens both heads.
    const auto re = bank_.stateR();
    const auto im = bank_.stateI();
    double r = 0.0;
    double i = 0.0;
    for (std::size_t n = 0; n < 2; ++n) {
        const std::size_t at = coreSlot(n);
        r += cavity_.share[0][n] * double(re[at]);
        i += cavity_.share[0][n] * double(im[at]);
    }
    double energy = r * r + i * i;
    for (std::size_t m = 1; m < std::min<std::size_t>(6, batter_.modes.size()); ++m) {
        const std::size_t at = batter_.range.begin + m - 1;
        energy += (double(re[at]) * double(re[at]) + double(im[at]) * double(im[at])) /
                  std::max(1e-12, batter_.level[m] * batter_.level[m]);
    }
    energy_ += energyShare_ * (energy - energy_);
    const double bent = std::exp2(dive_ / 1200.0 * std::min(preset_.diveCap, energy_ * preset_.diveScale));
    if (std::fabs(bent - bent_) > 1e-7) {
        bent_ = bent;
        const double extra = bent - 1.0;
        const double resonantExtra = 0.35 * extra;
        for (std::size_t n = 0; n < 2; ++n) {
            const std::size_t at = coreSlot(n);
            bank_.setPitch({at, at + ModalBank::kSimdStride},
                           float(1.0 + cavity_.weight[0][n] * extra + cavity_.weight[1][n] * resonantExtra));
        }
        bank_.setPitch(port_, float(1.0 + 0.25 * extra));
        bank_.setPitch(batter_.range, float(bent));
        bank_.setPitch(resonant_.range, float(1.0 + resonantExtra));
    }

    for (std::size_t g = 0; g < kGains; ++g) {
        double next = gain_[g] + glide_ * (target_[g] - gain_[g]);
        if (std::fabs(next - target_[g]) < 1e-6)
            next = target_[g];
        slope_[g] = (next - gain_[g]) / double(kControl);
    }

    if (hoopOn_ && bank_.isSilent(hoop_))
        hoopOn_ = false;
    if (upperOn_ && std::max({upperTo_[0], upperTo_[1], upperTo_[2], upperNow_[0], upperNow_[1], upperNow_[2]}) < 1e-6) {
        upperOn_ = false;
        upperTo_.fill(0.0);
        upperNow_.fill(0.0);
        for (std::size_t b = 0; b < upperBands_.size(); ++b) {
            scaleState(upperBands_[b], 0.0);
            scaleState(upperSkirts_[b], 0.0);
        }
    }
    const bool wires = target_[kWiresGain] > 0.0 || gain_[kWiresGain] > 0.0;
    if (wires != wiresOn_) {
        wiresOn_ = wires;
        snares_.settle();
    }

    if (wiresOn_) {
        double shake = r * r + i * i + kKitPush * kitPower_ / double(kControl);
        for (std::size_t n = 0; n < 2; ++n) {
            const std::size_t at = coreSlot(n);
            shake += cavity_.weight[1][n] * (double(re[at]) * double(re[at]) + double(im[at]) * double(im[at]));
        }
        snares_.advance(shake);
    }
    kitPower_ = 0.0;

    // Asleep once nothing has moved for long enough that the filters have forgotten it too.
    const bool silent = !contact_.on && contact_.crackLeft <= 0.0 && !upperOn_ && airborne_ == 0 && (!wiresOn_ || snares_.still()) && bank_.isSilent();
    silentSteps_ = silent ? silentSteps_ + 1 : 0;
    if (double(silentSteps_ * kControl) > 0.02 * sampleRate_)
        fallAsleep();
}

// At most one control step's samples, with no event among them.
void UnifiedShellModel::renderSpan(float* out, int len)
{
    Signal push, blast, att, batterOut{}, resonantOut{}, portOut{}, hoopOut{}, clickOut{}, thumpOut{};
    std::array<double, kControl> quiet;
    const auto count = std::size_t(len);
    const bool struck = contact_.on;
    bool blown = false;
    const auto crack = [this](double in) {
        double sum = 0.0;
        for (std::size_t b = 0; b < 3; ++b)
            if (contact_.gain[b] != 0.0)
                sum += contact_.gain[b] * click_[b].process(in);
        return sum * contact_.click;
    };

    for (std::size_t n = 0; n < count; ++n) {
        double pulse = 0.0, click = 0.0, thump = 0.0;
        if (contact_.on) {
            const double u = contact_.elapsed / contact_.length;
            if (u < 0.0) {
                const double pressed = 1.0 + contact_.elapsed / (preset_.pressSeconds * sampleRate_);
                thump = contact_.thump * std::min({1.0, pressed * kPressEdge, (1.0 - pressed) * kPressEdge});
                contact_.elapsed += 1.0;
            } else if (u < 1.0) {
                if (contact_.whip) {
                    pulse = 3.1 * std::sqrt(u) * std::pow(1.0 - u, 1.8);
                } else {
                    const double s = std::sin(std::numbers::pi * u);
                    pulse = s * s;
                    thump = std::sin(kTwoPi * u);
                }
                if (!contact_.whip)
                    click = crack(draws_.next()) * pulse;
                thump *= contact_.thump;
                contact_.elapsed += 1.0;
            } else {
                contact_.on = false;
            }
        }
        if (contact_.crackLeft > 0.0) {
            const double u = (kCrackLasts - contact_.crackLeft / sampleRate_ - preset_.crackSeconds) / kCrackWidth;
            click = crack(std::fabs(u) < 0.5 ? 0.5 + 0.5 * std::cos(kTwoPi * u) : 0.0);
            contact_.crackLeft -= 1.0;
        }
        clickOut[n] = float(click);
        thumpOut[n] = float(thump);
        push[n] = float(pulse);
        blast[n] = transit_[transitAt_];
        blown = blown || blast[n] != 0.0f;
        transit_[transitAt_] = float(pulse * contact_.air);
        if (pulse != 0.0)
            airborne_ = int(transit_.size());
        else if (airborne_ > 0)
            --airborne_;
        transitAt_ = transitAt_ + 1 == transit_.size() ? 0 : transitAt_ + 1;
        att[n] = choke_.next();
        quiet[n] = choked_;
        choked_ *= double(att[n]);
    }

    Signal upperOut{};
    if (upperOn_)
        for (std::size_t n = 0; n < count; ++n) {
            double sum = 0.0;
            for (std::size_t b = 0; b < upperBands_.size(); ++b) {
                upperNow_[b] += upperRise_ * (upperTo_[b] - upperNow_[b]);
                upperTo_[b] *= upperFall_[b];
                const double band = upperBands_[b].process(upperNoise_.next());
                sum += upperNow_[b] * (preset_.upper.steep ? upperSkirts_[b].process(band) : band);
            }
            upperOut[n] = float(sum * whiteGain_);
        }

    Signal knocks{}, hiss{};
    if (wiresOn_)
        snares_.render(control_, len, quiet.data(), knocks.data(), hiss.data());

    const float* fade = choking_ ? att.data() : nullptr;
    const float* kit = sympathetic_;
    std::array<ModalBank::Input, 3> coreIn, resonantIn;
    std::size_t coreInputs = 0, resonantInputs = 0;
    if (struck)
        coreIn[coreInputs++] = {.gainI = coreFromBatter_, .signal = push.data()};
    if (blown) {
        coreIn[coreInputs++] = {.gainI = coreFromAir_, .signal = blast.data()};
        resonantIn[resonantInputs++] = {.gainI = resonant_.gain, .signal = blast.data()};
    }
    if (kit != nullptr) {
        coreIn[coreInputs++] = {.gainI = coreFromKit_, .signal = kit};
        resonantIn[resonantInputs++] = {.gainI = resonantFromKit_, .signal = kit};
        for (std::size_t n = 0; n < count; ++n) {
            const double thrown = kitHighPass_.process(double(kit[n]));
            kitPower_ += thrown * thrown;
        }
    }
    if (wiresOn_)
        resonantIn[resonantInputs++] = {.gainI = resonantFromWires_, .signal = knocks.data()};

    const std::array<ModalBank::Pickup, 2> corePickups{{{coreToBatter_, batterOut.data()}, {coreToResonant_, resonantOut.data()}}};
    bank_.render({core_.begin, port_.begin}, len, {.att = fade, .inputs = {coreIn.data(), coreInputs}, .pickups = corePickups});
    if (preset_.portHz > 0.0)
        bank_.render(port_, len, {.out = portOut.data(), .att = fade, .inputs = {coreIn.data(), coreInputs}});
    const ModalBank::Input batterIn{.gainI = batter_.gain, .signal = push.data()};
    bank_.render(batter_.range, len,
                 {.out = batterOut.data(), .accumulate = true, .att = fade, .inputs = {&batterIn, struck ? 1u : 0u}});
    bank_.render(resonant_.range, len,
                 {.out = resonantOut.data(), .accumulate = true, .att = fade, .inputs = {resonantIn.data(), resonantInputs}});
    if (hoopOn_)
        bank_.render(hoop_, len, {.out = hoopOut.data(), .att = fade});

    // ---- The mics ----
    for (std::size_t n = 0; n < count; ++n) {
        const double at = double(control_ + int(n));
        const auto gain = [&](GainIndex g) { return gain_[g] + slope_[g] * at; };
        double y = double(batterOut[n]) * gain(kBatterGain) + double(resonantOut[n]) * gain(kResonantGain) +
                   double(portOut[n]) * gain(kPortGain) +
                   ((double(clickOut[n]) + double(upperOut[n])) * gain(kClickGain) + double(thumpOut[n])) * quiet[n] + double(hiss[n]) * gain(kWiresGain);
        if (preset_.lowCutHz > 0.0)
            y = micHighPass_.process(y);
        y += double(hoopOut[n]);  // the recording's Modes, low cut and all
        if (micLowPassOn_)
            y = micLowPass_.process(y);
        out[n] = float(preset_.outputGain * micBell_.process(y));
    }

    control_ += len;
    if (control_ == kControl) {
        control_ = 0;
        for (std::size_t g = 0; g < kGains; ++g)
            gain_[g] += slope_[g] * double(kControl);
    }
}

void UnifiedShellModel::render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params)
{
    const drum::ScopedFlushDenormals flushDenormals;
    const float* const kit = sympathetic_;
    apply(params);
    std::size_t next = 0;
    int at = 0;
    while (at < numSamples) {
        for (; next < events.size() && events[next].sampleOffset <= at; ++next)
            handle(events[next]);
        int until = std::min(numSamples, at + kControl - control_);
        if (next < events.size())
            until = std::min(until, events[next].sampleOffset);
        if (asleep_ && kit != nullptr) {  // it wakes at the very sample that shakes it, wherever the blocks are cut
            const float* const shaken =
                std::find_if(kit + at, kit + until, [](float x) { return std::fabs(x) > kAwakeFrom; });
            asleep_ = shaken != kit + at;
            if (asleep_)
                until = int(shaken - kit);
        }
        const int len = until - at;
        if (asleep_ && !lastStep_) {
            std::fill_n(out + at, len, 0.0f);
            control_ = (control_ + len) % kControl;
        } else {
            if (control_ == 0) {
                controlStep();
                lastStep_ = asleep_;  // the step is still rendered whole, for the noise that it draws
            }
            sympathetic_ = kit != nullptr ? kit + at : nullptr;
            renderSpan(out + at, len);
            lastStep_ = lastStep_ && control_ != 0;
        }
        at = until;
    }
    sympathetic_ = nullptr;
}

} // namespace

std::unique_ptr<DrumModel> createUnifiedShellModel(ShellKind kind, std::string*)
{
    return std::make_unique<UnifiedShellModel>(presetFor(kind));
}

} // namespace drum::models
