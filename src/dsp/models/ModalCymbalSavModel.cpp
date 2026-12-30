// Experimental CPU modal cymbal synthesis with Bilbao Offset-SAV nonlinear modal coupling
// (Bilbao, Ducceschi & Zama 2023; ADR 0002; tickets 22/26/27/29) and optional Berger tension modulation.
// Coupled modes step in double precision via exact impulse-invariant two-step oscillators with stiffness
// compensation (theta = 0) and O(G) Sherman-Morrison Offset-SAV; uncoupled main, wash, and bell modes run in
// ModalBank, sharing Excitation.h, ChokeRamp, TickVoice, and Silence from ModalCymbal.h.
// Factory: createModalCymbalSavModel().

#include "DrumData.h"
#include "DrumModel.h"
#include "Excitation.h"
#include "ModalBank.h"
#include "ModalCymbal.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace drum::models {
namespace {

namespace ex = drum::excitation;
using namespace drum::cymbal;

inline constexpr int kMaxGroupSize = 32;
inline constexpr int kMaxTermsPerMode = 8;
inline constexpr double kNearDupHz = 3.0;
inline constexpr double kEpsMultiplier = 100.0;
// Calibrates couplingDrive = 1.0 so velocity 1.0 (DrumData strength ~1.29 + dark-start norm ~1.34) sits
// close to modal_cymbal_cpu's loudness while clearly blooming, soft Strikes (vel ~0.1) stay nearly linear,
// and drive 2..4x pushes cleanly into saturated / chaotic territory.
inline constexpr double kBaseDriveScale = 0.36;
inline constexpr double kBergerMaxAlpha = 0.08;  // ~+4% (+68 cents) peak pitch glide at tensionGlide = 1, A = 1
inline constexpr double kVoeGuardThreshold = 0.25;

inline constexpr std::size_t kModSavTickLevel = 0;
inline constexpr std::size_t kModSavDarkStart = 1;
inline constexpr std::size_t kModSavCouplingOn = 2;
inline constexpr std::size_t kModSavDrive = 3;
inline constexpr std::size_t kModSavBloomSpeed = 4;
inline constexpr std::size_t kModSavTensionGlide = 5;
inline constexpr std::size_t kModSavWashLevel = 6;
inline constexpr std::size_t kModSavTopology = 7;

constexpr const char* kTopologyChoices[] = {"Balanced", "Wide", "Chaotic"};
inline constexpr std::size_t kTopologyCount = 3;

struct Trio {
    int i = 0;
    int j = 0;
    int k = 0;
    double detuneHz = 0.0;
};

// Prebuilt deterministic coupling graph (built once in prepare() from DrumData::modes alone,
// completely independent of sampleRate so 44.1 kHz and 48 kHz select identical graphs).
struct SavTopology {
    struct ModeInfo {
        int mainIdx = 0;      // index in data.modes
        int bankIdx = 0;      // index in ModalBank (main range)
        double freq0 = 0.0;   // fitted frequency (Hz)
        double sigma0 = 0.0;  // fitted decay rate (1/s)
        double e0 = 0.0;      // alpha=2 normalized excitation amplitude
        double gOut0 = 0.0;   // output gain L / e
        double phase0 = 0.0;  // fitted initial phase (rad)
        int ncar = 0;         // number of terms where this mode is the linear carrier x
    };

    struct Term {
        int lx = -1;          // local carrier index inside group
        int ly = 0;           // local input 1 index
        int lz = 0;           // local input 2 index
        bool hasLowInput = false;  // true if base f[y] < 1 kHz or f[z] < 1 kHz
        double gam0 = 0.0;    // base 3-wave coupling strength at tuning = 1
        double bBase = 0.0;   // base product coefficient at tuning = 1 (gam0 / aRef)
        // Runtime coefficients (updated on tune / drive / bloomSpeed change):
        double aEff = 0.0;
        double bEff = 0.0;
        bool active = false;
    };

    struct Group {
        std::vector<ModeInfo> modes;
        std::vector<Term> terms;
        double refPhysEnergy = 0.0;  // sum 0.5 * om0^2 * e0^2 at tuning = 1

        // Runtime per-mode coefficients & state (sized to modes.size() in prepare()):
        std::vector<double> q;
        std::vector<double> qm;
        std::vector<double> sP;
        std::vector<double> wP;
        std::vector<double> w0;
        std::vector<double> rUnchoked;
        std::vector<double> phiRad;
        std::vector<double> cosPhi;
        std::vector<double> accGain;
        std::vector<double> lambda;
        std::vector<double> kStiff;
        std::vector<unsigned char> active;

        // Runtime per-group SAV & Berger state:
        double phi = 0.0;       // Offset-SAV scalar: psi - sqrt(eps)
        double eps = 1e-24;
        double seps = 1e-12;
        double epsFloor = 1e-24;
        double kappaBk2 = 0.0;  // kappa_B * k^2
    };

    std::vector<Group> groups;
    std::vector<unsigned char> isCoupled;  // sized to data.modes.size()

    void clearState()
    {
        for (Group& g : groups) {
            std::fill(g.q.begin(), g.q.end(), 0.0);
            std::fill(g.qm.begin(), g.qm.end(), 0.0);
            g.phi = 0.0;
            g.eps = 1e-24;
            g.seps = 1e-12;
        }
    }
};

// Computes alpha = 2 excitation split from DrumData::modes: e_i = L_i (1000/f_i)^2 / max(e), g_i = L_i / e_i.
struct ModeSplit {
    std::vector<double> f;
    std::vector<double> om;
    std::vector<double> e;
    std::vector<double> gOut;
    std::vector<double> J0;
};

ModeSplit computeAlpha2Split(std::span<const ModeRow> modes)
{
    const std::size_t n = modes.size();
    ModeSplit s;
    s.f.resize(n);
    s.om.resize(n);
    s.e.resize(n, 0.0);
    s.gOut.resize(n, 0.0);
    s.J0.resize(n, 0.0);

    double maxE = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s.f[i] = modes[i].freqHz;
        s.om[i] = 2.0 * std::numbers::pi * s.f[i];
        if (s.f[i] > 0.0 && modes[i].level > 0.0) {
            const double r = 1000.0 / s.f[i];
            s.e[i] = modes[i].level * r * r;
            maxE = std::max(maxE, s.e[i]);
        }
    }
    if (maxE > 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            if (s.e[i] > 0.0) {
                s.e[i] /= maxE;
                s.gOut[i] = modes[i].level / s.e[i];
                s.J0[i] = 0.5 * s.om[i] * s.e[i] * s.e[i];
            }
        }
    }
    return s;
}

// Enumerates all near-resonant trios f_i + f_j ~ f_k within tolHz among sorted candidate mode indices C.
std::vector<Trio> findAllTrios(const std::vector<double>& f, const std::vector<int>& C, double tolHz)
{
    std::vector<double> fc(C.size());
    for (std::size_t idx = 0; idx < C.size(); ++idx)
        fc[idx] = f[std::size_t(C[idx])];

    std::vector<Trio> out;
    const std::size_t m = C.size();
    for (std::size_t x = 0; x < m; ++x) {
        const int i = C[x];
        const double fi = fc[x];
        for (std::size_t y = x; y < m; ++y) {
            const int j = C[y];
            const double fj = fc[y];
            if (i != j && std::abs(fi - fj) < kNearDupHz)
                continue;
            const double sum = fi + fj;
            const auto lo = std::lower_bound(fc.begin(), fc.end(), sum - tolHz);
            const auto hi = std::upper_bound(fc.begin(), fc.end(), sum + tolHz);
            for (auto it = lo; it != hi; ++it) {
                const int k = C[std::size_t(it - fc.begin())];
                const double fk = *it;
                if (k == i || k == j)
                    continue;
                if (std::min(std::abs(fk - fi), std::abs(fk - fj)) < kNearDupHz)
                    continue;
                out.push_back({i, j, k, sum - fk});
            }
        }
    }
    return out;
}

double betaCapAt(double freqHz, double fsRef)
{
    const double x = 2.0 * std::numbers::pi * freqHz / std::max(fsRef, 1.0);
    const double half = 0.5 * x;
    const double sinc = half > 1e-8 ? std::sin(half) / half : 1.0;
    return std::min(0.9, 0.9 * sinc * sinc);
}

// Finalizes a SavTopology from groups + raw terms (g, i, j, k), computing carriers, gam0, bBase, and sizing arrays.
struct RawTerm {
    int g = 0;
    int i = 0;
    int j = 0;
    int k = 0;
    double gam0 = 0.0;
};

SavTopology finalizeTopology(std::span<const ModeRow> modes, const ModeSplit& split,
                             const std::vector<int>& mainToBank, const std::vector<std::vector<int>>& groups,
                             const std::vector<RawTerm>& rawTerms, double fsRef)
{
    SavTopology topo;
    topo.isCoupled.assign(modes.size(), 0);
    const std::size_t ng = groups.size();
    topo.groups.resize(ng);

    // Count carriers per global mode (place = "hi": carrier is k).
    std::vector<int> ncar(modes.size(), 0);
    for (const RawTerm& rt : rawTerms)
        ++ncar[std::size_t(rt.k)];

    std::vector<int> localIndex(modes.size(), -1);
    for (std::size_t g = 0; g < ng; ++g) {
        auto& grp = topo.groups[g];
        const auto& members = groups[g];
        grp.modes.reserve(members.size());
        double refE = 0.0;
        for (std::size_t li = 0; li < members.size(); ++li) {
            const int m = members[li];
            localIndex[std::size_t(m)] = int(li);
            topo.isCoupled[std::size_t(m)] = 1;
            const ModeRow& row = modes[std::size_t(m)];
            SavTopology::ModeInfo mi;
            mi.mainIdx = m;
            mi.bankIdx = mainToBank[std::size_t(m)];
            mi.freq0 = row.freqHz;
            mi.sigma0 = row.decayPerSecond;
            mi.e0 = split.e[std::size_t(m)];
            mi.gOut0 = split.gOut[std::size_t(m)];
            mi.phase0 = row.phaseRad;
            mi.ncar = ncar[std::size_t(m)];
            grp.modes.push_back(mi);
            refE += 0.5 * split.om[std::size_t(m)] * split.om[std::size_t(m)] * mi.e0 * mi.e0;
        }
        grp.refPhysEnergy = std::max(refE, 1e-30);
        const std::size_t gm = grp.modes.size();
        grp.q.assign(gm, 0.0);
        grp.qm.assign(gm, 0.0);
        grp.sP.assign(gm, 0.0);
        grp.wP.assign(gm, 0.0);
        grp.w0.assign(gm, 0.0);
        grp.rUnchoked.assign(gm, 1.0);
        grp.phiRad.assign(gm, 0.0);
        grp.cosPhi.assign(gm, 1.0);
        grp.accGain.assign(gm, 0.0);
        grp.lambda.assign(gm, 0.0);
        grp.kStiff.assign(gm, 0.0);
        grp.active.assign(gm, 0);
    }

    for (const RawTerm& rt : rawTerms) {
        auto& grp = topo.groups[std::size_t(rt.g)];
        SavTopology::Term term;
        term.lx = localIndex[std::size_t(rt.k)];
        term.ly = localIndex[std::size_t(rt.i)];
        term.lz = localIndex[std::size_t(rt.j)];
        term.hasLowInput = (split.f[std::size_t(rt.i)] < 1000.0) || (split.f[std::size_t(rt.j)] < 1000.0);
        term.gam0 = rt.gam0;
        const int nc = std::max(1, ncar[std::size_t(rt.k)]);
        const double betaRef = betaCapAt(split.f[std::size_t(rt.k)], fsRef);
        const double aRef = split.om[std::size_t(rt.k)] * std::sqrt(betaRef / double(nc));
        term.bBase = aRef > 0.0 ? rt.gam0 / aRef : 0.0;
        grp.terms.push_back(term);
    }

    return topo;
}

// Builds Balanced (hi32t6x8) or Wide topology: pump-pair seed groups + upper-stage growth (r27.py + r29.py).
struct PumpGrowConfig {
    double bandLoHz = 300.0;
    double bandHiHz = 12000.0;
    double seedHiHz = 1414.0;
    int nSeeds = 12;
    int maxSeedGroups = 12;
    int seedGroupG = 8;
    double seedTolHz = 3.0;
    int growMaxG = 32;
    double growFminHz = 2000.0;
    double growFmaxHz = 8000.0;
    double growMinInHz = 1000.0;
    double growTolHz = 6.0;
    double T0 = 0.05;
    double tau = 1.0;
};

SavTopology buildPumpGrowTopology(std::span<const ModeRow> modes, const ModeSplit& split,
                                  const std::vector<int>& mainToBank, const PumpGrowConfig& cfg, double fsRef)
{
    const std::size_t n = modes.size();
    std::vector<int> C;
    for (std::size_t i = 0; i < n; ++i)
        if (split.f[i] >= cfg.bandLoHz && split.f[i] < cfg.bandHiHz && split.e[i] > 0.0)
            C.push_back(int(i));
    std::sort(C.begin(), C.end(), [&](int a, int b) {
        return split.f[std::size_t(a)] != split.f[std::size_t(b)]
                   ? split.f[std::size_t(a)] < split.f[std::size_t(b)]
                   : a < b;
    });
    if (C.size() < 3)
        return finalizeTopology(modes, split, mainToBank, {}, {}, fsRef);

    const std::vector<Trio> trios = findAllTrios(split.f, C, cfg.seedTolHz);
    std::vector<std::vector<int>> byMode(n);
    for (std::size_t t = 0; t < trios.size(); ++t) {
        const Trio& tr = trios[t];
        byMode[std::size_t(tr.i)].push_back(int(t));
        if (tr.j != tr.i)
            byMode[std::size_t(tr.j)].push_back(int(t));
        byMode[std::size_t(tr.k)].push_back(int(t));
    }

    // Top action seeds below seedHiHz.
    std::vector<int> seedCand;
    for (int m : C)
        if (split.f[std::size_t(m)] < cfg.seedHiHz)
            seedCand.push_back(m);
    std::sort(seedCand.begin(), seedCand.end(), [&](int a, int b) {
        return split.J0[std::size_t(a)] != split.J0[std::size_t(b)]
                   ? split.J0[std::size_t(a)] > split.J0[std::size_t(b)]
                   : a < b;
    });
    if (int(seedCand.size()) > cfg.nSeeds)
        seedCand.resize(std::size_t(cfg.nSeeds));
    std::vector<unsigned char> isSeed(n, 0);
    for (int s : seedCand)
        isSeed[std::size_t(s)] = 1;

    std::vector<double> Jeff = split.J0;
    std::vector<int> grp(n, -1);
    std::vector<std::vector<int>> groups;

    auto nearDup = [&](const std::vector<int>& mem, const std::vector<int>& added) {
        for (int a : added)
            for (int b : mem)
                if (std::abs(split.f[std::size_t(a)] - split.f[std::size_t(b)]) < kNearDupHz)
                    return true;
        return false;
    };

    auto trioDrive = [&](const Trio& tr, double tolHz) {
        const double base = std::min(Jeff[std::size_t(tr.i)], Jeff[std::size_t(tr.j)]);
        const double fk = split.f[std::size_t(tr.k)];
        const double clim = fk / 1000.0;
        const double wdet = 1.0 - 0.5 * std::abs(tr.detuneHz) / tolHz;
        const double pen = (fk >= 1000.0 && fk < 1414.0) ? 0.2 : 1.0;
        return base * clim * wdet * pen;
    };

    const int ngMax = std::min(cfg.maxSeedGroups, std::max(1, int(std::ceil(double(C.size()) / double(cfg.seedGroupG)))));
    for (int p : seedCand) {
        if (grp[std::size_t(p)] >= 0 || int(groups.size()) >= ngMax)
            continue;
        const int gi = int(groups.size());
        std::vector<int> mem{p};
        grp[std::size_t(p)] = gi;
        groups.push_back(mem);

        while (int(mem.size()) < cfg.seedGroupG) {
            int best = -1;
            double bestScore = 0.0;
            for (int m : mem) {
                for (int ti : byMode[std::size_t(m)]) {
                    const Trio& tr = trios[std::size_t(ti)];
                    std::array<int, 3> tri = {tr.i, tr.j, tr.k};
                    bool foreign = false;
                    std::vector<int> added;
                    for (int x : tri) {
                        if (grp[std::size_t(x)] >= 0 && grp[std::size_t(x)] != gi) {
                            foreign = true;
                            break;
                        }
                        if (grp[std::size_t(x)] < 0 && std::find(added.begin(), added.end(), x) == added.end())
                            added.push_back(x);
                    }
                    if (foreign || added.empty() || int(mem.size() + added.size()) > cfg.seedGroupG)
                        continue;
                    if (nearDup(mem, added))
                        continue;
                    int newSeeds = 0;
                    for (int x : added)
                        newSeeds += isSeed[std::size_t(x)] ? 1 : 0;
                    if (newSeeds > 0 && !(mem.size() == 1 && newSeeds == 1))
                        continue;
                    if (split.J0[std::size_t(tr.k)] >
                        std::max(split.J0[std::size_t(tr.i)], split.J0[std::size_t(tr.j)]))
                        continue;
                    const double sc = trioDrive(tr, cfg.seedTolHz);
                    if (sc > bestScore) {
                        bestScore = sc;
                        best = ti;
                    }
                }
            }
            if (best < 0)
                break;
            const Trio& tr = trios[std::size_t(best)];
            for (int x : {tr.i, tr.j, tr.k}) {
                if (grp[std::size_t(x)] < 0) {
                    grp[std::size_t(x)] = gi;
                    mem.push_back(x);
                }
            }
            Jeff[std::size_t(tr.k)] =
                std::max(Jeff[std::size_t(tr.k)], 0.5 * std::min(Jeff[std::size_t(tr.i)], Jeff[std::size_t(tr.j)]));
        }
        std::sort(mem.begin(), mem.end());
        groups[std::size_t(gi)] = std::move(mem);
    }

    // Keep groups with >= 2 modes and collect dense interior trios (up to smax=8 per mode, tmax=32 per group).
    std::vector<std::vector<int>> keptGroups;
    std::vector<int> gmap(n, -1);
    for (auto& gm : groups) {
        if (gm.size() < 2)
            continue;
        const int gi = int(keptGroups.size());
        for (int m : gm)
            gmap[std::size_t(m)] = gi;
        keptGroups.push_back(std::move(gm));
    }

    struct ScoredTrio {
        double score;
        int g, i, j, k;
    };
    std::vector<ScoredTrio> cand;
    for (const Trio& tr : trios) {
        const int gi = gmap[std::size_t(tr.i)];
        if (gi < 0 || gmap[std::size_t(tr.j)] != gi || gmap[std::size_t(tr.k)] != gi)
            continue;
        if (split.J0[std::size_t(tr.k)] > std::max(split.J0[std::size_t(tr.i)], split.J0[std::size_t(tr.j)]))
            continue;
        cand.push_back({trioDrive(tr, cfg.seedTolHz), gi, tr.i, tr.j, tr.k});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const ScoredTrio& a, const ScoredTrio& b) { return a.score > b.score; });

    std::vector<int> nterm(n, 0);
    std::vector<int> gterm(keptGroups.size(), 0);
    std::vector<RawTerm> seedTerms;
    for (const ScoredTrio& c : cand) {
        if (gterm[std::size_t(c.g)] >= 32)
            continue;
        if (nterm[std::size_t(c.i)] >= kMaxTermsPerMode || nterm[std::size_t(c.j)] >= kMaxTermsPerMode ||
            nterm[std::size_t(c.k)] >= kMaxTermsPerMode)
            continue;
        ++nterm[std::size_t(c.i)];
        if (c.j != c.i)
            ++nterm[std::size_t(c.j)];
        ++nterm[std::size_t(c.k)];
        ++gterm[std::size_t(c.g)];
        const double Jn = std::max(Jeff[std::size_t(c.i)], Jeff[std::size_t(c.j)]);
        const double Vt = 1.0 / (cfg.T0 * std::pow(1000.0 / split.f[std::size_t(c.k)], cfg.tau) * std::sqrt(Jn));
        const double gam0 = Vt * std::sqrt(8.0 * split.om[std::size_t(c.i)] * split.om[std::size_t(c.j)] *
                                           split.om[std::size_t(c.k)]);
        seedTerms.push_back({c.g, c.i, c.j, c.k, gam0});
    }

    // Prune modes left without any term and empty groups.
    std::vector<unsigned char> live(n, 0);
    for (const RawTerm& rt : seedTerms) {
        live[std::size_t(rt.i)] = 1;
        live[std::size_t(rt.j)] = 1;
        live[std::size_t(rt.k)] = 1;
    }
    std::vector<std::vector<int>> liveGroups;
    std::vector<int> remap(n, -1);
    for (const auto& gm : keptGroups) {
        std::vector<int> filtered;
        for (int m : gm)
            if (live[std::size_t(m)])
                filtered.push_back(m);
        if (filtered.empty())
            continue;
        const int gi = int(liveGroups.size());
        for (int m : filtered)
            remap[std::size_t(m)] = gi;
        liveGroups.push_back(std::move(filtered));
    }
    for (RawTerm& rt : seedTerms)
        rt.g = remap[std::size_t(rt.i)];

    // Step 2: Upper-stage growth (r29.py::grow).
    const std::vector<Trio> growTrios = findAllTrios(split.f, C, cfg.growTolHz);
    std::vector<RawTerm> allTerms = seedTerms;

    // Pre-index growTrios by (min(i,j)) or simply scan filtered trios touching >= minIn and k in [fmin, fmax].
    std::vector<Trio> eligibleGrow;
    eligibleGrow.reserve(growTrios.size());
    for (const Trio& tr : growTrios) {
        if (split.f[std::size_t(tr.i)] < cfg.growMinInHz || split.f[std::size_t(tr.j)] < cfg.growMinInHz)
            continue;
        const double fk = split.f[std::size_t(tr.k)];
        if (fk < cfg.growFminHz || fk > cfg.growFmaxHz)
            continue;
        if (split.J0[std::size_t(tr.k)] > std::max(split.J0[std::size_t(tr.i)], split.J0[std::size_t(tr.j)]))
            continue;
        eligibleGrow.push_back(tr);
    }

    std::vector<RawTerm> grownTerms;
    for (std::size_t g = 0; g < liveGroups.size(); ++g) {
        while (int(liveGroups[g].size()) < cfg.growMaxG) {
            int best = -1;
            double bestScore = 0.0;
            for (std::size_t t = 0; t < eligibleGrow.size(); ++t) {
                const Trio& tr = eligibleGrow[t];
                if (remap[std::size_t(tr.i)] != int(g) || remap[std::size_t(tr.j)] != int(g) ||
                    remap[std::size_t(tr.k)] >= 0)
                    continue;
                if (nterm[std::size_t(tr.i)] >= kMaxTermsPerMode || nterm[std::size_t(tr.j)] >= kMaxTermsPerMode)
                    continue;
                bool dup = false;
                const double fk = split.f[std::size_t(tr.k)];
                for (int m : liveGroups[g])
                    if (std::abs(fk - split.f[std::size_t(m)]) < kNearDupHz) {
                        dup = true;
                        break;
                    }
                if (dup)
                    continue;
                const double sc = std::min(Jeff[std::size_t(tr.i)], Jeff[std::size_t(tr.j)]) * (fk / 1000.0) *
                                  (1.0 - 0.5 * std::abs(tr.detuneHz) / cfg.growTolHz);
                if (sc > bestScore) {
                    bestScore = sc;
                    best = int(t);
                }
            }
            if (best < 0)
                break;
            const Trio& tr = eligibleGrow[std::size_t(best)];
            liveGroups[g].push_back(tr.k);
            remap[std::size_t(tr.k)] = int(g);
            ++nterm[std::size_t(tr.i)];
            if (tr.j != tr.i)
                ++nterm[std::size_t(tr.j)];
            ++nterm[std::size_t(tr.k)];
            Jeff[std::size_t(tr.k)] =
                std::max(Jeff[std::size_t(tr.k)], 0.5 * std::min(Jeff[std::size_t(tr.i)], Jeff[std::size_t(tr.j)]));
            grownTerms.push_back({int(g), tr.i, tr.j, tr.k, 0.0});
        }
        std::sort(liveGroups[g].begin(), liveGroups[g].end());
    }

    // Compute gam0 for newly grown terms using the final Jeff (matching r29.py::grow).
    for (RawTerm& rt : grownTerms) {
        const double Jn = std::max(Jeff[std::size_t(rt.i)], Jeff[std::size_t(rt.j)]);
        const double Vt = 1.0 / (cfg.T0 * std::pow(1000.0 / split.f[std::size_t(rt.k)], cfg.tau) * std::sqrt(Jn));
        rt.gam0 = Vt * std::sqrt(8.0 * split.om[std::size_t(rt.i)] * split.om[std::size_t(rt.j)] *
                                 split.om[std::size_t(rt.k)]);
        allTerms.push_back(rt);
    }

    return finalizeTopology(modes, split, mainToBank, liveGroups, allTerms, fsRef);
}

// Builds Chaotic topology (s32s8tau, ticket 24/27 global greedy chains: G <= 32, S <= 8, tau = 1).
SavTopology buildChainTopology(std::span<const ModeRow> modes, const ModeSplit& split,
                               const std::vector<int>& mainToBank, double fsRef)
{
    constexpr double kBandLo = 354.0;
    constexpr double kBandHi = 8000.0;
    constexpr double kTol = 3.0;
    constexpr double kT0 = 0.05;
    constexpr double kTau = 1.0;
    constexpr int kMaxGroupsKeep = 8;

    const std::size_t n = modes.size();
    std::vector<int> C;
    for (std::size_t i = 0; i < n; ++i)
        if (split.f[i] >= kBandLo && split.f[i] < kBandHi && split.e[i] > 0.0)
            C.push_back(int(i));
    std::sort(C.begin(), C.end(), [&](int a, int b) {
        return split.f[std::size_t(a)] != split.f[std::size_t(b)]
                   ? split.f[std::size_t(a)] < split.f[std::size_t(b)]
                   : a < b;
    });
    if (C.size() < 3)
        return finalizeTopology(modes, split, mainToBank, {}, {}, fsRef);

    const std::vector<Trio> trios = findAllTrios(split.f, C, kTol);
    const std::size_t nt = trios.size();
    std::vector<double> staticWeight(nt);
    for (std::size_t t = 0; t < nt; ++t) {
        const double fk = split.f[std::size_t(trios[t].k)];
        staticWeight[t] = (fk / 1000.0) * (1.0 - 0.5 * std::abs(trios[t].detuneHz) / kTol);
    }

    std::vector<double> Jeff = split.J0;
    std::vector<int> grp(n, -1);
    std::vector<int> nterm(n, 0);
    std::vector<unsigned char> alive(nt, 1);
    std::vector<std::vector<int>> groups;
    std::vector<Trio> buildTerms;

    const int ngMax = std::max(1, int(std::ceil(double(C.size()) / double(kMaxGroupSize))));

    auto nearDup = [&](const std::vector<int>& base, const std::vector<int>& added) {
        for (int a : added)
            for (int b : base)
                if (std::abs(split.f[std::size_t(a)] - split.f[std::size_t(b)]) < kNearDupHz)
                    return true;
        return false;
    };

    while (true) {
        int best = -1;
        double bestScore = 0.0;
        for (std::size_t t = 0; t < nt; ++t) {
            if (!alive[t])
                continue;
            const Trio& tr = trios[t];
            const double sc = std::sqrt(Jeff[std::size_t(tr.i)] * Jeff[std::size_t(tr.j)]) * staticWeight[t];
            if (sc > bestScore) {
                bestScore = sc;
                best = int(t);
            }
        }
        if (best < 0)
            break;
        alive[std::size_t(best)] = 0;
        const Trio& tr = trios[std::size_t(best)];
        if (nterm[std::size_t(tr.i)] >= kMaxTermsPerMode || nterm[std::size_t(tr.j)] >= kMaxTermsPerMode ||
            nterm[std::size_t(tr.k)] >= kMaxTermsPerMode)
            continue;

        std::vector<int> mem;
        for (int x : {tr.i, tr.j, tr.k})
            if (std::find(mem.begin(), mem.end(), x) == mem.end())
                mem.push_back(x);

        std::vector<int> gs;
        std::vector<int> added;
        for (int m : mem) {
            const int g = grp[std::size_t(m)];
            if (g >= 0) {
                if (std::find(gs.begin(), gs.end(), g) == gs.end())
                    gs.push_back(g);
            } else {
                added.push_back(m);
            }
        }
        std::sort(gs.begin(), gs.end());

        if (gs.empty()) {
            if (int(groups.size()) >= ngMax)
                continue;
            const int gi = int(groups.size());
            std::sort(mem.begin(), mem.end());
            groups.push_back(mem);
            for (int m : mem)
                grp[std::size_t(m)] = gi;
        } else {
            std::vector<int> base;
            for (int gg : gs)
                base.insert(base.end(), groups[std::size_t(gg)].begin(), groups[std::size_t(gg)].end());
            if (int(base.size() + added.size()) > kMaxGroupSize || nearDup(base, added))
                continue;
            // Also verify no near-dups across merged groups.
            bool mergeDup = false;
            for (std::size_t a = 0; a < gs.size() && !mergeDup; ++a)
                for (std::size_t b = a + 1; b < gs.size() && !mergeDup; ++b)
                    if (nearDup(groups[std::size_t(gs[a])], groups[std::size_t(gs[b])]))
                        mergeDup = true;
            if (mergeDup)
                continue;
            const int g0 = gs[0];
            for (std::size_t u = 1; u < gs.size(); ++u) {
                const int gg = gs[u];
                for (int m : groups[std::size_t(gg)])
                    grp[std::size_t(m)] = g0;
                groups[std::size_t(g0)].insert(groups[std::size_t(g0)].end(), groups[std::size_t(gg)].begin(),
                                               groups[std::size_t(gg)].end());
                groups[std::size_t(gg)].clear();
            }
            for (int m : added) {
                grp[std::size_t(m)] = g0;
                groups[std::size_t(g0)].push_back(m);
            }
            std::sort(groups[std::size_t(g0)].begin(), groups[std::size_t(g0)].end());
        }

        for (int m : mem)
            ++nterm[std::size_t(m)];
        Jeff[std::size_t(tr.k)] =
            std::max(Jeff[std::size_t(tr.k)], 0.5 * std::min(Jeff[std::size_t(tr.i)], Jeff[std::size_t(tr.j)]));
        buildTerms.push_back(tr);
    }

    // Collect non-empty groups and sort by total strike energy descending, keeping up to kMaxGroupsKeep.
    struct RankedGroup {
        double energy;
        std::vector<int> members;
    };
    std::vector<RankedGroup> ranked;
    for (auto& gm : groups) {
        if (gm.size() < 2)
            continue;
        double eSum = 0.0;
        for (int m : gm)
            eSum += 0.5 * split.om[std::size_t(m)] * split.om[std::size_t(m)] * split.e[std::size_t(m)] *
                    split.e[std::size_t(m)];
        ranked.push_back({eSum, std::move(gm)});
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const RankedGroup& a, const RankedGroup& b) { return a.energy > b.energy; });
    if (int(ranked.size()) > kMaxGroupsKeep)
        ranked.resize(kMaxGroupsKeep);

    std::vector<std::vector<int>> finalGroups;
    std::vector<int> gmap(n, -1);
    for (auto& rg : ranked) {
        const int gi = int(finalGroups.size());
        for (int m : rg.members)
            gmap[std::size_t(m)] = gi;
        finalGroups.push_back(std::move(rg.members));
    }

    std::vector<RawTerm> terms;
    for (const Trio& tr : buildTerms) {
        const int gi = gmap[std::size_t(tr.i)];
        if (gi < 0 || gmap[std::size_t(tr.j)] != gi || gmap[std::size_t(tr.k)] != gi)
            continue;
        const double Jn = std::max(Jeff[std::size_t(tr.i)], Jeff[std::size_t(tr.j)]);
        const double Vt = 1.0 / (kT0 * std::pow(1000.0 / split.f[std::size_t(tr.k)], kTau) * std::sqrt(Jn));
        const double gam0 = Vt * std::sqrt(8.0 * split.om[std::size_t(tr.i)] * split.om[std::size_t(tr.j)] *
                                           split.om[std::size_t(tr.k)]);
        terms.push_back({gi, tr.i, tr.j, tr.k, gam0});
    }

    return finalizeTopology(modes, split, mainToBank, finalGroups, terms, fsRef);
}

class SavMods {
public:
    explicit SavMods(const DrumData& data) : data_(data)
    {
        const auto floatSpec = [](ParamSpec s, double defaultVal) {
            const auto v = float(defaultVal);
            s.minValue = std::min(s.minValue, v);
            s.maxValue = std::max(s.maxValue, v);
            return withDefault(s, v);
        };
        specs_[kModSavTickLevel] = floatSpec(
            {.id = "tickLevelDb",
             .displayName = "Tick level",
             .minValue = -40.0f,
             .maxValue = 20.0f,
             .unit = "dB",
             .tooltip = "The stick tick's level against the Drum data's. At the bottom: no tick."},
            0.0);
        specs_[kModSavDarkStart] = floatSpec(
            {.id = "darkStartDb",
             .displayName = "Dark start",
             .minValue = 0.0f,
             .maxValue = 12.0f,
             .unit = "dB",
             .tooltip = "How far the high Modes fall at the hardest Strike."},
            data.excitation.darkDbMax);
        specs_[kModSavCouplingOn] = withDefault(
            {.id = "couplingOn",
             .displayName = "SAV coupling",
             .kind = ParamKind::Bool,
             .tooltip = "On: Bilbao Offset-SAV nonlinear modal coupling. Off: linear uncoupled Modes."},
            1.0f);
        specs_[kModSavDrive] = floatSpec(
            {.id = "couplingDrive",
             .displayName = "Coupling drive",
             .minValue = 0.0f,
             .maxValue = 4.0f,
             .skewCentre = 1.0f,
             .unit = "x",
             .tooltip = "Scales 3-wave coupling strength from linear through resonant bloom into chaos."},
            1.0);
        specs_[kModSavBloomSpeed] = floatSpec(
            {.id = "bloomSpeed",
             .displayName = "Bloom speed",
             .minValue = 0.33f,
             .maxValue = 3.0f,
             .skewCentre = 1.0f,
             .unit = "x",
             .tooltip = "Scales first-stage link speed (0.5x = slower swell). Applied cleanly on Strike."},
            0.5);
        specs_[kModSavTensionGlide] = floatSpec(
            {.id = "tensionGlide",
             .displayName = "Tension glide",
             .minValue = 0.0f,
             .maxValue = 1.0f,
             .unit = "",
             .tooltip = "Berger tension-modulation channel inside SAV for plate/gong pitch glide and shimmer."},
            0.0);
        specs_[kModSavWashLevel] = floatSpec(
            {.id = "washLevel",
             .displayName = "Wash level",
             .minValue = 0.0f,
             .maxValue = 2.0f,
             .skewCentre = 1.0f,
             .unit = "x",
             .tooltip = "Scales the low-band wash table (0 = pure SAV Modes, 1 = full low-end wash)."},
            1.0);
        specs_[kModSavTopology] = withDefault(
            {.id = "topology",
             .displayName = "Topology",
             .kind = ParamKind::Choice,
             .tooltip = "Prebuilt SAV coupling graph: Balanced (hi32t6x8), Wide (up to 10 kHz), or Chaotic (chains).",
             .choices = kTopologyChoices,
             .choiceCount = int(kTopologyCount)},
            0.0f);
    }

    std::span<const ParamSpec> specs() const { return specs_; }

    float tickLevelDb(const ModelParams& params) const
    {
        const auto v = float(readFloat(params, kModSavTickLevel, 0.0));
        return v <= specs_[kModSavTickLevel].minValue ? kTickOffDb : v;
    }
    double darkDb(const ModelParams& params) const { return readFloat(params, kModSavDarkStart, data_.excitation.darkDbMax); }
    bool couplingOn(const ModelParams& params) const { return readFloat(params, kModSavCouplingOn, 1.0) >= 0.5; }
    double drive(const ModelParams& params) const { return readFloat(params, kModSavDrive, 1.0); }
    double bloomSpeed(const ModelParams& params) const { return readFloat(params, kModSavBloomSpeed, 0.5); }
    double tensionGlide(const ModelParams& params) const { return readFloat(params, kModSavTensionGlide, 0.0); }
    double washLevel(const ModelParams& params) const { return readFloat(params, kModSavWashLevel, 1.0); }
    std::size_t topology(const ModelParams& params) const
    {
        const float norm = params.mods[kModSavTopology];
        const int idx = std::isfinite(norm) ? int(specs_[kModSavTopology].fromNorm(norm)) : 0;
        return std::size_t(std::clamp(idx, 0, int(kTopologyCount) - 1));
    }

private:
    double readFloat(const ModelParams& params, std::size_t mod, double exactDefault) const
    {
        const float norm = params.mods[mod];
        if (norm == specs_[mod].defaultNorm || !std::isfinite(norm))
            return exactDefault;
        return double(specs_[mod].fromNorm(norm));
    }

    const DrumData& data_;
    std::array<ParamSpec, kMaxModelMods> specs_;
};

class ModalCymbalSavModel final : public DrumModel {
public:
    explicit ModalCymbalSavModel(std::shared_ptr<const DrumData> data)
        : owner_(std::move(data)), data_(*owner_), mods_(data_)
    {
    }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        prepared_ = false;
        if (sampleRate <= 0.0 || !std::isfinite(sampleRate) || maxBlockSize <= 0)
            return;
        sampleRate_ = sampleRate;
        maxBlockSize_ = maxBlockSize;

        buildBankLayout();
        buildTopologies();

        tick_.prepare(data_, sampleRate_);
        choke_.prepare(sampleRate_);
        silence_.prepare(sampleRate_);

        appliedTuning_ = -1.0;
        appliedDecayScale_ = -1.0f;
        appliedChokeAtt_ = 1.0;
        appliedCouplingOn_ = true;
        appliedDrive_ = 1.0;
        appliedBloomSpeed_ = 0.5;
        appliedTensionGlide_ = 0.0;
        activeTopology_ = 0;

        prepared_ = true;
        reset();
    }

    void reset() override
    {
        if (!prepared_)
            return;
        bank_.reset();
        for (SavTopology& topo : topologies_)
            topo.clearState();
        tick_.reset();
        choke_.reset();
        silence_.reset();
        controlRemaining_ = 0;
        bellRings_ = false;
        idle_ = false;
        // Force clean SAV coefficient initialization on the next render() with default unchoked attenuation = 1.
        appliedTuning_ = -1.0;
        appliedDecayScale_ = -1.0f;
        appliedChokeAtt_ = 1.0;
        appliedDrive_ = -1.0;
        appliedBloomSpeed_ = -1.0;
        appliedTensionGlide_ = -1.0;
        activeTopology_ = 0;
        appliedCouplingOn_ = true;
        savHasEnergy_ = false;
    }

    void render(float* out, int numSamples, std::span<const ModelEvent> events, const ModelParams& params) override
    {
        if (numSamples <= 0)
            return;
        if (!prepared_ || numSamples > maxBlockSize_) {
            std::fill_n(out, numSamples, 0.0f);
            return;
        }
        ScopedFlushDenormals flushDenormals;

        applyBlockParams(params);

        std::size_t next = 0;
        int pos = 0;
        while (pos < numSamples) {
            if (idle_) {
                pos = sleepUntilStrike(out, pos, numSamples, events, next);
                if (pos == numSamples)
                    return;
                idle_ = false;
                silence_.reset();
            }
            if (controlRemaining_ == 0) {
                if (silence_.atControlBlock()) {
                    idle_ = true;
                    topologies_[activeTopology_].clearState();
                    savHasEnergy_ = false;
                    continue;
                }
                bellRings_ = !bank_.isSilent(bellRange_);
                controlRemaining_ = kControlBlock;
            }
            while (next < events.size() && std::clamp(events[next].sampleOffset, 0, numSamples - 1) <= pos)
                applyEvent(events[next++], params);
            int end = std::min(numSamples, pos + controlRemaining_);
            if (next < events.size())
                end = std::min(end, std::max(std::clamp(events[next].sampleOffset, 0, numSamples - 1), pos + 1));
            renderSpan(out + pos, end - pos);
            silence_.hear(out + pos, end - pos);
            controlRemaining_ -= end - pos;
            pos = end;
        }
    }

    std::span<const ParamSpec> paramSpecs() const override { return mods_.specs(); }

    double lastGpuTimeSeconds() const override { return 0.0; }

    bool isIdle() const override { return idle_; }

private:
    static constexpr std::uint32_t kPadding = 0xffffffffu;

    struct RingPair {
        std::uint32_t j = 0;
        std::uint32_t k = 0;
        double weight = 0.0;
    };

    void buildBankLayout()
    {
        const auto& laws = data_.excitation;
        bankModes_.clear();
        bankRow_.clear();
        mainToBank_.assign(data_.modes.size(), 0);
        std::vector<ModeRow> placed;

        const auto addTable = [&](std::span<const ModeRow> table, std::size_t firstRow, bool recordMainMap) {
            ModeRange range{bankModes_.size(), bankModes_.size()};
            for (std::size_t i = 0; i < table.size(); ++i) {
                if (recordMainMap)
                    mainToBank_[i] = int(bankModes_.size());
                bankModes_.push_back({table[i].freqHz, table[i].decayPerSecond});
                bankRow_.push_back(std::uint32_t(firstRow + i));
                placed.push_back(table[i]);
            }
            while (bankModes_.size() % ModalBank::kSimdStride != 0) {
                bankModes_.push_back({});
                bankRow_.push_back(kPadding);
                placed.push_back({});
            }
            range.end = bankModes_.size();
            return range;
        };

        mainRange_ = addTable(data_.modes, 0, true);
        washRange_ = addTable(data_.wash, data_.modes.size(), false);
        bellRange_ = addTable(data_.bell, data_.modes.size() + data_.wash.size(), false);

        bank_.prepare({.sampleRate = sampleRate_, .enableNoise = false});
        [[maybe_unused]] const ModeRange added = bank_.addModes(bankModes_);
        assert(added.begin == 0 && added.end == bankModes_.size());

        const std::size_t sz = bankModes_.size();
        unitR_.assign(sz, 0.0f);
        unitI_.assign(sz, 0.0f);
        high_.assign(sz, 0);
        isWash_.assign(sz, 0);
        washLow_.assign(sz, 0.0);
        ringWeight_.assign(sz, 0.0);
        for (auto& sg : spotGain_)
            sg.assign(sz, 0.0f);

        std::vector<std::size_t> ringModes;
        for (std::size_t k = 0; k < sz; ++k) {
            if (bankRow_[k] == kPadding)
                continue;
            const ModeRow& m = placed[k];
            const bool isMain = k < washRange_.begin;
            const bool isBell = k >= bellRange_.begin;
            unitR_[k] = float(m.level * std::cos(m.phaseRad));
            unitI_[k] = float(m.level * std::sin(m.phaseRad));
            isWash_[k] = (!isMain && !isBell) ? 1 : 0;
            high_[k] = (isWash_[k] == 0 && m.freqHz >= laws.darkAboveHz) ? 1 : 0;
            washLow_[k] = isMain ? ex::washLowWeight(laws, m.freqHz) : 0.0;
            for (std::size_t spot = 0; spot < kSpots; ++spot) {
                const SpotLaw* law = spotLaw(data_, spot);
                if (isBell)
                    spotGain_[spot][k] = (law == &data_.bellSpot) ? 1.0f : 0.0f;
                else if (law == nullptr)
                    spotGain_[spot][k] = 1.0f;
                else
                    spotGain_[spot][k] =
                        float(std::pow(10.0, (isMain ? spotDb(*law, m.freqHz) : law->washDb) / 20.0));
            }
            if (m.freqHz >= ex::kTickRingLoHz && m.freqHz < 0.5 * sampleRate_) {
                ringWeight_[k] = m.level * m.level *
                                 ex::tickRingPairWeight(m.freqHz, m.decayPerSecond, m.phaseRad, m.freqHz,
                                                        m.decayPerSecond, m.phaseRad);
                ringModes.push_back(k);
            }
        }

        std::sort(ringModes.begin(), ringModes.end(),
                  [&placed](std::size_t a, std::size_t b) { return placed[a].freqHz < placed[b].freqHz; });
        ringPairs_.clear();
        for (std::size_t a = 0; a < ringModes.size(); ++a) {
            const ModeRow& lower = placed[ringModes[a]];
            for (std::size_t b = a + 1;
                 b < ringModes.size() && placed[ringModes[b]].freqHz - lower.freqHz < ex::kTickRingPairHz; ++b) {
                const ModeRow& upper = placed[ringModes[b]];
                const double w = 2.0 * lower.level * upper.level *
                                 ex::tickRingPairWeight(lower.freqHz, lower.decayPerSecond, lower.phaseRad,
                                                        upper.freqHz, upper.decayPerSecond, upper.phaseRad);
                ringPairs_.push_back({std::uint32_t(ringModes[a]), std::uint32_t(ringModes[b]), w});
            }
        }

        strikeGain_ = bank_.modeArray();
        bankStrikeGain_ = bank_.modeArray();
    }

    void buildTopologies()
    {
        const ModeSplit split = computeAlpha2Split(data_.modes);
        // Reference sample rate <= 44.1 kHz keeps beta, a_t, and b_t identical across 44.1 / 48 / 96 kHz
        // while still honoring the discrete stability cap at lower sample rates (e.g. 32 kHz).
        const double fsRef = std::min(sampleRate_, 44100.0);

        // 0: Balanced (hi32t6x8, ticket 29 pick).
        PumpGrowConfig balanced;
        balanced.nSeeds = 12;
        balanced.maxSeedGroups = 12;
        balanced.seedHiHz = 1414.0;
        balanced.growMaxG = 32;
        balanced.growFminHz = 2000.0;
        balanced.growFmaxHz = 8000.0;
        balanced.growTolHz = 6.0;
        topologies_[0] = buildPumpGrowTopology(data_.modes, split, mainToBank_, balanced, fsRef);

        // 1: Wide Bloom (12-16 groups, grown up to 10 kHz, tol 8 Hz, G <= 32, S <= 8).
        PumpGrowConfig wide = balanced;
        wide.nSeeds = 24;
        wide.maxSeedGroups = 16;
        wide.seedHiHz = 1800.0;
        wide.growMaxG = 32;
        wide.growFminHz = 2000.0;
        wide.growFmaxHz = 10000.0;
        wide.growTolHz = 8.0;
        topologies_[1] = buildPumpGrowTopology(data_.modes, split, mainToBank_, wide, fsRef);

        // 2: Chaotic Chains (s32s8tau, ticket 27 kill-test winner: G <= 32, S <= 8, tau = 1).
        topologies_[2] = buildChainTopology(data_.modes, split, mainToBank_, fsRef);
    }

    void updateMainEnergies(double tuning)
    {
        mainEnergy_ = 0.0;
        highEnergy_ = 0.0;
        for (std::size_t k = mainRange_.begin; k < mainRange_.end; ++k) {
            if (bankRow_[k] == kPadding)
                continue;
            const double f = bankModes_[k].freqHz * tuning;
            if (f > 0.0 && f < 0.5 * sampleRate_) {
                const double power = double(unitR_[k]) * double(unitR_[k]) + double(unitI_[k]) * double(unitI_[k]);
                mainEnergy_ += power;
                if (high_[k] != 0)
                    highEnergy_ += power;
            }
        }
    }

    // Recomputes SAV linear and nonlinear coefficients (s_i', w_i', w_0, cosPhi, accGain, lambda, K_i,
    // aEff, bEff, kappaBk2) for the active topology from the latched parameters. Allocation-free.
    void updateSavCoefficients()
    {
        SavTopology& topo = topologies_[activeTopology_];
        const double k = 1.0 / sampleRate_;
        const double k2 = k * k;
        const double fsRef = std::min(sampleRate_, 44100.0);
        const double invDecay = 1.0 / double(appliedDecayScale_);
        const double chokeAtt = appliedChokeAtt_;
        const double gamma = appliedTuning_;
        const double gamma2 = gamma * gamma;
        const double bergerAlpha = kBergerMaxAlpha * appliedTensionGlide_;

        for (SavTopology::Group& g : topo.groups) {
            const std::size_t m = g.modes.size();
            double stepRefEnergy = 0.0;

            for (std::size_t x = 0; x < m; ++x) {
                const auto& mi = g.modes[x];
                const double f = mi.freq0 * gamma;
                const bool ok = f > 0.0 && f < 0.495 * sampleRate_;
                g.active[x] = ok ? 1 : 0;
                if (!ok) {
                    g.q[x] = 0.0;
                    g.qm[x] = 0.0;
                    g.sP[x] = 0.0;
                    g.wP[x] = 0.0;
                    g.w0[x] = 0.0;
                    g.rUnchoked[x] = 1.0;
                    g.phiRad[x] = 0.0;
                    g.cosPhi[x] = 1.0;
                    g.accGain[x] = 0.0;
                    g.lambda[x] = 0.0;
                    g.kStiff[x] = 0.0;
                    continue;
                }
                const double sigmaBase = mi.sigma0 * invDecay;
                const double rBase = std::exp(-sigmaBase * k);
                const double r = rBase * chokeAtt;
                const double phi = 2.0 * std::numbers::pi * f * k;
                const double cp = std::cos(phi);
                const double r2 = r * r;
                const double inv1pr2 = 1.0 / (1.0 + r2);
                const double s0 = (1.0 - r2) * inv1pr2;
                const double c4 = 4.0 * r * cp * inv1pr2;
                const double w0 = 2.0 - c4;
                const double sh = std::sin(0.5 * phi);
                const double omTuned = 2.0 * std::numbers::pi * f;

                g.sP[x] = s0;
                g.w0[x] = w0;
                g.rUnchoked[x] = rBase;
                g.phiRad[x] = phi;
                g.cosPhi[x] = cp;
                g.accGain[x] = (sh > 1e-12) ? mi.gOut0 / (4.0 * sh * sh) : 0.0;
                g.lambda[x] = omTuned * omTuned;
                g.kStiff[x] = 0.0;

                stepRefEnergy += 0.5 * w0 * mi.e0 * mi.e0;
            }

            g.epsFloor = std::max(1e-24, 1e-18 * stepRefEnergy);
            if (g.eps < g.epsFloor) {
                g.eps = g.epsFloor;
                g.seps = std::sqrt(g.eps);
            }

            // Berger coefficient: normalized by group's tuned reference energy so fractional pitch glide
            // delta(omega^2)/omega^2 ~ bergerAlpha at A = 1 regardless of tuning or sample rate.
            g.kappaBk2 = (appliedCouplingOn_ && bergerAlpha > 0.0)
                             ? (bergerAlpha / std::max(g.refPhysEnergy * gamma2, 1e-30)) * k2
                             : 0.0;

            if (appliedCouplingOn_) {
                // Count active terms per carrier mode in this group.
                std::array<int, kMaxGroupSize> activeNcar{};
                for (SavTopology::Term& t : g.terms) {
                    t.active = (t.lx >= 0 && g.active[std::size_t(t.lx)] != 0 && g.active[std::size_t(t.ly)] != 0 &&
                                g.active[std::size_t(t.lz)] != 0);
                    if (t.active)
                        ++activeNcar[std::size_t(t.lx)];
                }

                for (SavTopology::Term& t : g.terms) {
                    if (!t.active) {
                        t.aEff = 0.0;
                        t.bEff = 0.0;
                        continue;
                    }
                    const double fx = g.modes[std::size_t(t.lx)].freq0 * gamma;
                    const double omx = 2.0 * std::numbers::pi * fx;
                    const double beta = betaCapAt(fx, fsRef);
                    t.aEff = omx * std::sqrt(beta / double(std::max(1, activeNcar[std::size_t(t.lx)])));
                    const double speedScale = t.hasLowInput ? appliedBloomSpeed_ : 1.0;
                    t.bEff = t.bBase * (kBaseDriveScale * appliedDrive_) * speedScale;
                    g.kStiff[std::size_t(t.lx)] += k2 * t.aEff * t.aEff;
                }

                // Guarantee 0 < w' < 4 strictly even under extreme tuning / damping.
                for (std::size_t x = 0; x < m; ++x) {
                    if (g.active[x] == 0)
                        continue;
                    const double maxK = 0.92 * g.w0[x];
                    if (g.kStiff[x] > maxK && g.kStiff[x] > 0.0) {
                        const double shrink = std::sqrt(maxK / g.kStiff[x]);
                        for (SavTopology::Term& t : g.terms)
                            if (t.active && t.lx == int(x))
                                t.aEff *= shrink;
                        g.kStiff[x] = maxK;
                    }
                    g.wP[x] = g.w0[x] - g.kStiff[x];
                }
            } else {
                for (SavTopology::Term& t : g.terms)
                    t.active = false;
                for (std::size_t x = 0; x < m; ++x)
                    g.wP[x] = g.w0[x];
            }
        }
    }

    // Lightweight per-sample Choke damping update using cached rUnchoked and cosPhi (zero transcendentals).
    void updateSavChokeDamping(double chokeAtt)
    {
        SavTopology& topo = topologies_[activeTopology_];
        const bool coupled = appliedCouplingOn_;
        for (SavTopology::Group& g : topo.groups) {
            const std::size_t m = g.modes.size();
            for (std::size_t x = 0; x < m; ++x) {
                if (g.active[x] == 0)
                    continue;
                const double r = g.rUnchoked[x] * chokeAtt;
                const double r2 = r * r;
                const double inv1pr2 = 1.0 / (1.0 + r2);
                const double s0 = (1.0 - r2) * inv1pr2;
                const double c4 = 4.0 * r * g.cosPhi[x] * inv1pr2;
                const double w0 = 2.0 - c4;
                g.sP[x] = s0;
                g.w0[x] = w0;
                g.wP[x] = coupled ? std::max(0.05 * w0, w0 - g.kStiff[x]) : w0;
            }
        }
    }

    // Evaluates V_g(qMid) for one group (3-wave sum-of-squares + Berger tension term).
    double groupPotential(const SavTopology::Group& g, const double* qVec) const
    {
        const double k = 1.0 / sampleRate_;
        const double k2 = k * k;
        double V = 0.0;
        for (const SavTopology::Term& t : g.terms) {
            if (!t.active)
                continue;
            const double eta = t.aEff * qVec[t.lx] + t.bEff * qVec[t.ly] * qVec[t.lz];
            V += 0.5 * k2 * eta * eta;
        }
        if (g.kappaBk2 > 0.0) {
            double tau = 0.0;
            const std::size_t m = g.modes.size();
            for (std::size_t x = 0; x < m; ++x)
                if (g.active[x] != 0)
                    tau += g.lambda[x] * qVec[x] * qVec[x];
            V += 0.25 * g.kappaBk2 * tau * tau;
        }
        return V;
    }

    // Resizes eps_g and re-initializes Offset-SAV phi_g from the current (q, qm) state.
    void syncGroupSav(SavTopology::Group& g)
    {
        const std::size_t m = g.modes.size();
        double eCurr = 0.0;
        std::array<double, kMaxGroupSize> mid{};
        for (std::size_t x = 0; x < m; ++x) {
            if (g.active[x] == 0) {
                mid[x] = 0.0;
                continue;
            }
            const double dq = g.q[x] - g.qm[x];
            eCurr += 0.5 * dq * dq + 0.5 * g.w0[x] * g.q[x] * g.qm[x];
            mid[x] = 0.5 * (g.q[x] + g.qm[x]);
        }
        eCurr = std::max(eCurr, 0.0);
        const double v0 = appliedCouplingOn_ ? groupPotential(g, mid.data()) : 0.0;
        g.eps = std::max({g.epsFloor, 2.0 * kEpsMultiplier * eCurr, 2.0 * kEpsMultiplier * v0});
        g.seps = std::sqrt(g.eps);
        g.phi = appliedCouplingOn_ ? (2.0 * v0 / (std::sqrt(2.0 * v0 + g.eps) + g.seps)) : 0.0;
    }

    void applyBlockParams(const ModelParams& params)
    {
        const double tuning = tuneRatio(params);
        const float scale = decayScale(params);
        const bool couplingOn = mods_.couplingOn(params);
        const double tensionGlide = mods_.tensionGlide(params);
        const std::size_t topoIdx = mods_.topology(params);
        washLevel_ = float(mods_.washLevel(params));

        bool needSavCoef = false;
        bool needSavResync = false;

        if (topoIdx != activeTopology_) {
            topologies_[activeTopology_].clearState();
            activeTopology_ = topoIdx;
            topologies_[activeTopology_].clearState();
            appliedDrive_ = mods_.drive(params);
            appliedBloomSpeed_ = mods_.bloomSpeed(params);
            savHasEnergy_ = false;
            needSavCoef = true;
        }

        if (tuning != appliedTuning_) {
            appliedTuning_ = tuning;
            updateMainEnergies(tuning);
            bank_.setTuning(bank_.all(), tuning);
            needSavCoef = true;
            needSavResync = true;
        }
        if (scale != appliedDecayScale_) {
            appliedDecayScale_ = scale;
            bank_.setDecayScale(bank_.all(), double(scale));
            needSavCoef = true;
        }
        if (couplingOn != appliedCouplingOn_) {
            appliedCouplingOn_ = couplingOn;
            needSavCoef = true;
            needSavResync = true;
        }
        if (tensionGlide != appliedTensionGlide_) {
            appliedTensionGlide_ = tensionGlide;
            needSavCoef = true;
            needSavResync = true;
        }
        // Initialize drive/bloomSpeed on first render() after prepare()/reset().
        if (appliedDrive_ < 0.0 || appliedBloomSpeed_ < 0.0) {
            appliedDrive_ = mods_.drive(params);
            appliedBloomSpeed_ = mods_.bloomSpeed(params);
            needSavCoef = true;
        }

        if (needSavCoef) {
            updateSavCoefficients();
            if (needSavResync && savHasEnergy_)
                for (SavTopology::Group& g : topologies_[activeTopology_].groups)
                    syncGroupSav(g);
        }
    }

    void applyEvent(const ModelEvent& event, const ModelParams& params)
    {
        if (event.type == ModelEventType::Choke) {
            choke_.start();
            return;
        }
        if (event.type != ModelEventType::Strike)
            return;

        choke_.end();
        const double newDrive = mods_.drive(params);
        const double newSpeed = mods_.bloomSpeed(params);
        const bool nonlinearChanged = (newDrive != appliedDrive_) || (newSpeed != appliedBloomSpeed_);
        if (nonlinearChanged) {
            appliedChokeAtt_ = 1.0;
            appliedDrive_ = newDrive;
            appliedBloomSpeed_ = newSpeed;
            updateSavCoefficients();
        } else if (appliedChokeAtt_ != 1.0) {
            appliedChokeAtt_ = 1.0;
            updateSavChokeDamping(1.0);
        }

        const auto& laws = data_.excitation;
        const double strength = ex::strengthForVelocity(laws, event.velocity);
        const auto gains = ex::strikeGains(laws, strength, mods_.darkDb(params), mainEnergy_, highEnergy_);
        const std::size_t spot = spotOf(event.articulation);
        const std::vector<float>& spotG = spotGain_[spot];

        // Compute per-mode gains and analytic tick ring power over the full cymbal table.
        double ringPower = 0.0;
        const std::size_t sz = bankModes_.size();
        for (std::size_t k = 0; k < sz; ++k) {
            const double g = isWash_[k] != 0 ? gains.washGain : ex::mainModeGain(gains, high_[k] != 0, washLow_[k]);
            strikeGain_[k] = float(g * double(spotG[k]));
            ringPower += double(strikeGain_[k]) * double(strikeGain_[k]) * ringWeight_[k];
        }
        for (const RingPair& pair : ringPairs_)
            ringPower += double(strikeGain_[pair.j]) * double(strikeGain_[pair.k]) * pair.weight;

        // Excite uncoupled main modes + wash + bell in ModalBank (modes in the active SAV topology stay in SAV).
        SavTopology& topo = topologies_[activeTopology_];
        std::copy(strikeGain_.begin(), strikeGain_.end(), bankStrikeGain_.begin());
        for (std::size_t i = 0; i < data_.modes.size(); ++i)
            if (topo.isCoupled[i] != 0)
                bankStrikeGain_[std::size_t(mainToBank_[i])] = 0.0f;

        bank_.exciteModes(unitR_, unitI_, 1.0f, bank_.all(), bankStrikeGain_);
        bellRings_ = true;

        // Measured-state Strike / Re-strike superposition into SAV coupled groups.
        for (SavTopology::Group& g : topo.groups) {
            const std::size_t m = g.modes.size();
            for (std::size_t x = 0; x < m; ++x) {
                if (g.active[x] == 0)
                    continue;
                const auto& mi = g.modes[x];
                const double modeGain = double(strikeGain_[std::size_t(mi.bankIdx)]);
                const double amp = modeGain * mi.e0;
                g.q[x] += amp * std::cos(mi.phase0);
                g.qm[x] += (amp / g.rUnchoked[x]) * std::cos(mi.phase0 - g.phiRad[x]);
            }
            syncGroupSav(g);
        }
        savHasEnergy_ = !topo.groups.empty();

        tick_.strike(data_, strength, ringPower, spot, mods_.tickLevelDb(params));
    }

    // Steps all SAV groups by one sample and returns their summed acceleration readout.
    double stepSavSample()
    {
        SavTopology& topo = topologies_[activeTopology_];
        const double k = 1.0 / sampleRate_;
        const double k2 = k * k;
        double yAcc = 0.0;

        for (SavTopology::Group& g : topo.groups) {
            const std::size_t m = g.modes.size();
            if (m == 0)
                continue;

            std::array<double, kMaxGroupSize> ql{}, qml{}, rhs{}, qh{}, dinv{}, F{}, gr{}, qp{};

            for (std::size_t x = 0; x < m; ++x) {
                if (g.active[x] == 0) {
                    ql[x] = qml[x] = rhs[x] = qp[x] = 0.0;
                    continue;
                }
                ql[x] = g.q[x];
                qml[x] = g.qm[x];
                rhs[x] = (2.0 - g.wP[x]) * ql[x] - (1.0 - g.sP[x]) * qml[x];
            }

            if (!appliedCouplingOn_) {
                for (std::size_t x = 0; x < m; ++x)
                    if (g.active[x] != 0)
                        qp[x] = rhs[x] / (1.0 + g.sP[x]);
            } else {
                double V = 0.0;
                for (std::size_t x = 0; x < m; ++x)
                    F[x] = 0.0;

                for (const SavTopology::Term& t : g.terms) {
                    if (!t.active)
                        continue;
                    const double qx = ql[std::size_t(t.lx)];
                    const double qy = ql[std::size_t(t.ly)];
                    const double qz = ql[std::size_t(t.lz)];
                    const double eta = t.aEff * qx + t.bEff * qy * qz;
                    const double e = k2 * eta;
                    V += 0.5 * k2 * eta * eta;
                    F[std::size_t(t.lx)] += e * t.aEff;
                    F[std::size_t(t.ly)] += e * t.bEff * qz;
                    F[std::size_t(t.lz)] += e * t.bEff * qy;
                }

                if (g.kappaBk2 > 0.0) {
                    double tau = 0.0;
                    for (std::size_t x = 0; x < m; ++x)
                        if (g.active[x] != 0)
                            tau += g.lambda[x] * ql[x] * ql[x];
                    V += 0.25 * g.kappaBk2 * tau * tau;
                    const double coeff = g.kappaBk2 * tau;
                    for (std::size_t x = 0; x < m; ++x)
                        if (g.active[x] != 0)
                            F[x] += coeff * g.lambda[x] * ql[x];
                }

                // Soft emergency safety guard: only engages if V/eps ever leaves SAV's accurate regime (> 0.25).
                if (V > kVoeGuardThreshold * g.eps) {
                    g.eps = std::max(g.eps, 8.0 * V);
                    g.seps = std::sqrt(g.eps);
                    g.phi = 2.0 * V / (std::sqrt(2.0 * V + g.eps) + g.seps);
                }

                const double sq = std::sqrt(2.0 * V + g.eps);
                const double invSq = 1.0 / sq;
                double sa = 0.0, sd = 0.0, s0 = 0.0, sdr = 0.0;
                for (std::size_t x = 0; x < m; ++x) {
                    if (g.active[x] == 0)
                        continue;
                    const double D = 1.0 / (1.0 + g.sP[x]);
                    const double gx = F[x] * invSq;
                    dinv[x] = D;
                    gr[x] = gx;
                    qh[x] = rhs[x] * D;
                    sa += gx * qh[x];
                    sd += gx * (D * gx);
                    s0 += gx * qml[x];
                    sdr += gx * (D * F[x]);
                }

                const double delta = 2.0 * V / (sq + g.seps);
                const double u = 1.0 + (g.phi - delta) * invSq;
                const double gq = (sa - (sdr * u - 0.25 * sd * s0)) / (1.0 + 0.25 * sd);

                bool sane = std::isfinite(gq);
                for (std::size_t x = 0; x < m; ++x) {
                    if (g.active[x] == 0)
                        continue;
                    const double qNext = qh[x] - dinv[x] * (F[x] * u - 0.25 * s0 * gr[x]) - 0.25 * dinv[x] * gr[x] * gq;
                    qp[x] = qNext;
                    if (!std::isfinite(qNext) || std::abs(qNext) > 1e4)
                        sane = false;
                }
                const double phiNext = g.phi + 0.5 * (gq - s0);
                if (!sane || !std::isfinite(phiNext)) {
                    // Hard backstop: never emit NaN/Inf.
                    std::fill(g.q.begin(), g.q.end(), 0.0);
                    std::fill(g.qm.begin(), g.qm.end(), 0.0);
                    g.phi = 0.0;
                    g.eps = g.epsFloor;
                    g.seps = std::sqrt(g.eps);
                    continue;
                }
                g.phi = phiNext;
            }

            // Acceleration readout eliminates 63-125 Hz combination tones (ticket 23).
            for (std::size_t x = 0; x < m; ++x) {
                if (g.active[x] == 0)
                    continue;
                yAcc += g.accGain[x] * (2.0 * ql[x] - qp[x] - qml[x]);
                g.qm[x] = ql[x];
                g.q[x] = qp[x];
            }
        }
        return yAcc;
    }

    void renderSpan(float* out, int length)
    {
        for (int n = 0; n < length; ++n)
            attenuation_[std::size_t(n)] = choke_.next();
        const float* att = attenuation_[std::size_t(length - 1)] != 1.0f ? attenuation_.data() : nullptr;

        // Uncoupled main modes + bell modes into out.
        bank_.render(mainRange_, length, {.out = out, .att = att});
        if (bellRings_)
            bank_.render(bellRange_, length, {.out = out, .accumulate = true, .att = att});

        // Wash table scaled by washLevel.
        if (washLevel_ > 0.0f) {
            bank_.render(washRange_, length, {.out = washBuf_.data(), .att = att});
            const float wl = washLevel_;
            for (int n = 0; n < length; ++n)
                out[n] += wl * washBuf_[std::size_t(n)];
        } else {
            // Still advance wash phasors so raising washLevel mid-ring stays consistent.
            bank_.render(washRange_, length, {.out = washBuf_.data(), .att = att});
        }

        // SAV coupled modes + stick tick.
        if (savHasEnergy_) {
            for (int n = 0; n < length; ++n) {
                const double ca = double(attenuation_[std::size_t(n)]);
                if (ca != appliedChokeAtt_) {
                    appliedChokeAtt_ = ca;
                    updateSavChokeDamping(ca);
                }
                const double ySav = stepSavSample();
                out[n] += float(ySav) + tick_.next();
            }
        } else {
            for (int n = 0; n < length; ++n)
                out[n] += tick_.next();
        }
    }

    const std::shared_ptr<const DrumData> owner_;  // declared first so runtime-loaded DrumData outlives data_
    const DrumData& data_;
    const SavMods mods_;
    bool prepared_ = false;
    double sampleRate_ = 48000.0;
    int maxBlockSize_ = 0;

    // Linear ModalBank (uncoupled main modes + wash + bell) and metadata.
    ModalBank bank_;
    ModeRange mainRange_{}, washRange_{}, bellRange_{};
    std::vector<ModeDef> bankModes_;
    std::vector<std::uint32_t> bankRow_;
    std::vector<int> mainToBank_;
    std::vector<float> unitR_, unitI_;
    std::vector<unsigned char> high_, isWash_;
    std::vector<double> washLow_, ringWeight_;
    std::array<std::vector<float>, kSpots> spotGain_;
    std::vector<RingPair> ringPairs_;
    double mainEnergy_ = 0.0;
    double highEnergy_ = 0.0;
    std::vector<float> strikeGain_;
    std::vector<float> bankStrikeGain_;

    // Prebuilt SAV topologies (0 = Balanced, 1 = Wide, 2 = Chaotic).
    std::array<SavTopology, kTopologyCount> topologies_;
    std::size_t activeTopology_ = 0;

    // Shared cymbal helpers.
    ChokeRamp choke_;
    TickVoice tick_;
    Silence silence_;

    // Fixed-size per-span scratch buffers (allocation-free render).
    std::array<float, std::size_t(kControlBlock)> attenuation_{};
    std::array<float, std::size_t(kControlBlock)> washBuf_{};

    // Cached runtime parameters.
    double appliedTuning_ = -1.0;
    float appliedDecayScale_ = -1.0f;
    double appliedChokeAtt_ = 1.0;
    bool appliedCouplingOn_ = true;
    double appliedDrive_ = -1.0;
    double appliedBloomSpeed_ = -1.0;
    double appliedTensionGlide_ = -1.0;
    float washLevel_ = 1.0f;

    int controlRemaining_ = 0;
    bool bellRings_ = false;
    bool savHasEnergy_ = false;
    bool idle_ = false;
};

} // namespace

std::unique_ptr<DrumModel> createModalCymbalSavModel(std::shared_ptr<const DrumData> data, std::string* /*errorOut*/)
{
    return std::make_unique<ModalCymbalSavModel>(std::move(data));
}

} // namespace drum::models
