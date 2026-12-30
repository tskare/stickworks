// Deterministic GPU modal cymbal kernels:
//   cymbal_control  - Stage 1 energy reduction + Bloom cascade (1 SIMD-group per control tick)
//   cymbal_advance  - per-Mode stepping + per-SIMD-group partial sums (1 thread per Mode)
//   cymbal_sum      - fixed-order reduction of partial sums (1 thread per sample, no float atomics)
#include <metal_stdlib>
#include "ModalCymbalShared.h"
using namespace metal;

// Prototype 33's per-Mode noise, as in ModalCymbal.h.
constant uint kLcgMul = 1664525u;
constant uint kLcgAdd = 1013904223u;
constant float kUniformScale = 3.4641016151377544f / 4294967296.0f;
constant float kUniformOffset = 1.7320508075688772f;
constant uint kNoStrike = 0xffffffffu;

// A stage's saturating curve (ModalCymbal.h, stageCurve), in float.
static float stageCurve(float x, float m, float knee)
{
    if (x <= 1e-18f)
        return 0.0f;
    if (fabs(m - 1.0f) < 1e-6f)
        return x;
    const float xdm = precise::pow(x, m - 1.0f);
    return x * (xdm * (1.0f + knee)) / (xdm + knee);
}

// The drain's per-sample factor, exp(-x): ModalCymbal.h's drainFactor, operation for operation, so both Models
// multiply the same coefficient bits.
static float drainFactor(float x)
{
    if (x <= 0.0f)
        return 1.0f;
    if (x < 0.05f)
        return 1.0f - x * (1.0f - x * (0.5f - x * (1.0f / 6.0f - x * (1.0f / 24.0f - x * (1.0f / 120.0f)))));
    return precise::exp(-x);
}

// Once per control block, from the state at its start (ModalCymbal.h, cascadeTick): Stage 1's energy over its
// reference sets the drain rate; the drained power fills the bath, whose outflow runs through the four stages.
kernel void cymbal_control(device const CymbalModeState* state     [[buffer(0)]],
                           device const cymbal_uint*     stage1    [[buffer(1)]],
                           device CymbalControl&         control   [[buffer(2)]],
                           device float*                 segFill   [[buffer(3)]],
                           constant CymbalTickParams&    p         [[buffer(4)]],
                           uint lane [[thread_index_in_simdgroup]])
{
    // Each lane sums its share of Stage 1 in list order; simd_sum then adds the lanes in the hardware's fixed order.
    float e = 0.0f;
    for (uint i = lane; i < p.stage1Count; i += CYMBAL_SIMD) {
        const CymbalModeState s = state[stage1[i]];
        e += 0.5f * (s.zr * s.zr + s.zi * s.zi);
    }
    const float e1 = simd_sum(e) / p.stage1Reference;
    if (lane != 0)
        return;

    const float ep = precise::pow(max(e1, 0.0f), p.hillP);
    const float gamma = p.gammaMax * ep / (ep + p.halfP);
    const float power = 2.0f * gamma * e1;
    float bath = control.bath * p.bathKeep + (power / p.bathRate) * p.bathLeak;
    float flow = bath / p.tauBath;
    control.gamma = gamma;
    control.bath = bath;
    for (uint s = 0; s < CYMBAL_STAGES; ++s) {
        const float held = control.held[s] * p.stageKeep + (flow / p.stageRate) * p.stageLeak;
        control.held[s] = held;
        flow = held / p.tauStage;
        const float curved = stageCurve(flow / p.stagePeak[s], p.stageM[s], p.knee);
        const float root = sqrt(curved);
        control.drive[s] = p.gain[s] * root;
        const float boostRaw = precise::pow(curved, p.fillQ);
        const float boost = p.fillCap * boostRaw / (p.fillCap + max(0.0f, boostRaw - 1.0f));
        const float fill = p.fillScale[s] * root * boost;
        control.fillAmp[s] = fill;
        segFill[p.segment * CYMBAL_STAGES + s] = fill;
    }
}

// Specializing on kStrikes/kChoking avoids branch overhead on steady-state segments (~25% faster on M2 Pro).
// Explicit fma() calls keep rounding identical across the four specializations so block size doesn't alter output.
template <bool kStrikes, bool kChoking>
static void advance(thread CymbalModeState& s, const CymbalModeConst c, float cr, float sr, bool driven,
                    constant CymbalSegmentParams& seg, uint length, const threadgroup float* att,
                    device const cymbal_uint* strikeOffset, device const float* strikeGain, device float* out, uint k,
                    uint lane)
{
    const float beta = s.beta;
    const float input = seg.noiseInput;
    uint strike = seg.strikeBegin;
    // No sample index reaches kNoStrike, so the Strike loop ends at the segment's last Strike.
    uint strikeAt = kStrikes ? strikeOffset[strike] - seg.start : kNoStrike;
    float zr = s.zr;
    float zi = s.zi;
    float qr = s.qr;
    float qi = s.qi;
    uint noise = s.noise;
    for (uint n = 0; n < length; ++n) {
        if (kStrikes) {
            while (strikeAt == n) {
                const float g = strikeGain[strike * seg.modeCount + k];
                zr = fma(g, c.unitR, zr);
                zi = fma(g, c.unitI, zi);
                ++strike;
                strikeAt = strike < seg.strikeEnd ? strikeOffset[strike] - seg.start : kNoStrike;
            }
        }
        const float a = zr;
        const float b = zi;
        const float sum = simd_sum(a);
        if (lane == 0)
            out[n] = sum;
        const float at = kChoking ? att[n] : 1.0f;
        if (driven) {
            // The Mode's noise: two fresh unit-variance draws through its resonator.
            uint x = noise * kLcgMul + kLcgAdd;
            const float ur = fma(float(x ^ (x >> 16)), kUniformScale, -kUniformOffset);
            x = x * kLcgMul + kLcgAdd;
            const float ui = fma(float(x ^ (x >> 16)), kUniformScale, -kUniformOffset);
            noise = x;
            const float nqr = (c.rqc * qr - c.rqs * qi) + input * ur;
            const float nqi = (c.rqs * qr + c.rqc * qi) + input * ui;
            qr = nqr;
            qi = nqi;
            zr = fma(beta, nqr, at * fma(cr, a, -(sr * b)));
            zi = fma(beta, nqi, at * fma(sr, a, cr * b));
        } else {
            zr = at * fma(cr, a, -(sr * b));
            zi = at * fma(sr, a, cr * b);
        }
    }
    s.zr = zr;
    s.zi = zi;
    s.qr = qr;
    s.qi = qi;
    s.noise = noise;
}

// One segment: every Mode through its samples.
kernel void cymbal_advance(device CymbalModeState*         state        [[buffer(0)]],
                           device const CymbalModeConst*   consts       [[buffer(5)]],
                           device const CymbalControl&     control      [[buffer(2)]],
                           device const float*             attenuation  [[buffer(6)]],
                           device const cymbal_uint*       strikeOffset [[buffer(7)]],
                           device const float*             strikeGain   [[buffer(8)]],
                           device float*                   partial      [[buffer(9)]],
                           constant CymbalSegmentParams&   seg          [[buffer(10)]],
                           uint k     [[thread_position_in_grid]],
                           uint local [[thread_index_in_threadgroup]],
                           uint group [[threadgroup_position_in_grid]],
                           uint sgi   [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    const uint length = min(seg.length, uint(CYMBAL_MAX_SEGMENT));  // the host never sends more
    const bool strikes = seg.strikeBegin < seg.strikeEnd;
    const bool choking = seg.choking != 0;

    // The Choke's per-sample factor is the same for every Mode: staged once in threadgroup memory, so the loop
    // doesn't reload it after each partial-sum store (crash-cymbal ticket 08).
    threadgroup float att[CYMBAL_MAX_SEGMENT];
    if (choking) {
        for (uint i = local; i < length; i += CYMBAL_THREADGROUP)
            att[i] = attenuation[seg.start + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const CymbalModeConst c = consts[k];
    CymbalModeState s = state[k];
    const float d = drainFactor(c.drainW * control.gamma * seg.dt);
    const float cr = c.crBare * d;
    const float sr = c.srBare * d;
    if (seg.tickAtStart != 0)
        s.beta = c.driveStage >= 0 ? control.drive[c.driveStage] * c.driveFd : 0.0f;
    const bool driven = seg.bloomOn != 0 && c.driveStage >= 0;
    const uint row = (group * CYMBAL_THREADGROUP) / CYMBAL_SIMD + sgi;
    device float* out = partial + row * seg.stride + seg.start;

    if (!strikes && !choking)
        advance<false, false>(s, c, cr, sr, driven, seg, length, att, strikeOffset, strikeGain, out, k, lane);
    else if (!choking)
        advance<true, false>(s, c, cr, sr, driven, seg, length, att, strikeOffset, strikeGain, out, k, lane);
    else if (!strikes)
        advance<false, true>(s, c, cr, sr, driven, seg, length, att, strikeOffset, strikeGain, out, k, lane);
    else
        advance<true, true>(s, c, cr, sr, driven, seg, length, att, strikeOffset, strikeGain, out, k, lane);
    state[k] = s;
}

// The block's output: each sample's SIMD-group sums, added in row order.
kernel void cymbal_sum(device const float*        partial [[buffer(9)]],
                       device float*              out     [[buffer(11)]],
                       constant CymbalSumParams&  p       [[buffer(12)]],
                       uint i [[thread_position_in_grid]])
{
    if (i >= p.length)
        return;
    const uint n = p.start + i;
    float acc = 0.0f;
    for (uint row = 0; row < p.simdCount; ++row)
        acc += partial[row * p.stride + n];
    out[n] = acc;
}
