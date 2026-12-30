// The GPU keep-busy filler's kernel (PROJECT_SPEC.md §3 rule 6), used only when MetalBridge's filler is on.
// Ported from crash-cymbal ticket 07's `spin_chunk` (.scratch/crash-cymbal/prototypes/07-step2-stall/kernels.metal):
// a dependent FMA chain per thread, `iters` long, so each dispatch is a few microseconds of real ALU work that the
// compiler cannot fold away.
#include <metal_stdlib>
using namespace metal;

kernel void keep_busy_spin(device float*  out   [[buffer(0)]],
                           constant uint& iters [[buffer(1)]],
                           uint tid [[thread_position_in_grid]])
{
    float a = float(tid) * 1e-7f;
    float b = 1.0f - a;
    for (uint i = 0; i < iters; ++i) {
        a = fma(a, 0.99991f, 1e-5f);
        b = fma(b, 0.99993f, a);
    }
    out[tid] = a + b;
}
