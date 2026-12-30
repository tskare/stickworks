// Phase 0 proof-of-life kernel (PROJECT_SPEC.md §4, Phase 0): one thread per output sample. The CPU has already
// worked out each sample's phase and amplitude (Strikes, Chokes and the 440 Hz phase advance happen there, sample by
// sample), so the GPU's output depends only on per-sample inputs and is identical at any host block size.
#include <metal_stdlib>
using namespace metal;

kernel void sine_render(device const float* phases [[buffer(0)]],
                        device const float* amps   [[buffer(1)]],
                        device float*       out    [[buffer(2)]],
                        constant uint&      count  [[buffer(3)]],
                        uint gid [[thread_position_in_grid]])
{
    if (gid >= count)
        return;
    out[gid] = amps[gid] * sin(phases[gid]);
}
