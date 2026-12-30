#pragma once

// Enables arm64 FPCR.FZ (flush denormals to zero) for the current scope so decaying tails don't stall.

#include <cstdint>

namespace drum {

class ScopedFlushDenormals {
public:
    ScopedFlushDenormals()
    {
#if defined(__aarch64__)
        saved_ = __builtin_arm_rsr64("fpcr");
        __builtin_arm_wsr64("fpcr", saved_ | (std::uint64_t(1) << 24));  // FPCR.FZ
#endif
    }
    ~ScopedFlushDenormals()
    {
#if defined(__aarch64__)
        __builtin_arm_wsr64("fpcr", saved_);
#endif
    }
    ScopedFlushDenormals(const ScopedFlushDenormals&) = delete;
    ScopedFlushDenormals& operator=(const ScopedFlushDenormals&) = delete;

private:
    std::uint64_t saved_ = 0;
};

} // namespace drum
