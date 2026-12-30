#pragma once

#include <cstdint>

namespace drum {

enum class ShellKind : std::uint8_t { Kick, Snare, TomHigh, TomMid, TomFloor };

// Mix-in for Models that accept sympathetic bleed from other drums (discovered once off-thread via dynamic_cast).
class SympatheticInput {
public:
    virtual ~SympatheticInput() = default;

    // Sets mono bleed buffer for the next render() call only (valid until render() returns; nullptr disables).
    // Call on the render thread before render(). Exclude the drum's own output; do not skip render() when non-null.
    virtual void setSympatheticInput(const float* mono) noexcept = 0;
};

} // namespace drum
