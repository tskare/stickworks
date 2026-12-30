#pragma once

// Offline-generated shell Mode data (assets/mode_tables/shell_*/ via tools/shell_data_gen).

#include <span>

namespace drum::shells {

// Circular drumhead mode (m nodal diameters, n nodal circles): J_m(root * r / R) * cos/sin(m * (theta - angle)).
struct HeadMode {
    int m = 0;
    int n = 1;
    bool second = false;      // sine partner of lug-split doublet
    double root = 0.0;        // n-th zero of J_m
    double ratio = 1.0;       // frequency relative to (0,1)
    double angle = 0.0;       // radians
    double decay = 0.0;       // 1/s on coated head; 0 = use parametric head law
    double level = 1.0;       // multiplier relative to parametric law (wires off)
    double levelWired = 1.0;  // multiplier with snare wires engaged
    double wires = 0.0;       // snare-wire coupling weight
};

struct TableMode {
    double freqHz = 0.0;
    double decayPerSecond = 0.0;
    double level = 0.0;
    double phaseRad = 0.0;
};

// modes[0] on each head is always (0,1).
struct ShellData {
    std::span<const HeadMode> batter;
    std::span<const HeadMode> resonant;
};

const ShellData& kick();
const ShellData& snare();
const ShellData& tomHigh();
const ShellData& tomMid();
const ShellData& tomFloor();

std::span<const TableMode> snareHoop();

} // namespace drum::shells
