#pragma once

// 32x32 circular disc grid shared by FdtdSurface and WaveguideMesh (units = disc radius).
// Boundary nodes tie to the true circle with spring stiffness min(1/d, 2) so the first 10 modes match
// Bessel zeros within 0.6% without increasing the Laplacian row-sum stability bound.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace drum::models {

inline constexpr int kNodesAcross = 32;
inline constexpr int kGhost = 2;  // rows and columns of still nodes on each side
inline constexpr int kGridStride = kNodesAcross + 2 * kGhost;
inline constexpr int kGridCells = kGridStride * kGridStride;
inline constexpr double kSpacing = 2.0 / kNodesAcross;
static_assert(kGridStride % 4 == 0);

// The square root of the smallest eigenvalue of minus this grid's Laplacian, tied at the rim: the disc's own is the first
// zero of J0, 2.4048. A membrane with wave speed c sounds at c * kFundamentalRoot / (2 pi).
inline constexpr double kFundamentalRoot = 2.399913;

template <class T>
using GridField = std::array<T, std::size_t(kGridCells)>;

// The node indices [begin, end), in whole groups of four: one row's, or several rows' with the few still nodes between them.
struct GridSpan {
    int begin = 0;
    int end = 0;
};

// The grid Models' inner loop: body(n) for every node of the rows, four at a time in NEON registers. The bodies are plain
// arithmetic on arrays that the compiler vectorizes; what the pragma promises it is that no node's result is read by
// another's in the same pass. (No unrolling beyond that: the leftovers of a short row would run one by one.)
template <class Body>
inline void forNodes(const std::vector<GridSpan>& rows, Body body)
{
    for (const GridSpan& row : rows) {
#if defined(__clang__)
#pragma clang loop vectorize(assume_safety) interleave_count(1)
#endif
        for (std::ptrdiff_t n = row.begin; n < row.end; ++n)
            body(n);
    }
}

// The sum of body(n) over the rows, in four running sums, so that it vectorizes without reordering anything by itself.
template <class T, class Body>
inline double sumNodes(const std::vector<GridSpan>& rows, Body body)
{
    double sum = 0.0;
    for (const GridSpan& row : rows) {
        T lanes[4] = {};
        for (std::ptrdiff_t n = row.begin; n < row.end; n += 4)
            for (std::ptrdiff_t j = 0; j < 4; ++j)
                lanes[j] += body(n + j);
        sum += double((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]));
    }
    return sum;
}

class SurfaceGrid {
public:
    SurfaceGrid()
    {
        constexpr double kInside = 1.0 - 0.25 * kSpacing;  // a node closer to the rim than this would hardly move
        for (int j = 0; j < kGridStride; ++j)
            for (int i = 0; i < kGridStride; ++i)
                inside[at(j, i)] = std::hypot(coordinate(i), coordinate(j)) < kInside ? 1.0 : 0.0;
        for (int j = 1; j + 1 < kGridStride; ++j) {
            int first = kGridStride, last = -1;
            for (int i = 1; i + 1 < kGridStride; ++i) {
                const std::size_t n = at(j, i);
                if (inside[n] == 0.0)
                    continue;
                first = std::min(first, i);
                last = i;
                ++nodes;
                const double x = std::fabs(coordinate(i)), y = std::fabs(coordinate(j));
                const double gapX = (std::sqrt(1.0 - y * y) - x) / kSpacing;
                const double gapY = (std::sqrt(1.0 - x * x) - y) / kSpacing;
                double rim = 0.0;
                for (const auto& [neighbour, gap] : {std::pair{at(j, i - 1), gapX}, std::pair{at(j, i + 1), gapX},
                                                     std::pair{at(j - 1, i), gapY}, std::pair{at(j + 1, i), gapY}}) {
                    if (inside[neighbour] != 0.0)
                        neighbours[n] += 1.0;
                    else
                        rim += std::min(1.0 / gap, 2.0);
                }
                rimTies[n] = rim;
                if (rim > 0.0)
                    rimNodes.push_back(int(n));
            }
            if (last < 0)
                continue;
            const int row = j * kGridStride;
            innerRows.push_back({row + first / 4 * 4, row + (last + 4) / 4 * 4});
        }
        // One row and one column more on each side: the still nodes just outside the rim.
        for (std::size_t r = 0; r < innerRows.size() + 2; ++r) {
            int first = kGridStride, last = 0;
            for (std::size_t near = r > 2 ? r - 2 : 0; near <= r && near < innerRows.size(); ++near) {
                first = std::min(first, innerRows[near].begin % kGridStride);
                last = std::max(last, (innerRows[near].end - 1) % kGridStride);
            }
            const int row = (innerRows.front().begin / kGridStride - 1 + int(r)) * kGridStride;
            outerRows.push_back({row + (first - 1) / 4 * 4, row + std::min(kGridStride, (last + 5) / 4 * 4)});
        }
        join(innerRows);
        join(outerRows);
    }

    static constexpr std::size_t at(int row, int column) { return std::size_t(row * kGridStride + column); }
    static constexpr double coordinate(int index) { return (double(index - kGhost) - 0.5 * (kNodesAcross - 1)) * kSpacing; }

    // A Strike's footprint: a Gaussian of standard deviation `width` around (radius, angle), its values adding up to the
    // number of moving nodes. So pushing it at speed 1 gives the disc the momentum of moving as a whole at speed 1.
    void footprint(double radius, double angle, double width, GridField<float>& shape) const
    {
        const double x = radius * std::cos(angle), y = radius * std::sin(angle);
        std::array<double, std::size_t(kGridStride)> gx{}, gy{};
        for (int i = 0; i < kGridStride; ++i) {
            const double dx = (coordinate(i) - x) / width, dy = (coordinate(i) - y) / width;
            gx[std::size_t(i)] = std::exp(-0.5 * dx * dx);
            gy[std::size_t(i)] = std::exp(-0.5 * dy * dy);
        }
        double sum = 0.0;
        for (int j = 0; j < kGridStride; ++j)
            for (int i = 0; i < kGridStride; ++i) {
                const std::size_t n = at(j, i);
                const double g = inside[n] * gx[std::size_t(i)] * gy[std::size_t(j)];
                shape[n] = float(g);
                sum += g;
            }
        const float scale = float(double(nodes) / std::max(sum, 1e-30));
        for (float& s : shape)
            s *= scale;
    }

    // Takes `share` of the footprint's mean away. What a stand does for a surface with a free rim: a Strike rings it, but
    // doesn't send it flying.
    void hold(GridField<float>& shape, double share) const
    {
        double sum = 0.0;
        for (float s : shape)
            sum += double(s);
        const double mean = share * sum / double(nodes);
        for (std::size_t n = 0; n < shape.size(); ++n)
            shape[n] = float(double(shape[n]) - mean * inside[n]);
    }

    GridField<double> inside{};      // 1 for a node that moves, else 0
    GridField<double> neighbours{};  // how many of its four neighbours move
    GridField<double> rimTies{};     // the summed stiffness of its ties to the rim, in whole springs: at most 2 for each
                                     // of the 4 - neighbours that don't move
    std::vector<int> rimNodes;       // the nodes with a tie
    std::vector<GridSpan> innerRows;  // spans that hold every moving node
    std::vector<GridSpan> outerRows;  // and the still ones around them
    int nodes = 0;                    // moving nodes

private:
    // Runs over the gap between two rows where that is quicker than ending one loop and starting another.
    static void join(std::vector<GridSpan>& rows)
    {
        std::vector<GridSpan> joined;
        for (const GridSpan& row : rows) {
            if (!joined.empty() && row.begin - joined.back().end <= 16)
                joined.back().end = row.end;
            else
                joined.push_back(row);
        }
        rows = std::move(joined);
    }
};

// Four nodes and their weights: a readout at any point of the disc.
struct Taps {
    std::array<int, 4> node{};
    std::array<float, 4> weight{};

    static Taps at(double radius, double angle)
    {
        const double column = radius * std::cos(angle) / kSpacing + 0.5 * (kNodesAcross - 1) + kGhost;
        const double row = radius * std::sin(angle) / kSpacing + 0.5 * (kNodesAcross - 1) + kGhost;
        const int i = int(std::floor(column)), j = int(std::floor(row));
        const double fx = column - i, fy = row - j;
        const int n = j * kGridStride + i;
        return {{n, n + 1, n + kGridStride, n + kGridStride + 1},
                {float((1.0 - fx) * (1.0 - fy)), float(fx * (1.0 - fy)), float((1.0 - fx) * fy), float(fx * fy)}};
    }
    template <class T>
    float read(const GridField<T>& field) const
    {
        float sum = 0.0f;
        for (std::size_t t = 0; t < 4; ++t)
            sum += weight[t] * float(field[std::size_t(node[t])]);
        return sum;
    }
};

} // namespace drum::models
