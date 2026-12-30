// Shared C++/MSL structs for modal_cymbal (plain 4-byte fields for identical layout).
#pragma once

#ifdef __METAL_VERSION__
typedef uint cymbal_uint;
#else
#include <cstdint>
typedef std::uint32_t cymbal_uint;
#endif

#define CYMBAL_STAGES 4
#define CYMBAL_THREADGROUP 64
#define CYMBAL_SIMD 32
#define CYMBAL_MAX_SEGMENT 256

struct CymbalModeConst {
    float crBare, srBare;  // r*cos(w*dt), r*sin(w*dt) at current Decay, before drain
    float drainW;
    float driveFd;         // driveLevel * AR(1) noise factor
    float rqc, rqs;        // noise resonator pole
    float unitR, unitI;    // level * e^{i * phase}
    int driveStage;        // 0..3 for Stages 2..5, -1 otherwise
};

struct CymbalModeState {
    float zr, zi;
    float qr, qi;
    float beta;
    cymbal_uint noise;
};

struct CymbalControl {
    float gamma;
    float bath;
    float held[CYMBAL_STAGES];
    float drive[CYMBAL_STAGES];
    float fillAmp[CYMBAL_STAGES];
};

struct CymbalTickParams {
    float stage1Reference;
    float gammaMax, hillP, halfP;
    float bathRate, bathLeak;
    float bathKeep, tauBath;
    float stageRate, stageLeak;
    float stageKeep, tauStage;
    float stagePeak[CYMBAL_STAGES];
    float stageM[CYMBAL_STAGES];
    float gain[CYMBAL_STAGES];
    float fillScale[CYMBAL_STAGES];
    float knee, fillQ, fillCap;
    cymbal_uint stage1Count;
    cymbal_uint segment;
};

struct CymbalSegmentParams {
    cymbal_uint start;
    cymbal_uint length;  // <= CYMBAL_MAX_SEGMENT
    cymbal_uint strikeBegin, strikeEnd;
    cymbal_uint modeCount;
    cymbal_uint stride;  // maxBlockSize (partial-sum row stride)
    cymbal_uint bloomOn;
    cymbal_uint tickAtStart;
    cymbal_uint choking;
    float dt;
    float noiseInput;
};

struct CymbalSumParams {
    cymbal_uint start, length;
    cymbal_uint simdCount;
    cymbal_uint stride;
};
