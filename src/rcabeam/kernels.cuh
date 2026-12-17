// Device helpers shared by core.cu and ensemble.cu: complex arithmetic, the RCA
// delay and aperture rules, and fast-time interpolation.
#pragma once

#include <cuda_runtime.h>

namespace {
__device__ float2 add(float2 a, float2 b) {
  return make_float2(a.x + b.x, a.y + b.y);
}
__device__ float2 mul(float2 a, float2 b) {
  return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ float norm2(float2 a) { return a.x * a.x + a.y * a.y; }
// Signed square root a / sqrt(|a|), zero at zero.
__device__ float2 root(float2 a) {
  float m = hypotf(a.x, a.y);
  float w = m > 0 ? rsqrtf(m) : 0;
  return make_float2(a.x * w, a.y * w);
}

// Dynamic receive aperture: an element at lateral distance dv from a voxel at
// depth z is used within z / (2 fn); fn <= 0 uses every element.
__device__ bool receive_active(float dv, float z, float fn) {
  return fn <= 0 || fabsf(dv) <= z / (2 * fn);
}
// Travel time from a voxel at depth z to a line element at lateral distance dv.
__device__ float receive_delay(float z, float dv, float c) {
  return sqrtf(z * z + dv * dv) / c;
}
// Arrival time of a plane wave of steering sine sn and cosine cs at depth z and
// position u along the steered axis.
__device__ float transmit_delay(float z, float u, float sn, float cs, float c) {
  return (z * cs + u * sn) / c;
}

// Fast-time interpolation of baseband IQ. All modes accept the same samples as
// linear interpolation (0 <= index <= ns - 1); taps beyond either end repeat the
// nearest valid sample.
constexpr int INTERPOLATION_NEAREST = 0;
constexpr int INTERPOLATION_LINEAR = 1;
constexpr int INTERPOLATION_CUBIC = 2;

template <int INTERP>
__host__ __device__ constexpr int interpolation_taps() {
  return INTERP == INTERPOLATION_NEAREST  ? 1
         : INTERP == INTERPOLATION_LINEAR ? 2
                                          : 4;
}

// Sample row read by tap `tap` for an index whose integer part is i0 and
// fractional part is w.
template <int INTERP>
__device__ int tap_row(int tap, int i0, float w, int ns) {
  if constexpr (INTERP == INTERPOLATION_NEAREST) {
    return min(i0 + (w >= 0.5f ? 1 : 0), ns - 1);
  } else if constexpr (INTERP == INTERPOLATION_LINEAR) {
    return tap == 0 ? i0 : min(i0 + 1, ns - 1);
  } else {
    return tap == 0   ? max(i0 - 1, 0)
           : tap == 1 ? i0
           : tap == 2 ? min(i0 + 1, ns - 1)
                      : min(i0 + 2, ns - 1);
  }
}

// Catmull-Rom spline (cubic Hermite with tangents (p2 - p0) / 2) through p1
// and p2, as used by other open-source RCA beamformers:
// https://cubic.org/docs/hermite.htm
__device__ float2 catmull_rom(float2 p0, float2 p1, float2 p2, float2 p3,
                              float t) {
  float ax = 0.5f * (3.f * (p1.x - p2.x) - p0.x + p3.x);
  float ay = 0.5f * (3.f * (p1.y - p2.y) - p0.y + p3.y);
  float bx = p0.x - 2.5f * p1.x + 2.f * p2.x - 0.5f * p3.x;
  float by = p0.y - 2.5f * p1.y + 2.f * p2.y - 0.5f * p3.y;
  float cx = 0.5f * (p2.x - p0.x), cy = 0.5f * (p2.y - p0.y);
  return make_float2(fmaf(fmaf(fmaf(ax, t, bx), t, cx), t, p1.x),
                     fmaf(fmaf(fmaf(ay, t, by), t, cy), t, p1.y));
}

// Value at fractional index i0 + w, with 0 <= i0 + w <= ns - 1; `load(row)`
// returns the sample at an integer row.
template <int INTERP, typename Load>
__device__ float2 interpolate_rows(Load load, int i0, float w, int ns) {
  if constexpr (INTERP == INTERPOLATION_NEAREST) {
    return load(tap_row<INTERP>(0, i0, w, ns));
  } else if constexpr (INTERP == INTERPOLATION_LINEAR) {
    float2 a = load(tap_row<INTERP>(0, i0, w, ns)),
           b = load(tap_row<INTERP>(1, i0, w, ns));
    return make_float2(fmaf(w, b.x - a.x, a.x), fmaf(w, b.y - a.y, a.y));
  } else {
    return catmull_rom(
        load(tap_row<INTERP>(0, i0, w, ns)), load(tap_row<INTERP>(1, i0, w, ns)),
        load(tap_row<INTERP>(2, i0, w, ns)), load(tap_row<INTERP>(3, i0, w, ns)),
        w);
  }
}
} // namespace
