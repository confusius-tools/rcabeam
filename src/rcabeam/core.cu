#include "rcabeam.h"
#include "kernels.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

static rcabeam_status launch_status() {
  return cudaGetLastError() == cudaSuccess ? RCABEAM_SUCCESS
                                           : RCABEAM_ERROR_CUDA;
}

const char *rcabeam_status_string(rcabeam_status status) {
  switch (status) {
  case RCABEAM_SUCCESS:
    return "success";
  case RCABEAM_ERROR_CUDA:
    return "cuda error";
  case RCABEAM_ERROR_ARGUMENT:
    return "invalid argument";
  }
  return "unknown error";
}

__global__ void opw_kernel(const float2 *iq, float2 *out, size_t n_voxels,
                           size_t n_angles, size_t n_frames) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  size_t n = n_voxels * n_frames;
  if (i >= n)
    return;
  size_t voxel = i / n_frames;
  size_t frame = i - voxel * n_frames;
  float2 acc = make_float2(0.0f, 0.0f);
  size_t base = voxel * n_angles * n_frames + frame;
  for (size_t angle = 0; angle < n_angles; ++angle) {
    acc = add(acc, iq[base + angle * n_frames]);
  }
  out[i] = acc;
}

__global__ void xdoppler_pd_kernel(const float2 *iq, float *out,
                                   size_t n_voxels, size_t n_angles,
                                   size_t n_frames, size_t rc_start,
                                   size_t rc_count, size_t cr_start,
                                   size_t cr_count) {
  size_t voxel = blockIdx.x * blockDim.x + threadIdx.x;
  if (voxel >= n_voxels)
    return;
  float2 mean = make_float2(0.0f, 0.0f);
  size_t base = voxel * n_angles * n_frames;
  for (size_t frame = 0; frame < n_frames; ++frame) {
    float2 rc = make_float2(0.0f, 0.0f);
    float2 cr = make_float2(0.0f, 0.0f);
    for (size_t a = 0; a < rc_count; ++a)
      rc = add(rc, iq[base + (rc_start + a) * n_frames + frame]);
    for (size_t a = 0; a < cr_count; ++a)
      cr = add(cr, iq[base + (cr_start + a) * n_frames + frame]);
    mean = add(mean, mul(rc, make_float2(cr.x, -cr.y)));
  }
  mean.x /= static_cast<float>(n_frames);
  mean.y /= static_cast<float>(n_frames);
  out[voxel] = hypotf(mean.x, mean.y);
}

__global__ void rc_fmas_pd_kernel(const float2 *iq, float *out, size_t n_voxels,
                                  size_t n_angles, size_t n_frames,
                                  size_t rc_start, size_t rc_count,
                                  size_t cr_start, size_t cr_count) {
  size_t voxel = blockIdx.x * blockDim.x + threadIdx.x;
  if (voxel >= n_voxels)
    return;
  float power = 0.0f;
  size_t base = voxel * n_angles * n_frames;
  for (size_t frame = 0; frame < n_frames; ++frame) {
    float2 rc = make_float2(0.0f, 0.0f);
    float2 cr = make_float2(0.0f, 0.0f);
    for (size_t a = 0; a < rc_count; ++a)
      rc = add(rc, root(iq[base + (rc_start + a) * n_frames + frame]));
    for (size_t a = 0; a < cr_count; ++a)
      cr = add(cr, root(iq[base + (cr_start + a) * n_frames + frame]));
    power += norm2(mul(rc, cr));
  }
  out[voxel] = power / static_cast<float>(n_frames);
}

rcabeam_status rcabeam_opw_device(const void *iq, void *out, size_t n_voxels,
                                  size_t n_angles, size_t n_frames) {
  if (iq == nullptr || out == nullptr || n_voxels == 0 || n_angles == 0 ||
      n_frames == 0)
    return RCABEAM_ERROR_ARGUMENT;
  int threads = 256;
  int blocks = static_cast<int>((n_voxels * n_frames + threads - 1) / threads);
  opw_kernel<<<blocks, threads>>>(static_cast<const float2 *>(iq),
                                  static_cast<float2 *>(out), n_voxels,
                                  n_angles, n_frames);
  return launch_status();
}

rcabeam_status rcabeam_xdoppler_pd_device(const void *iq, float *out,
                                          size_t n_voxels, size_t n_angles,
                                          size_t n_frames, size_t rc_start,
                                          size_t rc_count, size_t cr_start,
                                          size_t cr_count) {
  if (iq == nullptr || out == nullptr || n_voxels == 0 || n_angles == 0 ||
      n_frames == 0)
    return RCABEAM_ERROR_ARGUMENT;
  if (rc_start + rc_count > n_angles || cr_start + cr_count > n_angles)
    return RCABEAM_ERROR_ARGUMENT;
  int threads = 256;
  int blocks = static_cast<int>((n_voxels + threads - 1) / threads);
  xdoppler_pd_kernel<<<blocks, threads>>>(
      static_cast<const float2 *>(iq), out, n_voxels, n_angles, n_frames,
      rc_start, rc_count, cr_start, cr_count);
  return launch_status();
}

rcabeam_status rcabeam_rc_fmas_pd_device(const void *iq, float *out,
                                         size_t n_voxels, size_t n_angles,
                                         size_t n_frames, size_t rc_start,
                                         size_t rc_count, size_t cr_start,
                                         size_t cr_count) {
  if (iq == nullptr || out == nullptr || n_voxels == 0 || n_angles == 0 ||
      n_frames == 0)
    return RCABEAM_ERROR_ARGUMENT;
  if (rc_start + rc_count > n_angles || cr_start + cr_count > n_angles)
    return RCABEAM_ERROR_ARGUMENT;
  int threads = 256;
  int blocks = static_cast<int>((n_voxels + threads - 1) / threads);
  rc_fmas_pd_kernel<<<blocks, threads>>>(static_cast<const float2 *>(iq), out,
                                         n_voxels, n_angles, n_frames, rc_start,
                                         rc_count, cr_start, cr_count);
  return launch_status();
}

template <int INTERP>
__device__ __forceinline__ float2 delay_sample(
    const float2 *iq_ch, const float *scan_coords, const float *elements,
    const float *angles, const float *t_start, size_t n_samples,
    size_t n_channels, size_t n_angles, size_t voxel, size_t ch, size_t angle,
    int config, float c, float fs, float f_demod, float f_number) {
  float x = scan_coords[3 * voxel + 0];
  float z = scan_coords[3 * voxel + 1];
  float y = scan_coords[3 * voxel + 2];
  float dv = (config == 0 ? x : y) - elements[ch];
  if (!receive_active(dv, z, f_number))
    return make_float2(0.0f, 0.0f);
  float sn, cs;
  sincosf(angles[angle], &sn, &cs);
  float tau = transmit_delay(z, config == 0 ? y : x, sn, cs, c) +
              receive_delay(z, dv, c);
  float sample = (tau - t_start[angle]) * fs;
  if (!(sample >= 0 && sample <= n_samples - 1))
    return make_float2(0.0f, 0.0f);
  int i0 = static_cast<int>(floorf(sample));
  auto load = [&](int row) {
    return iq_ch[(static_cast<size_t>(row) * n_channels + ch) * n_angles + angle];
  };
  float2 val = interpolate_rows<INTERP>(load, i0, sample - static_cast<float>(i0),
                                        static_cast<int>(n_samples));
  float ph = 2.0f * CUDART_PI_F * f_demod * tau;
  sincosf(ph, &sn, &cs);
  return mul(val, make_float2(cs, sn));
}

template <int INTERP>
__global__ void delay_rca_channels_kernel(
    const float2 *iq_ch, const float *scan_coords, const float *elements,
    const float *angles, const float *t_start, float2 *out, size_t n_samples,
    size_t n_channels, size_t n_angles, size_t n_voxels, int config, float c,
    float fs, float f_demod, float f_number) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  size_t n = n_voxels * n_angles;
  if (i >= n)
    return;
  size_t voxel = i / n_angles;
  size_t angle = i - voxel * n_angles;
  float2 acc = make_float2(0.0f, 0.0f);
  for (size_t ch = 0; ch < n_channels; ++ch) {
    acc = add(acc, delay_sample<INTERP>(iq_ch, scan_coords, elements, angles, t_start,
                                 n_samples, n_channels, n_angles, voxel, ch,
                                 angle, config, c, fs, f_demod, f_number));
  }
  out[i] = acc;
}

static bool invalid_delay_args(const void *iq_ch, const float *scan_coords_m,
                               const float *elements_m, const float *angles_rad,
                               const float *t_start_s, const void *out,
                               size_t n_samples, size_t n_channels,
                               size_t n_angles, size_t n_voxels, int config,
                               int interpolation) {
  return iq_ch == nullptr || scan_coords_m == nullptr ||
         elements_m == nullptr || angles_rad == nullptr ||
         t_start_s == nullptr || out == nullptr || n_samples < 2 ||
         n_channels == 0 || n_angles == 0 || n_voxels == 0 ||
         (config != 0 && config != 1) || interpolation < 0 ||
         interpolation > 2;
}

// Launch KERNEL<interpolation>; the mode is a template argument, so each one is
// its own instantiation.
#define LAUNCH_DELAY(KERNEL, BLOCKS, ...)                                      \
  switch (interpolation) {                                                     \
  case INTERPOLATION_NEAREST:                                                  \
    KERNEL<INTERPOLATION_NEAREST><<<BLOCKS, threads>>>(__VA_ARGS__);           \
    break;                                                                     \
  case INTERPOLATION_LINEAR:                                                   \
    KERNEL<INTERPOLATION_LINEAR><<<BLOCKS, threads>>>(__VA_ARGS__);            \
    break;                                                                     \
  default:                                                                     \
    KERNEL<INTERPOLATION_CUBIC><<<BLOCKS, threads>>>(__VA_ARGS__);             \
  }

rcabeam_status rcabeam_delay_rca_channels_device(
    const void *iq_ch, const float *scan_coords_m, const float *elements_m,
    const float *angles_rad, const float *t_start_s, void *out,
    size_t n_samples, size_t n_channels, size_t n_angles, size_t n_voxels,
    int config, float sound_speed_m_s, float sampling_freq_hz,
    float demod_freq_hz, float f_number, int interpolation) {
  if (invalid_delay_args(iq_ch, scan_coords_m, elements_m, angles_rad,
                         t_start_s, out, n_samples, n_channels, n_angles,
                         n_voxels, config, interpolation))
    return RCABEAM_ERROR_ARGUMENT;
  int threads = 128;
  int blocks = static_cast<int>((n_voxels * n_angles + threads - 1) / threads);
  LAUNCH_DELAY(
      delay_rca_channels_kernel, blocks, static_cast<const float2 *>(iq_ch),
      scan_coords_m, elements_m, angles_rad, t_start_s,
      static_cast<float2 *>(out), n_samples, n_channels, n_angles, n_voxels,
      config, sound_speed_m_s, sampling_freq_hz, demod_freq_hz, f_number);
  return launch_status();
}

template <int INTERP>
__global__ void delay_rca_channel_sum_kernel(
    const float2 *iq_ch, const float *scan_coords, const float *elements,
    const float *angles, const float *t_start, float2 *channel_sum,
    size_t n_samples, size_t n_channels, size_t n_angles, size_t n_voxels,
    int config, float c, float fs, float f_demod, float f_number) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  size_t n = n_voxels * n_channels;
  if (i >= n)
    return;
  size_t voxel = i / n_channels;
  size_t ch = i - voxel * n_channels;
  float2 acc = make_float2(0.0f, 0.0f);
  for (size_t angle = 0; angle < n_angles; ++angle) {
    acc = add(acc, delay_sample<INTERP>(iq_ch, scan_coords, elements, angles, t_start,
                                 n_samples, n_channels, n_angles, voxel, ch,
                                 angle, config, c, fs, f_demod, f_number));
  }
  channel_sum[i] = acc;
}

__global__ void n_active_kernel(const float *scan_coords, const float *elements,
                                float *n_active, size_t n_channels,
                                size_t n_voxels, int config, float f_number) {
  size_t voxel = blockIdx.x * blockDim.x + threadIdx.x;
  if (voxel >= n_voxels)
    return;
  float x = scan_coords[3 * voxel + 0];
  float z = scan_coords[3 * voxel + 1];
  float y = scan_coords[3 * voxel + 2];
  float v_rx = config == 0 ? x : y;
  float count = 0.0f;
  for (size_t ch = 0; ch < n_channels; ++ch) {
    count += receive_active(v_rx - elements[ch], z, f_number) ? 1.0f : 0.0f;
  }
  n_active[voxel] = count;
}

rcabeam_status rcabeam_delay_rca_channel_data_device(
    const void *iq_ch, const float *scan_coords_m, const float *elements_m,
    const float *angles_rad, const float *t_start_s, void *channel_sum,
    void *angle_sum, float *n_active, size_t n_samples, size_t n_channels,
    size_t n_angles, size_t n_voxels, int config, float sound_speed_m_s,
    float sampling_freq_hz, float demod_freq_hz, float f_number,
    int interpolation) {
  if (invalid_delay_args(iq_ch, scan_coords_m, elements_m, angles_rad,
                         t_start_s, angle_sum, n_samples, n_channels, n_angles,
                         n_voxels, config, interpolation))
    return RCABEAM_ERROR_ARGUMENT;
  if (channel_sum == nullptr || n_active == nullptr)
    return RCABEAM_ERROR_ARGUMENT;
  int threads = 128;
  int angle_blocks =
      static_cast<int>((n_voxels * n_angles + threads - 1) / threads);
  int channel_blocks =
      static_cast<int>((n_voxels * n_channels + threads - 1) / threads);
  int voxel_blocks = static_cast<int>((n_voxels + threads - 1) / threads);
  LAUNCH_DELAY(
      delay_rca_channels_kernel, angle_blocks,
      static_cast<const float2 *>(iq_ch), scan_coords_m, elements_m, angles_rad,
      t_start_s, static_cast<float2 *>(angle_sum), n_samples, n_channels,
      n_angles, n_voxels, config, sound_speed_m_s, sampling_freq_hz,
      demod_freq_hz, f_number);
  LAUNCH_DELAY(
      delay_rca_channel_sum_kernel, channel_blocks,
      static_cast<const float2 *>(iq_ch), scan_coords_m, elements_m, angles_rad,
      t_start_s, static_cast<float2 *>(channel_sum), n_samples, n_channels,
      n_angles, n_voxels, config, sound_speed_m_s, sampling_freq_hz,
      demod_freq_hz, f_number);
  n_active_kernel<<<voxel_blocks, threads>>>(scan_coords_m, elements_m,
                                             n_active, n_channels, n_voxels,
                                             config, f_number);
  return launch_status();
}
