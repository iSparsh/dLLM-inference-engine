// docs/INTERFACES.md: Rotate Q in place and write rotated K and original V
// (§3.2).
//
// One thread block per query row, 64 x 16 threads. Thread (d, y) owns the
// rotate-half pair (d, d+64) of one head: y < 12 rotates query head y in
// place, y = 12..13 rotates key head y-12 into the cache, y = 14..15 copies
// value head y-14 into the cache. Rounding matches the bf16 reference:
// each product x*cos and rotate_half(x)*sin is rounded to bf16, then the two
// are added and rounded again. q_start is read on the device (graph-safe);
// only cache slots [q_start, q_start + M) are written.
#include "checks.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>

namespace {
constexpr int kHalf = 64;

__device__ __forceinline__ float bf16_round(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

// out = round(round(x*c) + round(r*s)) where r is the rotate-half partner.
__device__ __forceinline__ __nv_bfloat16 rope1(float x, float c, float r,
                                               float s) {
  return __float2bfloat16(bf16_round(x * c) + bf16_round(r * s));
}

__global__ void __launch_bounds__(kHalf * 16)
    rope_kv_write_kernel(__nv_bfloat16 *__restrict__ q, int64_t q_s0,
                         int64_t q_s1, const __nv_bfloat16 *__restrict__ k,
                         int64_t k_s0, int64_t k_s1,
                         const __nv_bfloat16 *__restrict__ v, int64_t v_s0,
                         int64_t v_s1, __nv_bfloat16 *__restrict__ k_cache,
                         int64_t kc_s0, int64_t kc_s1,
                         __nv_bfloat16 *__restrict__ v_cache, int64_t vc_s0,
                         int64_t vc_s1, const int *__restrict__ q_start,
                         int64_t cache_len,
                         const __nv_bfloat16 *__restrict__ cos, int64_t cos_s0,
                         const __nv_bfloat16 *__restrict__ sin, int64_t sin_s0) {
  const int row = blockIdx.x, d = threadIdx.x, y = threadIdx.y;
  const int64_t p = *q_start + row;
  if (p < 0 || p >= cache_len)
    return;

  if (y >= 14) { // value head: plain copy into the cache
    const __nv_bfloat16 *src = v + row * v_s0 + (y - 14) * v_s1;
    __nv_bfloat16 *dst = v_cache + (y - 14) * vc_s0 + p * vc_s1;
    dst[d] = src[d];
    dst[d + kHalf] = src[d + kHalf];
    return;
  }
  const __nv_bfloat16 *src;
  __nv_bfloat16 *dst;
  if (y < 12) {
    src = dst = q + row * q_s0 + y * q_s1; // in place: both halves read first
  } else {
    src = k + row * k_s0 + (y - 12) * k_s1;
    dst = k_cache + (y - 12) * kc_s0 + p * kc_s1;
  }
  const float x1 = __bfloat162float(src[d]);
  const float x2 = __bfloat162float(src[d + kHalf]);
  const __nv_bfloat16 *c = cos + p * cos_s0, *s = sin + p * sin_s0;
  // rotate_half(x) = [-x2, x1]
  dst[d] = rope1(x1, __bfloat162float(c[d]), -x2, __bfloat162float(s[d]));
  dst[d + kHalf] = rope1(x2, __bfloat162float(c[d + kHalf]), x1,
                         __bfloat162float(s[d + kHalf]));
}

void rope_kv_write(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor k_cache,
                   at::Tensor v_cache, at::Tensor q_start, at::Tensor cos,
                   at::Tensor sin) {
  check(q, q.device(), at::kBFloat16, {-1, 12, 128}, "q");
  check(k, q.device(), at::kBFloat16, {q.size(0), 2, 128}, "k");
  check(v, q.device(), at::kBFloat16, {q.size(0), 2, 128}, "v");
  check(k_cache, q.device(), at::kBFloat16, {2, -1, 128}, "k_cache");
  check(v_cache, q.device(), at::kBFloat16, {2, k_cache.size(1), 128},
        "v_cache");
  check(q_start, q.device(), at::kInt, {1}, "q_start");
  // The engine passes the cache sliced to the current length bucket but the
  // full cos/sin tables, so require at least as many rows as cache slots.
  // Only rows < q_start + M <= cache slots are read.
  check(cos, q.device(), at::kBFloat16, {-1, 128}, "cos");
  check(sin, q.device(), at::kBFloat16, {cos.size(0), 128}, "sin");
  TORCH_CHECK(cos.size(0) >= k_cache.size(1),
              "cos/sin need at least as many rows as cache slots");
  if (q.size(0) == 0)
    return;
  c10::cuda::CUDAGuard guard(q.device());
  auto bf = [](const at::Tensor &x) {
    return reinterpret_cast<__nv_bfloat16 *>(x.data_ptr<at::BFloat16>());
  };
  rope_kv_write_kernel<<<q.size(0), dim3(kHalf, 16), 0,
                         c10::cuda::getCurrentCUDAStream()>>>(
      bf(q), q.stride(0), q.stride(1), bf(k), k.stride(0), k.stride(1), bf(v),
      v.stride(0), v.stride(1), bf(k_cache), k_cache.stride(0),
      k_cache.stride(1), bf(v_cache), v_cache.stride(0), v_cache.stride(1),
      q_start.data_ptr<int>(), k_cache.size(1), bf(cos), cos.stride(0), bf(sin),
      sin.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace
TORCH_LIBRARY_IMPL(dllm, CUDA, m) { m.impl("rope_kv_write", rope_kv_write); }
