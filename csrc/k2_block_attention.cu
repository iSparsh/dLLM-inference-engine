// docs/INTERFACES.md: Return absolute block-causal grouped-query attention
// (§3.3).
//
// Two versions live here so the report can compare them step by step.
// DLLM_K2_VERSION=1 selects v1; the default is the latest. DLLM_K2_ROWS
// overrides v2's query-row tile (1, 2, 4, 8 or 16) for tuning sweeps.
//
// v1: one thread block per (query row, query head). Simple and obviously
// correct, but each KV head is read once per query head (6x) and each thread
// reads a key row on its own (uncoalesced).
//
// v2: one thread block per (KV head, tile of R query rows). All 6 query heads
// of the KV head and all R rows share each K/V tile, staged once in shared
// memory with coalesced 16-byte loads. Each warp owns up to NQ query vectors
// (row, head); lane j scores key j of the 32-key tile against all of them,
// then the warp accumulates p·V with lane j owning output dims 4j..4j+3.
// Tiles past the last visible key are never loaded.
//
// Both: fp32 online softmax (running max m and sum l), visible prefix
// [0, end) computed from device-resident q_start (graph-safe), output rounded
// to bf16 once.
#include "checks.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <cuda_bf16.h>

namespace {
constexpr int kHeads = 12;
constexpr int kGroup = 6; // query heads per KV head
constexpr int kDim = 128;

// Last key (exclusive) that absolute position p may see.
__device__ __forceinline__ int visible_end(int start, int m_rows, int p,
                                           int block_size) {
  return min(start + m_rows, (p / block_size + 1) * block_size);
}

// ---------------------------------------------------------------- v1 ------
constexpr int kV1Threads = 128;
constexpr int kV1Warps = kV1Threads / 32;

template <bool IsMax> __device__ float block_reduce(float x, float *scratch) {
  for (int o = 16; o > 0; o >>= 1) {
    float y = __shfl_xor_sync(0xffffffff, x, o);
    x = IsMax ? fmaxf(x, y) : x + y;
  }
  if (threadIdx.x % 32 == 0)
    scratch[threadIdx.x / 32] = x;
  __syncthreads();
  x = scratch[0];
  for (int w = 1; w < kV1Warps; ++w)
    x = IsMax ? fmaxf(x, scratch[w]) : x + scratch[w];
  __syncthreads(); // scratch is reused by the next reduction
  return x;
}

__global__ void __launch_bounds__(kV1Threads)
    block_attention_v1(const __nv_bfloat16 *__restrict__ q, int64_t q_s0,
                       int64_t q_s1, const __nv_bfloat16 *__restrict__ k,
                       int64_t k_s0, int64_t k_s1,
                       const __nv_bfloat16 *__restrict__ v, int64_t v_s0,
                       int64_t v_s1, const int *__restrict__ q_start, int m_rows,
                       int block_size, float scale,
                       __nv_bfloat16 *__restrict__ out) {
  const int h = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const int start = *q_start;
  const int end = visible_end(start, m_rows, start + row, block_size);
  const __nv_bfloat16 *kh = k + (h / kGroup) * k_s0;
  const __nv_bfloat16 *vh = v + (h / kGroup) * v_s0;

  __shared__ float qs[kDim];
  __shared__ float probs[kV1Threads];
  __shared__ float scratch[kV1Warps];
  qs[t] = __bfloat162float(q[row * q_s0 + h * q_s1 + t]) * scale;
  __syncthreads();

  float m = -INFINITY, l = 0.f, acc = 0.f;
  for (int j0 = 0; j0 < end; j0 += kV1Threads) {
    const int j = j0 + t;
    float s = -INFINITY;
    if (j < end) {
      const __nv_bfloat16 *kr = kh + j * k_s1;
      float dot = 0.f;
#pragma unroll 8
      for (int d = 0; d < kDim; ++d)
        dot = fmaf(qs[d], __bfloat162float(kr[d]), dot);
      s = dot;
    }
    // Every tile holds at least one visible key (j0 < end), so m_new is finite.
    const float m_new = fmaxf(m, block_reduce<true>(s, scratch));
    const float e = j < end ? expf(s - m_new) : 0.f;
    probs[t] = e;
    const float corr = expf(m - m_new); // exp(-inf) = 0 on the first tile
    l = l * corr + block_reduce<false>(e, scratch); // also syncs probs
    acc *= corr;
    const int n = min(kV1Threads, end - j0);
    for (int jj = 0; jj < n; ++jj)
      acc = fmaf(probs[jj], __bfloat162float(vh[(j0 + jj) * v_s1 + t]), acc);
    m = m_new;
    __syncthreads(); // probs is overwritten by the next tile
  }
  out[(row * kHeads + h) * kDim + t] = __float2bfloat16(acc / l);
}

// ---------------------------------------------------------------- v2 ------
constexpr int kV2Threads = 256;
constexpr int kV2Warps = kV2Threads / 32;
constexpr int kTile = 32;           // keys per shared-memory tile (one per lane)
constexpr int kKStride = kDim + 2;  // padded K row: 65 words, so lane j's reads
                                    // of row j hit distinct banks
constexpr int kWords = kDim / 2;    // bf16x2 words per row
constexpr int kMaxRows = 16;

// Copy keys [j0, j0+kTile) of one KV head into shared memory. Rows at or past
// `end` are zero-filled and never read from global memory: those cache slots
// may hold stale data.
template <bool Vec>
__device__ __forceinline__ void load_tile(const __nv_bfloat16 *__restrict__ src,
                                          int64_t row_stride, int j0, int end,
                                          __nv_bfloat16 *dst, int dst_stride) {
  if constexpr (Vec) {
    // 32 rows x 16 chunks of 8 bf16 (16 bytes); 2 chunks per thread.
    for (int idx = threadIdx.x; idx < kTile * (kDim / 8); idx += kV2Threads) {
      const int r = idx / (kDim / 8), c = idx % (kDim / 8);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (j0 + r < end)
        val = *reinterpret_cast<const uint4 *>(src + (j0 + r) * row_stride +
                                               c * 8);
      // dst rows are only 4-byte aligned when padded: store as 4 words.
      auto *d = reinterpret_cast<uint32_t *>(dst + r * dst_stride + c * 8);
      d[0] = val.x;
      d[1] = val.y;
      d[2] = val.z;
      d[3] = val.w;
    }
  } else {
    for (int idx = threadIdx.x; idx < kTile * kDim; idx += kV2Threads) {
      const int r = idx / kDim, c = idx % kDim;
      dst[r * dst_stride + c] = j0 + r < end
                                    ? src[(j0 + r) * row_stride + c]
                                    : __float2bfloat16(0.f);
    }
  }
}

template <int NQ, bool Vec>
__global__ void __launch_bounds__(kV2Threads)
    block_attention_v2(const __nv_bfloat16 *__restrict__ q, int64_t q_s0,
                       int64_t q_s1, const __nv_bfloat16 *__restrict__ k,
                       int64_t k_s0, int64_t k_s1,
                       const __nv_bfloat16 *__restrict__ v, int64_t v_s0,
                       int64_t v_s1, const int *__restrict__ q_start, int m_rows,
                       int rows, int block_size, float scale,
                       __nv_bfloat16 *__restrict__ out) {
  const int kvh = blockIdx.x, row0 = blockIdx.y * rows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int start = *q_start;
  const int n_vec = rows * kGroup; // query vectors in this block
  // Rows are in increasing position order, so the last row sees the most.
  const int tile_end =
      visible_end(start, m_rows, start + row0 + rows - 1, block_size);

  __shared__ __nv_bfloat16 qs[kMaxRows * kGroup * kDim];
  __shared__ __nv_bfloat16 ks[kTile * kKStride];
  __shared__ __nv_bfloat16 vs[kTile * kDim];

  // Stage this block's query vectors: vector i is (row0 + i / 6, head i % 6).
  for (int idx = threadIdx.x; idx < n_vec * kDim; idx += kV2Threads) {
    const int i = idx / kDim, d = idx % kDim;
    qs[idx] = q[(row0 + i / kGroup) * q_s0 + (kvh * kGroup + i % kGroup) * q_s1 +
                d];
  }

  // Per query vector owned by this warp: vector index, visible end, online
  // softmax state, and 4 output dims per lane.
  int vec[NQ], end[NQ];
  float m[NQ], l[NQ], acc[NQ][4];
#pragma unroll
  for (int i = 0; i < NQ; ++i) {
    vec[i] = warp + i * kV2Warps;
    end[i] = vec[i] < n_vec ? visible_end(start, m_rows,
                                          start + row0 + vec[i] / kGroup,
                                          block_size)
                            : 0; // unused slot: sees nothing
    m[i] = -INFINITY;
    l[i] = 0.f; // per-lane partial sum, reduced across the warp at the end
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  }

  const __nv_bfloat16 *kh = k + kvh * k_s0, *vh = v + kvh * v_s0;
  for (int j0 = 0; j0 < tile_end; j0 += kTile) {
    __syncthreads(); // previous tile fully consumed (and qs staged)
    load_tile<Vec>(kh, k_s1, j0, tile_end, ks, kKStride);
    load_tile<Vec>(vh, v_s1, j0, tile_end, vs, kDim);
    __syncthreads();

    // Scores: lane j scores key j0+j against each of the warp's vectors.
    // K words are read once per chunk and reused across all NQ vectors; q
    // reads are warp-uniform (shared-memory broadcast).
    float s[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i)
      s[i] = 0.f;
    const auto *krow =
        reinterpret_cast<const __nv_bfloat162 *>(ks + lane * kKStride);
#pragma unroll 2
    for (int w0 = 0; w0 < kWords; w0 += 8) {
      float2 kf[8];
#pragma unroll
      for (int u = 0; u < 8; ++u)
        kf[u] = __bfloat1622float2(krow[w0 + u]);
#pragma unroll
      for (int i = 0; i < NQ; ++i) {
        if (j0 >= end[i]) // warp-uniform: nothing visible in this tile
          continue;
        const auto *qrow =
            reinterpret_cast<const __nv_bfloat162 *>(qs + vec[i] * kDim);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const float2 qf = __bfloat1622float2(qrow[w0 + u]);
          s[i] = fmaf(qf.x, kf[u].x, fmaf(qf.y, kf[u].y, s[i]));
        }
      }
    }

    // Online softmax update per vector. A vector with no visible key in this
    // tile gets p = 0 and corr = 1 (m is already finite from tile 0, which
    // always holds key 0).
    float p[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      const float si = j0 + lane < end[i] ? s[i] * scale : -INFINITY;
      float tmax = si;
      for (int o = 16; o > 0; o >>= 1)
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, o));
      const float m_new = fmaxf(m[i], tmax);
      if (m_new == -INFINITY) { // unused slot (vec >= n_vec)
        p[i] = 0.f;
        continue;
      }
      const float corr = expf(m[i] - m_new);
      p[i] = expf(si - m_new);
      l[i] = l[i] * corr + p[i];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[i][c] *= corr;
      m[i] = m_new;
    }

    // p·V: lane owns dims 4*lane..4*lane+3; V words are reused across vectors.
    const int n = min(kTile, tile_end - j0);
    for (int jj = 0; jj < n; ++jj) {
      const auto *vrow =
          reinterpret_cast<const __nv_bfloat162 *>(vs + jj * kDim) + lane * 2;
      const float2 v01 = __bfloat1622float2(vrow[0]);
      const float2 v23 = __bfloat1622float2(vrow[1]);
#pragma unroll
      for (int i = 0; i < NQ; ++i) {
        const float pj = __shfl_sync(0xffffffff, p[i], jj);
        acc[i][0] = fmaf(pj, v01.x, acc[i][0]);
        acc[i][1] = fmaf(pj, v01.y, acc[i][1]);
        acc[i][2] = fmaf(pj, v23.x, acc[i][2]);
        acc[i][3] = fmaf(pj, v23.y, acc[i][3]);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < NQ; ++i) {
    if (vec[i] >= n_vec)
      continue;
    float li = l[i];
    for (int o = 16; o > 0; o >>= 1)
      li += __shfl_xor_sync(0xffffffff, li, o);
    const int row = row0 + vec[i] / kGroup, h = kvh * kGroup + vec[i] % kGroup;
    auto *o = reinterpret_cast<__nv_bfloat162 *>(out + (row * kHeads + h) * kDim) +
              lane * 2;
    o[0] = __floats2bfloat162_rn(acc[i][0] / li, acc[i][1] / li);
    o[1] = __floats2bfloat162_rn(acc[i][2] / li, acc[i][3] / li);
  }
}

int env_int(const char *name, int fallback) {
  const char *s = std::getenv(name);
  return s ? std::atoi(s) : fallback;
}

bool aligned16(const at::Tensor &t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 &&
         t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0;
}

at::Tensor block_attention(at::Tensor q, at::Tensor k_cache, at::Tensor v_cache,
                           at::Tensor q_start, int64_t block_size) {
  check(q, q.device(), at::kBFloat16, {-1, 12, 128}, "q");
  check(k_cache, q.device(), at::kBFloat16, {2, -1, 128}, "k_cache");
  check(v_cache, q.device(), at::kBFloat16, {2, k_cache.size(1), 128},
        "v_cache");
  check(q_start, q.device(), at::kInt, {1}, "q_start");
  TORCH_CHECK(block_size > 0 &&
                  (q.size(0) == 1 || q.size(0) == 32 || q.size(0) == 64),
              "unsupported block_size or M");
  c10::cuda::CUDAGuard guard(q.device());
  const int m_rows = static_cast<int>(q.size(0));
  auto out = at::empty({m_rows, kHeads, kDim}, q.options());
  auto bf = [](const at::Tensor &x) {
    return reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr<at::BFloat16>());
  };
  auto *o = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>());
  const float scale = 1.f / sqrtf(static_cast<float>(kDim));
  auto stream = c10::cuda::getCurrentCUDAStream();

  if (env_int("DLLM_K2_VERSION", 2) == 1) {
    block_attention_v1<<<dim3(kHeads, m_rows), kV1Threads, 0, stream>>>(
        bf(q), q.stride(0), q.stride(1), bf(k_cache), k_cache.stride(0),
        k_cache.stride(1), bf(v_cache), v_cache.stride(0), v_cache.stride(1),
        q_start.data_ptr<int>(), m_rows, static_cast<int>(block_size), scale,
        o);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  // Default: about 32 thread blocks (M=32 -> 2 rows, M=64 -> 4). Each block
  // streams the whole visible prefix serially, so fewer, fatter blocks lose;
  // swept on the RTX 3070 Ti Laptop with rows in {1, 2, 4, 8, 16}.
  const int rows =
      m_rows == 1 ? 1 : env_int("DLLM_K2_ROWS", m_rows / 16);
  TORCH_CHECK(rows == 1 || rows == 2 || rows == 4 || rows == 8 || rows == 16,
              "DLLM_K2_ROWS must be 1, 2, 4, 8 or 16");
  const bool vec = aligned16(k_cache) && aligned16(v_cache);
  const dim3 grid(2, m_rows / rows);
#define K2_LAUNCH(NQ, VEC)                                                     \
  block_attention_v2<NQ, VEC><<<grid, kV2Threads, 0, stream>>>(                \
      bf(q), q.stride(0), q.stride(1), bf(k_cache), k_cache.stride(0),         \
      k_cache.stride(1), bf(v_cache), v_cache.stride(0), v_cache.stride(1),    \
      q_start.data_ptr<int>(), m_rows, rows, static_cast<int>(block_size),     \
      scale, o)
#define K2_DISPATCH(NQ) vec ? K2_LAUNCH(NQ, true) : K2_LAUNCH(NQ, false)
  // NQ = ceil(6 * rows / 8 warps) query vectors per warp.
  switch (rows) {
  case 1: K2_DISPATCH(1); break;
  case 2: K2_DISPATCH(2); break;
  case 4: K2_DISPATCH(3); break;
  case 8: K2_DISPATCH(6); break;
  default: K2_DISPATCH(12); break;
  }
#undef K2_DISPATCH
#undef K2_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
} // namespace
TORCH_LIBRARY_IMPL(dllm, CUDA, m) {
  m.impl("block_attention", block_attention);
}
