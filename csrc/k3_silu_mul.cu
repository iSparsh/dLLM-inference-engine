#include "checks.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
__global__ void silu_mul_kernel(const __nv_bfloat16* in, __nv_bfloat16* out,
                                int64_t in_stride, int64_t out_stride, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t row = idx / 8960;
  int64_t col = idx % 8960;
  float g = __bfloat162float(in[row * in_stride + col]);
  float u = __bfloat162float(in[row * in_stride + col + 8960]);
  float s = g / (1.0f + expf(-g));
  __nv_bfloat16 rounded_s = __float2bfloat16_rn(s);
  out[row * out_stride + col] = __float2bfloat16_rn(__bfloat162float(rounded_s) * u);
}
union Vec8 { uint4 packed; __nv_bfloat16 v[8]; };
__global__ void silu_vec(const __nv_bfloat16* in, __nv_bfloat16* out, int64_t stride, int64_t n) {
  int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n) return;
  int64_t row=i/1120,col=(i%1120)*8;
  Vec8 g,u,o;
  g.packed=*reinterpret_cast<const uint4*>(in+row*stride+col);
  u.packed=*reinterpret_cast<const uint4*>(in+row*stride+col+8960);
  #pragma unroll
  for(int j=0;j<8;j++){float x=__bfloat162float(g.v[j]); o.v[j]=__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(x/(1.f+expf(-x))))*__bfloat162float(u.v[j]));}
  *reinterpret_cast<uint4*>(out+i*8)=o.packed;
}
at::Tensor silu_mul(at::Tensor gate_up) {
  check(gate_up, gate_up.device(), at::kBFloat16, {-1, 17920}, "gate_up");
  c10::cuda::CUDAGuard guard(gate_up.device());
  auto out = at::empty({gate_up.size(0), 8960}, gate_up.options());
  int64_t n = gate_up.size(0) * 8960;
  if (n) {
    if ((reinterpret_cast<uintptr_t>(gate_up.data_ptr()) % 16 == 0) && gate_up.stride(0)%8==0) {
      silu_vec<<<(n/8+127)/128,128,0,c10::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr<at::BFloat16>()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),gate_up.stride(0),n/8);
    } else silu_mul_kernel<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      gate_up.stride(0), out.stride(0), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
}
TORCH_LIBRARY_IMPL(dllm, CUDA, m) { m.impl("silu_mul", silu_mul); }
