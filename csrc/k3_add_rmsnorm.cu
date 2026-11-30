#include "checks.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int H = 1536;
__global__ void rms_kernel(const __nv_bfloat16* x, __nv_bfloat16* residual,
                           const __nv_bfloat16* weight, __nv_bfloat16* out,
                           int64_t xs, int64_t rs, int64_t os, float eps) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  __shared__ float sums[256];
  float sq = 0.0f;
  // The updated residual must round to bf16 BEFORE the reduction.
  for (int col = tid; col < H; col += blockDim.x) {
    int64_t ridx = (int64_t)row * rs + col;
    float r = __bfloat162float(residual[ridx]);
    if (x) {
      r += __bfloat162float(x[(int64_t)row * xs + col]);
      residual[ridx] = __float2bfloat16_rn(r);
      r = __bfloat162float(residual[ridx]);
    }
    sq += r * r;
  }
  for(int d=16;d;d/=2) sq+=__shfl_down_sync(0xffffffff,sq,d);
  if(tid%32==0) sums[tid/32]=sq;
  __syncthreads();
  if(tid<32){float v=tid<8?sums[tid]:0.f;for(int d=16;d;d/=2)v+=__shfl_down_sync(0xffffffff,v,d);if(!tid)sums[0]=v;}
  __syncthreads();
  float inv = rsqrtf(sums[0] / (float)H + eps);
  for (int col = tid; col < H; col += blockDim.x) {
    float r = __bfloat162float(residual[(int64_t)row * rs + col]);
    __nv_bfloat16 norm = __float2bfloat16_rn(r * inv);
    float result = __bfloat162float(norm) * __bfloat162float(weight[col]);
    out[(int64_t)row * os + col] = __float2bfloat16_rn(result);
  }
}
union Vec8 { uint4 packed; __nv_bfloat16 v[8]; };
__global__ void rms_vec(const __nv_bfloat16* x,__nv_bfloat16* r,const __nv_bfloat16* w,__nv_bfloat16* out,int64_t xs,int64_t rs,float eps){
  int t=threadIdx.x,row=blockIdx.x; Vec8 v,a,b; float sq=0;
  if(t<192){v.packed=*reinterpret_cast<const uint4*>(r+row*rs+t*8);if(x)a.packed=*reinterpret_cast<const uint4*>(x+row*xs+t*8);
  #pragma unroll
  for(int j=0;j<8;j++){if(x)v.v[j]=__float2bfloat16_rn(__bfloat162float(v.v[j])+__bfloat162float(a.v[j]));float f=__bfloat162float(v.v[j]);sq+=f*f;}
  if(x)*reinterpret_cast<uint4*>(r+row*rs+t*8)=v.packed;}
  __shared__ float sums[8];
  for(int d=16;d;d/=2)sq+=__shfl_down_sync(0xffffffff,sq,d);
  if(t%32==0)sums[t/32]=sq;__syncthreads();
  if(t<32){float f=t<8?sums[t]:0.f;for(int d=16;d;d/=2)f+=__shfl_down_sync(0xffffffff,f,d);if(!t)sums[0]=f;}__syncthreads();
  if(t<192){float inv=rsqrtf(sums[0]/1536.f+eps);b.packed=*reinterpret_cast<const uint4*>(w+t*8);
  #pragma unroll
  for(int j=0;j<8;j++)v.v[j]=__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(__bfloat162float(v.v[j])*inv))*__bfloat162float(b.v[j]));
  *reinterpret_cast<uint4*>(out+row*1536+t*8)=v.packed;}
}
at::Tensor add_rmsnorm(std::optional<at::Tensor> x, at::Tensor residual,
                       at::Tensor weight, double eps) {
  check(residual, residual.device(), at::kBFloat16, {-1, H}, "residual");
  check(weight, residual.device(), at::kBFloat16, {H}, "weight");
  if (x) check(*x, residual.device(), at::kBFloat16, {residual.size(0), H}, "x");
  c10::cuda::CUDAGuard guard(residual.device());
  auto out = at::empty({residual.size(0), H}, residual.options());
  if (residual.size(0)) {
    bool aligned = reinterpret_cast<uintptr_t>(residual.data_ptr())%16==0 && residual.stride(0)%8==0 && reinterpret_cast<uintptr_t>(weight.data_ptr())%16==0 && (!x || (reinterpret_cast<uintptr_t>(x->data_ptr())%16==0 && x->stride(0)%8==0));
    if(aligned) rms_vec<<<residual.size(0),256,0,c10::cuda::getCurrentCUDAStream()>>>(x?reinterpret_cast<const __nv_bfloat16*>(x->data_ptr<at::BFloat16>()):nullptr,reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),x?x->stride(0):0,residual.stride(0),(float)eps);
    else rms_kernel<<<residual.size(0), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      x ? reinterpret_cast<const __nv_bfloat16*>(x->data_ptr<at::BFloat16>()) : nullptr,
      reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      x ? x->stride(0) : 0, residual.stride(0), out.stride(0), (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
}
TORCH_LIBRARY_IMPL(dllm, CUDA, m) { m.impl("add_rmsnorm", add_rmsnorm); }
