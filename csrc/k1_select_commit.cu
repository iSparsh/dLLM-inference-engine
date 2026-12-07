#include "checks.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace {
constexpr int V=151936, C=4096, N=38;
__device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float reduce(float v, bool maximum) {
  __shared__ float a[8];
  int lane=threadIdx.x%32, warp=threadIdx.x/32;
  for(int d=16;d;d/=2) { float b=__shfl_down_sync(0xffffffff,v,d); v=maximum?fmaxf(v,b):v+b; }
  if(!lane) a[warp]=v;
  __syncthreads();
  if(!warp) { v=lane<8?a[lane]:(maximum?-INFINITY:0.f); for(int d=16;d;d/=2) {float b=__shfl_down_sync(0xffffffff,v,d); v=maximum?fmaxf(v,b):v+b;} if(!lane) a[0]=v; }
  __syncthreads(); float result=a[0]; __syncthreads(); return result;
}
__global__ void partial_kernel(const __nv_bfloat16* l,int64_t stride,const int* w,float* p) {
  int slot=w[0]+blockIdx.y, chunk=blockIdx.x, t=threadIdx.x;
  int o=(blockIdx.y*N+chunk)*2;
  if(slot<0 || slot>=w[1] || slot>=32) {if(!t){p[o]=-INFINITY;p[o+1]=0;} return;}
  l+=int64_t(max(slot-1,0))*stride;
  float values[16], m=-INFINITY;
  #pragma unroll
  for(int j=0;j<16;j++){int i=chunk*C+t+j*256; values[j]=i<V?__bfloat162float(l[i]):-INFINITY; m=fmaxf(m,values[j]);}
  m=reduce(m,true); float sum=0;
  #pragma unroll
  for(int j=0;j<16;j++) sum+=isfinite(m)?expf(values[j]-m):0.f;
  sum=reduce(sum,false); if(!t){p[o]=m;p[o+1]=sum;}
}
__global__ void merge_kernel(const float* p,float* r){
  int row=blockIdx.x,t=threadIdx.x; p+=row*N*2;
  float m=-INFINITY; for(int j=t;j<N;j+=32)m=fmaxf(m,p[2*j]);
  for(int d=16;d;d/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
  float s=0; if(isfinite(m)) for(int j=t;j<N;j+=32)s+=p[2*j+1]*expf(p[2*j]-m);
  for(int d=16;d;d/=2)s+=__shfl_xor_sync(0xffffffff,s,d);
  if(!t){r[2*row]=m;r[2*row+1]=s;}
}
__global__ void candidate_kernel(const __nv_bfloat16* l,int64_t stride,const int* w,const float* r,const float* p,int* g){
  int row=blockIdx.y, chunk=blockIdx.x,t=threadIdx.x,slot=w[0]+row,o=row*N+chunk;
  float m=r[2*row],s=r[2*row+1];
  // Skip a chunk only if even its maximum rounds below the global maximum.
  if(slot<0 || slot>=w[1] || slot>=32 || rounded(expf(p[2*o]-m)/s)<rounded(1.f/s)){if(!t)g[o]=V;return;}
  l+=int64_t(max(slot-1,0))*stride; int best=V;
  for(int i=chunk*C+t;i<min(V,(chunk+1)*C);i+=256) if(rounded(expf(__bfloat162float(l[i])-m)/s)==rounded(1.f/s)) best=min(best,i);
  // Integer indices are exactly representable as float; max of negatives is min.
  float b=reduce(-float(best),true); if(!t)g[o]=int(-b);
}
__global__ void commit_kernel(const float* r,const int* g,int64_t* tokens,const int* w,int* stats,float tau,int64_t mask){
  int w1=min(w[1],w[0]+8), i=threadIdx.x, k=i-w[0];
  bool active=i>=w[0]&&i<w1, eligible=active&&tokens[i]==mask;
  float p=eligible?rounded(1.f/r[2*k+1]):-INFINITY, best=p;
  for(int d=16;d;d/=2)best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,d));
  unsigned ties=__ballot_sync(0xffffffff,eligible&&p==best);
  bool selected=eligible&&(p>tau||i==__ffs(ties)-1);
  if(selected){int guess=V;for(int j=0;j<N;j++)guess=min(guess,g[k*N+j]);tokens[i]=guess;}
  unsigned count=__ballot_sync(0xffffffff,selected);
  bool masked=tokens[i]==mask;
  unsigned wm=__ballot_sync(0xffffffff,masked&&active),bm=__ballot_sync(0xffffffff,masked);
  if(!i){stats[0]=__popc(count);stats[1]=!wm;stats[2]=!bm;}
}
at::Tensor select_commit(at::Tensor logits, at::Tensor tokens,
                         at::Tensor window, double tau, int64_t mask_id) {
  check(logits, logits.device(), at::kBFloat16, {32, 151936}, "logits");
  check(tokens, logits.device(), at::kLong, {32}, "tokens");
  check(window, logits.device(), at::kInt, {2}, "window");
  c10::cuda::CUDAGuard guard(logits.device());
  auto partial = at::empty({8, 38, 2}, logits.options().dtype(at::kFloat));
  auto rows = at::empty({8, 2}, logits.options().dtype(at::kFloat));
  auto guesses = at::empty({8, 38}, window.options());
  auto stats = at::empty({3}, window.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto l = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
  partial_kernel<<<dim3(38,8),256,0,stream>>>(l, logits.stride(0), window.data_ptr<int32_t>(), partial.data_ptr<float>());
  merge_kernel<<<8,32,0,stream>>>(partial.data_ptr<float>(), rows.data_ptr<float>());
  candidate_kernel<<<dim3(38,8),256,0,stream>>>(l, logits.stride(0), window.data_ptr<int32_t>(), rows.data_ptr<float>(), partial.data_ptr<float>(), guesses.data_ptr<int32_t>());
  commit_kernel<<<1,32,0,stream>>>(rows.data_ptr<float>(), guesses.data_ptr<int32_t>(), tokens.data_ptr<int64_t>(), window.data_ptr<int32_t>(), stats.data_ptr<int32_t>(), __bfloat162float(__float2bfloat16_rn((float)tau)), mask_id);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return stats;
}
}
TORCH_LIBRARY_IMPL(dllm, CUDA, m) { m.impl("select_commit", select_commit); }
