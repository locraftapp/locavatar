// Native FP16 LoRA merge / stochastic E4M3 quantization.
// Philox counter and grid mapping match PyTorch DistributionTemplates.h
// (BSD-3-Clause); rounding contract matches ComfyUI/comfy-kitchen (Apache-2.0).
#include "h3_lora_merge.h"
#include "h3_kernels.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
namespace h3::cuda {
namespace {
void ck(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}
void cb(cublasStatus_t x){if(x!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("LoRA merge cuBLAS failed");}
struct Blas {cublasHandle_t h;Blas(){cb(cublasCreate(&h));}~Blas(){cublasDestroy(h);}};
__device__ float h(float x){return __half2float(__float2half_rn(x));}
__global__ void f32(const __nv_bfloat16* x,float* y,int64_t n){int64_t i=blockIdx.x*int64_t(blockDim.x)+threadIdx.x;if(i<n)y[i]=__bfloat162float(x[i]);}
__global__ void merged_kernel(const __nv_fp8_e4m3* w,const float* delta,__half* dst,int64_t n,float scale,float factor,unsigned* maxbits){
 // All threads participate, including the final block's inactive tail.
 __shared__ unsigned maxima[256];
 int64_t i=blockIdx.x*int64_t(blockDim.x)+threadIdx.x;
 unsigned local=0;
 if(i<n){
  float base=h(float(w[i])*scale);
  float v=h(base+h(delta[i]*factor));
  dst[i]=__float2half_rn(v);
  if(!isfinite(v))atomicExch(maxbits+1,1u);
  else local=__float_as_uint(fabsf(v));
 }
 maxima[threadIdx.x]=local;
 __syncthreads();
 for(unsigned offset=128;offset;offset>>=1){
  if(threadIdx.x<offset)maxima[threadIdx.x]=max(maxima[threadIdx.x],maxima[threadIdx.x+offset]);
  __syncthreads();
 }
 if(threadIdx.x==0)atomicMax(maxbits,maxima[0]);
}
__global__ void scale_kernel(const unsigned* maxbits,float* scale){float s=__uint_as_float(*maxbits)*(1.f/448.f);*scale=1.f/fminf(65504.f,fmaxf(-65504.f,1.f/s));}
// Retain half rounding at every upstream eager Tensor operation.
__device__ uint8_t round_fp8(float v,unsigned rng){
 float av=fabsf(v);float exponent=fminf(15.f,fmaxf(0.f,h(floorf(h(log2f(av)))+7.f)));
 bool normal=exponent!=0;float mantissa=normal?h(h(h(av/h(exp2f(h(exponent-7.f))))-1.f)*8.f):h(av/(1.f/512.f));
 mantissa=h(mantissa+h(float(rng)*(1.f/256.f)));mantissa=h(floorf(mantissa)/8.f);
 float value=normal?h(h(exp2f(h(exponent-7.f)))*h(1.f+mantissa)):h((1.f/64.f)*mantissa);
 value=h((v>0?1.f:v<0?-1.f:0.f)*value);value=fminf(448.f,fmaxf(-448.f,value));return __nv_cvt_float_to_fp8(value,__NV_SATFINITE,__NV_E4M3);
}
// Stateless Philox4x32-10; counter=(iteration,0,subsequence_lo,subsequence_hi).
__device__ uint4 philox(uint64_t sequence,uint64_t iteration,uint64_t seed){
 uint4 c=make_uint4(uint32_t(iteration),uint32_t(iteration>>32),uint32_t(sequence),uint32_t(sequence>>32));
 uint32_t k0=seed,k1=seed>>32;
 for(int i=0;i<10;++i){uint32_t a=c.x*0xd2511f53u,b=c.z*0xcd9e8d57u;
  c=make_uint4(__umulhi(c.z,0xcd9e8d57u)^c.y^k0,b,__umulhi(c.x,0xd2511f53u)^c.w^k1,a);k0+=0x9e3779b9u;k1+=0xbb67ae85u;}
 return c;
}
__global__ void quant_kernel(const __half* input,uint8_t* q,uint8_t* rng_out,int64_t n,const float* scale,uint64_t seed,int rng_stride){
 int64_t i=blockIdx.x*int64_t(blockDim.x)+threadIdx.x;if(i>=n)return;
 uint64_t sequence=i%rng_stride,iteration=i/(int64_t(rng_stride)*4);int lane=(i/rng_stride)%4;
 uint4 rv=philox(sequence,iteration,seed);unsigned vals[4]={rv.x,rv.y,rv.z,rv.w};unsigned u=vals[lane]%256;
 float v=h(__half2float(input[i])*h(1.f/(*scale)));q[i]=round_fp8(v,u);if(rng_out)rng_out[i]=u;
}
uint32_t seed_key(std::string key){uint32_t c=0xffffffff;for(unsigned char b:key){c^=b;for(int j=0;j<8;++j)c=(c&1)?(c>>1)^0xedb88320:c>>1;}return c^0xffffffff;}

} // namespace
MergedFp8Weight merge_lora_fp8(const Tensor& base, float base_scale,
                             const Tensor& down, const Tensor& up, float factor,
                             const std::string& key) {
    auto valid=[](const Tensor& t){return t.data() && t.backend()==Backend::CUDA && t.ndim()==2 && t.is_contiguous() && t.size(0)>0 && t.size(1)>0 && t.size(0)<=std::numeric_limits<int>::max() && t.size(1)<=std::numeric_limits<int>::max();};
    if(!valid(base)||!valid(down)||!valid(up)||base.dtype()!=DataType::FP8_E4M3||down.dtype()!=DataType::BF16||up.dtype()!=DataType::BF16||down.size(1)!=base.size(1)||up.size(0)!=base.size(0)||up.size(1)!=down.size(0)||!std::isfinite(base_scale)||base_scale<=0||!std::isfinite(factor)||key.empty())
        throw std::invalid_argument("Invalid resident FP8 LoRA merge operands");
    const int n=base.size(0),k=base.size(1),r=down.size(0);
    Tensor uf(up.shape(),DataType::FP32,Backend::CUDA),df(down.shape(),DataType::FP32,Backend::CUDA),delta(base.shape(),DataType::FP32,Backend::CUDA),merged(base.shape(),DataType::FP16,Backend::CUDA),maxbits({2},DataType::FP32,Backend::CUDA);
    MergedFp8Weight result{Tensor(base.shape(),DataType::FP8_E4M3,Backend::CUDA),Tensor({1},DataType::FP32,Backend::CUDA)};
    f32<<<(up.numel()+255)/256,256>>>((const __nv_bfloat16*)up.data(),(float*)uf.data(),up.numel());
    f32<<<(down.numel()+255)/256,256>>>((const __nv_bfloat16*)down.data(),(float*)df.data(),down.numel());
    // Keep a separate handle so the engine's selected GEMM mode is unaffected.
    Blas blas;cb(cublasSetMathMode(blas.h,CUBLAS_PEDANTIC_MATH));const float one=1,zero=0;
    cb(cublasGemmEx(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,k,n,r,&one,df.data(),CUDA_R_32F,k,uf.data(),CUDA_R_32F,r,&zero,delta.data(),CUDA_R_32F,k,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
    ck(cudaMemset(maxbits.data(),0,maxbits.size_bytes()));
    merged_kernel<<<(base.numel()+255)/256,256>>>((const __nv_fp8_e4m3*)base.data(),(const float*)delta.data(),(__half*)merged.data(),base.numel(),base_scale,factor,(unsigned*)maxbits.data());
    // Preparation is outside the denoise hot path. Refuse nonfinite weights
    // before quantization; never silently clamp an overflowed LoRA merge.
    unsigned invalid=0;ck(cudaMemcpy(&invalid,(unsigned*)maxbits.data()+1,sizeof(invalid),cudaMemcpyDeviceToHost));
    if(invalid)throw std::runtime_error("Nonfinite FP16 resident LoRA merged weight");
    scale_kernel<<<1,1>>>((unsigned*)maxbits.data(),(float*)result.scale.data());
    cudaDeviceProp prop;int device=0;ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&prop,device));
    const int rng_grid=std::min<int64_t>((base.numel()+255)/256,prop.multiProcessorCount*(prop.maxThreadsPerMultiProcessor/256));
    quant_kernel<<<(base.numel()+255)/256,256>>>((const __half*)merged.data(),(uint8_t*)result.weight.data(),nullptr,base.numel(),(const float*)result.scale.data(),seed_key(key),rng_grid*256);
    ck(cudaGetLastError());return result;
}

namespace {
__global__ void activation_fp8(const float* x,__nv_fp8_e4m3* out,int64_t n,float scale){
    int64_t i=blockIdx.x*int64_t(blockDim.x)+threadIdx.x;
    if(i<n)out[i]=__nv_fp8_e4m3(fminf(448.f,fmaxf(-448.f,__bfloat162float(__float2bfloat16_rn(x[i]))/scale)));
}
__global__ void swiglu_bf16(const __nv_bfloat16* x,float* out,int64_t count,int inner){
    const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const int64_t base=(i/inner)*2*inner+i%inner;
    const float gate=__bfloat162float(x[base]);
    out[i]=(gate/(1+expf(-gate)))*__bfloat162float(x[base+inner]);
}
__global__ void expand_bf16(const __nv_bfloat16* x,float* out,int64_t n){int64_t i=blockIdx.x*int64_t(blockDim.x)+threadIdx.x;if(i<n)out[i]=__bfloat162float(x[i]);}
struct LtPlan {
    cublasLtHandle_t handle=nullptr;cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    ~LtPlan(){if(pref)cublasLtMatmulPreferenceDestroy(pref);if(c)cublasLtMatrixLayoutDestroy(c);if(b)cublasLtMatrixLayoutDestroy(b);if(a)cublasLtMatrixLayoutDestroy(a);if(op)cublasLtMatmulDescDestroy(op);if(handle)cublasLtDestroy(handle);}
};
}
static Tensor merged_fp8_linear_impl(const Tensor& input,const MergedFp8Weight& weight,float activation_scale,bool swiglu){
    if(!input.data()||input.backend()!=Backend::CUDA||input.dtype()!=DataType::FP32||input.ndim()!=2||!input.is_contiguous()||input.size(0)<=0||!weight.weight.data()||weight.weight.backend()!=Backend::CUDA||weight.weight.dtype()!=DataType::FP8_E4M3||weight.weight.ndim()!=2||!weight.weight.is_contiguous()||input.size(1)!=weight.weight.size(1)||!weight.scale.data()||weight.scale.backend()!=Backend::CUDA||weight.scale.dtype()!=DataType::FP32||weight.scale.numel()!=1||!std::isfinite(activation_scale)||activation_scale<=0||input.size(0)>std::numeric_limits<int>::max()||weight.weight.size(0)>std::numeric_limits<int>::max()||weight.weight.size(1)>std::numeric_limits<int>::max())throw std::invalid_argument("Invalid merged FP8 linear operands");
    const int m=input.size(0),k=input.size(1),n=weight.weight.size(0);
    Tensor quant(input.shape(),DataType::FP8_E4M3,Backend::CUDA),output({m,swiglu?n/2:n},DataType::FP32,Backend::CUDA),bfout({m,n},DataType::BF16,Backend::CUDA),as({1},DataType::FP32,Backend::CPU),workspace({4<<20},DataType::UINT8,Backend::CUDA);
    *(float*)as.data()=activation_scale;as=as.to_cuda();
    activation_fp8<<<(input.numel()+255)/256,256>>>((const float*)input.data(),(__nv_fp8_e4m3*)quant.data(),input.numel(),activation_scale);
    LtPlan plan;cb(cublasLtCreate(&plan.handle));cb(cublasLtMatmulDescCreate(&plan.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));cublasOperation_t trans=CUBLAS_OP_T;const int8_t fast=0;
    cb(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    cb(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast,sizeof(fast)));
    const void* ws=weight.scale.data();const void* xs=as.data();
    cb(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&ws,sizeof(ws)));
    cb(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&xs,sizeof(xs)));
    cb(cublasLtMatrixLayoutCreate(&plan.a,CUDA_R_8F_E4M3,k,n,k));cb(cublasLtMatrixLayoutCreate(&plan.b,CUDA_R_8F_E4M3,k,m,k));cb(cublasLtMatrixLayoutCreate(&plan.c,CUDA_R_16BF,n,m,n));
    cb(cublasLtMatmulPreferenceCreate(&plan.pref));size_t bytes=workspace.size_bytes();cb(cublasLtMatmulPreferenceSetAttribute(plan.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    cublasLtMatmulHeuristicResult_t algo;int count=0;cb(cublasLtMatmulAlgoGetHeuristic(plan.handle,plan.op,plan.a,plan.b,plan.c,plan.c,plan.pref,1,&algo,&count));if(!count)throw std::runtime_error("No merged FP8 algorithm");
    const float one=1,zero=0;cb(cublasLtMatmul(plan.handle,plan.op,&one,weight.weight.data(),plan.a,quant.data(),plan.b,&zero,bfout.data(),plan.c,bfout.data(),plan.c,&algo.algo,workspace.data(),bytes,nullptr));
    if(swiglu)swiglu_bf16<<<(output.numel()+255)/256,256>>>((const __nv_bfloat16*)bfout.data(),(float*)output.data(),output.numel(),n/2);
    else expand_bf16<<<(output.numel()+255)/256,256>>>((const __nv_bfloat16*)bfout.data(),(float*)output.data(),output.numel());ck(cudaGetLastError());return output;
}
Tensor merged_fp8_linear(const Tensor& input,const MergedFp8Weight& weight,float activation_scale){
    return merged_fp8_linear_impl(input,weight,activation_scale,false);
}
Tensor merged_fp8_linear_swiglu(const Tensor& input,const MergedFp8Weight& weight,float activation_scale){
    if(weight.weight.ndim()!=2||weight.weight.size(0)%2)throw std::invalid_argument("SwiGLU projection requires even width");
    return merged_fp8_linear_impl(input,weight,activation_scale,true);
}
} // namespace h3::cuda
