#include "cuda/flash_attention.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef LOCAVATAR_NO_SM80_FLASH
#include "flash.h"
#include "launchers.h"
#include <cutlass/bfloat16.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
namespace h3::cuda {
namespace {
thread_local bool enabled = false;
thread_local bool sage_enabled = false;
thread_local uint64_t calls = 0;
void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
// Compute capability is immutable for a device during this process. Keep the
// current-device lookup on every call, but avoid the much more expensive full
// properties query on every attention layer. Cache only successful queries,
// separately per device and host thread; no GPU storage or context is retained.
int current_device_major() {
 int device = 0;
 check(cudaGetDevice(&device));
 thread_local std::unordered_map<int, int> major_by_device;
 const auto found = major_by_device.find(device);
 if (found != major_by_device.end()) return found->second;
 cudaDeviceProp prop{};
 check(cudaGetDeviceProperties(&prop, device));
 major_by_device.emplace(device, prop.major);
 return prop.major;
}
// The Q/K/V staging, BF16 output, LSE and FP32 output are ordered on the
// legacy default stream. Retain them per shape to avoid allocator churn
// across the 1498 attention calls in a 56-frame four-step run. The returned
// FP32 output is consumed before the next attention call on that stream.
struct FlashScratch {
 Tensor qb, kb, vb, ob, lse, output, sage_out;
 Tensor q8, k8, v8, qscale, kscale, vscale, anchors;
 int sage_padded = 0;
 int h = 0, t = 0, d = 0;
 void ensure(int heads, int tokens, int dim) {
  if (h == heads && t == tokens && d == dim && qb.data()) return;
  h = heads; t = tokens; d = dim;
  sage_padded = 0;
  q8 = Tensor(); k8 = Tensor(); v8 = Tensor(); qscale = Tensor(); kscale = Tensor();
  vscale = Tensor(); anchors = Tensor(); sage_out = Tensor();
  output = Tensor();
  const std::vector<int64_t> qshape{heads, tokens, dim};
  qb = Tensor(qshape, DataType::BF16, Backend::CUDA);
  kb = Tensor(qshape, DataType::BF16, Backend::CUDA);
  vb = Tensor(qshape, DataType::BF16, Backend::CUDA);
  ob = Tensor(qshape, DataType::BF16, Backend::CUDA);
  lse = Tensor({heads, tokens}, DataType::FP32, Backend::CUDA);
 }
};
thread_local FlashScratch flash_scratch;
// Q, K and V have identical contiguous shapes.  Keeping the three casts in
// one launch removes two launch/dispatch trips for every attention call while
// preserving the exact per-element conversion used by the previous path.
__global__ void cast_qkv(const float* q,const float* k,const float* v,
                         __nv_bfloat16* qb,__nv_bfloat16* kb,__nv_bfloat16* vb,
                         int64_t count) {
 const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<count){
  qb[i]=__float2bfloat16_rn(q[i]);
  kb[i]=__float2bfloat16_rn(k[i]);
  vb[i]=__float2bfloat16_rn(v[i]);
 }
}
__global__ void merge_output(const __nv_bfloat16* x,float* y,int64_t count,int tokens,int dim,int heads) {
 const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<count){const int col=i%(heads*dim),row=i/(heads*dim);y[i]=__bfloat162float(x[(int64_t(col/dim)*tokens+row)*dim+col%dim]);}
}
__global__ void merge_bf16(const __nv_bfloat16* input, __nv_bfloat16* output, int64_t count,
                           int tokens, int dim, int heads) {
 const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
 if (index >= count) return;
 const int column = index % (heads * dim), row = index / (heads * dim);
 output[index] = input[(int64_t(column / dim) * tokens + row) * dim + column % dim];
}
Tensor flash_attention_bf16_core(const Tensor&q,const Tensor&k,const Tensor&v) {
#ifdef LOCAVATAR_NO_SM80_FLASH
 (void)q; (void)k; (void)v;
 throw std::runtime_error("flash-bf16 requires SM80 or newer");
#else
 const int h=q.size(0),t=q.size(1),d=q.size(2);
 flash_scratch.ensure(h, t, d);
 Tensor& ob = flash_scratch.ob;
 Tensor& lse = flash_scratch.lse;
 Flash_fwd_params p{};p.q_ptr=const_cast<void*>(q.data());p.k_ptr=const_cast<void*>(k.data());p.v_ptr=const_cast<void*>(v.data());p.o_ptr=ob.data();p.softmax_lse_ptr=lse.data();
 p.q_batch_stride=p.k_batch_stride=p.v_batch_stride=p.o_batch_stride=int64_t(h)*t*d;
 p.q_row_stride=p.k_row_stride=p.v_row_stride=p.o_row_stride=d;
 p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=int64_t(t)*d;
 p.b=1;p.h=p.h_k=h;p.h_h_k_ratio=1;p.seqlen_q=t;p.seqlen_k=t;p.seqlen_q_rounded=p.seqlen_k_rounded=((t+127)/128)*128;p.total_q=t;p.d=p.d_rounded=d;
 p.scale_softmax=1.f/std::sqrt(float(d));p.scale_softmax_log2=p.scale_softmax*1.4426950408889634f;
 p.p_dropout=1.f;p.p_dropout_in_uint8_t=255;p.rp_dropout=1.f;p.scale_softmax_rp_dropout=p.scale_softmax;
 p.is_bf16=true;p.is_causal=false;p.window_size_left=p.window_size_right=-1;p.is_seqlens_k_cumulative=true;p.num_splits=1;
 if(d==128)run_mha_fwd_<cutlass::bfloat16_t,128,false>(p,nullptr);
 else run_mha_fwd_<cutlass::bfloat16_t,64,false>(p,nullptr);
 check(cudaGetLastError());++calls;
 if (!flash_scratch.output.data() || flash_scratch.output.shape() != std::vector<int64_t>{t, int64_t(h) * d})
  flash_scratch.output = Tensor({t, int64_t(h) * d},DataType::FP32,Backend::CUDA);
 Tensor& output = flash_scratch.output;
 merge_output<<<(output.numel()+255)/256,256>>>((const __nv_bfloat16*)ob.data(),(float*)output.data(),output.numel(),t,d,h);
 check(cudaGetLastError());return output;
#endif
}

Tensor sage_attention_bf16_core(const Tensor& q, const Tensor& k, const Tensor& v) {
#ifdef LOCAVATAR_NO_SM80_FLASH
 (void)q; (void)k; (void)v;
 throw std::runtime_error("sage-int8 requires SM80 or newer");
#else
 const int h=q.size(0), t=q.size(1), d=q.size(2);
 if (d != 128) throw std::invalid_argument("SageAttention H3 path requires head_dim=128");
 flash_scratch.ensure(h, t, d);
 if (!flash_scratch.sage_out.data() || flash_scratch.sage_out.shape() != std::vector<int64_t>{t, int64_t(h) * d})
  flash_scratch.sage_out = Tensor({t, int64_t(h) * d}, DataType::FP32, Backend::CUDA);
 const int padded = ((t + 127) / 128) * 128;
 if (flash_scratch.sage_padded != padded || !flash_scratch.q8.data()) {
  flash_scratch.q8 = Tensor({h,t,d}, DataType::INT8, Backend::CUDA);
  flash_scratch.k8 = Tensor({h,t,d}, DataType::INT8, Backend::CUDA);
  flash_scratch.v8 = Tensor({int64_t(h)*d,padded}, DataType::INT8, Backend::CUDA);
  flash_scratch.qscale = Tensor({1,h,((t+127)/128)*32}, DataType::FP32, Backend::CUDA);
  flash_scratch.kscale = Tensor({1,h,((t+127)/128)*4}, DataType::FP32, Backend::CUDA);
  flash_scratch.vscale = Tensor({int64_t(h)*d}, DataType::FP32, Backend::CUDA);
  flash_scratch.anchors = Tensor({static_cast<int64_t>(h * sizeof(int))}, DataType::UINT8, Backend::CUDA);
  flash_scratch.sage_padded = padded;
 }
 auto& s = flash_scratch;
 constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;
 const int64_t q_stride_b = int64_t(h)*t*d, q_stride_h = int64_t(t)*d, q_stride_n = d;
 jasna_ltx::sage_attention::launch_quant_qk_per_thread_int8(
     q.data(), s.q8.data(), s.qscale.data(), k.data(), s.k8.data(), s.kscale.data(),
     1, h, t, h, t, d, 128, 32, 128, 128,
     q_stride_b, q_stride_h, q_stride_n, q_stride_b, q_stride_h, q_stride_n,
     dtype_bf16, s.anchors.data(), nullptr);
 jasna_ltx::sage_attention::launch_quant_v_int8_kernel(
     v.data(), s.v8.data(), s.vscale.data(), 1, h, t, d, padded,
     q_stride_b, q_stride_h, q_stride_n, dtype_bf16, nullptr);
 jasna_ltx::sage_attention::launch_sage_attn_kernel(
     s.q8.data(), s.k8.data(), s.v8.data(), s.ob.data(), s.qscale.data(), s.kscale.data(),
     s.vscale.data(), nullptr, 0, 0, 0, 0, -1, 128, 1, t, t, h, h, d,
     q_stride_b, d, q_stride_h, q_stride_b, d, q_stride_h,
     int64_t(h)*d*padded, int64_t(d)*padded, padded,
     q_stride_b, d, q_stride_h, 1.f/std::sqrt(float(d)), dtype_bf16, nullptr, nullptr);
 check(cudaGetLastError());
 ++calls;
 Tensor& out = s.sage_out;
 merge_output<<<(out.numel()+255)/256,256>>>((const __nv_bfloat16*)s.ob.data(),
     (float*)out.data(), out.numel(), t, d, h);
 check(cudaGetLastError());
 return out;
#endif
}
}
void set_attention_backend(const char* b) {
 const std::string value(b);
 if(value!="tiled"&&value!="flash-bf16"&&value!="sage-int8")throw std::invalid_argument("attention backend must be tiled, flash-bf16 or sage-int8");
 enabled=value=="flash-bf16"||value=="sage-int8";
 sage_enabled=value=="sage-int8";calls=0;
}
const char* attention_backend(){return sage_enabled?"sage-int8":enabled?"flash-bf16":"tiled";}
uint64_t flash_attention_calls(){return calls;}
Tensor flash_attention_heads(const Tensor&q,const Tensor&k,const Tensor&v) {
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::FP32||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::FP32||v.dtype()!=DataType::FP32||!q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(0)<1||q.size(1)<1||(q.size(2)!=64&&q.size(2)!=128))throw std::invalid_argument("Invalid FlashAttention prepared QKV");
 if(current_device_major()<8)throw std::runtime_error("flash-bf16 requires SM80 or newer");
 flash_scratch.ensure(q.size(0), q.size(1), q.size(2));
 Tensor& qb = flash_scratch.qb;
 Tensor& kb = flash_scratch.kb;
 Tensor& vb = flash_scratch.vb;
 cast_qkv<<<(q.numel()+255)/256,256>>>(static_cast<const float*>(q.data()),static_cast<const float*>(k.data()),static_cast<const float*>(v.data()),static_cast<__nv_bfloat16*>(qb.data()),static_cast<__nv_bfloat16*>(kb.data()),static_cast<__nv_bfloat16*>(vb.data()),q.numel());
 check(cudaGetLastError());
 return flash_attention_bf16_core(qb,kb,vb);
}
Tensor flash_attention_heads_bf16(const Tensor&q,const Tensor&k,const Tensor&v) {
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::BF16||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::BF16||v.dtype()!=DataType::BF16||!q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(0)<1||q.size(1)<1||(q.size(2)!=64&&q.size(2)!=128))throw std::invalid_argument("Invalid BF16 FlashAttention prepared QKV");
 if(current_device_major()<8)throw std::runtime_error("flash-bf16 requires SM80 or newer");
 return flash_attention_bf16_core(q,k,v);
}
static int flash_split_count(int heads, int queries, int keys) {
 const int query_blocks = heads * ((queries + 63) / 64);
 const int key_blocks = (keys + 127) / 128;
 if (key_blocks <= 1) return 1;
 int device = 0, sm_count = 0;
 check(cudaGetDevice(&device));
 check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
 const int wave_size = sm_count * 2;
 if (query_blocks >= 0.8f * wave_size) return 1;
 const int max_splits = std::min({128, wave_size, key_blocks});
 std::array<float, 128> occupancy{};
 float peak = 0.f;
 for (int split = 1; split <= max_splits; ++split) {
  if (split > 1 && (key_blocks + split - 1) / split == (key_blocks + split - 2) / (split - 1)) continue;
  const float waves = float(query_blocks * split) / wave_size;
  occupancy[split - 1] = waves / std::ceil(waves);
  peak = std::max(peak, occupancy[split - 1]);
 }
 for (int split = 1; split <= max_splits; ++split) {
  if (occupancy[split - 1] >= 0.85 * peak) return split;
 }
 return 1;
}

static Tensor rectangular_attention(const Tensor& q, const Tensor& k, const Tensor& v, DataType output_dtype,
                                    bool split_kv = false) {
#ifdef LOCAVATAR_NO_SM80_FLASH
 (void)q; (void)k; (void)v; (void)output_dtype; (void)split_kv;
 throw std::runtime_error("flash-bf16 requires SM80 or newer");
#else
 if(q.backend()!=Backend::CUDA || k.backend()!=Backend::CUDA || v.backend()!=Backend::CUDA ||
    q.dtype()!=DataType::BF16 || k.dtype()!=DataType::BF16 || v.dtype()!=DataType::BF16 ||
    q.ndim()!=3 || k.ndim()!=3 || k.shape()!=v.shape() || q.size(0)!=k.size(0) ||
    q.size(2)!=k.size(2) || (q.size(2)!=64 && q.size(2)!=128) || q.size(1)<1 || k.size(1)<1 ||
    !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous())
  throw std::invalid_argument("Invalid rectangular BF16 QKV");
 const int h=q.size(0),nq=q.size(1),nk=k.size(1),d=q.size(2);
 const bool direct_bf16 = (output_dtype == DataType::BF16);
 Tensor out({nq,int64_t(h)*d},output_dtype,Backend::CUDA);
 Tensor ob;
 if (!direct_bf16) ob = Tensor(q.shape(),DataType::BF16,Backend::CUDA);
 Tensor lse({h,nq},DataType::FP32,Backend::CUDA);
 Flash_fwd_params p{};
 p.q_ptr=const_cast<void*>(q.data());p.k_ptr=const_cast<void*>(k.data());p.v_ptr=const_cast<void*>(v.data());
 p.o_ptr=direct_bf16 ? out.data() : ob.data();p.softmax_lse_ptr=lse.data();
 p.q_batch_stride=int64_t(h)*nq*d;p.o_batch_stride=int64_t(h)*nq*d;
 p.k_batch_stride=p.v_batch_stride=int64_t(h)*nk*d;
 p.q_row_stride=p.k_row_stride=p.v_row_stride=d;
 p.o_row_stride=direct_bf16 ? int64_t(h)*d : d;
 p.q_head_stride=int64_t(nq)*d;p.o_head_stride=direct_bf16 ? d : int64_t(nq)*d;
 p.k_head_stride=p.v_head_stride=int64_t(nk)*d;
 p.b=1;p.h=p.h_k=h;p.h_h_k_ratio=1;p.seqlen_q=nq;p.seqlen_k=nk;
 p.seqlen_q_rounded=((nq+127)/128)*128;p.seqlen_k_rounded=((nk+127)/128)*128;
 p.total_q=nq;p.d=p.d_rounded=d;p.scale_softmax=1.f/std::sqrt(float(d));
 p.scale_softmax_log2=p.scale_softmax*1.4426950408889634f;
 p.p_dropout=1.f;p.p_dropout_in_uint8_t=255;p.rp_dropout=1.f;p.scale_softmax_rp_dropout=p.scale_softmax;
 p.is_bf16=true;p.is_causal=false;p.window_size_left=p.window_size_right=-1;
 p.is_seqlens_k_cumulative=true;p.num_splits=1;
 Tensor partial_lse, partial_output;
 if (split_kv && d == 128) {
  p.num_splits = flash_split_count(h, nq, nk);
  if (p.num_splits > 1) {
   partial_lse = Tensor({p.num_splits, h, nq}, DataType::FP32, Backend::CUDA);
   partial_output = Tensor({p.num_splits, h, nq, d}, DataType::FP32, Backend::CUDA);
   p.softmax_lseaccum_ptr = partial_lse.data();
   p.oaccum_ptr = partial_output.data();
  }
 }
 if(d==64)run_mha_fwd_<cutlass::bfloat16_t,64,false>(p,nullptr);
 else run_mha_fwd_<cutlass::bfloat16_t,128,false>(p,nullptr);
 check(cudaGetLastError());
 if (!direct_bf16) {
  merge_output<<<(out.numel()+255)/256,256>>>((const __nv_bfloat16*)ob.data(),(float*)out.data(),out.numel(),nq,d,h);
  check(cudaGetLastError());
 }
 return out;
#endif
}
Tensor flash_attention_rect_bf16(const Tensor& q,const Tensor& k,const Tensor& v) {
 return rectangular_attention(q,k,v,DataType::FP32);
}
Tensor flash_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v, bool split_kv) {
 if (current_device_major() < 8) throw std::runtime_error("flash-bf16 requires SM80 or newer");
 return rectangular_attention(q, k, v, DataType::BF16, split_kv);
}
Tensor sage_attention_heads_bf16(const Tensor&q,const Tensor&k,const Tensor&v) {
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::BF16||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||
    k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::BF16||v.dtype()!=DataType::BF16||
    !q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(0)!=56||q.size(1)<1||q.size(2)!=128)
   throw std::invalid_argument("Invalid SageAttention H3 QKV");
 if(current_device_major()<8)throw std::runtime_error("sage-int8 requires SM80 or newer");
 return sage_attention_bf16_core(q,k,v);
}

Tensor sage_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v) {
#ifdef LOCAVATAR_NO_SM80_FLASH
 (void)q; (void)k; (void)v;
 throw std::runtime_error("sage-int8 requires SM80 or newer");
#else
 const int h = q.size(0), nq = q.size(1), nk = k.size(1), d = q.size(2);
 if (d != 128) throw std::invalid_argument("SageAttention rect path requires head_dim=128");
 const int padded_nk = ((nk + 127) / 128) * 128;
 const int qscale_len = ((nq + 127) / 128) * 32;
 const int kscale_len = ((nk + 127) / 128) * 4;
 struct SageRectScratch {
  Tensor q8, k8, v8, qscale, kscale, vscale, anchors;
  int64_t q_cap = 0, k_cap = 0, v_cap = 0, qs_cap = 0, ks_cap = 0, vs_cap = 0, a_cap = 0;
  void ensure(int h_, int nq_, int nk_, int pad_nk_, int qs_, int ks_) {
   const int64_t qn = int64_t(h_) * nq_ * 128;
   const int64_t kn = int64_t(h_) * nk_ * 128;
   const int64_t vn = int64_t(h_) * 128 * pad_nk_;
   const int64_t qsn = int64_t(h_) * qs_;
   const int64_t ksn = int64_t(h_) * ks_;
   const int64_t vsn = int64_t(h_) * 128;
   const int64_t an = int64_t(h_) * sizeof(int);
   if (qn > q_cap) { q8 = Tensor({qn}, DataType::INT8, Backend::CUDA); q_cap = qn; }
   if (kn > k_cap) { k8 = Tensor({kn}, DataType::INT8, Backend::CUDA); k_cap = kn; }
   if (vn > v_cap) { v8 = Tensor({vn}, DataType::INT8, Backend::CUDA); v_cap = vn; }
   if (qsn > qs_cap) { qscale = Tensor({qsn}, DataType::FP32, Backend::CUDA); qs_cap = qsn; }
   if (ksn > ks_cap) { kscale = Tensor({ksn}, DataType::FP32, Backend::CUDA); ks_cap = ksn; }
   if (vsn > vs_cap) { vscale = Tensor({vsn}, DataType::FP32, Backend::CUDA); vs_cap = vsn; }
   if (an > a_cap) { anchors = Tensor({an}, DataType::UINT8, Backend::CUDA); a_cap = an; }
  }
 };
 static thread_local SageRectScratch s;
 s.ensure(h, nq, nk, padded_nk, qscale_len, kscale_len);
 constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;
 const int64_t q_sb = int64_t(h) * nq * d, q_sh = int64_t(nq) * d;
 const int64_t k_sb = int64_t(h) * nk * d, k_sh = int64_t(nk) * d;
 jasna_ltx::sage_attention::launch_quant_qk_per_thread_int8(
     q.data(), s.q8.data(), s.qscale.data(), k.data(), s.k8.data(), s.kscale.data(),
     1, h, nq, h, nk, d, 128, 32, 128, 128,
     q_sb, q_sh, d, k_sb, k_sh, d, dtype_bf16, s.anchors.data(), nullptr);
 jasna_ltx::sage_attention::launch_quant_v_int8_kernel(
     v.data(), s.v8.data(), s.vscale.data(), 1, h, nk, d, padded_nk,
     k_sb, k_sh, d, dtype_bf16, nullptr);
 Tensor out({nq, int64_t(h) * d}, DataType::BF16, Backend::CUDA);
 jasna_ltx::sage_attention::launch_sage_attn_kernel(
     s.q8.data(), s.k8.data(), s.v8.data(), out.data(), s.qscale.data(), s.kscale.data(),
     s.vscale.data(), nullptr, 0, 0, 0, 0, -1, 128, 1, nq, nk, h, h, d,
     q_sb, d, q_sh, k_sb, d, k_sh,
     int64_t(h) * d * padded_nk, int64_t(d) * padded_nk, padded_nk,
     q_sb, int64_t(h) * d, d, 1.f / std::sqrt(float(d)), dtype_bf16, nullptr, nullptr);
 check(cudaGetLastError());
 return out;
#endif
}

namespace {
using BF16_s = __nv_bfloat16;

__device__ __forceinline__ void sage75_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
 uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
 asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
              : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void sage75_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
 uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
 asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
              : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void sage75_mma_s8s8(int& d0, int& d1, uint32_t a, uint32_t b) {
 asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
              : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void sage75_mma_s8s8_zero(int& d0, int& d1, uint32_t a, uint32_t b) {
 asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {0, 0};\n"
              : "=r"(d0), "=r"(d1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void sage75_mma_u8s8(int& d0, int& d1, uint32_t a, uint32_t b) {
 asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
              : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void sage75_mma_u8s8_zero(int& d0, int& d1, uint32_t a, uint32_t b) {
 asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {0, 0};\n"
              : "=r"(d0), "=r"(d1) : "r"(a), "r"(b));
}

template <typename T>
__device__ __forceinline__ float sage75_to_f32(T v);
template <> __device__ __forceinline__ float sage75_to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float sage75_to_f32<BF16_s>(BF16_s v) { return __bfloat162float(v); }

__device__ __forceinline__ uint32_t sage75_pack_s8x4(int a, int b, int c, int d) {
 return (uint32_t(a & 0xFF)) | (uint32_t(b & 0xFF) << 8) | (uint32_t(c & 0xFF) << 16) | (uint32_t(d & 0xFF) << 24);
}

template <typename T>
__global__ void sage75_quant_q_d128(const T* __restrict__ q, int8_t* __restrict__ q_i8,
                                    float* __restrict__ q_scale, int total_rows, float sm_log2e) {
 const int warp_in_block = threadIdx.x >> 5;
 const int lane = threadIdx.x & 31;
 const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
 if (row >= total_rows) return;
 const uint2 raw = *reinterpret_cast<const uint2*>(q + int64_t(row) * 128 + lane * 4);
 const T* elems = reinterpret_cast<const T*>(&raw);
 float v0 = sage75_to_f32(elems[0]), v1 = sage75_to_f32(elems[1]);
 float v2 = sage75_to_f32(elems[2]), v3 = sage75_to_f32(elems[3]);
 float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
 for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
 const float inv = amax > 0.f ? (127.f / amax) : 0.f;
 if (lane == 0) q_scale[row] = (amax / 127.f) * sm_log2e;
 *reinterpret_cast<uint32_t*>(q_i8 + int64_t(row) * 128 + lane * 4) = sage75_pack_s8x4(
     max(-127, min(127, __float2int_rn(v0 * inv))),
     max(-127, min(127, __float2int_rn(v1 * inv))),
     max(-127, min(127, __float2int_rn(v2 * inv))),
     max(-127, min(127, __float2int_rn(v3 * inv))));
}

template <typename T>
__global__ void sage75_kv_stats_d128(const T* __restrict__ k, const T* __restrict__ v,
                                     float* __restrict__ k_mean, float* __restrict__ v_scale, int H, int Sk) {
 const int d_base = blockIdx.x * 32;
 const int h = blockIdx.y;
 const int tx = threadIdx.x & 31;
 const int ty = threadIdx.x >> 5;
 const int d = d_base + tx;
 const T* k_base = k + int64_t(h) * Sk * 128 + d;
 const T* v_base = v + int64_t(h) * Sk * 128 + d;
 float ksum = 0.f, vamax = 0.f;
 for (int r = ty; r < Sk; r += 8) {
  ksum += sage75_to_f32(k_base[int64_t(r) * 128]);
  vamax = fmaxf(vamax, fabsf(sage75_to_f32(v_base[int64_t(r) * 128])));
 }
 __shared__ float sk[8][32];
 __shared__ float sv[8][32];
 sk[ty][tx] = ksum;
 sv[ty][tx] = vamax;
 __syncthreads();
 if (ty == 0) {
  float tot = sk[0][tx] + sk[1][tx] + sk[2][tx] + sk[3][tx] + sk[4][tx] + sk[5][tx] + sk[6][tx] + sk[7][tx];
  float mx = fmaxf(fmaxf(fmaxf(sv[0][tx], sv[1][tx]), fmaxf(sv[2][tx], sv[3][tx])),
                   fmaxf(fmaxf(sv[4][tx], sv[5][tx]), fmaxf(sv[6][tx], sv[7][tx])));
  k_mean[h * 128 + d] = tot / float(Sk);
  v_scale[h * 128 + d] = mx / 127.f;
 }
}

template <typename T>
__global__ void sage75_quant_k_block128(const T* __restrict__ k, const float* __restrict__ k_mean,
                                        int8_t* __restrict__ k_i8, float* __restrict__ k_blk_scale,
                                        int H, int Sk, int num_k_blocks) {
 const int kb = blockIdx.x;
 const int h = blockIdx.y;
 const int warp = threadIdx.x >> 5;
 const int lane = threadIdx.x & 31;
 const int k_base = kb * 128;
 const float* mu = k_mean + h * 128;
 const float mu0 = mu[lane * 4 + 0], mu1 = mu[lane * 4 + 1], mu2 = mu[lane * 4 + 2], mu3 = mu[lane * 4 + 3];
 float amax = 0.f;
 const T* k_head = k + int64_t(h) * Sk * 128;
 #pragma unroll
 for (int i = 0; i < 16; ++i) {
  const int r = k_base + warp * 16 + i;
  if (r < Sk) {
   const uint2 raw = *reinterpret_cast<const uint2*>(k_head + int64_t(r) * 128 + lane * 4);
   const T* e = reinterpret_cast<const T*>(&raw);
   amax = fmaxf(amax, fmaxf(fmaxf(fabsf(sage75_to_f32(e[0]) - mu0), fabsf(sage75_to_f32(e[1]) - mu1)),
                            fmaxf(fabsf(sage75_to_f32(e[2]) - mu2), fabsf(sage75_to_f32(e[3]) - mu3))));
  }
 }
 for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
 __shared__ float s_wmax[8];
 if (lane == 0) s_wmax[warp] = amax;
 __syncthreads();
 if (threadIdx.x == 0) {
  float bm = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                   fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
  s_wmax[0] = bm;
  k_blk_scale[h * num_k_blocks + kb] = bm / 127.f;
 }
 __syncthreads();
 const float bm = s_wmax[0];
 const float inv = bm > 0.f ? (127.f / bm) : 0.f;
 int8_t* dst_head = k_i8 + int64_t(h) * Sk * 128;
 #pragma unroll
 for (int i = 0; i < 16; ++i) {
  const int r = k_base + warp * 16 + i;
  if (r < Sk) {
   const uint2 raw = *reinterpret_cast<const uint2*>(k_head + int64_t(r) * 128 + lane * 4);
   const T* e = reinterpret_cast<const T*>(&raw);
   *reinterpret_cast<uint32_t*>(dst_head + int64_t(r) * 128 + lane * 4) = sage75_pack_s8x4(
       max(-127, min(127, __float2int_rn((sage75_to_f32(e[0]) - mu0) * inv))),
       max(-127, min(127, __float2int_rn((sage75_to_f32(e[1]) - mu1) * inv))),
       max(-127, min(127, __float2int_rn((sage75_to_f32(e[2]) - mu2) * inv))),
       max(-127, min(127, __float2int_rn((sage75_to_f32(e[3]) - mu3) * inv))));
  }
 }
}

template <typename T>
__global__ void sage75_quant_v_transpose(const T* __restrict__ v, const float* __restrict__ v_scale,
                                         int8_t* __restrict__ v_t, int H, int Sk, int Sk_pad) {
 __shared__ int8_t tile[64][33];
 const int k_base = blockIdx.x * 64;
 const int d_base = blockIdx.y * 32;
 const int h = blockIdx.z;
 const int tx = threadIdx.x;
 const int ty = threadIdx.y;
 const float sc = v_scale[h * 128 + d_base + tx];
 const float inv = sc > 0.f ? (1.f / sc) : 0.f;
 const T* src_head = v + int64_t(h) * Sk * 128;
 #pragma unroll
 for (int i = 0; i < 8; ++i) {
  const int r = ty + i * 8;
  const int k = k_base + r;
  int8_t qv = 0;
  if (k < Sk) {
   int qi = __float2int_rn(sage75_to_f32(src_head[int64_t(k) * 128 + d_base + tx]) * inv);
   qv = static_cast<int8_t>(max(-127, min(127, qi)));
  }
  tile[r][tx] = qv;
 }
 __syncthreads();
 int8_t* dst_head = v_t + int64_t(h) * 128 * Sk_pad;
 const int tid = ty * 32 + tx;
 const int d_local = tid >> 4;
 const int k4 = tid & 15;
 #pragma unroll
 for (int half = 0; half < 2; ++half) {
  const int d = d_local + half * 16;
  const int k0 = k4 * 4;
  *reinterpret_cast<uint32_t*>(dst_head + int64_t(d_base + d) * Sk_pad + k_base + k0) =
      sage75_pack_s8x4(tile[k0 + 0][d], tile[k0 + 1][d], tile[k0 + 2][d], tile[k0 + 3][d]);
 }
}

__global__ __launch_bounds__(256, 1)
void sage75_attn_d128_kernel(const int8_t* __restrict__ q_i8, const float* __restrict__ q_scale,
                             const int8_t* __restrict__ k_i8, const float* __restrict__ k_blk_scale,
                             const int8_t* __restrict__ v_t, const float* __restrict__ v_scale,
                             BF16_s* __restrict__ out, int H, int Sq, int Sk, int Sk_pad) {
 constexpr int BM = 128, BN = 128, D = 128;
 __shared__ __align__(16) uint4 smem_k[BN][8];
 __shared__ __align__(16) uint4 smem_v[D][8];

 const int tid = threadIdx.x;
 const int warp = tid >> 5;
 const int lane = tid & 31;
 const int lane_r = lane >> 2;
 const int lane_k = lane & 3;
 const int q_base = blockIdx.x * BM;
 const int h = blockIdx.y;
 const int num_k_blocks = (Sk + BN - 1) / BN;

 const int8_t* q_head = q_i8 + int64_t(h) * Sq * D;
 const float* qsc_head = q_scale + int64_t(h) * Sq;
 const int8_t* k_head = k_i8 + int64_t(h) * Sk * D;
 const float* kbsc_head = k_blk_scale + int64_t(h) * num_k_blocks;
 const int8_t* vt_head = v_t + int64_t(h) * D * Sk_pad;

 const int r0 = tid >> 3, c0 = tid & 7;
 const int ld_mat = lane >> 3;
 const int ld_row = lane & 7;
 const int q_ld_r = warp * 16 + (ld_mat & 1) * 8 + ld_row;
 const int q_xor = q_ld_r & 7;

 #pragma unroll
 for (int it = 0; it < 4; ++it) {
  const int r = r0 + it * 32;
  smem_k[r][c0 ^ (r & 7)] = (q_base + r < Sq)
      ? *reinterpret_cast<const uint4*>(q_head + int64_t(q_base + r) * D + c0 * 16) : uint4{};
 }
 __syncthreads();

 uint32_t qa[8][2];
 #pragma unroll
 for (int ks = 0; ks < 8; ++ks) {
  sage75_ldmatrix_x2(qa[ks][0], qa[ks][1], &smem_k[q_ld_r][ks ^ q_xor]);
 }
 __syncthreads();

 #pragma unroll
 for (int it = 0; it < 4; ++it) {
  const int r = r0 + it * 32;
  smem_k[r][c0 ^ (r & 7)] = (r < Sk)
      ? *reinterpret_cast<const uint4*>(k_head + int64_t(r) * D + c0 * 16) : uint4{};
 }
 __syncthreads();

 float q_sc[2];
 #pragma unroll
 for (int m = 0; m < 2; ++m) {
  const int r = q_base + warp * 16 + m * 8 + lane_r;
  q_sc[m] = (r < Sq) ? qsc_head[r] : 0.f;
 }

 float o_acc[2][16][2]{};
 float m_i[2] = {-1e30f, -1e30f};
 float l_i[2] = {0.f, 0.f};

 const int base_lane = lane & ~3;
 const int shuf_src0 = base_lane + ((lane_k & 1) << 1);
 const int shuf_src1 = shuf_src0 + 1;
 const uint32_t perm_sel = (lane_k < 2) ? 0x5410u : 0x7632u;

 for (int kb = 0; kb < num_k_blocks; ++kb) {
  const int k_base = kb * BN;
  const bool is_tail = (k_base + BN > Sk);

  uint4 rv[4];
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
   const int r = r0 + it * 32;
   rv[it] = *reinterpret_cast<const uint4*>(vt_head + int64_t(r) * Sk_pad + k_base + c0 * 16);
  }

  int s_dot[2][16][2];
  uint32_t kb_reg[2][4];
  {
   const int k_ld_r0 = ld_mat * 8 + ld_row;
   sage75_ldmatrix_x4(kb_reg[0][0], kb_reg[0][1], kb_reg[0][2], kb_reg[0][3], &smem_k[k_ld_r0][0 ^ (k_ld_r0 & 7)]);
  }
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
   #pragma unroll
   for (int nb = 0; nb < 4; ++nb) {
    const int cur_slot = (ks * 4 + nb) & 1;
    const int nxt_slot = cur_slot ^ 1;
    if (ks < 7 || nb < 3) {
     const int n_nb = (nb == 3) ? 0 : (nb + 1);
     const int n_ks = (nb == 3) ? (ks + 1) : ks;
     const int k_ld_rn = n_nb * 32 + ld_mat * 8 + ld_row;
     sage75_ldmatrix_x4(kb_reg[nxt_slot][0], kb_reg[nxt_slot][1], kb_reg[nxt_slot][2], kb_reg[nxt_slot][3],
                        &smem_k[k_ld_rn][n_ks ^ (k_ld_rn & 7)]);
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
     #pragma unroll
     for (int n = 0; n < 4; ++n) {
      if (ks == 0) sage75_mma_s8s8_zero(s_dot[m][nb * 4 + n][0], s_dot[m][nb * 4 + n][1], qa[ks][m], kb_reg[cur_slot][n]);
      else sage75_mma_s8s8(s_dot[m][nb * 4 + n][0], s_dot[m][nb * 4 + n][1], qa[ks][m], kb_reg[cur_slot][n]);
     }
    }
   }
  }

  #pragma unroll
  for (int it = 0; it < 4; ++it) {
   const int r = r0 + it * 32;
   smem_v[r][c0 ^ (r & 7)] = rv[it];
  }

  const float k_sc = kbsc_head[kb];
  uint32_t p_reg[2][8];
  float p_scale[2];
  #pragma unroll
  for (int m = 0; m < 2; ++m) {
   const float qk_sc = q_sc[m] * k_sc;
   int imax = -2147483647;
   if (!is_tail) {
    #pragma unroll
    for (int n = 0; n < 16; ++n) imax = max(imax, max(s_dot[m][n][0], s_dot[m][n][1]));
   } else {
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
     const int c0_k = n * 8 + lane_k * 2;
     if (k_base + c0_k < Sk) imax = max(imax, s_dot[m][n][0]);
     if (k_base + c0_k + 1 < Sk) imax = max(imax, s_dot[m][n][1]);
    }
   }
   imax = max(imax, __shfl_xor_sync(0xffffffffu, imax, 1));
   imax = max(imax, __shfl_xor_sync(0xffffffffu, imax, 2));
   const float bm = float(imax) * qk_sc;
   const float new_m = fmaxf(m_i[m], bm);
   const float alpha = (kb == 0) ? 0.f : exp2f(m_i[m] - new_m);
   const float beta = exp2f(bm - new_m);

   if (kb > 0 && alpha != 1.f) {
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
     o_acc[m][d][0] *= alpha;
     o_acc[m][d][1] *= alpha;
    }
   }

   float bl = 0.f;
   #pragma unroll
   for (int ks = 0; ks < 8; ++ks) {
    const int n0 = ks * 2, n1 = ks * 2 + 1;
    float p00, p01, p10, p11;
    if (!is_tail) {
     p00 = exp2f(float(s_dot[m][n0][0] - imax) * qk_sc);
     p01 = exp2f(float(s_dot[m][n0][1] - imax) * qk_sc);
     p10 = exp2f(float(s_dot[m][n1][0] - imax) * qk_sc);
     p11 = exp2f(float(s_dot[m][n1][1] - imax) * qk_sc);
    } else {
     const int c0_k = n0 * 8 + lane_k * 2;
     const int c1_k = n1 * 8 + lane_k * 2;
     p00 = (k_base + c0_k < Sk) ? exp2f(float(s_dot[m][n0][0] - imax) * qk_sc) : 0.f;
     p01 = (k_base + c0_k + 1 < Sk) ? exp2f(float(s_dot[m][n0][1] - imax) * qk_sc) : 0.f;
     p10 = (k_base + c1_k < Sk) ? exp2f(float(s_dot[m][n1][0] - imax) * qk_sc) : 0.f;
     p11 = (k_base + c1_k + 1 < Sk) ? exp2f(float(s_dot[m][n1][1] - imax) * qk_sc) : 0.f;
    }
    bl += (p00 + p01) + (p10 + p11);
    const uint32_t both = static_cast<uint32_t>(__float2int_rn(p00 * 255.f)) |
                          (static_cast<uint32_t>(__float2int_rn(p01 * 255.f)) << 8) |
                          (static_cast<uint32_t>(__float2int_rn(p10 * 255.f)) << 16) |
                          (static_cast<uint32_t>(__float2int_rn(p11 * 255.f)) << 24);
    const uint32_t b0 = __shfl_sync(0xffffffffu, both, shuf_src0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, both, shuf_src1);
    p_reg[m][ks] = __byte_perm(b0, b1, perm_sel);
   }
   bl += __shfl_xor_sync(0xffffffffu, bl, 1);
   bl += __shfl_xor_sync(0xffffffffu, bl, 2);
   l_i[m] = l_i[m] * alpha + bl * beta;
   m_i[m] = new_m;
   p_scale[m] = beta * (1.f / 255.f);
  }

  __syncthreads();

  uint4 rk[4];
  const bool has_next = (kb + 1 < num_k_blocks);
  if (has_next) {
   const int nk_base = (kb + 1) * BN;
   #pragma unroll
   for (int it = 0; it < 4; ++it) {
    const int r = r0 + it * 32;
    rk[it] = (nk_base + r < Sk)
        ? *reinterpret_cast<const uint4*>(k_head + int64_t(nk_base + r) * D + c0 * 16) : uint4{};
   }
  }

  #pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
   int pv_dot[2][4][2];
   const int v_ld_r = nb * 32 + ld_mat * 8 + ld_row;
   const int v_xor = v_ld_r & 7;
   uint32_t vb[2][4];
   sage75_ldmatrix_x4(vb[0][0], vb[0][1], vb[0][2], vb[0][3], &smem_v[v_ld_r][0 ^ v_xor]);
   #pragma unroll
   for (int ks = 0; ks < 8; ++ks) {
    const int fc = ks & 1, fn = fc ^ 1;
    if (ks < 7) {
     sage75_ldmatrix_x4(vb[fn][0], vb[fn][1], vb[fn][2], vb[fn][3], &smem_v[v_ld_r][(ks + 1) ^ v_xor]);
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
     #pragma unroll
     for (int n = 0; n < 4; ++n) {
      if (ks == 0) sage75_mma_u8s8_zero(pv_dot[m][n][0], pv_dot[m][n][1], p_reg[m][ks], vb[fc][n]);
      else sage75_mma_u8s8(pv_dot[m][n][0], pv_dot[m][n][1], p_reg[m][ks], vb[fc][n]);
     }
    }
   }
   #pragma unroll
   for (int m = 0; m < 2; ++m) {
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
     o_acc[m][nb * 4 + n][0] = fmaf(float(pv_dot[m][n][0]), p_scale[m], o_acc[m][nb * 4 + n][0]);
     o_acc[m][nb * 4 + n][1] = fmaf(float(pv_dot[m][n][1]), p_scale[m], o_acc[m][nb * 4 + n][1]);
    }
   }
  }

  if (has_next) {
   #pragma unroll
   for (int it = 0; it < 4; ++it) {
    const int r = r0 + it * 32;
    smem_k[r][c0 ^ (r & 7)] = rk[it];
   }
   __syncthreads();
  }
 }

 const float* vsc = v_scale + h * D;
 #pragma unroll
 for (int m = 0; m < 2; ++m) {
  const int r = q_base + warp * 16 + m * 8 + lane_r;
  if (r >= Sq) continue;
  const float inv_l = 1.f / l_i[m];
  BF16_s* dst_row = out + int64_t(r) * (H * D) + h * D;
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
   const int d0 = n * 8 + lane_k * 2;
   const BF16_s b0 = __float2bfloat16_rn(o_acc[m][n][0] * inv_l * vsc[d0]);
   const BF16_s b1 = __float2bfloat16_rn(o_acc[m][n][1] * inv_l * vsc[d0 + 1]);
   __nv_bfloat162 pair(b0, b1);
   *reinterpret_cast<uint32_t*>(dst_row + d0) = *reinterpret_cast<uint32_t*>(&pair);
  }
 }
}

template <typename T>
Tensor launch_sage_sm75_d128(const Tensor& q, const Tensor& k, const Tensor& v) {
 const int H = static_cast<int>(q.size(0));
 const int Sq = static_cast<int>(q.size(1));
 const int Sk = static_cast<int>(k.size(1));
 const int num_k_blocks = (Sk + 127) / 128;
 const int Sk_pad = num_k_blocks * 128;

 Tensor q8({int64_t(H) * Sq * 128}, DataType::INT8, Backend::CUDA);
 Tensor qsc({int64_t(H) * Sq}, DataType::FP32, Backend::CUDA);
 Tensor k8({int64_t(H) * Sk * 128}, DataType::INT8, Backend::CUDA);
 Tensor kbsc({int64_t(H) * num_k_blocks}, DataType::FP32, Backend::CUDA);
 Tensor kmu({int64_t(H) * 128}, DataType::FP32, Backend::CUDA);
 Tensor vt8({int64_t(H) * 128 * Sk_pad}, DataType::INT8, Backend::CUDA);
 Tensor vsc({int64_t(H) * 128}, DataType::FP32, Backend::CUDA);
 Tensor out({Sq, int64_t(H) * 128}, DataType::BF16, Backend::CUDA);

 const float sm_log2e = (1.f / std::sqrt(128.f)) * 1.4426950408889634f;
 sage75_quant_q_d128<T><<<(H * Sq + 7) / 8, 256>>>(
     static_cast<const T*>(q.data()), static_cast<int8_t*>(q8.data()),
     static_cast<float*>(qsc.data()), H * Sq, sm_log2e);
 sage75_kv_stats_d128<T><<<dim3(4, H), 256>>>(
     static_cast<const T*>(k.data()), static_cast<const T*>(v.data()),
     static_cast<float*>(kmu.data()), static_cast<float*>(vsc.data()), H, Sk);
 sage75_quant_k_block128<T><<<dim3(num_k_blocks, H), 256>>>(
     static_cast<const T*>(k.data()), static_cast<const float*>(kmu.data()),
     static_cast<int8_t*>(k8.data()), static_cast<float*>(kbsc.data()), H, Sk, num_k_blocks);
 sage75_quant_v_transpose<T><<<dim3(Sk_pad / 64, 4, H), dim3(32, 8)>>>(
     static_cast<const T*>(v.data()), static_cast<const float*>(vsc.data()),
     static_cast<int8_t*>(vt8.data()), H, Sk, Sk_pad);
 sage75_attn_d128_kernel<<<dim3((Sq + 127) / 128, H), 256>>>(
     static_cast<const int8_t*>(q8.data()), static_cast<const float*>(qsc.data()),
     static_cast<const int8_t*>(k8.data()), static_cast<const float*>(kbsc.data()),
     static_cast<const int8_t*>(vt8.data()), static_cast<const float*>(vsc.data()),
     static_cast<BF16_s*>(out.data()), H, Sq, Sk, Sk_pad);
 check(cudaGetLastError());
 return out;
}
} // namespace

Tensor sage_attention_sm75_d128(const Tensor& q, const Tensor& k, const Tensor& v) {
 if (q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3 || q.size(2) != 128 || k.size(2) != 128 || v.size(2) != 128 ||
     q.size(0) != k.size(0) || k.size(0) != v.size(0) || k.size(1) != v.size(1) || q.dtype() != k.dtype() || k.dtype() != v.dtype())
  throw std::invalid_argument("sage_attention_sm75_d128 expects matching [H, S, 128] FP16 or BF16 tensors");
 if (q.dtype() == DataType::FP16) return launch_sage_sm75_d128<__half>(q, k, v);
 if (q.dtype() == DataType::BF16) return launch_sage_sm75_d128<BF16_s>(q, k, v);
 throw std::invalid_argument("sage_attention_sm75_d128 expects FP16 or BF16");
}
}
