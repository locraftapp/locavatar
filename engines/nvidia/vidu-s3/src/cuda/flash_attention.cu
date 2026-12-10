#include "cuda/flash_attention.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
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
}
