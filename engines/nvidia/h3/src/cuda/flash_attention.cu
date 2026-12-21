#include "cuda/flash_attention.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "flash.h"
#include "launchers.h"
#include <cutlass/bfloat16.h>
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
 Tensor qb, kb, vb, ob, lse, output, output_bf16, sage_out, sage_out_bf16;
 Tensor q8, k8, v8, qscale, kscale, vscale, anchors;
 int sage_cap_padded = 0;
 int sage_cta_k = 0;
 int h = 0, cap_t = 0, d = 0;
 void ensure(int heads, int tokens, int dim) {
  if (h == heads && d == dim && tokens <= cap_t && qb.data()) return;
  const int new_cap = (h == heads && d == dim) ? std::max(cap_t, tokens) : tokens;
  h = heads; cap_t = new_cap; d = dim;
  sage_cap_padded = 0;
  sage_cta_k = 0;
  q8 = Tensor(); k8 = Tensor(); v8 = Tensor(); qscale = Tensor(); kscale = Tensor();
  vscale = Tensor(); anchors = Tensor(); sage_out = Tensor(); sage_out_bf16 = Tensor();
  output = Tensor(); output_bf16 = Tensor();
  const std::vector<int64_t> qshape{heads, cap_t, dim};
  qb = Tensor(qshape, DataType::BF16, Backend::CUDA);
  kb = Tensor(qshape, DataType::BF16, Backend::CUDA);
  vb = Tensor(qshape, DataType::BF16, Backend::CUDA);
  ob = Tensor(qshape, DataType::BF16, Backend::CUDA);
  lse = Tensor({heads, cap_t}, DataType::FP32, Backend::CUDA);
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
__global__ void merge_bf16_vec8(const uint4* __restrict__ input, uint4* __restrict__ output,
                                int64_t count8, int tokens, int dim8, int heads) {
 const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
 if (idx >= count8) return;
 const int row_w = heads * dim8;
 const int row = static_cast<int>(idx / row_w);
 const int col = static_cast<int>(idx - int64_t(row) * row_w);
 const int h = col / dim8;
 const int d = col - h * dim8;
 output[idx] = input[(int64_t(h) * tokens + row) * dim8 + d];
}
static inline void launch_merge_bf16(const void* src, void* dst, int64_t numel,
                                     int tokens, int dim, int heads, cudaStream_t stream = nullptr) {
 if ((dim & 7) == 0) {
  const int64_t c8 = numel >> 3;
  merge_bf16_vec8<<<(c8 + 255) / 256, 256, 0, stream>>>(
      static_cast<const uint4*>(src), static_cast<uint4*>(dst), c8, tokens, dim >> 3, heads);
 } else {
  merge_bf16<<<(numel + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), numel, tokens, dim, heads);
 }
}
Tensor flash_attention_bf16_core(const Tensor&q,const Tensor&k,const Tensor&v, bool bf16_output = false) {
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
 const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
 if(d==128)run_mha_fwd_<cutlass::bfloat16_t,128,false>(p,stream);
 else run_mha_fwd_<cutlass::bfloat16_t,64,false>(p,stream);
 check(cudaGetLastError());++calls;
 if (bf16_output) {
  if (!flash_scratch.output_bf16.data() || flash_scratch.output_bf16.size(0) < t ||
      flash_scratch.output_bf16.size(1) != int64_t(h) * d)
   flash_scratch.output_bf16 = Tensor({flash_scratch.cap_t, int64_t(h) * d}, DataType::BF16, Backend::CUDA);
  Tensor out = flash_scratch.output_bf16.slice_first_dim(0, t);
  launch_merge_bf16(ob.data(), out.data(), out.numel(), t, d, h, stream);
  check(cudaGetLastError());return out;
 }
 if (!flash_scratch.output.data() || flash_scratch.output.size(0) < t ||
     flash_scratch.output.size(1) != int64_t(h) * d)
  flash_scratch.output = Tensor({flash_scratch.cap_t, int64_t(h) * d}, DataType::FP32, Backend::CUDA);
 Tensor out = flash_scratch.output.slice_first_dim(0, t);
 merge_output<<<(out.numel()+255)/256,256,0,stream>>>((const __nv_bfloat16*)ob.data(),(float*)out.data(),out.numel(),t,d,h);
 check(cudaGetLastError());return out;
}

Tensor sage_attention_bf16_core(const Tensor& q, const Tensor& k, const Tensor& v, bool bf16_output = false) {
 const int h=q.size(0), t=q.size(1), d=q.size(2);
 if (d != 64 && d != 128) throw std::invalid_argument("SageAttention H3 path requires head_dim=64 or 128");
 flash_scratch.ensure(h, t, d);
 const int cta_k = (d == 64) ? 64 : 128;
 const int padded = ((t + cta_k - 1) / cta_k) * cta_k;
 const int cap_padded = ((flash_scratch.cap_t + cta_k - 1) / cta_k) * cta_k;
 if (padded > flash_scratch.sage_cap_padded || flash_scratch.sage_cta_k != cta_k || !flash_scratch.q8.data()) {
  flash_scratch.q8 = Tensor({h, flash_scratch.cap_t, d}, DataType::INT8, Backend::CUDA);
  flash_scratch.k8 = Tensor({h, flash_scratch.cap_t, d}, DataType::INT8, Backend::CUDA);
  flash_scratch.v8 = Tensor({int64_t(h)*d, cap_padded}, DataType::INT8, Backend::CUDA);
  flash_scratch.qscale = Tensor({1, h, ((flash_scratch.cap_t+127)/128)*32}, DataType::FP32, Backend::CUDA);
  flash_scratch.kscale = Tensor({1, h, ((flash_scratch.cap_t+cta_k-1)/cta_k)*4}, DataType::FP32, Backend::CUDA);
  flash_scratch.vscale = Tensor({int64_t(h)*d}, DataType::FP32, Backend::CUDA);
  flash_scratch.anchors = Tensor({static_cast<int64_t>(h * sizeof(int))}, DataType::UINT8, Backend::CUDA);
  flash_scratch.sage_cap_padded = cap_padded;
  flash_scratch.sage_cta_k = cta_k;
 }
 auto& s = flash_scratch;
 const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
 constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;
 const int64_t q_stride_b = int64_t(h)*t*d, q_stride_h = int64_t(t)*d, q_stride_n = d;
 jasna_ltx::sage_attention::launch_quant_qk_per_thread_int8(
     q.data(), s.q8.data(), s.qscale.data(), k.data(), s.k8.data(), s.kscale.data(),
     1, h, t, h, t, d, 128, 32, cta_k, cta_k,
     q_stride_b, q_stride_h, q_stride_n, q_stride_b, q_stride_h, q_stride_n,
     dtype_bf16, s.anchors.data(), stream);
 jasna_ltx::sage_attention::launch_quant_v_int8_kernel(
     v.data(), s.v8.data(), s.vscale.data(), 1, h, t, d, padded,
     q_stride_b, q_stride_h, q_stride_n, dtype_bf16, stream);
 jasna_ltx::sage_attention::launch_sage_attn_kernel(
     s.q8.data(), s.k8.data(), s.v8.data(), s.ob.data(), s.qscale.data(), s.kscale.data(),
     s.vscale.data(), nullptr, 0, 0, 0, 0, -1, cta_k, 1, t, t, h, h, d,
     q_stride_b, d, q_stride_h, q_stride_b, d, q_stride_h,
     int64_t(h)*d*padded, int64_t(d)*padded, padded,
     q_stride_b, d, q_stride_h, 1.f/std::sqrt(float(d)), dtype_bf16, stream, nullptr);
 check(cudaGetLastError());
 ++calls;
 if (bf16_output) {
  if (!s.sage_out_bf16.data() || s.sage_out_bf16.size(0) < t || s.sage_out_bf16.size(1) != int64_t(h) * d)
   s.sage_out_bf16 = Tensor({s.cap_t, int64_t(h) * d}, DataType::BF16, Backend::CUDA);
  Tensor out = s.sage_out_bf16.slice_first_dim(0, t);
  launch_merge_bf16(s.ob.data(), out.data(), out.numel(), t, d, h, stream);
  check(cudaGetLastError());
  return out;
 }
 if (!s.sage_out.data() || s.sage_out.size(0) < t || s.sage_out.size(1) != int64_t(h) * d)
  s.sage_out = Tensor({s.cap_t, int64_t(h) * d}, DataType::FP32, Backend::CUDA);
 Tensor out = s.sage_out.slice_first_dim(0, t);
 merge_output<<<(out.numel()+255)/256,256,0,stream>>>((const __nv_bfloat16*)s.ob.data(),
     (float*)out.data(), out.numel(), t, d, h);
 check(cudaGetLastError());
 return out;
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
 const int64_t flat_n = q.numel();
 Tensor qb = flash_scratch.qb.reshape({flash_scratch.qb.numel()}).slice_first_dim(0, flat_n).reshape(q.shape());
 Tensor kb = flash_scratch.kb.reshape({flash_scratch.kb.numel()}).slice_first_dim(0, flat_n).reshape(q.shape());
 Tensor vb = flash_scratch.vb.reshape({flash_scratch.vb.numel()}).slice_first_dim(0, flat_n).reshape(q.shape());
 const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
 cast_qkv<<<(q.numel()+255)/256,256,0,stream>>>(static_cast<const float*>(q.data()),static_cast<const float*>(k.data()),static_cast<const float*>(v.data()),static_cast<__nv_bfloat16*>(qb.data()),static_cast<__nv_bfloat16*>(kb.data()),static_cast<__nv_bfloat16*>(vb.data()),q.numel());
 check(cudaGetLastError());
 return flash_attention_bf16_core(qb,kb,vb);
}
Tensor flash_attention_heads_bf16(const Tensor&q,const Tensor&k,const Tensor&v) {
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::BF16||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::BF16||v.dtype()!=DataType::BF16||!q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(0)<1||q.size(1)<1||(q.size(2)!=64&&q.size(2)!=128))throw std::invalid_argument("Invalid BF16 FlashAttention prepared QKV");
 if(current_device_major()<8)throw std::runtime_error("flash-bf16 requires SM80 or newer");
 return flash_attention_bf16_core(q,k,v,false);
}
Tensor flash_attention_heads_bf16_output(const Tensor&q,const Tensor&k,const Tensor&v) {
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::BF16||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::BF16||v.dtype()!=DataType::BF16||!q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(0)<1||q.size(1)<1||(q.size(2)!=64&&q.size(2)!=128))throw std::invalid_argument("Invalid BF16 FlashAttention prepared QKV");
 if(current_device_major()<8)throw std::runtime_error("flash-bf16 requires SM80 or newer");
 return flash_attention_bf16_core(q,k,v,true);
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

struct RectScratch {
 Tensor ob, lse, out_fp32, out_bf16;
 Tensor q8, k8, v8, qscale, kscale, vscale, anchors;
 int h = 0, nq = 0, nk = 0, d = 0, padded_nk = 0;
 void ensure_flash(int heads, int qlen, int dim) {
  if (h == heads && nq == qlen && d == dim && ob.data()) return;
  h = heads; nq = qlen; d = dim;
  ob = Tensor({heads, qlen, dim}, DataType::BF16, Backend::CUDA);
  lse = Tensor({heads, qlen}, DataType::FP32, Backend::CUDA);
  out_fp32 = Tensor();
  out_bf16 = Tensor();
 }
 void ensure_sage(int heads, int qlen, int klen, int dim) {
  ensure_flash(heads, qlen, dim);
  const int padded = ((klen + 127) / 128) * 128;
  const int qblocks = (qlen + 127) / 128;
  const int kblocks = (klen + 127) / 128;
  if (!q8.data() || q8.size(0) != heads || q8.size(1) != qlen || q8.size(2) != dim) {
   q8 = Tensor({heads, qlen, dim}, DataType::INT8, Backend::CUDA);
   qscale = Tensor({1, heads, qblocks * 32}, DataType::FP32, Backend::CUDA);
  }
  if (!k8.data() || nk != klen || padded_nk != padded || k8.size(0) != heads || k8.size(2) != dim) {
   nk = klen; padded_nk = padded;
   k8 = Tensor({heads, klen, dim}, DataType::INT8, Backend::CUDA);
   v8 = Tensor({int64_t(heads) * dim, padded}, DataType::INT8, Backend::CUDA);
   kscale = Tensor({1, heads, kblocks * 4}, DataType::FP32, Backend::CUDA);
   vscale = Tensor({int64_t(heads) * dim}, DataType::FP32, Backend::CUDA);
   anchors = Tensor({static_cast<int64_t>(heads * sizeof(int))}, DataType::UINT8, Backend::CUDA);
  }
  if (!out_bf16.data() || out_bf16.size(0) != qlen || out_bf16.size(1) != int64_t(heads) * dim)
   out_bf16 = Tensor({qlen, int64_t(heads) * dim}, DataType::BF16, Backend::CUDA);
 }
};
thread_local RectScratch rect_scratch;

static Tensor rectangular_attention(const Tensor& q, const Tensor& k, const Tensor& v, DataType output_dtype,
                                    bool split_kv = false) {
 if(q.backend()!=Backend::CUDA || k.backend()!=Backend::CUDA || v.backend()!=Backend::CUDA ||
    q.dtype()!=DataType::BF16 || k.dtype()!=DataType::BF16 || v.dtype()!=DataType::BF16 ||
    q.ndim()!=3 || k.ndim()!=3 || k.shape()!=v.shape() || q.size(0)!=k.size(0) ||
    q.size(2)!=k.size(2) || (q.size(2)!=64 && q.size(2)!=128) || q.size(1)<1 || k.size(1)<1 ||
    !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous())
  throw std::invalid_argument("Invalid rectangular BF16 QKV");
 const int h=q.size(0),nq=q.size(1),nk=k.size(1),d=q.size(2);
 rect_scratch.ensure_flash(h, nq, d);
 Tensor& ob = rect_scratch.ob;
 Tensor& lse = rect_scratch.lse;
 Flash_fwd_params p{};
 p.q_ptr=const_cast<void*>(q.data());p.k_ptr=const_cast<void*>(k.data());p.v_ptr=const_cast<void*>(v.data());
 p.o_ptr=ob.data();p.softmax_lse_ptr=lse.data();
 p.q_batch_stride=p.o_batch_stride=int64_t(h)*nq*d;p.k_batch_stride=p.v_batch_stride=int64_t(h)*nk*d;
 p.q_row_stride=p.k_row_stride=p.v_row_stride=p.o_row_stride=d;
 p.q_head_stride=p.o_head_stride=int64_t(nq)*d;p.k_head_stride=p.v_head_stride=int64_t(nk)*d;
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
 Tensor out;
 if (output_dtype == DataType::BF16) {
  if (!rect_scratch.out_bf16.data() || rect_scratch.out_bf16.size(0) != nq || rect_scratch.out_bf16.size(1) != int64_t(h) * d)
   rect_scratch.out_bf16 = Tensor({nq, int64_t(h) * d}, DataType::BF16, Backend::CUDA);
  out = rect_scratch.out_bf16;
  merge_bf16<<<(out.numel()+255)/256,256>>>(static_cast<const __nv_bfloat16*>(ob.data()),
    static_cast<__nv_bfloat16*>(out.data()),out.numel(),nq,d,h);
 } else {
  if (!rect_scratch.out_fp32.data() || rect_scratch.out_fp32.size(0) != nq || rect_scratch.out_fp32.size(1) != int64_t(h) * d)
   rect_scratch.out_fp32 = Tensor({nq, int64_t(h) * d}, DataType::FP32, Backend::CUDA);
  out = rect_scratch.out_fp32;
  merge_output<<<(out.numel()+255)/256,256>>>((const __nv_bfloat16*)ob.data(),(float*)out.data(),out.numel(),nq,d,h);
 }
 check(cudaGetLastError());return out;
}
Tensor flash_attention_rect_bf16(const Tensor& q,const Tensor& k,const Tensor& v) {
 return rectangular_attention(q,k,v,DataType::FP32);
}
Tensor flash_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v, bool split_kv) {
 if (current_device_major() < 8) throw std::runtime_error("flash-bf16 requires SM80 or newer");
 return rectangular_attention(q, k, v, DataType::BF16, split_kv);
}
Tensor sage_attention_heads_bf16(const Tensor&q,const Tensor&k,const Tensor&v) {
 const bool valid_shape = (q.size(0) == 56 && q.size(2) == 128) || (q.size(0) == 32 && q.size(2) == 64);
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::BF16||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||
    k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::BF16||v.dtype()!=DataType::BF16||
    !q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(1)<1||!valid_shape)
   throw std::invalid_argument("Invalid SageAttention H3 QKV");
 if(current_device_major()<8)throw std::runtime_error("sage-int8 requires SM80 or newer");
 return sage_attention_bf16_core(q,k,v,false);
}
Tensor sage_attention_heads_bf16_output(const Tensor&q,const Tensor&k,const Tensor&v) {
 const bool valid_shape = (q.size(0) == 56 && q.size(2) == 128) || (q.size(0) == 32 && q.size(2) == 64);
 if(q.backend()!=Backend::CUDA||q.dtype()!=DataType::BF16||q.ndim()!=3||q.shape()!=k.shape()||q.shape()!=v.shape()||
    k.backend()!=Backend::CUDA||v.backend()!=Backend::CUDA||k.dtype()!=DataType::BF16||v.dtype()!=DataType::BF16||
    !q.is_contiguous()||!k.is_contiguous()||!v.is_contiguous()||q.size(1)<1||!valid_shape)
   throw std::invalid_argument("Invalid SageAttention H3 QKV");
 if(current_device_major()<8)throw std::runtime_error("sage-int8 requires SM80 or newer");
 return sage_attention_bf16_core(q,k,v,true);
}
Tensor sage_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v) {
 if (q.backend()!=Backend::CUDA || k.backend()!=Backend::CUDA || v.backend()!=Backend::CUDA ||
     q.dtype()!=DataType::BF16 || k.dtype()!=DataType::BF16 || v.dtype()!=DataType::BF16 ||
     q.ndim()!=3 || k.ndim()!=3 || k.shape()!=v.shape() ||
     q.size(0)!=56 || k.size(0)!=56 || q.size(2)!=128 || k.size(2)!=128 || q.size(1)<1 || k.size(1)<1)
   throw std::invalid_argument("Invalid rectangular SageAttention H3 QKV");
 if (current_device_major() < 8) throw std::runtime_error("sage-int8 requires SM80 or newer");
 const int h = q.size(0), nq = q.size(1), nk = k.size(1), d = q.size(2);
 rect_scratch.ensure_sage(h, nq, nk, d);
 auto& s = rect_scratch;
 const int padded = s.padded_nk;
 constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;
 const int64_t q_stride_b = int64_t(h) * nq * d, q_stride_h = int64_t(nq) * d, q_stride_n = d;
 const int64_t k_stride_b = int64_t(h) * nk * d, k_stride_h = int64_t(nk) * d, k_stride_n = d;
 jasna_ltx::sage_attention::launch_quant_qk_per_thread_int8(
     q.data(), s.q8.data(), s.qscale.data(), k.data(), s.k8.data(), s.kscale.data(),
     1, h, nq, h, nk, d, 128, 32, 128, 128,
     q_stride_b, q_stride_h, q_stride_n, k_stride_b, k_stride_h, k_stride_n,
     dtype_bf16, s.anchors.data(), nullptr);
 jasna_ltx::sage_attention::launch_quant_v_int8_kernel(
     v.data(), s.v8.data(), s.vscale.data(), 1, h, nk, d, padded,
     k_stride_b, k_stride_h, k_stride_n, dtype_bf16, nullptr);
 jasna_ltx::sage_attention::launch_sage_attn_kernel(
     s.q8.data(), s.k8.data(), s.v8.data(), s.ob.data(), s.qscale.data(), s.kscale.data(),
     s.vscale.data(), nullptr, 0, 0, 0, 0, -1, 128, 1, nq, nk, h, h, d,
     q_stride_b, d, q_stride_h, k_stride_b, d, k_stride_h,
     int64_t(h) * d * padded, int64_t(d) * padded, padded,
     q_stride_b, d, q_stride_h, 1.f / std::sqrt(float(d)), dtype_bf16, nullptr, nullptr);
 check(cudaGetLastError());
 ++calls;
 Tensor& out = s.out_bf16;
 launch_merge_bf16(s.ob.data(), out.data(), out.numel(), nq, d, h);
 check(cudaGetLastError());
 return out;
}

namespace {
struct SagePrefixBlockCache {
 uint64_t key_hash = 0;
 int prefix_len = 0, total_len = 0, padded_nk = 0;
 int k_cap = 0, v_cap = 0;
 Tensor k8, kscale, v8, vscale, anchor_vec;
 Tensor k_prefix_tail, v_prefix_tail;
};
constexpr int kMaxSageCacheBlocks = 50;
thread_local std::array<SagePrefixBlockCache, kMaxSageCacheBlocks> sage_prefix_cache;
thread_local int sage_prefix_cache_budget_checked_len = -1;
thread_local bool sage_prefix_cache_allowed = true;

__global__ void copy_bf16_head_slice_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int src_len, int src_off, int dst_len, int copy_rows) {
 // 128 BF16 elements = 16 uint4 per row; 16 threads/row -> 16 rows/block (256 threads).
 const int head = blockIdx.y;
 const int lane16 = threadIdx.x & 15;
 const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
 if (r >= copy_rows) return;
 const int64_t s_idx = (int64_t(head) * src_len + (src_off + r)) * 16 + lane16;
 const int64_t d_idx = (int64_t(head) * dst_len + r) * 16 + lane16;
 dst[d_idx] = src[s_idx];
}

bool check_sage_prefix_cache_budget(int total_len) {
 static const bool disabled = []() {
  const char* e = std::getenv("H3_DISABLE_SAGE_PREFIX_CACHE");
  return e && e[0] == '1';
 }();
 if (disabled) return false;
 if (total_len <= sage_prefix_cache_budget_checked_len) return sage_prefix_cache_allowed;
 const int padded = ((total_len + 127) / 128) * 128;
 size_t existing = 0;
 for (const auto& c : sage_prefix_cache) {
  existing += size_t(c.k_cap) * 56 * 128 + size_t(c.v_cap) * 56 * 128;
 }
 const size_t needed = size_t(kMaxSageCacheBlocks) * 56 * 128 * (size_t(total_len) + size_t(padded) + 128);
 const size_t delta = needed > existing ? (needed - existing) : 0;
 size_t free_b = 0, total_b = 0;
 if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
 sage_prefix_cache_budget_checked_len = total_len;
 // Keep 4.0 GiB headroom so co-resident MOSS-TTS + NanoVSR 2x (even at 480x2) never OOM.
 sage_prefix_cache_allowed = (free_b > delta + (size_t(4) << 30));
 return sage_prefix_cache_allowed;
}
}

void clear_sage_prefix_cache() {
 for (auto& c : sage_prefix_cache) c = SagePrefixBlockCache{};
 sage_prefix_cache_budget_checked_len = -1;
 sage_prefix_cache_allowed = true;
}

bool sage_prefix_cache_is_hit(int block_index, uint64_t key_hash, int prefix_len, int total_len,
                              const Tensor*& k_prefix_tail_out, const Tensor*& v_prefix_tail_out) {
 if (block_index < 0 || block_index >= kMaxSageCacheBlocks || prefix_len < 256) return false;
 const auto& c = sage_prefix_cache[block_index];
 if (c.key_hash == key_hash && c.prefix_len == prefix_len && c.total_len == total_len && c.k8.data() && c.v8.data()) {
  k_prefix_tail_out = &c.k_prefix_tail;
  v_prefix_tail_out = &c.v_prefix_tail;
  return true;
 }
 return false;
}

Tensor sage_attention_rect_cached_populate_bf16(int block_index, uint64_t key_hash, int prefix_len,
                                                const Tensor& q, const Tensor& k_full, const Tensor& v_full) {
 const int h = q.size(0), nq = q.size(1), nk = k_full.size(1), d = q.size(2);
 if (block_index < 0 || block_index >= kMaxSageCacheBlocks || h != 56 || d != 128 || prefix_len < 256 ||
     !check_sage_prefix_cache_budget(nk)) {
  return sage_attention_rect_bf16_output(q, k_full, v_full);
 }
 if (current_device_major() < 8) throw std::runtime_error("sage-int8 requires SM80 or newer");
 rect_scratch.ensure_flash(h, nq, d);
 const int qblocks = (nq + 127) / 128;
 if (!rect_scratch.q8.data() || rect_scratch.q8.size(0) != h || rect_scratch.q8.size(1) != nq || rect_scratch.q8.size(2) != d) {
  rect_scratch.q8 = Tensor({h, nq, d}, DataType::INT8, Backend::CUDA);
  rect_scratch.qscale = Tensor({1, h, qblocks * 32}, DataType::FP32, Backend::CUDA);
 }
 if (!rect_scratch.anchors.data())
  rect_scratch.anchors = Tensor({static_cast<int64_t>(h * sizeof(int))}, DataType::UINT8, Backend::CUDA);
 if (!rect_scratch.out_bf16.data() || rect_scratch.out_bf16.size(0) != nq || rect_scratch.out_bf16.size(1) != int64_t(h) * d)
  rect_scratch.out_bf16 = Tensor({nq, int64_t(h) * d}, DataType::BF16, Backend::CUDA);

 auto& c = sage_prefix_cache[block_index];
 const int padded = ((nk + 127) / 128) * 128;
 const int kblocks = (nk + 127) / 128;
 if (c.k_cap < nk || !c.k8.data()) {
  c.k_cap = nk;
  c.k8 = Tensor({int64_t(h) * nk * d}, DataType::INT8, Backend::CUDA);
  c.kscale = Tensor({1, h, kblocks * 4}, DataType::FP32, Backend::CUDA);
 }
 if (c.v_cap < padded || !c.v8.data()) {
  c.v_cap = padded;
  c.v8 = Tensor({int64_t(h) * d * padded}, DataType::INT8, Backend::CUDA);
 }
 if (!c.vscale.data()) c.vscale = Tensor({int64_t(h) * d}, DataType::FP32, Backend::CUDA);
 if (!c.anchor_vec.data()) c.anchor_vec = Tensor({h, d}, DataType::FP32, Backend::CUDA);

 const int prefix_k_full = prefix_len & ~127;
 const int rem_k = prefix_len - prefix_k_full;
 const int prefix_v_full = prefix_len & ~15;
 const int rem_v = prefix_len - prefix_v_full;
 if (rem_k > 0) {
  if (!c.k_prefix_tail.data() || c.k_prefix_tail.size(1) != rem_k)
   c.k_prefix_tail = Tensor({h, rem_k, d}, DataType::BF16, Backend::CUDA);
  copy_bf16_head_slice_kernel<<<dim3((rem_k + 15) / 16, h), 256>>>(
      static_cast<const uint4*>(k_full.data()), static_cast<uint4*>(c.k_prefix_tail.data()),
      nk, prefix_k_full, rem_k, rem_k);
 } else {
  c.k_prefix_tail = Tensor();
 }
 if (rem_v > 0) {
  if (!c.v_prefix_tail.data() || c.v_prefix_tail.size(1) != rem_v)
   c.v_prefix_tail = Tensor({h, rem_v, d}, DataType::BF16, Backend::CUDA);
  copy_bf16_head_slice_kernel<<<dim3((rem_v + 15) / 16, h), 256>>>(
      static_cast<const uint4*>(v_full.data()), static_cast<uint4*>(c.v_prefix_tail.data()),
      nk, prefix_v_full, rem_v, rem_v);
 } else {
  c.v_prefix_tail = Tensor();
 }

 auto& s = rect_scratch;
 constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;
 const int64_t q_stride_b = int64_t(h) * nq * d, q_stride_h = int64_t(nq) * d, q_stride_n = d;
 const int64_t k_stride_b = int64_t(h) * nk * d, k_stride_h = int64_t(nk) * d, k_stride_n = d;
 jasna_ltx::sage_attention::launch_quant_qk_per_thread_int8(
     q.data(), s.q8.data(), s.qscale.data(), k_full.data(), c.k8.data(), c.kscale.data(),
     1, h, nq, h, nk, d, 128, 32, 128, 128,
     q_stride_b, q_stride_h, q_stride_n, k_stride_b, k_stride_h, k_stride_n,
     dtype_bf16, s.anchors.data(), nullptr);
 jasna_ltx::sage_attention::launch_extract_k_anchor_vec(
     k_full.data(), s.anchors.data(), static_cast<float*>(c.anchor_vec.data()), h, nk, nullptr);
 jasna_ltx::sage_attention::launch_quant_v_int8_kernel_scaled(
     v_full.data(), c.v8.data(), c.vscale.data(), 1, h, nk, d, padded,
     k_stride_b, k_stride_h, k_stride_n, dtype_bf16, 1.12f, nullptr);
 jasna_ltx::sage_attention::launch_sage_attn_kernel(
     s.q8.data(), c.k8.data(), c.v8.data(), s.ob.data(), s.qscale.data(), c.kscale.data(),
     c.vscale.data(), nullptr, 0, 0, 0, 0, -1, 128, 1, nq, nk, h, h, d,
     q_stride_b, d, q_stride_h, k_stride_b, d, k_stride_h,
     int64_t(h) * d * padded, int64_t(d) * padded, padded,
     q_stride_b, d, q_stride_h, 1.f / std::sqrt(float(d)), dtype_bf16, nullptr, nullptr);
 check(cudaGetLastError());
 c.key_hash = key_hash;
 c.prefix_len = prefix_len;
 c.total_len = nk;
 c.padded_nk = padded;
 ++calls;
 Tensor& out = s.out_bf16;
 launch_merge_bf16(s.ob.data(), out.data(), out.numel(), nq, d, h);
 check(cudaGetLastError());
 return out;
}

Tensor sage_attention_rect_cached_hit_bf16(int block_index, const Tensor& q,
                                           const Tensor& k_tail, const Tensor& v_tail) {
 auto& c = sage_prefix_cache[block_index];
 const int h = q.size(0), nq = q.size(1), nk = c.total_len, d = q.size(2);
 const int padded = c.padded_nk;
 const int prefix_k_full = c.prefix_len & ~127;
 const int prefix_v_full = c.prefix_len & ~15;
 const int tail_k_len = static_cast<int>(k_tail.size(1));
 const int tail_v_len = static_cast<int>(v_tail.size(1));

 auto& s = rect_scratch;
 s.ensure_flash(h, nq, d);
 const int qblocks = (nq + 127) / 128;
 if (!s.q8.data() || s.q8.size(0) != h || s.q8.size(1) != nq || s.q8.size(2) != d) {
  s.q8 = Tensor({h, nq, d}, DataType::INT8, Backend::CUDA);
  s.qscale = Tensor({1, h, qblocks * 32}, DataType::FP32, Backend::CUDA);
 }
 if (!s.out_bf16.data() || s.out_bf16.size(0) != nq || s.out_bf16.size(1) != int64_t(h) * d)
  s.out_bf16 = Tensor({nq, int64_t(h) * d}, DataType::BF16, Backend::CUDA);

 constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;
 const int64_t q_stride_b = int64_t(h) * nq * d, q_stride_h = int64_t(nq) * d;
 const int64_t k_stride_b = int64_t(h) * nk * d, k_stride_h = int64_t(nk) * d;
 jasna_ltx::sage_attention::launch_quant_qk_tail_c128_int8(
     q.data(), s.q8.data(), s.qscale.data(),
     k_tail.data(), c.k8.data(), c.kscale.data(),
     static_cast<const float*>(c.anchor_vec.data()),
     h, nq, prefix_k_full, tail_k_len, nk, nullptr);
 jasna_ltx::sage_attention::launch_quant_v_tail_int8_kernel(
     v_tail.data(), c.v8.data(), c.vscale.data(),
     h, prefix_v_full, tail_v_len, nk, d, padded, nullptr);
 jasna_ltx::sage_attention::launch_sage_attn_kernel(
     s.q8.data(), c.k8.data(), c.v8.data(), s.ob.data(), s.qscale.data(), c.kscale.data(),
     c.vscale.data(), nullptr, 0, 0, 0, 0, -1, 128, 1, nq, nk, h, h, d,
     q_stride_b, d, q_stride_h, k_stride_b, d, k_stride_h,
     int64_t(h) * d * padded, int64_t(d) * padded, padded,
     q_stride_b, d, q_stride_h, 1.f / std::sqrt(float(d)), dtype_bf16, nullptr, nullptr);
 check(cudaGetLastError());
 ++calls;
 Tensor& out = s.out_bf16;
 launch_merge_bf16(s.ob.data(), out.data(), out.numel(), nq, d, h);
 check(cudaGetLastError());
 return out;
}
}
