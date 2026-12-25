#include "joyai_vae.h"

#include <cublas_v2.h>
#include <cudnn.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace joyai {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

inline void cudnn_check(cudnnStatus_t st, const char* what) {
    if (st != CUDNN_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": " + cudnnGetErrorString(st));
}

inline void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " cublasStatus=" + std::to_string(int(st)));
}

struct Conv3dW {
    __nv_bfloat16* w = nullptr;  // NDHWC [Cout, kT, kH, kW, Cin]
    __nv_bfloat16* b = nullptr;  // [Cout]
    int Cout = 0, Cin = 0, kT = 1, kH = 1, kW = 1;
};

struct ResBlockW {
    __nv_bfloat16* norm1_gamma = nullptr;
    Conv3dW conv1;
    __nv_bfloat16* norm2_gamma = nullptr;
    Conv3dW conv2;
    Conv3dW shortcut;
    int Cin = 0, Cout = 0;
};

struct AttnBlockW {
    __nv_bfloat16* norm_gamma = nullptr;
    Conv3dW q, k, v, proj_out;
    int C = 0;
};

struct DownBlockW {
    Conv3dW conv;
    int Cin = 0, Cout = 0;
    bool temporal_ds = false;
};

struct UpBlockW {
    Conv3dW conv;
    int Cin = 0, Cout = 0;
    bool temporal_us = false;
};

struct HeadResW {
    __nv_bfloat16* dw_w = nullptr;  // [32, 9]
    __nv_bfloat16* dw_b = nullptr;  // [32]
    __nv_bfloat16* pw_w = nullptr;  // [32, 32]
    __nv_bfloat16* pw_b = nullptr;  // [32]
};

struct ConvPlanKey {
    int Cin, Cout, T, H, W;
    bool operator==(const ConvPlanKey& o) const {
        return Cin == o.Cin && Cout == o.Cout && T == o.T && H == o.H && W == o.W;
    }
};

struct ConvPlanKeyHash {
    size_t operator()(const ConvPlanKey& k) const {
        size_t h = size_t(k.Cin) * 73856093ULL;
        h ^= size_t(k.Cout) * 19349663ULL;
        h ^= size_t(k.T) * 83492791ULL;
        h ^= size_t(k.H) * 2654435761ULL;
        h ^= size_t(k.W) * 1099511628211ULL;
        return h;
    }
};

struct Conv3dPlan {
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnFilterDescriptor_t w_desc = nullptr;
    cudnnConvolutionDescriptor_t c_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    size_t ws_bytes = 0;

    ~Conv3dPlan() {
        if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
        if (c_desc) cudnnDestroyConvolutionDescriptor(c_desc);
        if (w_desc) cudnnDestroyFilterDescriptor(w_desc);
        if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
    }
};

struct BufPool {
    struct Slot {
        __nv_bfloat16* ptr = nullptr;
        size_t cap = 0;
        bool in_use = false;
    };
    std::vector<Slot> slots;

    ~BufPool() {
        for (auto& s : slots) if (s.ptr) cudaFree(s.ptr);
    }

    __nv_bfloat16* acquire(size_t need) {
        int best = -1;
        for (int i = 0; i < int(slots.size()); ++i) {
            if (!slots[i].in_use && slots[i].cap >= need) {
                if (best < 0 || slots[i].cap < slots[best].cap) best = i;
            }
        }
        if (best >= 0) {
            slots[best].in_use = true;
            return slots[best].ptr;
        }
        int grow = -1;
        for (int i = 0; i < int(slots.size()); ++i) {
            if (!slots[i].in_use) {
                if (grow < 0 || slots[i].cap > slots[grow].cap) grow = i;
            }
        }
        __nv_bfloat16* ptr = nullptr;
        cuda_check(cudaMalloc(&ptr, need * sizeof(__nv_bfloat16)), "VaeBufPool cudaMalloc");
        if (grow >= 0) {
            cudaFree(slots[grow].ptr);
            slots[grow] = {ptr, need, true};
        } else {
            slots.push_back({ptr, need, true});
        }
        return ptr;
    }

    void release(__nv_bfloat16* ptr) {
        if (!ptr) return;
        for (auto& s : slots) {
            if (s.ptr == ptr) {
                s.in_use = false;
                return;
            }
        }
    }
};

struct CacheSlot {
    __nv_bfloat16* ptr = nullptr;
    size_t cap = 0;
    bool valid = false;
    ~CacheSlot() { if (ptr) cudaFree(ptr); }
    void ensure(size_t elems) {
        if (elems <= cap && ptr) return;
        if (ptr) cudaFree(ptr);
        cuda_check(cudaMalloc(&ptr, elems * sizeof(__nv_bfloat16)), "CacheSlot malloc");
        cap = elems;
    }
};

// Convert [Cout, Cin, kT, kH, kW] BF16 -> NDHWC [Cout, kT, kH, kW, Cin] BF16 on host and upload
__nv_bfloat16* upload_conv3d_ndhwc(const SafetensorsFile& sf, const std::string& key, int& Cout, int& Cin, int& kT, int& kH, int& kW) {
    const auto& m = sf.meta(key);
    Cout = int(m.shape[0]);
    Cin = int(m.shape[1]);
    kT = int(m.shape[2]);
    kH = int(m.shape[3]);
    kW = int(m.shape[4]);
    const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(sf.data_ptr(key));
    std::vector<__nv_bfloat16> dst(static_cast<size_t>(m.numel()));
    for (int co = 0; co < Cout; ++co) {
        for (int t = 0; t < kT; ++t) {
            for (int h = 0; h < kH; ++h) {
                for (int w = 0; w < kW; ++w) {
                    for (int ci = 0; ci < Cin; ++ci) {
                        size_t sidx = ((((size_t(co) * Cin + ci) * kT + t) * kH + h) * kW) + w;
                        size_t didx = ((((size_t(co) * kT + t) * kH + h) * kW + w) * Cin) + ci;
                        dst[didx] = src[sidx];
                    }
                }
            }
        }
    }
    __nv_bfloat16* dev = nullptr;
    cuda_check(cudaMalloc(&dev, dst.size() * sizeof(__nv_bfloat16)), "cudaMalloc conv3d w");
    cuda_check(cudaMemcpy(dev, dst.data(), dst.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D conv3d w");
    return dev;
}

__nv_bfloat16* upload_conv2d_nhwc(const SafetensorsFile& sf, const std::string& key, int& Cout, int& Cin, int& kH, int& kW) {
    const auto& m = sf.meta(key);
    Cout = int(m.shape[0]);
    Cin = int(m.shape[1]);
    kH = int(m.shape[2]);
    kW = int(m.shape[3]);
    const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(sf.data_ptr(key));
    std::vector<__nv_bfloat16> dst(static_cast<size_t>(m.numel()));
    for (int co = 0; co < Cout; ++co) {
        for (int h = 0; h < kH; ++h) {
            for (int w = 0; w < kW; ++w) {
                for (int ci = 0; ci < Cin; ++ci) {
                    size_t sidx = (((size_t(co) * Cin + ci) * kH + h) * kW) + w;
                    size_t didx = (((size_t(co) * kH + h) * kW + w) * Cin) + ci;
                    dst[didx] = src[sidx];
                }
            }
        }
    }
    __nv_bfloat16* dev = nullptr;
    cuda_check(cudaMalloc(&dev, dst.size() * sizeof(__nv_bfloat16)), "cudaMalloc conv2d w");
    cuda_check(cudaMemcpy(dev, dst.data(), dst.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D conv2d w");
    return dev;
}

}  // namespace

struct JoyAIVae::Impl {
    BlasContext* blas = nullptr;
    cudnnHandle_t cudnn = nullptr;
    void* cudnn_ws = nullptr;
    size_t cudnn_ws_bytes = 0;
    std::unordered_map<ConvPlanKey, Conv3dPlan*, ConvPlanKeyHash> conv_plans;

    BufPool pool;
    float* attn_scores_f32 = nullptr;
    size_t attn_scores_cap = 0;

    // Config
    int in_channels = 3;
    int out_channels = 3;
    int patch_size = 2;
    int latent_channels = 64;
    int layers_per_block = 2;
    int chunk_size = 48;
    int ffactor_spatial = 16;
    int ffactor_temporal = 8;
    std::vector<int> block_in_channels;
    std::vector<bool> temporal_downsample;

    float* d_latents_mean = nullptr;
    float* d_latents_std = nullptr;
    float* d_latents_inv_std = nullptr;

    // Weights to free on destruction
    std::vector<void*> owned_ptrs;

    // Stem
    __nv_bfloat16* stem_proj_w = nullptr;  // [12, 27]

    // Encoder
    Conv3dW enc_conv_in;
    struct EncBlockItem {
        bool is_down = false;
        ResBlockW res;
        DownBlockW down;
    };
    std::vector<EncBlockItem> enc_down_blocks;
    ResBlockW enc_mid0, enc_mid2;
    AttnBlockW enc_mid1;
    __nv_bfloat16* enc_norm_out_gamma = nullptr;
    Conv3dW enc_conv_out;
    int enc_conv_num = 0;

    // Decoder
    Conv3dW dec_conv_in;
    ResBlockW dec_mid0, dec_mid2;
    AttnBlockW dec_mid1;
    struct DecBlockItem {
        bool is_up = false;
        ResBlockW res;
        UpBlockW up;
    };
    std::vector<DecBlockItem> dec_up_blocks;
    __nv_bfloat16* dec_norm_out_gamma = nullptr;
    Conv3dW dec_conv_out;
    int dec_conv_num = 0;

    // Head
    __nv_bfloat16* head_conv_in_w = nullptr;
    __nv_bfloat16* head_conv_in_b = nullptr;
    HeadResW head_blocks[4];
    __nv_bfloat16* head_reduce_w = nullptr;
    __nv_bfloat16* head_reduce_b = nullptr;
    __nv_bfloat16* head_conv_out_w = nullptr;
    __nv_bfloat16* head_conv_out_b = nullptr;

    Impl() {
        cudnn_check(cudnnCreate(&cudnn), "cudnnCreate");
    }

    ~Impl() {
        for (auto& kv : conv_plans) delete kv.second;
        if (cudnn_ws) cudaFree(cudnn_ws);
        if (attn_scores_f32) cudaFree(attn_scores_f32);
        for (void* p : owned_ptrs) cudaFree(p);
        if (cudnn) cudnnDestroy(cudnn);
    }

    template <typename T>
    T* track(T* p) {
        if (p) owned_ptrs.push_back(p);
        return p;
    }

    Conv3dW load_conv3d(const SafetensorsFile& sf, const std::string& prefix) {
        Conv3dW cw;
        cw.w = track(upload_conv3d_ndhwc(sf, prefix + ".weight", cw.Cout, cw.Cin, cw.kT, cw.kH, cw.kW));
        if (sf.has(prefix + ".bias")) {
            cw.b = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(prefix + ".bias", DType::BF16)));
        }
        return cw;
    }

    ResBlockW load_res(const SafetensorsFile& sf, const std::string& prefix, int Cin, int Cout) {
        ResBlockW r;
        r.Cin = Cin;
        r.Cout = Cout;
        r.norm1_gamma = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(prefix + ".norm1.gamma", DType::BF16)));
        r.conv1 = load_conv3d(sf, prefix + ".conv1");
        r.norm2_gamma = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(prefix + ".norm2.gamma", DType::BF16)));
        r.conv2 = load_conv3d(sf, prefix + ".conv2");
        if (Cin != Cout) {
            r.shortcut = load_conv3d(sf, prefix + ".nin_shortcut");
        }
        return r;
    }

    AttnBlockW load_attn(const SafetensorsFile& sf, const std::string& prefix, int C) {
        AttnBlockW a;
        a.C = C;
        a.norm_gamma = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(prefix + ".norm.gamma", DType::BF16)));
        a.q = load_conv3d(sf, prefix + ".q");
        a.k = load_conv3d(sf, prefix + ".k");
        a.v = load_conv3d(sf, prefix + ".v");
        a.proj_out = load_conv3d(sf, prefix + ".proj_out");
        return a;
    }

    void ensure_cudnn_ws(size_t bytes) {
        if (bytes <= cudnn_ws_bytes && cudnn_ws) return;
        if (cudnn_ws) cudaFree(cudnn_ws);
        cuda_check(cudaMalloc(&cudnn_ws, bytes), "cudaMalloc cudnn_ws");
        cudnn_ws_bytes = bytes;
    }

    void ensure_attn_scores(size_t elems) {
        if (elems <= attn_scores_cap && attn_scores_f32) return;
        if (attn_scores_f32) cudaFree(attn_scores_f32);
        cuda_check(cudaMalloc(&attn_scores_f32, elems * sizeof(float)), "cudaMalloc attn_scores_f32");
        attn_scores_cap = elems;
    }

    // 3x3x3 conv with padT=0, padH=1, padW=1 on pre-temporally-padded input [T_pad = T + 2, H, W, Cin] -> [T, H, W, Cout]
    Conv3dPlan* get_conv3d_plan(int Cin, int Cout, int T_pad, int H, int W) {
        ConvPlanKey key{Cin, Cout, T_pad, H, W};
        auto it = conv_plans.find(key);
        if (it != conv_plans.end()) return it->second;

        auto* plan = new Conv3dPlan();
        int x_dims[5] = {1, Cin, T_pad, H, W};
        int x_strides[5] = {T_pad * H * W * Cin, 1, H * W * Cin, W * Cin, Cin};
        cudnn_check(cudnnCreateTensorDescriptor(&plan->x_desc), "x_desc");
        cudnn_check(cudnnSetTensorNdDescriptor(plan->x_desc, CUDNN_DATA_BFLOAT16, 5, x_dims, x_strides), "set x_desc");

        int w_dims[5] = {Cout, Cin, 3, 3, 3};
        cudnn_check(cudnnCreateFilterDescriptor(&plan->w_desc), "w_desc");
        cudnn_check(cudnnSetFilterNdDescriptor(plan->w_desc, CUDNN_DATA_BFLOAT16, CUDNN_TENSOR_NHWC, 5, w_dims), "set w_desc");

        int pads[3] = {0, 1, 1};
        int strides[3] = {1, 1, 1};
        int dilations[3] = {1, 1, 1};
        cudnn_check(cudnnCreateConvolutionDescriptor(&plan->c_desc), "c_desc");
        cudnn_check(cudnnSetConvolutionNdDescriptor(plan->c_desc, 3, pads, strides, dilations,
                                                    CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "set c_desc");
        cudnn_check(cudnnSetConvolutionMathType(plan->c_desc, CUDNN_TENSOR_OP_MATH), "set math");

        int T_out = T_pad - 2;
        int y_dims[5] = {1, Cout, T_out, H, W};
        int y_strides[5] = {T_out * H * W * Cout, 1, H * W * Cout, W * Cout, Cout};
        cudnn_check(cudnnCreateTensorDescriptor(&plan->y_desc), "y_desc");
        cudnn_check(cudnnSetTensorNdDescriptor(plan->y_desc, CUDNN_DATA_BFLOAT16, 5, y_dims, y_strides), "set y_desc");

        cudnnConvolutionFwdAlgoPerf_t perfs[8]{};
        int returned = 0;
        cudnnStatus_t st = cudnnGetConvolutionForwardAlgorithm_v7(
            cudnn, plan->x_desc, plan->w_desc, plan->c_desc, plan->y_desc, 8, &returned, perfs);
        size_t max_ws = 256ULL * 1024ULL * 1024ULL;
        bool picked = false;
        if (st == CUDNN_STATUS_SUCCESS && returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (perfs[i].status == CUDNN_STATUS_SUCCESS && perfs[i].memory <= max_ws) {
                    plan->algo = perfs[i].algo;
                    plan->ws_bytes = perfs[i].memory;
                    picked = true;
                    break;
                }
            }
        }
        if (!picked) {
            plan->algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
            cudnnGetConvolutionForwardWorkspaceSize(
                cudnn, plan->x_desc, plan->w_desc, plan->c_desc, plan->y_desc, plan->algo, &plan->ws_bytes);
        }
        conv_plans.emplace(key, plan);
        return plan;
    }

    // Run ChunkCausalConv3d(3x3x3) with 1-frame causal cache slot.
    // Input x: [T, H, W, Cin] -> returns newly acquired pool buffer [T, H, W, Cout].
    __nv_bfloat16* run_causal_conv3d(
        const Conv3dW& cw,
        const __nv_bfloat16* x,
        int T, int H, int W,
        std::vector<CacheSlot>& cache,
        int& cache_idx,
        cudaStream_t stream) {
        const size_t frame_elems = size_t(H) * W * cw.Cin;
        CacheSlot& slot = cache[cache_idx++];

        // Temporal pad: [front (1 frame), x (T frames), back (last frame of x)]
        const int T_pad = T + 2;
        __nv_bfloat16* x_pad = pool.acquire(size_t(T_pad) * frame_elems);
        // Front: prev cache if valid, else x[0] (for chunk 0 T==1 so padding_front == x)
        const __nv_bfloat16* front_src = slot.valid ? slot.ptr : x;
        cuda_check(cudaMemcpyAsync(x_pad, front_src, frame_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "pad front");
        cuda_check(cudaMemcpyAsync(x_pad + frame_elems, x, size_t(T) * frame_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "pad mid");
        cuda_check(cudaMemcpyAsync(x_pad + size_t(T + 1) * frame_elems, x + size_t(T - 1) * frame_elems,
                                   frame_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "pad back");

        // Update cache slot with last frame of x
        slot.ensure(frame_elems);
        cuda_check(cudaMemcpyAsync(slot.ptr, x + size_t(T - 1) * frame_elems,
                                   frame_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "save cache");
        slot.valid = true;

        Conv3dPlan* plan = get_conv3d_plan(cw.Cin, cw.Cout, T_pad, H, W);
        if (plan->ws_bytes > 0) ensure_cudnn_ws(plan->ws_bytes);
        __nv_bfloat16* y = pool.acquire(size_t(T) * H * W * cw.Cout);

        cudnn_check(cudnnSetStream(cudnn, stream), "cudnnSetStream");
        const float alpha = 1.0f, beta = 0.0f;
        cudnn_check(cudnnConvolutionForward(
            cudnn, &alpha, plan->x_desc, x_pad, plan->w_desc, cw.w,
            plan->c_desc, plan->algo, cudnn_ws, cudnn_ws_bytes,
            &beta, plan->y_desc, y), "cudnnConvolutionForward");
        pool.release(x_pad);

        if (cw.b) {
            launch_add_bias_bf16(y, cw.b, T * H * W, cw.Cout, stream);
        }
        return y;
    }

    __nv_bfloat16* run_resblock(
        const ResBlockW& rb,
        __nv_bfloat16* x,  // owned by caller (consumed/released here if replaced)
        int T, int H, int W,
        std::vector<CacheSlot>& cache, int& cache_idx,
        cudaStream_t stream) {
        const int npix = T * H * W;
        __nv_bfloat16* h = pool.acquire(size_t(npix) * rb.Cin);
        xvae_launch_rmsnorm_ndhwc(x, rb.norm1_gamma, h, npix, rb.Cin, true, stream);
        __nv_bfloat16* h1 = run_causal_conv3d(rb.conv1, h, T, H, W, cache, cache_idx, stream);
        pool.release(h);

        __nv_bfloat16* h2_in = pool.acquire(size_t(npix) * rb.Cout);
        xvae_launch_rmsnorm_ndhwc(h1, rb.norm2_gamma, h2_in, npix, rb.Cout, true, stream);
        pool.release(h1);

        __nv_bfloat16* h2 = run_causal_conv3d(rb.conv2, h2_in, T, H, W, cache, cache_idx, stream);
        pool.release(h2_in);

        if (rb.Cin != rb.Cout) {
            __nv_bfloat16* sc = pool.acquire(size_t(npix) * rb.Cout);
            blas->bf16_gemm(x, rb.shortcut.w, rb.shortcut.b, sc, npix, rb.Cout, rb.Cin, stream);
            pool.release(x);
            launch_add_inplace_bf16(h2, sc, int64_t(npix) * rb.Cout, stream);
            pool.release(sc);
        } else {
            launch_add_inplace_bf16(h2, x, int64_t(npix) * rb.Cout, stream);
            pool.release(x);
        }
        return h2;
    }

    __nv_bfloat16* run_attnblock(
        const AttnBlockW& ab,
        __nv_bfloat16* x,
        int T, int H, int W,
        cudaStream_t stream) {
        const int HW = H * W;
        const int npix = T * HW;
        const int C = ab.C;
        __nv_bfloat16* h_in = pool.acquire(size_t(npix) * C);
        xvae_launch_rmsnorm_ndhwc(x, ab.norm_gamma, h_in, npix, C, false, stream);

        __nv_bfloat16* q = pool.acquire(size_t(npix) * C);
        __nv_bfloat16* k = pool.acquire(size_t(npix) * C);
        __nv_bfloat16* v = pool.acquire(size_t(npix) * C);
        blas->bf16_gemm(h_in, ab.q.w, ab.q.b, q, npix, C, C, stream);
        blas->bf16_gemm(h_in, ab.k.w, ab.k.b, k, npix, C, C, stream);
        blas->bf16_gemm(h_in, ab.v.w, ab.v.b, v, npix, C, C, stream);
        pool.release(h_in);

        ensure_attn_scores(size_t(HW) * HW);
        __nv_bfloat16* probs = pool.acquire(size_t(HW) * HW);
        __nv_bfloat16* attn_out = pool.acquire(size_t(npix) * C);
        const float alpha = 1.0f, beta = 0.0f;
        const float scale = 1.0f / std::sqrt(float(C));
        cublas_check(cublasSetStream(blas->cublas_handle(), stream), "cublasSetStream attn");

        for (int t = 0; t < T; ++t) {
            const __nv_bfloat16* qt = q + size_t(t) * HW * C;
            const __nv_bfloat16* kt = k + size_t(t) * HW * C;
            const __nv_bfloat16* vt = v + size_t(t) * HW * C;
            __nv_bfloat16* ot = attn_out + size_t(t) * HW * C;
            // Row-major scores[HW, HW] = qt[HW, C] @ kt[HW, C]^T -> col-major scores^T = kt @ qt^T
            cublas_check(cublasGemmEx(
                blas->cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                HW, HW, C, &alpha,
                kt, CUDA_R_16BF, C,
                qt, CUDA_R_16BF, C,
                &beta, attn_scores_f32, CUDA_R_32F, HW,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vae attn qk");
            launch_softmax_f32_to_bf16(attn_scores_f32, probs, HW, HW, scale, stream);
            // Row-major ot[HW, C] = probs[HW, HW] @ vt[HW, C] -> col-major ot^T = vt^T @ probs^T
            cublas_check(cublasGemmEx(
                blas->cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                C, HW, HW, &alpha,
                vt, CUDA_R_16BF, C,
                probs, CUDA_R_16BF, HW,
                &beta, ot, CUDA_R_16BF, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vae attn pv");
        }
        pool.release(probs);
        pool.release(v);
        pool.release(k);
        pool.release(q);

        __nv_bfloat16* proj = pool.acquire(size_t(npix) * C);
        blas->bf16_gemm(attn_out, ab.proj_out.w, ab.proj_out.b, proj, npix, C, C, stream);
        pool.release(attn_out);

        launch_add_inplace_bf16(x, proj, int64_t(npix) * C, stream);
        pool.release(proj);
        return x;
    }

    __nv_bfloat16* run_encoder_chunk(
        const __nv_bfloat16* x_in, int T, int H, int W,
        std::vector<CacheSlot>& cache, bool first_chunk,
        int& out_T, int& out_H, int& out_W,
        cudaStream_t stream) {
        int cache_idx = 0;
        __nv_bfloat16* x = run_causal_conv3d(enc_conv_in, x_in, T, H, W, cache, cache_idx, stream);
        int curT = T, curH = H, curW = W;
        for (const auto& item : enc_down_blocks) {
            if (!item.is_down) {
                x = run_resblock(item.res, x, curT, curH, curW, cache, cache_idx, stream);
            } else {
                const auto& db = item.down;
                __nv_bfloat16* c_out = run_causal_conv3d(db.conv, x, curT, curH, curW, cache, cache_idx, stream);
                int r1 = db.temporal_ds ? 2 : 1;
                int T_eff = (db.temporal_ds && first_chunk) ? (curT + 1) : curT;
                int nextT = T_eff / r1;
                int nextH = curH >> 1;
                int nextW = curW >> 1;
                __nv_bfloat16* y = pool.acquire(size_t(nextT) * nextH * nextW * db.Cout);
                xvae_launch_downsample_rearrange_add(x, c_out, y, curT, curH, curW, db.Cin, db.Cout,
                                                     db.temporal_ds, first_chunk, stream);
                pool.release(c_out);
                pool.release(x);
                x = y;
                curT = nextT;
                curH = nextH;
                curW = nextW;
            }
        }
        x = run_resblock(enc_mid0, x, curT, curH, curW, cache, cache_idx, stream);
        x = run_attnblock(enc_mid1, x, curT, curH, curW, stream);
        x = run_resblock(enc_mid2, x, curT, curH, curW, cache, cache_idx, stream);

        int C_last = block_in_channels.back();
        __nv_bfloat16* h_norm = pool.acquire(size_t(curT) * curH * curW * C_last);
        xvae_launch_rmsnorm_ndhwc(x, enc_norm_out_gamma, h_norm, curT * curH * curW, C_last, true, stream);
        pool.release(x);
        __nv_bfloat16* h_out = run_causal_conv3d(enc_conv_out, h_norm, curT, curH, curW, cache, cache_idx, stream);
        pool.release(h_norm);
        out_T = curT;
        out_H = curH;
        out_W = curW;
        return h_out;
    }

    __nv_bfloat16* run_decoder_chunk(
        const __nv_bfloat16* z_in, int T, int H, int W,
        std::vector<CacheSlot>& cache, bool first_chunk,
        int& out_T, int& out_H, int& out_W,
        cudaStream_t stream) {
        int cache_idx = 0;
        __nv_bfloat16* x = run_causal_conv3d(dec_conv_in, z_in, T, H, W, cache, cache_idx, stream);
        int curT = T, curH = H, curW = W;
        x = run_resblock(dec_mid0, x, curT, curH, curW, cache, cache_idx, stream);
        x = run_attnblock(dec_mid1, x, curT, curH, curW, stream);
        x = run_resblock(dec_mid2, x, curT, curH, curW, cache, cache_idx, stream);

        for (const auto& item : dec_up_blocks) {
            if (!item.is_up) {
                x = run_resblock(item.res, x, curT, curH, curW, cache, cache_idx, stream);
            } else {
                const auto& ub = item.up;
                __nv_bfloat16* c_out = run_causal_conv3d(ub.conv, x, curT, curH, curW, cache, cache_idx, stream);
                int r1 = ub.temporal_us ? 2 : 1;
                int nextT = curT * r1 - ((ub.temporal_us && first_chunk) ? 1 : 0);
                int nextH = curH * 2;
                int nextW = curW * 2;
                __nv_bfloat16* y = pool.acquire(size_t(nextT) * nextH * nextW * ub.Cout);
                xvae_launch_upsample_rearrange_add(x, c_out, y, curT, curH, curW, ub.Cin, ub.Cout,
                                                   ub.temporal_us, first_chunk, stream);
                pool.release(c_out);
                pool.release(x);
                x = y;
                curT = nextT;
                curH = nextH;
                curW = nextW;
            }
        }
        int C_last = block_in_channels.front();  // 128
        __nv_bfloat16* h_norm = pool.acquire(size_t(curT) * curH * curW * C_last);
        xvae_launch_rmsnorm_ndhwc(x, dec_norm_out_gamma, h_norm, curT * curH * curW, C_last, true, stream);
        pool.release(x);
        __nv_bfloat16* h_out = run_causal_conv3d(dec_conv_out, h_norm, curT, curH, curW, cache, cache_idx, stream);
        pool.release(h_norm);
        out_T = curT;
        out_H = curH;
        out_W = curW;
        return h_out;
    }
};

JoyAIVae::JoyAIVae() : impl_(new Impl()) {}
JoyAIVae::~JoyAIVae() { delete impl_; }

int JoyAIVae::ffactor_temporal() const { return impl_->ffactor_temporal; }
int JoyAIVae::ffactor_spatial() const { return impl_->ffactor_spatial; }
int JoyAIVae::latent_channels() const { return impl_->latent_channels; }
int JoyAIVae::chunk_size() const { return impl_->chunk_size; }

void JoyAIVae::load(const std::string& vae_dir, BlasContext* blas) {
    impl_->blas = blas;
    std::ifstream cfg_f(vae_dir + "/config.json");
    if (!cfg_f) throw std::runtime_error("Cannot open VAE config.json in " + vae_dir);
    auto cfg = nlohmann::json::parse(cfg_f);

    impl_->in_channels = cfg.at("in_channels").get<int>();
    impl_->out_channels = cfg.at("out_channels").get<int>();
    impl_->patch_size = cfg.at("patch_size").get<int>();
    impl_->latent_channels = cfg.at("latent_channels").get<int>();
    impl_->layers_per_block = cfg.at("layers_per_block").get<int>();
    impl_->chunk_size = cfg.at("chunk_size").get<int>();
    impl_->block_in_channels = cfg.at("block_in_channels").get<std::vector<int>>();
    impl_->temporal_downsample = cfg.at("temporal_downsample").get<std::vector<bool>>();

    int n_tds = 0;
    for (bool b : impl_->temporal_downsample) if (b) ++n_tds;
    impl_->ffactor_temporal = 1 << n_tds;
    impl_->ffactor_spatial = impl_->patch_size * (1 << (int(impl_->temporal_downsample.size()) - 1));

    auto mean_v = cfg.at("latents_mean").get<std::vector<float>>();
    auto std_v = cfg.at("latents_std").get<std::vector<float>>();
    std::vector<float> inv_std_v(std_v.size());
    for (size_t i = 0; i < std_v.size(); ++i) inv_std_v[i] = 1.0f / std_v[i];

    cuda_check(cudaMalloc(&impl_->d_latents_mean, mean_v.size() * 4), "malloc mean");
    cuda_check(cudaMalloc(&impl_->d_latents_std, std_v.size() * 4), "malloc std");
    cuda_check(cudaMalloc(&impl_->d_latents_inv_std, inv_std_v.size() * 4), "malloc inv_std");
    impl_->track(impl_->d_latents_mean);
    impl_->track(impl_->d_latents_std);
    impl_->track(impl_->d_latents_inv_std);
    cuda_check(cudaMemcpy(impl_->d_latents_mean, mean_v.data(), mean_v.size() * 4, cudaMemcpyHostToDevice), "H2D mean");
    cuda_check(cudaMemcpy(impl_->d_latents_std, std_v.data(), std_v.size() * 4, cudaMemcpyHostToDevice), "H2D std");
    cuda_check(cudaMemcpy(impl_->d_latents_inv_std, inv_std_v.data(), inv_std_v.size() * 4, cudaMemcpyHostToDevice), "H2D inv_std");

    SafetensorsFile sf;
    if (!sf.open(vae_dir + "/diffusion_pytorch_model.safetensors")) {
        throw std::runtime_error("Cannot open VAE safetensors in " + vae_dir);
    }

    // Stem: [12, 27, 1, 1] -> [12, 27]
    impl_->stem_proj_w = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda("stem.proj.weight", DType::BF16)));

    // Encoder
    impl_->enc_conv_in = impl_->load_conv3d(sf, "encoder.conv_in");
    int enc_c = 1;  // conv_in
    int down_idx = 0;
    for (size_t i = 0; i < impl_->block_in_channels.size(); ++i) {
        int ch = impl_->block_in_channels[i];
        for (int r = 0; r < impl_->layers_per_block; ++r) {
            Impl::EncBlockItem it;
            it.is_down = false;
            it.res = impl_->load_res(sf, "encoder.down_blocks." + std::to_string(down_idx++), ch, ch);
            impl_->enc_down_blocks.push_back(it);
            enc_c += 2;
        }
        if (i + 1 < impl_->block_in_channels.size()) {
            Impl::EncBlockItem it;
            it.is_down = true;
            it.down.Cin = ch;
            it.down.Cout = impl_->block_in_channels[i + 1];
            it.down.temporal_ds = impl_->temporal_downsample[i];
            it.down.conv = impl_->load_conv3d(sf, "encoder.down_blocks." + std::to_string(down_idx++) + ".conv");
            impl_->enc_down_blocks.push_back(it);
            enc_c += 1;
        }
    }
    int mid_c = impl_->block_in_channels.back();
    impl_->enc_mid0 = impl_->load_res(sf, "encoder.mid_blocks.0", mid_c, mid_c);
    impl_->enc_mid1 = impl_->load_attn(sf, "encoder.mid_blocks.1", mid_c);
    impl_->enc_mid2 = impl_->load_res(sf, "encoder.mid_blocks.2", mid_c, mid_c);
    impl_->enc_norm_out_gamma = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda("encoder.norm_out.gamma", DType::BF16)));
    impl_->enc_conv_out = impl_->load_conv3d(sf, "encoder.conv_out");
    enc_c += 5;  // mid0(2) + mid2(2) + conv_out(1)
    impl_->enc_conv_num = enc_c;

    // Decoder (reversed block_in_channels, same temporal_downsample order!)
    std::vector<int> rev_ch(impl_->block_in_channels.rbegin(), impl_->block_in_channels.rend());
    impl_->dec_conv_in = impl_->load_conv3d(sf, "decoder.conv_in");
    impl_->dec_mid0 = impl_->load_res(sf, "decoder.mid_blocks.0", rev_ch[0], rev_ch[0]);
    impl_->dec_mid1 = impl_->load_attn(sf, "decoder.mid_blocks.1", rev_ch[0]);
    impl_->dec_mid2 = impl_->load_res(sf, "decoder.mid_blocks.2", rev_ch[0], rev_ch[0]);
    int dec_c = 5;  // conv_in(1) + mid0(2) + mid2(2)
    int up_idx = 0;
    for (size_t i = 0; i < rev_ch.size(); ++i) {
        int ch = rev_ch[i];
        for (int r = 0; r < impl_->layers_per_block + 1; ++r) {
            Impl::DecBlockItem it;
            it.is_up = false;
            it.res = impl_->load_res(sf, "decoder.up_blocks." + std::to_string(up_idx++), ch, ch);
            impl_->dec_up_blocks.push_back(it);
            dec_c += 2;
        }
        if (i + 1 < rev_ch.size()) {
            Impl::DecBlockItem it;
            it.is_up = true;
            it.up.Cin = ch;
            it.up.Cout = rev_ch[i + 1];
            it.up.temporal_us = impl_->temporal_downsample[i];
            it.up.conv = impl_->load_conv3d(sf, "decoder.up_blocks." + std::to_string(up_idx++) + ".conv");
            impl_->dec_up_blocks.push_back(it);
            dec_c += 1;
        }
    }
    impl_->dec_norm_out_gamma = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda("decoder.norm_out.gamma", DType::BF16)));
    impl_->dec_conv_out = impl_->load_conv3d(sf, "decoder.conv_out");
    dec_c += 1;
    impl_->dec_conv_num = dec_c;

    // Head (2D NHWC weights)
    int dummy_co, dummy_ci, dummy_kh, dummy_kw;
    impl_->head_conv_in_w = impl_->track(upload_conv2d_nhwc(sf, "head.conv_in.weight", dummy_co, dummy_ci, dummy_kh, dummy_kw));
    impl_->head_conv_in_b = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda("head.conv_in.bias", DType::BF16)));
    for (int i = 0; i < 4; ++i) {
        std::string p = "head.blocks." + std::to_string(i);
        // dw.weight is [32, 1, 3, 3] -> already [32, 9] contiguous!
        impl_->head_blocks[i].dw_w = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".dw.weight", DType::BF16)));
        impl_->head_blocks[i].dw_b = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".dw.bias", DType::BF16)));
        // pw.weight is [32, 32, 1, 1] -> already [32, 32] contiguous!
        impl_->head_blocks[i].pw_w = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".pw.weight", DType::BF16)));
        impl_->head_blocks[i].pw_b = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".pw.bias", DType::BF16)));
    }
    impl_->head_reduce_w = impl_->track(upload_conv2d_nhwc(sf, "head.reduce.weight", dummy_co, dummy_ci, dummy_kh, dummy_kw));
    impl_->head_reduce_b = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda("head.reduce.bias", DType::BF16)));
    impl_->head_conv_out_w = impl_->track(upload_conv2d_nhwc(sf, "head.conv_out.weight", dummy_co, dummy_ci, dummy_kh, dummy_kw));
    impl_->head_conv_out_b = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda("head.conv_out.bias", DType::BF16)));
}

int JoyAIVae::encode_u8_to_latent(
    const uint8_t* rgb_u8_dev, int T, int H, int W,
    bool normalize, bool deterministic, uint64_t rng_seed,
    __nv_bfloat16* latent_cthw_out, cudaStream_t stream) {
    __nv_bfloat16* px = impl_->pool.acquire(size_t(T) * H * W * 3);
    xvae_launch_u8_to_bf16_norm(rgb_u8_dev, px, int64_t(T) * H * W * 3, stream);
    int T_lat = encode_px_ndhwc_to_latent(px, T, H, W, normalize, deterministic, rng_seed, latent_cthw_out, stream);
    impl_->pool.release(px);
    return T_lat;
}

int JoyAIVae::encode_px_ndhwc_to_latent(
    const __nv_bfloat16* px_ndhwc_dev, int T, int H, int W,
    bool normalize, bool deterministic, uint64_t rng_seed,
    __nv_bfloat16* latent_cthw_out, cudaStream_t stream) {
    // 1. Stem (3x3 pixel_unshuffle -> 1x1 proj -> 2x2 pixel_shuffle) if divisible by 3
    int curH = H, curW = W;
    __nv_bfloat16* stem_out = nullptr;
    const __nv_bfloat16* after_stem = px_ndhwc_dev;
    if (H % 3 == 0 && W % 3 == 0) {
        int h3 = H / 3, w3 = W / 3;
        __nv_bfloat16* unshuf = impl_->pool.acquire(size_t(T) * h3 * w3 * 27);
        xvae_launch_pixel_unshuffle_nhwc(px_ndhwc_dev, unshuf, T, H, W, 3, 3, stream);
        __nv_bfloat16* proj = impl_->pool.acquire(size_t(T) * h3 * w3 * 12);
        impl_->blas->bf16_gemm(unshuf, impl_->stem_proj_w, nullptr, proj, T * h3 * w3, 12, 27, stream);
        impl_->pool.release(unshuf);
        curH = h3 * 2;
        curW = w3 * 2;
        stem_out = impl_->pool.acquire(size_t(T) * curH * curW * 3);
        xvae_launch_pixel_shuffle_nhwc(proj, stem_out, T, h3, w3, 3, 2, stream);
        impl_->pool.release(proj);
        after_stem = stem_out;
    }

    // 2. Patchify(2) -> [T, curH/2, curW/2, 12]
    int pH = curH / 2, pW = curW / 2;
    __nv_bfloat16* patched = impl_->pool.acquire(size_t(T) * pH * pW * 12);
    xvae_launch_patchify2_ndhwc(after_stem, patched, T, curH, curW, 3, stream);
    if (stem_out) impl_->pool.release(stem_out);

    // 3. Chunked causal encode (chunk 0 = frame 0, subsequent chunks = chunk_size=48 frames)
    std::vector<CacheSlot> enc_cache(static_cast<size_t>(impl_->enc_conv_num));
    int iter = 1 + (T > 1 ? ((T - 1 + impl_->chunk_size - 1) / impl_->chunk_size) : 0);
    int lat_H = pH / 8, lat_W = pW / 8;
    int total_T_lat = 1 + (T > 1 ? ((T - 1 + impl_->ffactor_temporal - 1) / impl_->ffactor_temporal) : 0);
    __nv_bfloat16* h_all = impl_->pool.acquire(size_t(total_T_lat) * lat_H * lat_W * (impl_->latent_channels * 2));
    int t_lat_cursor = 0;

    for (int i = 0; i < iter; ++i) {
        int t_start = (i == 0) ? 0 : (1 + (i - 1) * impl_->chunk_size);
        int t_len = (i == 0) ? 1 : std::min(impl_->chunk_size, T - t_start);
        int oT = 0, oH = 0, oW = 0;
        const __nv_bfloat16* chunk_ptr = patched + size_t(t_start) * pH * pW * 12;
        __nv_bfloat16* h = impl_->run_encoder_chunk(chunk_ptr, t_len, pH, pW, enc_cache, (i == 0), oT, oH, oW, stream);
        size_t copy_elems = size_t(oT) * oH * oW * (impl_->latent_channels * 2);
        cuda_check(cudaMemcpyAsync(
            h_all + size_t(t_lat_cursor) * oH * oW * (impl_->latent_channels * 2),
            h, copy_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "copy enc chunk");
        impl_->pool.release(h);
        t_lat_cursor += oT;
        lat_H = oH;
        lat_W = oW;
    }
    impl_->pool.release(patched);

    // 4. Posterior sample/mode + optional normalize + NDHWC -> CTHW
    xvae_launch_posterior_sample_norm_ndhwc_to_cthw(
        h_all, impl_->d_latents_mean, impl_->d_latents_inv_std, latent_cthw_out,
        t_lat_cursor, lat_H, lat_W, impl_->latent_channels,
        normalize, deterministic, rng_seed, stream);
    impl_->pool.release(h_all);
    return t_lat_cursor;
}

void JoyAIVae::denormalize_latent(
    const __nv_bfloat16* in_cthw, __nv_bfloat16* out_cthw,
    int T_lat, int H_lat, int W_lat, cudaStream_t stream) {
    xvae_launch_denorm_cthw(in_cthw, impl_->d_latents_mean, impl_->d_latents_std, out_cthw,
                            T_lat, H_lat, W_lat, impl_->latent_channels, stream);
}

int JoyAIVae::decode_latent(
    const __nv_bfloat16* latent_cthw_dev, int T_lat, int H_lat, int W_lat,
    bool denormalize, __nv_bfloat16* px_ndhwc_out, uint8_t* rgb_u8_out, cudaStream_t stream) {
    // 1. Optional denorm + CTHW -> NDHWC [T_lat, H_lat, W_lat, 64]
    __nv_bfloat16* z_denorm = nullptr;
    const __nv_bfloat16* z_src = latent_cthw_dev;
    if (denormalize) {
        z_denorm = impl_->pool.acquire(size_t(impl_->latent_channels) * T_lat * H_lat * W_lat);
        denormalize_latent(latent_cthw_dev, z_denorm, T_lat, H_lat, W_lat, stream);
        z_src = z_denorm;
    }
    __nv_bfloat16* z_ndhwc = impl_->pool.acquire(size_t(T_lat) * H_lat * W_lat * impl_->latent_channels);
    xvae_launch_cthw_to_ndhwc(z_src, z_ndhwc, impl_->latent_channels, T_lat, H_lat, W_lat, stream);
    if (z_denorm) impl_->pool.release(z_denorm);

    // 2. Chunked causal decode (chunk 0 = 1 latent frame -> 1 pixel frame, next chunks = 6 latent frames -> 48 pixel frames)
    int lat_chunk = impl_->chunk_size / impl_->ffactor_temporal;  // 6
    int iter = 1 + (T_lat > 1 ? ((T_lat - 1 + lat_chunk - 1) / lat_chunk) : 0);
    int total_T_out = 1 + (T_lat - 1) * impl_->ffactor_temporal;
    int pH = H_lat * 8, pW = W_lat * 8;
    __nv_bfloat16* dec_all = impl_->pool.acquire(size_t(total_T_out) * pH * pW * 12);
    std::vector<CacheSlot> dec_cache(static_cast<size_t>(impl_->dec_conv_num));
    int t_out_cursor = 0;

    for (int i = 0; i < iter; ++i) {
        int t_start = (i == 0) ? 0 : (1 + (i - 1) * lat_chunk);
        int t_len = (i == 0) ? 1 : std::min(lat_chunk, T_lat - t_start);
        int oT = 0, oH = 0, oW = 0;
        const __nv_bfloat16* chunk_ptr = z_ndhwc + size_t(t_start) * H_lat * W_lat * impl_->latent_channels;
        __nv_bfloat16* h = impl_->run_decoder_chunk(chunk_ptr, t_len, H_lat, W_lat, dec_cache, (i == 0), oT, oH, oW, stream);
        cuda_check(cudaMemcpyAsync(
            dec_all + size_t(t_out_cursor) * oH * oW * 12,
            h, size_t(oT) * oH * oW * 12 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "copy dec chunk");
        impl_->pool.release(h);
        t_out_cursor += oT;
        pH = oH;
        pW = oW;
    }
    impl_->pool.release(z_ndhwc);

    // 3. unpatchify(2) -> [T_out, uH, uW, 3]
    int uH = pH * 2, uW = pW * 2;
    __nv_bfloat16* unpatched = impl_->pool.acquire(size_t(t_out_cursor) * uH * uW * 3);
    xvae_launch_unpatchify2_ndhwc(dec_all, unpatched, t_out_cursor, pH, pW, 3, stream);
    impl_->pool.release(dec_all);

    // 4. Head (1.5x neural upsampler)
    int oH = int(std::lround(double(uH) * 1.5));
    int oW = int(std::lround(double(uW) * 1.5));
    __nv_bfloat16* f0 = impl_->pool.acquire(size_t(t_out_cursor) * uH * uW * 32);
    __nv_bfloat16* f1 = impl_->pool.acquire(size_t(t_out_cursor) * uH * uW * 32);
    xvae_launch_conv2d_3x3_nhwc(unpatched, impl_->head_conv_in_w, impl_->head_conv_in_b, f0,
                                t_out_cursor, uH, uW, 3, 32, true, stream);
    for (int i = 0; i < 4; ++i) {
        xvae_launch_head_resblock_nhwc(f0, impl_->head_blocks[i].dw_w, impl_->head_blocks[i].dw_b,
                                       impl_->head_blocks[i].pw_w, impl_->head_blocks[i].pw_b,
                                       f1, t_out_cursor, uH, uW, 32, stream);
        std::swap(f0, f1);
    }
    impl_->pool.release(f1);

    __nv_bfloat16* red = impl_->pool.acquire(size_t(t_out_cursor) * uH * uW * 12);
    xvae_launch_conv2d_3x3_nhwc(f0, impl_->head_reduce_w, impl_->head_reduce_b, red,
                                t_out_cursor, uH, uW, 32, 12, false, stream);
    impl_->pool.release(f0);

    __nv_bfloat16* f_up = impl_->pool.acquire(size_t(t_out_cursor) * oH * oW * 12);
    xvae_launch_bilinear_upsample_nhwc(red, f_up, t_out_cursor, uH, uW, oH, oW, 12, stream);
    impl_->pool.release(red);

    __nv_bfloat16* res = impl_->pool.acquire(size_t(t_out_cursor) * oH * oW * 3);
    xvae_launch_conv2d_3x3_nhwc(f_up, impl_->head_conv_out_w, impl_->head_conv_out_b, res,
                                t_out_cursor, oH, oW, 12, 3, false, stream);
    impl_->pool.release(f_up);

    __nv_bfloat16* base = impl_->pool.acquire(size_t(t_out_cursor) * oH * oW * 3);
    xvae_launch_bilinear_upsample_nhwc(unpatched, base, t_out_cursor, uH, uW, oH, oW, 3, stream);
    impl_->pool.release(unpatched);

    __nv_bfloat16* final_px = px_ndhwc_out ? px_ndhwc_out : impl_->pool.acquire(size_t(t_out_cursor) * oH * oW * 3);
    xvae_launch_add_clamp_bf16(base, res, final_px, int64_t(t_out_cursor) * oH * oW * 3, -1.0f, 1.0f, stream);
    impl_->pool.release(base);
    impl_->pool.release(res);

    if (rgb_u8_out) {
        xvae_launch_bf16_to_u8_clamp(final_px, rgb_u8_out, int64_t(t_out_cursor) * oH * oW * 3, stream);
    }
    if (!px_ndhwc_out) impl_->pool.release(final_px);
    return t_out_cursor;
}

void JoyAIVae::release_scratch() {
    for (auto& s : impl_->pool.slots) {
        if (s.ptr) cudaFree(s.ptr);
    }
    impl_->pool.slots.clear();
    if (impl_->cudnn_ws) {
        cudaFree(impl_->cudnn_ws);
        impl_->cudnn_ws = nullptr;
        impl_->cudnn_ws_bytes = 0;
    }
    if (impl_->attn_scores_f32) {
        cudaFree(impl_->attn_scores_f32);
        impl_->attn_scores_f32 = nullptr;
        impl_->attn_scores_cap = 0;
    }
}

void JoyAIVae::warmup(int H, int W, cudaStream_t stream) {
    int lat_h = (H * 2 / 3) / impl_->ffactor_spatial;
    int lat_w = (W * 2 / 3) / impl_->ffactor_spatial;
    __nv_bfloat16* dummy_px = impl_->pool.acquire(size_t(1 + impl_->ffactor_temporal) * H * W * 3);
    __nv_bfloat16* dummy_lat = impl_->pool.acquire(size_t(impl_->latent_channels) * 2 * lat_h * lat_w);
    cuda_check(cudaMemsetAsync(dummy_px, 0, size_t(1 + impl_->ffactor_temporal) * H * W * 3 * sizeof(__nv_bfloat16), stream), "zero warm px");
    cuda_check(cudaMemsetAsync(dummy_lat, 0, size_t(impl_->latent_channels) * 2 * lat_h * lat_w * sizeof(__nv_bfloat16), stream), "zero warm lat");
    encode_px_ndhwc_to_latent(dummy_px, 1, H, W, false, true, 0, dummy_lat, stream);
    encode_px_ndhwc_to_latent(dummy_px, 1 + impl_->ffactor_temporal, H, W, false, true, 0, dummy_lat, stream);
    decode_latent(dummy_lat, 1, lat_h, lat_w, false, nullptr, nullptr, stream);
    decode_latent(dummy_lat, 2, lat_h, lat_w, false, nullptr, nullptr, stream);
    impl_->pool.release(dummy_lat);
    impl_->pool.release(dummy_px);
}

}  // namespace joyai
