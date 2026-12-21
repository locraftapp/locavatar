#include "wan22_vae.h"

#include <cublas_v2.h>
#include <cudnn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace wearact {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

inline void cudnn_check(cudnnStatus_t st, const char* what) {
    if (st != CUDNN_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": " + cudnnGetErrorString(st));
    }
}

inline void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + " cublasStatus=" + std::to_string(int(st)));
    }
}

constexpr std::array<float, 48> kWan22Mean = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f,  0.0174f,  0.1838f,  0.1557f,
    -0.1382f,  0.0542f,  0.2813f,  0.0891f,  0.1570f, -0.0098f,  0.0375f, -0.1825f,
    -0.2246f, -0.1207f, -0.0698f,  0.5109f,  0.2665f, -0.2108f, -0.2158f,  0.2502f,
    -0.2055f, -0.0322f,  0.1109f,  0.1567f, -0.0729f,  0.0899f, -0.2799f, -0.1230f,
    -0.0313f, -0.1649f,  0.0117f,  0.0723f, -0.2839f, -0.2083f, -0.0520f,  0.3748f,
     0.0152f,  0.1957f,  0.1433f, -0.2944f,  0.3573f, -0.0548f, -0.1681f, -0.0667f,
};

constexpr std::array<float, 48> kWan22Std = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
};

struct ConvWeight {
    __nv_bfloat16* w = nullptr;  // NDHWC [Cout, kT, kH, kW, Cin] or NHWC [Cout, kH, kW, Cin] or [Cout, Cin]
    __nv_bfloat16* b = nullptr;  // [Cout]
    int Cout = 0, Cin = 0, kT = 1, kH = 1, kW = 1;
    int ndim = 5;
};

struct ConvPlanKey {
    int ndim, N, Cin, Cout, T, H, W, kT, kH, kW, st, sy, sx, pt, py, px;
    bool operator==(const ConvPlanKey& o) const {
        return std::memcmp(this, &o, sizeof(ConvPlanKey)) == 0;
    }
};

struct ConvPlanKeyHash {
    size_t operator()(const ConvPlanKey& k) const {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(&k);
        size_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < sizeof(ConvPlanKey) / 4; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }
};

struct CachedConvPlan {
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnFilterDescriptor_t w_desc = nullptr;
    cudnnConvolutionDescriptor_t c_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    size_t ws_bytes = 0;

    ~CachedConvPlan() {
        if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
        if (c_desc) cudnnDestroyConvolutionDescriptor(c_desc);
        if (w_desc) cudnnDestroyFilterDescriptor(w_desc);
        if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
    }
};

struct FeatCacheSlot {
    __nv_bfloat16* ptr = nullptr;
    size_t cap_elems = 0;
    int T = 0, H = 0, W = 0, C = 0;
    bool is_rep = false;

    void clear() {
        T = H = W = C = 0;
        is_rep = false;
    }
    void ensure(size_t elems) {
        if (elems <= cap_elems && ptr) return;
        if (ptr) cudaFree(ptr);
        cuda_check(cudaMalloc(&ptr, elems * sizeof(__nv_bfloat16)), "FeatCacheSlot malloc");
        cap_elems = elems;
    }
    ~FeatCacheSlot() {
        if (ptr) cudaFree(ptr);
    }
};

struct BufPool {
    struct Entry {
        __nv_bfloat16* ptr = nullptr;
        size_t cap = 0;
        bool in_use = false;
    };
    std::vector<Entry> entries;

    __nv_bfloat16* acquire(size_t need, size_t& out_cap) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
            if (!entries[i].in_use && entries[i].cap >= need) {
                if (best < 0 || entries[i].cap < entries[best].cap) best = i;
            }
        }
        if (best >= 0) {
            entries[best].in_use = true;
            out_cap = entries[best].cap;
            return entries[best].ptr;
        }
        // Reuse smallest unused buffer by growing it, or allocate a new slot.
        int grow_idx = -1;
        for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
            if (!entries[i].in_use) {
                if (grow_idx < 0 || entries[i].cap > entries[grow_idx].cap) grow_idx = i;
            }
        }
        __nv_bfloat16* ptr = nullptr;
        cuda_check(cudaMalloc(&ptr, need * sizeof(__nv_bfloat16)), "BufPool malloc");
        if (grow_idx >= 0) {
            cudaFree(entries[grow_idx].ptr);
            entries[grow_idx] = {ptr, need, true};
        } else {
            entries.push_back({ptr, need, true});
        }
        out_cap = need;
        return ptr;
    }

    void release(__nv_bfloat16* ptr) {
        if (!ptr) return;
        for (auto& e : entries) {
            if (e.ptr == ptr) {
                e.in_use = false;
                return;
            }
        }
    }

    ~BufPool() {
        for (auto& e : entries) {
            if (e.ptr) cudaFree(e.ptr);
        }
    }
};

thread_local BufPool* g_active_vae_pool = nullptr;

struct ManagedBuf {
    __nv_bfloat16* ptr = nullptr;
    size_t cap = 0;
    int T = 0, H = 0, W = 0, C = 0;

    void resize(int t, int h, int w, int c) {
        T = t; H = h; W = w; C = c;
        const size_t need = static_cast<size_t>(t) * h * w * c;
        if (need > cap || ptr == nullptr) {
            if (ptr && g_active_vae_pool) g_active_vae_pool->release(ptr);
            else if (ptr) cudaFree(ptr);
            if (g_active_vae_pool) {
                ptr = g_active_vae_pool->acquire(need, cap);
            } else {
                cuda_check(cudaMalloc(&ptr, need * sizeof(__nv_bfloat16)), "ManagedBuf malloc");
                cap = need;
            }
        }
    }
    int64_t numel() const { return static_cast<int64_t>(T) * H * W * C; }
    ~ManagedBuf() {
        if (ptr) {
            if (g_active_vae_pool) g_active_vae_pool->release(ptr);
            else cudaFree(ptr);
        }
    }
};

// Convert NCDHW [Cout, Cin, kT, kH, kW] -> NDHWC [Cout, kT, kH, kW, Cin] on host.
std::vector<__nv_bfloat16> to_ndhwc_filter(const __nv_bfloat16* src, int Cout, int Cin, int kT, int kH, int kW) {
    const size_t total = static_cast<size_t>(Cout) * Cin * kT * kH * kW;
    std::vector<__nv_bfloat16> dst(total);
    for (int co = 0; co < Cout; ++co) {
        for (int ci = 0; ci < Cin; ++ci) {
            for (int kt = 0; kt < kT; ++kt) {
                for (int kh = 0; kh < kH; ++kh) {
                    for (int kw = 0; kw < kW; ++kw) {
                        const size_t sidx = ((((static_cast<size_t>(co) * Cin + ci) * kT + kt) * kH + kh) * kW) + kw;
                        const size_t didx = ((((static_cast<size_t>(co) * kT + kt) * kH + kh) * kW + kw) * Cin) + ci;
                        dst[didx] = src[sidx];
                    }
                }
            }
        }
    }
    return dst;
}

}  // namespace

struct Wan22Vae::Impl {
    cudnnHandle_t cudnn = nullptr;
    cublasHandle_t cublas = nullptr;
    void* cudnn_ws = nullptr;
    size_t cudnn_ws_bytes = 256ULL * 1024ULL * 1024ULL;

    std::unordered_map<std::string, ConvWeight> convs;
    std::unordered_map<std::string, __nv_bfloat16*> gammas;
    std::vector<void*> owned_weights;

    float* d_mean_48 = nullptr;
    float* d_std_48 = nullptr;
    float* d_inv_std_48 = nullptr;

    std::unordered_map<ConvPlanKey, CachedConvPlan*, ConvPlanKeyHash> plans;
    std::unordered_map<std::string, FeatCacheSlot*> enc_cache;
    std::unordered_map<std::string, FeatCacheSlot*> dec_cache;
    BufPool buf_pool;

    // Reusable buffers for attention softmax
    float* d_attn_scores = nullptr;
    size_t attn_scores_cap = 0;
    __nv_bfloat16* d_attn_scores_bf16 = nullptr;
    size_t attn_scores_bf16_cap = 0;
    __nv_bfloat16* d_attn_qkv = nullptr;
    size_t attn_qkv_cap = 0;
    __nv_bfloat16* d_attn_out = nullptr;
    size_t attn_out_cap = 0;

    Impl() {
        cudnn_check(cudnnCreate(&cudnn), "cudnnCreate");
        cublas_check(cublasCreate(&cublas), "cublasCreate");
        cuda_check(cudaMalloc(&cudnn_ws, cudnn_ws_bytes), "cudnn_ws");

        std::array<float, 48> inv_std{};
        for (int i = 0; i < 48; ++i) inv_std[i] = 1.0f / kWan22Std[i];
        cuda_check(cudaMalloc(&d_mean_48, 48 * sizeof(float)), "d_mean_48");
        cuda_check(cudaMalloc(&d_std_48, 48 * sizeof(float)), "d_std_48");
        cuda_check(cudaMalloc(&d_inv_std_48, 48 * sizeof(float)), "d_inv_std_48");
        cuda_check(cudaMemcpy(d_mean_48, kWan22Mean.data(), 48 * sizeof(float), cudaMemcpyHostToDevice), "mean");
        cuda_check(cudaMemcpy(d_std_48, kWan22Std.data(), 48 * sizeof(float), cudaMemcpyHostToDevice), "std");
        cuda_check(cudaMemcpy(d_inv_std_48, inv_std.data(), 48 * sizeof(float), cudaMemcpyHostToDevice), "inv_std");
    }

    ~Impl() {
        for (auto& kv : plans) delete kv.second;
        for (auto& kv : enc_cache) delete kv.second;
        for (auto& kv : dec_cache) delete kv.second;
        for (void* p : owned_weights) cudaFree(p);
        if (d_attn_scores) cudaFree(d_attn_scores);
        if (d_attn_scores_bf16) cudaFree(d_attn_scores_bf16);
        if (d_attn_qkv) cudaFree(d_attn_qkv);
        if (d_attn_out) cudaFree(d_attn_out);
        if (d_mean_48) cudaFree(d_mean_48);
        if (d_std_48) cudaFree(d_std_48);
        if (d_inv_std_48) cudaFree(d_inv_std_48);
        if (cudnn_ws) cudaFree(cudnn_ws);
        if (cublas) cublasDestroy(cublas);
        if (cudnn) cudnnDestroy(cudnn);
    }

    void load_safetensors_weights(const std::string& path, const std::string& strip_prefix) {
        SafetensorsFile sf;
        if (!sf.open(path)) throw std::runtime_error("Cannot open VAE safetensors: " + path);

        auto keys = sf.keys();
        for (const auto& raw_key : keys) {
            std::string key = raw_key;
            if (!strip_prefix.empty()) {
                if (key.rfind(strip_prefix, 0) != 0) continue;
                key = key.substr(strip_prefix.size());
            }
            const auto& m = sf.meta(raw_key);
            if (key.size() > 6 && key.substr(key.size() - 6) == ".gamma") {
                void* dev = sf.upload_cuda(raw_key, DType::BF16);
                owned_weights.push_back(dev);
                gammas[key.substr(0, key.size() - 6)] = static_cast<__nv_bfloat16*>(dev);
            } else if (key.size() > 7 && key.substr(key.size() - 7) == ".weight") {
                const std::string base = key.substr(0, key.size() - 7);
                auto& cw = convs[base];
                // Read as host BF16 first
                std::vector<__nv_bfloat16> h_w(static_cast<size_t>(m.numel()));
                if (m.dtype == DType::BF16) {
                    std::memcpy(h_w.data(), sf.data_ptr(raw_key), m.nbytes);
                } else if (m.dtype == DType::FP32) {
                    const float* fp = static_cast<const float*>(sf.data_ptr(raw_key));
                    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = __float2bfloat16(fp[i]);
                } else {
                    throw std::runtime_error("Unsupported VAE weight dtype for " + raw_key);
                }
                if (m.shape.size() == 5) {
                    cw.ndim = 5;
                    cw.Cout = static_cast<int>(m.shape[0]);
                    cw.Cin = static_cast<int>(m.shape[1]);
                    cw.kT = static_cast<int>(m.shape[2]);
                    cw.kH = static_cast<int>(m.shape[3]);
                    cw.kW = static_cast<int>(m.shape[4]);
                    auto nhwc = to_ndhwc_filter(h_w.data(), cw.Cout, cw.Cin, cw.kT, cw.kH, cw.kW);
                    void* dev = nullptr;
                    cuda_check(cudaMalloc(&dev, nhwc.size() * sizeof(__nv_bfloat16)), "conv3d w");
                    cuda_check(cudaMemcpy(dev, nhwc.data(), nhwc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D w3");
                    owned_weights.push_back(dev);
                    cw.w = static_cast<__nv_bfloat16*>(dev);
                } else if (m.shape.size() == 4) {
                    cw.ndim = 4;
                    cw.Cout = static_cast<int>(m.shape[0]);
                    cw.Cin = static_cast<int>(m.shape[1]);
                    cw.kT = 1;
                    cw.kH = static_cast<int>(m.shape[2]);
                    cw.kW = static_cast<int>(m.shape[3]);
                    auto nhwc = to_ndhwc_filter(h_w.data(), cw.Cout, cw.Cin, 1, cw.kH, cw.kW);
                    void* dev = nullptr;
                    cuda_check(cudaMalloc(&dev, nhwc.size() * sizeof(__nv_bfloat16)), "conv2d w");
                    cuda_check(cudaMemcpy(dev, nhwc.data(), nhwc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D w2");
                    owned_weights.push_back(dev);
                    cw.w = static_cast<__nv_bfloat16*>(dev);
                }
            } else if (key.size() > 5 && key.substr(key.size() - 5) == ".bias") {
                const std::string base = key.substr(0, key.size() - 5);
                void* dev = sf.upload_cuda(raw_key, DType::BF16);
                owned_weights.push_back(dev);
                convs[base].b = static_cast<__nv_bfloat16*>(dev);
            }
        }
    }

    const ConvWeight& get_conv(const std::string& name) const {
        auto it = convs.find(name);
        if (it == convs.end() || it->second.w == nullptr) {
            throw std::runtime_error("Missing VAE conv weight: " + name);
        }
        return it->second;
    }

    const __nv_bfloat16* get_gamma(const std::string& name) const {
        auto it = gammas.find(name);
        if (it == gammas.end()) throw std::runtime_error("Missing VAE gamma: " + name);
        return it->second;
    }

    void gemm_1x1(const __nv_bfloat16* x, const ConvWeight& cw, __nv_bfloat16* y, int N_pix, cudaStream_t stream) {
        cublas_check(cublasSetStream(cublas, stream), "cublasSetStream");
        const float alpha = 1.0f, beta = 0.0f;
        cublas_check(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            cw.Cout, N_pix, cw.Cin,
            &alpha,
            cw.w, CUDA_R_16BF, cw.Cin,
            x, CUDA_R_16BF, cw.Cin,
            &beta,
            y, CUDA_R_16BF, cw.Cout,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vae 1x1 gemm");
        if (cw.b) vae_launch_add_bias_ndhwc(y, cw.b, N_pix, cw.Cout, stream);
    }

    CachedConvPlan* get_plan(const ConvPlanKey& key, const __nv_bfloat16* x_sample, const __nv_bfloat16* w_sample, __nv_bfloat16* y_sample, cudaStream_t stream) {
        auto it = plans.find(key);
        if (it != plans.end()) return it->second;

        auto* p = new CachedConvPlan();
        cudnn_check(cudnnCreateTensorDescriptor(&p->x_desc), "x_desc");
        cudnn_check(cudnnCreateFilterDescriptor(&p->w_desc), "w_desc");
        cudnn_check(cudnnCreateConvolutionDescriptor(&p->c_desc), "c_desc");
        cudnn_check(cudnnCreateTensorDescriptor(&p->y_desc), "y_desc");

        if (key.ndim == 5) {
            const int x_dims[5] = {1, key.Cin, key.T, key.H, key.W};
            const int x_strides[5] = {key.T * key.H * key.W * key.Cin, 1, key.H * key.W * key.Cin, key.W * key.Cin, key.Cin};
            cudnn_check(cudnnSetTensorNdDescriptor(p->x_desc, CUDNN_DATA_BFLOAT16, 5, x_dims, x_strides), "set x5");

            const int w_dims[5] = {key.Cout, key.Cin, key.kT, key.kH, key.kW};
            cudnn_check(cudnnSetFilterNdDescriptor(p->w_desc, CUDNN_DATA_BFLOAT16, CUDNN_TENSOR_NHWC, 5, w_dims), "set w5");

            const int pads[3] = {key.pt, key.py, key.px};
            const int strides[3] = {key.st, key.sy, key.sx};
            const int dils[3] = {1, 1, 1};
            cudnn_check(cudnnSetConvolutionNdDescriptor(p->c_desc, 3, pads, strides, dils, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "set c5");
            cudnn_check(cudnnSetConvolutionMathType(p->c_desc, CUDNN_TENSOR_OP_MATH), "math5");

            const int To = (key.T + 2 * key.pt - key.kT) / key.st + 1;
            const int Ho = (key.H + 2 * key.py - key.kH) / key.sy + 1;
            const int Wo = (key.W + 2 * key.px - key.kW) / key.sx + 1;
            const int y_dims[5] = {1, key.Cout, To, Ho, Wo};
            const int y_strides[5] = {To * Ho * Wo * key.Cout, 1, Ho * Wo * key.Cout, Wo * key.Cout, key.Cout};
            cudnn_check(cudnnSetTensorNdDescriptor(p->y_desc, CUDNN_DATA_BFLOAT16, 5, y_dims, y_strides), "set y5");
        } else {
            // 4D NHWC conv2d with batch = T
            cudnn_check(cudnnSetTensor4dDescriptor(p->x_desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_BFLOAT16, key.N, key.Cin, key.H, key.W), "set x4");
            cudnn_check(cudnnSetFilter4dDescriptor(p->w_desc, CUDNN_DATA_BFLOAT16, CUDNN_TENSOR_NHWC, key.Cout, key.Cin, key.kH, key.kW), "set w4");
            cudnn_check(cudnnSetConvolution2dDescriptor(p->c_desc, key.py, key.px, key.sy, key.sx, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "set c4");
            cudnn_check(cudnnSetConvolutionMathType(p->c_desc, CUDNN_TENSOR_OP_MATH), "math4");
            const int Ho = (key.H + 2 * key.py - key.kH) / key.sy + 1;
            const int Wo = (key.W + 2 * key.px - key.kW) / key.sx + 1;
            cudnn_check(cudnnSetTensor4dDescriptor(p->y_desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_BFLOAT16, key.N, key.Cout, Ho, Wo), "set y4");
        }

        // Autotune fastest cuDNN Tensor Core algo once per shape, verifying actual execution
        // (on Ada sm_89 / cuDNN 9, some 5D NDHWC BF16 shapes like Cin=12 require perf[i].mathType
        //  or a fallback candidate rather than forcing CUDNN_TENSOR_OP_MATH on the first heuristic).
        cudnn_check(cudnnSetStream(cudnn, stream), "cudnnSetStream tune");
        constexpr int kMaxAlgos = 8;
        cudnnConvolutionFwdAlgoPerf_t perf[kMaxAlgos];
        int returned = 0;
        bool found = false;
        const float alpha_chk = 1.0f, beta_chk = 0.0f;

        auto try_candidates = [&](int count) -> bool {
            for (int i = 0; i < count; ++i) {
                if (perf[i].status != CUDNN_STATUS_SUCCESS || perf[i].memory > cudnn_ws_bytes) continue;
                cudnnSetConvolutionMathType(p->c_desc, perf[i].mathType);
                cudnnStatus_t st = cudnnConvolutionForward(
                    cudnn, &alpha_chk, p->x_desc, x_sample, p->w_desc, w_sample, p->c_desc, perf[i].algo,
                    cudnn_ws, cudnn_ws_bytes, &beta_chk, p->y_desc, y_sample);
                if (st == CUDNN_STATUS_SUCCESS) {
                    p->algo = perf[i].algo;
                    p->ws_bytes = perf[i].memory;
                    return true;
                }
            }
            return false;
        };

        for (cudnnMathType_t mtype : {CUDNN_TENSOR_OP_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION, CUDNN_DEFAULT_MATH}) {
            if (found) break;
            cudnnSetConvolutionMathType(p->c_desc, mtype);
            returned = 0;
            if (cudnnFindConvolutionForwardAlgorithmEx(
                    cudnn, p->x_desc, x_sample, p->w_desc, w_sample, p->c_desc, p->y_desc, y_sample,
                    kMaxAlgos, &returned, perf, cudnn_ws, cudnn_ws_bytes) == CUDNN_STATUS_SUCCESS) {
                found = try_candidates(returned);
            }
            if (!found) {
                returned = 0;
                if (cudnnGetConvolutionForwardAlgorithm_v7(
                        cudnn, p->x_desc, p->w_desc, p->c_desc, p->y_desc, kMaxAlgos, &returned, perf) == CUDNN_STATUS_SUCCESS) {
                    found = try_candidates(returned);
                }
            }
        }
        if (!found) {
            throw std::runtime_error(
                "No valid cuDNN forward convolution algorithm found for ndim=" + std::to_string(key.ndim) +
                " N=" + std::to_string(key.N) + " Cin=" + std::to_string(key.Cin) + " Cout=" + std::to_string(key.Cout) +
                " T=" + std::to_string(key.T) + " H=" + std::to_string(key.H) + " W=" + std::to_string(key.W) +
                " k=" + std::to_string(key.kT) + "x" + std::to_string(key.kH) + "x" + std::to_string(key.kW));
        }

        plans.emplace(key, p);
        return p;
    }

    void run_conv3d_raw(const ManagedBuf& in, const ConvWeight& cw, ManagedBuf& out, int st, int py, int px, cudaStream_t stream) {
        if (cw.kT == 1 && cw.kH == 1 && cw.kW == 1 && st == 1 && py == 0 && px == 0) {
            out.resize(in.T, in.H, in.W, cw.Cout);
            gemm_1x1(in.ptr, cw, out.ptr, in.T * in.H * in.W, stream);
            return;
        }
        const int To = (in.T - cw.kT) / st + 1;
        const int Ho = in.H + 2 * py - cw.kH + 1;
        const int Wo = in.W + 2 * px - cw.kW + 1;
        out.resize(To, Ho, Wo, cw.Cout);
        ConvPlanKey key{5, 1, cw.Cin, cw.Cout, in.T, in.H, in.W, cw.kT, cw.kH, cw.kW, st, 1, 1, 0, py, px};
        auto* plan = get_plan(key, in.ptr, cw.w, out.ptr, stream);
        cudnn_check(cudnnSetStream(cudnn, stream), "cudnnSetStream 3d");
        const float alpha = 1.0f, beta = 0.0f;
        cudnn_check(cudnnConvolutionForward(
            cudnn, &alpha, plan->x_desc, in.ptr, plan->w_desc, cw.w, plan->c_desc, plan->algo,
            cudnn_ws, cudnn_ws_bytes, &beta, plan->y_desc, out.ptr), "conv3d fwd");
        if (cw.b) vae_launch_add_bias_ndhwc(out.ptr, cw.b, To * Ho * Wo, cw.Cout, stream);
    }

    void run_conv2d(const ManagedBuf& in, const std::string& name, ManagedBuf& out, int stride, int pad, cudaStream_t stream) {
        const auto& cw = get_conv(name);
        const int Ho = (in.H + 2 * pad - cw.kH) / stride + 1;
        const int Wo = (in.W + 2 * pad - cw.kW) / stride + 1;
        out.resize(in.T, Ho, Wo, cw.Cout);
        ConvPlanKey key{4, in.T, cw.Cin, cw.Cout, 1, in.H, in.W, 1, cw.kH, cw.kW, 1, stride, stride, 0, pad, pad};
        auto* plan = get_plan(key, in.ptr, cw.w, out.ptr, stream);
        cudnn_check(cudnnSetStream(cudnn, stream), "cudnnSetStream 2d");
        const float alpha = 1.0f, beta = 0.0f;
        cudnn_check(cudnnConvolutionForward(
            cudnn, &alpha, plan->x_desc, in.ptr, plan->w_desc, cw.w, plan->c_desc, plan->algo,
            cudnn_ws, cudnn_ws_bytes, &beta, plan->y_desc, out.ptr), "conv2d fwd");
        if (cw.b) vae_launch_add_bias_ndhwc(out.ptr, cw.b, in.T * Ho * Wo, cw.Cout, stream);
    }

    FeatCacheSlot* get_slot(std::unordered_map<std::string, FeatCacheSlot*>& map, const std::string& name) {
        auto it = map.find(name);
        if (it != map.end()) return it->second;
        auto* s = new FeatCacheSlot();
        map.emplace(name, s);
        return s;
    }

    // Standard CausalConv3d(kT=3, pad_t=1) with CACHE_T=2 causal temporal cache.
    void run_causal_conv3d(
        const ManagedBuf& in,
        const std::string& name,
        ManagedBuf& out,
        std::unordered_map<std::string, FeatCacheSlot*>* cache_map,
        cudaStream_t stream) {
        const auto& cw = get_conv(name);
        const int py = cw.kH / 2;
        const int px = cw.kW / 2;
        if (cw.kT == 1) {
            run_conv3d_raw(in, cw, out, 1, py, px, stream);
            return;
        }
        const int front_total = cw.kT - 1;  // 2 for kT=3
        const size_t frame_elems = static_cast<size_t>(in.H) * in.W * in.C;
        const size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);

        FeatCacheSlot* slot = cache_map ? get_slot(*cache_map, name) : nullptr;
        const int prev_t = (slot && !slot->is_rep) ? slot->T : 0;
        const int pad_front = std::max(0, front_total - prev_t);
        const int drop = std::max(0, prev_t - front_total);
        const int prev_used = std::max(0, prev_t - drop);

        ManagedBuf padded;
        padded.resize(pad_front + prev_used + in.T, in.H, in.W, in.C);
        if (pad_front > 0) {
            cudaMemsetAsync(padded.ptr, 0, static_cast<size_t>(pad_front) * frame_bytes, stream);
        }
        if (prev_used > 0) {
            cudaMemcpyAsync(padded.ptr + static_cast<size_t>(pad_front) * frame_elems,
                            slot->ptr + static_cast<size_t>(drop) * frame_elems,
                            static_cast<size_t>(prev_used) * frame_bytes,
                            cudaMemcpyDeviceToDevice, stream);
        }
        cudaMemcpyAsync(padded.ptr + static_cast<size_t>(pad_front + prev_used) * frame_elems,
                        in.ptr,
                        static_cast<size_t>(in.T) * frame_bytes,
                        cudaMemcpyDeviceToDevice, stream);

        // Update causal cache to last min(2, padded_real_frames) frames matching vae2_2.py!
        if (slot) {
            const int keep = std::min(2, in.T);
            if (keep < 2 && prev_t > 0) {
                // Concatenate [prev_last, x_0]
                slot->ensure(2 * frame_elems);
                if (prev_t >= 2) {
                    cudaMemcpyAsync(slot->ptr, slot->ptr + frame_elems, frame_bytes, cudaMemcpyDeviceToDevice, stream);
                }
                cudaMemcpyAsync(slot->ptr + frame_elems, in.ptr, frame_bytes, cudaMemcpyDeviceToDevice, stream);
                slot->T = 2;
            } else {
                slot->ensure(static_cast<size_t>(keep) * frame_elems);
                cudaMemcpyAsync(slot->ptr, in.ptr + static_cast<size_t>(in.T - keep) * frame_elems,
                                static_cast<size_t>(keep) * frame_bytes, cudaMemcpyDeviceToDevice, stream);
                slot->T = keep;
            }
            slot->H = in.H; slot->W = in.W; slot->C = in.C;
            slot->is_rep = false;
        }

        run_conv3d_raw(padded, cw, out, 1, py, px, stream);
    }

    void run_residual(
        const ManagedBuf& in,
        const std::string& prefix,
        ManagedBuf& out,
        std::unordered_map<std::string, FeatCacheSlot*>* cache_map,
        cudaStream_t stream) {
        ManagedBuf h1, h2;
        h1.resize(in.T, in.H, in.W, in.C);
        vae_launch_rms_norm_ndhwc(in.ptr, get_gamma(prefix + ".residual.0"), h1.ptr, in.T * in.H * in.W, in.C, true, stream);
        run_causal_conv3d(h1, prefix + ".residual.2", h2, cache_map, stream);

        h1.resize(h2.T, h2.H, h2.W, h2.C);
        vae_launch_rms_norm_ndhwc(h2.ptr, get_gamma(prefix + ".residual.3"), h1.ptr, h2.T * h2.H * h2.W, h2.C, true, stream);
        run_causal_conv3d(h1, prefix + ".residual.6", out, cache_map, stream);

        const std::string sc_key = prefix + ".shortcut";
        if (convs.find(sc_key) != convs.end()) {
            h2.resize(in.T, in.H, in.W, out.C);
            gemm_1x1(in.ptr, get_conv(sc_key), h2.ptr, in.T * in.H * in.W, stream);
            vae_launch_add_inplace_bf16(out.ptr, h2.ptr, out.numel(), stream);
        } else {
            vae_launch_add_inplace_bf16(out.ptr, in.ptr, out.numel(), stream);
        }
    }

    void run_middle_attention(ManagedBuf& x, const std::string& prefix, cudaStream_t stream) {
        const int T = x.T, H = x.H, W = x.W, C = x.C;
        const int HW = H * W;

        ManagedBuf norm_x;
        norm_x.resize(T, H, W, C);
        vae_launch_rms_norm_ndhwc(x.ptr, get_gamma(prefix + ".norm"), norm_x.ptr, T * HW, C, false, stream);

        const size_t qkv_need = static_cast<size_t>(T) * HW * 3 * C;
        if (qkv_need > attn_qkv_cap) {
            if (d_attn_qkv) cudaFree(d_attn_qkv);
            cuda_check(cudaMalloc(&d_attn_qkv, qkv_need * sizeof(__nv_bfloat16)), "d_attn_qkv");
            attn_qkv_cap = qkv_need;
        }
        const size_t score_need = static_cast<size_t>(HW) * HW;
        if (score_need > attn_scores_cap) {
            if (d_attn_scores) cudaFree(d_attn_scores);
            cuda_check(cudaMalloc(&d_attn_scores, score_need * sizeof(float)), "d_attn_scores");
            attn_scores_cap = score_need;
        }
        if (score_need > attn_scores_bf16_cap) {
            if (d_attn_scores_bf16) cudaFree(d_attn_scores_bf16);
            cuda_check(cudaMalloc(&d_attn_scores_bf16, score_need * sizeof(__nv_bfloat16)), "d_attn_scores_bf16");
            attn_scores_bf16_cap = score_need;
        }
        const size_t out_need = static_cast<size_t>(T) * HW * C;
        if (out_need > attn_out_cap) {
            if (d_attn_out) cudaFree(d_attn_out);
            cuda_check(cudaMalloc(&d_attn_out, out_need * sizeof(__nv_bfloat16)), "d_attn_out");
            attn_out_cap = out_need;
        }

        // to_qkv: [T*HW, C] -> [T*HW, 3*C]
        gemm_1x1(norm_x.ptr, get_conv(prefix + ".to_qkv"), d_attn_qkv, T * HW, stream);

        cublas_check(cublasSetStream(cublas, stream), "attn cublasSetStream");
        const float alpha = 1.0f, beta = 0.0f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(C));
        for (int t = 0; t < T; ++t) {
            const __nv_bfloat16* q_ptr = d_attn_qkv + static_cast<size_t>(t) * HW * 3 * C;
            const __nv_bfloat16* k_ptr = q_ptr + C;
            const __nv_bfloat16* v_ptr = q_ptr + 2 * C;
            __nv_bfloat16* o_ptr = d_attn_out + static_cast<size_t>(t) * HW * C;

            // S[HW, HW] (row-major FP32) = Q[HW, C] @ K[HW, C]^T
            cublas_check(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                HW, HW, C,
                &alpha,
                k_ptr, CUDA_R_16BF, 3 * C,
                q_ptr, CUDA_R_16BF, 3 * C,
                &beta,
                d_attn_scores, CUDA_R_32F, HW,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vae attn QK");

            vae_launch_attn_softmax_to_bf16(d_attn_scores, d_attn_scores_bf16, HW, HW, scale, stream);

            // O[HW, C] (row-major BF16) = S[HW, HW] @ V[HW, C]
            // Col-major: O^T[C, HW] = V^T[C, HW] (opN, ld=3*C) @ S^T[HW, HW] (opN, ld=HW)
            cublas_check(cublasGemmEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                C, HW, HW,
                &alpha,
                v_ptr, CUDA_R_16BF, 3 * C,
                d_attn_scores_bf16, CUDA_R_16BF, HW,
                &beta,
                o_ptr, CUDA_R_16BF, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vae attn SV");
        }

        // proj + residual
        gemm_1x1(d_attn_out, get_conv(prefix + ".proj"), norm_x.ptr, T * HW, stream);
        vae_launch_add_inplace_bf16(x.ptr, norm_x.ptr, x.numel(), stream);
    }

    // Run Encoder3d on a single temporal slice (T=1 for first frame or T=4 for steady frames).
    void run_encoder_slice(
        const ManagedBuf& slice_in,
        ManagedBuf& slice_out,
        std::unordered_map<std::string, FeatCacheSlot*>* cache_map,
        cudaStream_t stream) {
        // temperal_downsample = [False, True, True] for levels 0, 1, 2 (level 3 has no downsample).
        static constexpr bool kTempDown[4] = {false, true, true, false};
        static constexpr bool kDownFlag[4] = {true, true, true, false};
        static constexpr int kLevelOutC[4] = {160, 320, 640, 640};

        ManagedBuf cur, next;
        run_causal_conv3d(slice_in, "encoder.conv1", cur, cache_map, stream);

        for (int lvl = 0; lvl < 4; ++lvl) {
            const std::string grp = "encoder.downsamples." + std::to_string(lvl) + ".downsamples.";
            ManagedBuf level_in;
            level_in.resize(cur.T, cur.H, cur.W, cur.C);
            cudaMemcpyAsync(level_in.ptr, cur.ptr, static_cast<size_t>(cur.numel()) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);

            for (int rb = 0; rb < 2; ++rb) {
                run_residual(cur, grp + std::to_string(rb), next, cache_map, stream);
                std::swap(cur.ptr, next.ptr);
                std::swap(cur.cap, next.cap);
                cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;
            }

            if (kDownFlag[lvl]) {
                // Spatial ZeroPad2d((0,1,0,1)) + Conv2d(k=3, stride=2)
                ManagedBuf pad2d;
                pad2d.resize(cur.T, cur.H + 1, cur.W + 1, cur.C);
                vae_launch_pad_spatial_0101_ndhwc(cur.ptr, pad2d.ptr, cur.T, cur.H, cur.W, cur.C, stream);
                run_conv2d(pad2d, grp + "2.resample.1", next, 2, 0, stream);
                std::swap(cur.ptr, next.ptr);
                std::swap(cur.cap, next.cap);
                cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;

                if (kTempDown[lvl]) {
                    const std::string tc_name = grp + "2.time_conv";
                    FeatCacheSlot* slot = cache_map ? get_slot(*cache_map, tc_name) : nullptr;
                    const size_t frame_elems = static_cast<size_t>(cur.H) * cur.W * cur.C;
                    const size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);
                    if (slot == nullptr) {
                        // Non-cached path (single frame T=1): identity if T==1
                        if (cur.T > 1) {
                            run_conv3d_raw(cur, get_conv(tc_name), next, 2, 0, 0, stream);
                            std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap);
                            cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;
                        }
                    } else if (slot->T == 0) {
                        // First call (T=1): cache 1 frame, skip time_conv!
                        slot->ensure(frame_elems);
                        cudaMemcpyAsync(slot->ptr, cur.ptr, frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        slot->T = 1; slot->H = cur.H; slot->W = cur.W; slot->C = cur.C;
                    } else {
                        // Subsequent call: concat [last_cached(1), cur(T)] -> conv3d(kT=3, st=2, pad=0)
                        ManagedBuf cat;
                        cat.resize(1 + cur.T, cur.H, cur.W, cur.C);
                        cudaMemcpyAsync(cat.ptr, slot->ptr, frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        cudaMemcpyAsync(cat.ptr + frame_elems, cur.ptr, static_cast<size_t>(cur.T) * frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        // Update cache to last 1 frame of cur
                        cudaMemcpyAsync(slot->ptr, cur.ptr + static_cast<size_t>(cur.T - 1) * frame_elems, frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        run_conv3d_raw(cat, get_conv(tc_name), next, 2, 0, 0, stream);
                        std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap);
                        cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;
                    }
                }
            }

            // AvgDown3D shortcut + residual add!
            const int ft = kTempDown[lvl] ? 2 : 1;
            const int fs = kDownFlag[lvl] ? 2 : 1;
            vae_launch_avg_down3d_add_ndhwc(level_in.ptr, cur.ptr, level_in.T, level_in.H, level_in.W, level_in.C, kLevelOutC[lvl], ft, fs, stream);
        }

        // Middle: Residual 0 -> Attention 1 -> Residual 2
        run_residual(cur, "encoder.middle.0", next, cache_map, stream);
        std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap); cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;
        run_middle_attention(cur, "encoder.middle.1", stream);
        run_residual(cur, "encoder.middle.2", next, cache_map, stream);
        std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap); cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;

        // Head: RMS_norm + SiLU -> CausalConv3d(640 -> 96)
        next.resize(cur.T, cur.H, cur.W, cur.C);
        vae_launch_rms_norm_ndhwc(cur.ptr, get_gamma("encoder.head.0"), next.ptr, cur.T * cur.H * cur.W, cur.C, true, stream);
        run_causal_conv3d(next, "encoder.head.2", slice_out, cache_map, stream);
    }

    // Run LightVAE 64-ch Decoder3d on a single latent frame (T=1).
    void run_decoder_frame(
        const ManagedBuf& lat_frame,
        ManagedBuf& out_patch12,
        bool first_chunk,
        cudaStream_t stream) {
        // LightVAE 64-ch Decoder: dim=64, dim_mult=[1,2,4,4], temperal_upsample=[True, True, False]
        static constexpr bool kTempUp[4] = {true, true, false, false};
        static constexpr bool kUpFlag[4] = {true, true, true, false};

        ManagedBuf cur, next;
        run_causal_conv3d(lat_frame, "decoder.conv1", cur, &dec_cache, stream);

        run_residual(cur, "decoder.middle.0", next, &dec_cache, stream);
        std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap); cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;
        run_middle_attention(cur, "decoder.middle.1", stream);
        run_residual(cur, "decoder.middle.2", next, &dec_cache, stream);
        std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap); cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;

        for (int lvl = 0; lvl < 4; ++lvl) {
            const std::string grp = "decoder.upsamples." + std::to_string(lvl) + ".upsamples.";
            ManagedBuf level_in;
            if (kUpFlag[lvl]) {
                level_in.resize(cur.T, cur.H, cur.W, cur.C);
                cudaMemcpyAsync(level_in.ptr, cur.ptr, static_cast<size_t>(cur.numel()) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            }

            // 3 ResidualBlocks per upsample level (num_res_blocks + 1 = 3)
            for (int rb = 0; rb < 3; ++rb) {
                run_residual(cur, grp + std::to_string(rb), next, &dec_cache, stream);
                std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap);
                cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;
            }

            if (kUpFlag[lvl]) {
                if (kTempUp[lvl]) {
                    const std::string tc_name = grp + "3.time_conv";
                    FeatCacheSlot* slot = get_slot(dec_cache, tc_name);
                    if (slot->T == 0 && !slot->is_rep) {
                        // First latent frame: mark Rep sentinel, skip time_conv!
                        slot->is_rep = true;
                    } else {
                        const size_t frame_elems = static_cast<size_t>(cur.H) * cur.W * cur.C;
                        const size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);
                        const bool was_rep = slot->is_rep;
                        // Save new cache (2 frames)
                        ManagedBuf new_cache;
                        if (cur.T < 2) {
                            new_cache.resize(2, cur.H, cur.W, cur.C);
                            if (was_rep) {
                                cudaMemsetAsync(new_cache.ptr, 0, frame_bytes, stream);
                            } else {
                                cudaMemcpyAsync(new_cache.ptr, slot->ptr + static_cast<size_t>(slot->T - 1) * frame_elems,
                                                frame_bytes, cudaMemcpyDeviceToDevice, stream);
                            }
                            cudaMemcpyAsync(new_cache.ptr + frame_elems, cur.ptr, frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        } else {
                            new_cache.resize(2, cur.H, cur.W, cur.C);
                            cudaMemcpyAsync(new_cache.ptr, cur.ptr + static_cast<size_t>(cur.T - 2) * frame_elems,
                                            2 * frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        }

                        // Build padded input [2 + cur.T, H, W, C]
                        const int prev_t = was_rep ? 0 : slot->T;
                        const int pad_front = std::max(0, 2 - prev_t);
                        const int drop = std::max(0, prev_t - 2);
                        const int prev_used = std::max(0, prev_t - drop);
                        ManagedBuf padded;
                        padded.resize(pad_front + prev_used + cur.T, cur.H, cur.W, cur.C);
                        if (pad_front > 0) cudaMemsetAsync(padded.ptr, 0, static_cast<size_t>(pad_front) * frame_bytes, stream);
                        if (prev_used > 0) {
                            cudaMemcpyAsync(padded.ptr + static_cast<size_t>(pad_front) * frame_elems,
                                            slot->ptr + static_cast<size_t>(drop) * frame_elems,
                                            static_cast<size_t>(prev_used) * frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        }
                        cudaMemcpyAsync(padded.ptr + static_cast<size_t>(pad_front + prev_used) * frame_elems,
                                        cur.ptr, static_cast<size_t>(cur.T) * frame_bytes, cudaMemcpyDeviceToDevice, stream);

                        // Store updated cache
                        slot->ensure(2 * frame_elems);
                        cudaMemcpyAsync(slot->ptr, new_cache.ptr, 2 * frame_bytes, cudaMemcpyDeviceToDevice, stream);
                        slot->T = 2; slot->H = cur.H; slot->W = cur.W; slot->C = cur.C;
                        slot->is_rep = false;

                        // Conv3d(k=(3,1,1), C -> 2*C) + temporal_unpack -> [2*T, H, W, C]
                        run_conv3d_raw(padded, get_conv(tc_name), next, 1, 0, 0, stream);
                        cur.resize(next.T * 2, next.H, next.W, next.C / 2);
                        vae_launch_temporal_unpack_ndhwc(next.ptr, cur.ptr, next.T, next.H, next.W, next.C / 2, stream);
                    }
                }

                // Spatial 2x nearest upsample + Conv2d(k=3, pad=1)
                ManagedBuf up2d;
                up2d.resize(cur.T, cur.H * 2, cur.W * 2, cur.C);
                vae_launch_upsample_nearest2d_ndhwc(cur.ptr, up2d.ptr, cur.T, cur.H, cur.W, cur.C, stream);
                run_conv2d(up2d, grp + "3.resample.1", next, 1, 1, stream);
                std::swap(cur.ptr, next.ptr); std::swap(cur.cap, next.cap);
                cur.T = next.T; cur.H = next.H; cur.W = next.W; cur.C = next.C;

                // DupUp3D shortcut + residual add!
                const int ft = kTempUp[lvl] ? 2 : 1;
                vae_launch_dup_up3d_add_ndhwc(level_in.ptr, cur.ptr, level_in.T, level_in.H, level_in.W, level_in.C,
                                              cur.C, ft, 2, first_chunk, stream);
            }
        }

        // Head: RMS_norm + SiLU -> CausalConv3d(64 -> 12)
        next.resize(cur.T, cur.H, cur.W, cur.C);
        vae_launch_rms_norm_ndhwc(cur.ptr, get_gamma("decoder.head.0"), next.ptr, cur.T * cur.H * cur.W, cur.C, true, stream);
        run_causal_conv3d(next, "decoder.head.2", out_patch12, &dec_cache, stream);
    }
};

Wan22Vae::Wan22Vae() : impl_(new Impl()) {}
Wan22Vae::~Wan22Vae() { delete impl_; }

void Wan22Vae::load(const std::string& encoder_safetensors, const std::string& lightvae_decoder_safetensors) {
    impl_->load_safetensors_weights(encoder_safetensors, "");
    // LightVAE pruned decoder may have "ae.student." prefix or bare keys.
    SafetensorsFile probe;
    if (!probe.open(lightvae_decoder_safetensors)) {
        throw std::runtime_error("Cannot open LightVAE decoder: " + lightvae_decoder_safetensors);
    }
    const bool has_ae_prefix = probe.has("ae.student.decoder.conv1.weight");
    probe.close();
    impl_->load_safetensors_weights(lightvae_decoder_safetensors, has_ae_prefix ? "ae.student." : "");
}

void Wan22Vae::clear_encoder_cache() {
    for (auto& kv : impl_->enc_cache) kv.second->clear();
}

void Wan22Vae::clear_decoder_cache() {
    for (auto& kv : impl_->dec_cache) kv.second->clear();
}

void Wan22Vae::encode_u8_to_latent(
    const uint8_t* rgb_u8_dev,
    int T, int H, int W,
    bool first_chunk,
    bool use_cache,
    __nv_bfloat16* latent_fchw_out,
    cudaStream_t stream) {
    g_active_vae_pool = &impl_->buf_pool;
    if (!use_cache) clear_encoder_cache();
    ManagedBuf patched;
    patched.resize(T, H / 2, W / 2, 12);
    vae_launch_u8_to_patch2_ndhwc(rgb_u8_dev, patched.ptr, T, H, W, stream);

    const int iters = first_chunk ? (1 + (T - 1) / 4) : (T / 4);
    const size_t patch_frame_elems = static_cast<size_t>(H / 2) * (W / 2) * 12;
    ManagedBuf all_lat96;
    all_lat96.resize(iters, H / 16, W / 16, 96);
    const size_t lat_frame_elems = static_cast<size_t>(H / 16) * (W / 16) * 96;

    auto* cmap = use_cache ? &impl_->enc_cache : nullptr;
    for (int i = 0; i < iters; ++i) {
        const int t0 = first_chunk ? (i == 0 ? 0 : 1 + 4 * (i - 1)) : (4 * i);
        const int dt = (first_chunk && i == 0) ? 1 : 4;
        ManagedBuf slice_in, slice_out;
        slice_in.resize(dt, H / 2, W / 2, 12);
        cudaMemcpyAsync(slice_in.ptr, patched.ptr + static_cast<size_t>(t0) * patch_frame_elems,
                        static_cast<size_t>(dt) * patch_frame_elems * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
        impl_->run_encoder_slice(slice_in, slice_out, cmap, stream);
        cudaMemcpyAsync(all_lat96.ptr + static_cast<size_t>(i) * lat_frame_elems, slice_out.ptr,
                        lat_frame_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
    }

    // conv1 (1x1x1: 96 -> 96) + normalize first 48 channels -> [iters, 48, H/16, W/16]
    ManagedBuf conv1_out;
    conv1_out.resize(iters, H / 16, W / 16, 96);
    impl_->gemm_1x1(all_lat96.ptr, impl_->get_conv("conv1"), conv1_out.ptr, iters * (H / 16) * (W / 16), stream);
    vae_launch_latent_norm_ndhwc_to_fchw(conv1_out.ptr, impl_->d_mean_48, impl_->d_inv_std_48,
                                         latent_fchw_out, iters, H / 16, W / 16, stream);
    if (!use_cache) clear_encoder_cache();
}

int Wan22Vae::decode_latent_to_u8(
    const __nv_bfloat16* latent_fchw_dev,
    int T_lat, int lat_h, int lat_w,
    bool first_chunk,
    uint8_t* rgb_u8_out,
    int out_h, int out_w,
    cudaStream_t stream) {
    g_active_vae_pool = &impl_->buf_pool;
    ManagedBuf z_ndhwc, z_conv2;
    z_ndhwc.resize(T_lat, lat_h, lat_w, 48);
    vae_launch_latent_denorm_fchw_to_ndhwc(latent_fchw_dev, impl_->d_mean_48, impl_->d_std_48,
                                           z_ndhwc.ptr, T_lat, lat_h, lat_w, stream);
    z_conv2.resize(T_lat, lat_h, lat_w, 48);
    impl_->gemm_1x1(z_ndhwc.ptr, impl_->get_conv("conv2"), z_conv2.ptr, T_lat * lat_h * lat_w, stream);

    const size_t lat_frame_elems = static_cast<size_t>(lat_h) * lat_w * 48;
    const size_t rgb_frame_bytes = static_cast<size_t>(out_h) * out_w * 3;
    int total_frames = 0;

    for (int i = 0; i < T_lat; ++i) {
        ManagedBuf f_in, out_patch12;
        f_in.resize(1, lat_h, lat_w, 48);
        cudaMemcpyAsync(f_in.ptr, z_conv2.ptr + static_cast<size_t>(i) * lat_frame_elems,
                        lat_frame_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        impl_->run_decoder_frame(f_in, out_patch12, first_chunk && (i == 0), stream);
        vae_launch_unpatch2_ndhwc_to_u8(
            out_patch12.ptr,
            rgb_u8_out + static_cast<size_t>(total_frames) * rgb_frame_bytes,
            out_patch12.T, out_patch12.H, out_patch12.W, out_h, out_w, stream);
        total_frames += out_patch12.T;
    }
    return total_frames;
}

}  // namespace wearact
