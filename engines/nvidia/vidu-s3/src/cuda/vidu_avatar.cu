#include "models/vidu_avatar.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <array>
#include <map>
#include <tuple>
#include <stdexcept>

namespace vidu {
using h3::Backend;
using h3::DataType;
using BF16 = __nv_bfloat16;

namespace {
constexpr int threads = 256;
constexpr int backbone_group = 128;

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Vidu cuBLAS failure: " + std::to_string(status));
}

struct BlasHandle {
    cublasLtHandle_t value{};
    BlasHandle() { check_blas(cublasLtCreate(&value)); }
    ~BlasHandle() { cublasLtDestroy(value); }
};

struct MatmulPlan {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t weight{}, input{}, output{};
    cublasLtMatmulPreference_t preference{};
    ~MatmulPlan() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (output) cublasLtMatrixLayoutDestroy(output);
        if (input) cublasLtMatrixLayoutDestroy(input);
        if (weight) cublasLtMatrixLayoutDestroy(weight);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }
};

int blocks_for(int64_t count) { return (count + threads - 1) / threads; }

// swizzled_grouped_dot uses ldmatrix + mma.m8n8k16, which only beats the m16n8k32 path
// on Turing. Ampere and newer keep tiled_grouped_dot.
bool prefers_swizzled_dot() {
    static std::array<int, 16> cache{};
    int device = 0;
    check_cuda(cudaGetDevice(&device));
    if (device < 0 || device >= int(cache.size())) return false;
    if (cache[device] == 0) {
        int major = 0, minor = 0;
        check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        cache[device] = (major == 7 && minor >= 5) ? 1 : -1;
    }
    return cache[device] == 1;
}

__device__ __forceinline__ BF16 bf16_add(BF16 a, BF16 b) {
#if __CUDA_ARCH__ >= 800
    return __hadd(a, b);
#else
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
#endif
}

__global__ void unpack(const uint8_t* packed, const __half* scale, BF16* weight, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned pair = packed[index];
    const float factor = __half2float(scale[index / (backbone_group / 2)]);
    weight[2 * index] = __float2bfloat16_rn((int((pair & 15) ^ 8) - 8) * factor);
    weight[2 * index + 1] = __float2bfloat16_rn((int((pair >> 4) ^ 8) - 8) * factor);
}

__global__ void unpack_fp16(const uint8_t* packed, const __half* scale, __half* weight, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned pair = packed[index];
    const float factor = __half2float(scale[index / (backbone_group / 2)]);
    weight[2 * index] = __float2half_rn((int((pair & 15) ^ 8) - 8) * factor);
    weight[2 * index + 1] = __float2half_rn((int((pair >> 4) ^ 8) - 8) * factor);
}

template<int Group, bool SwiGLU>
__global__ void quantize(const BF16* input, int8_t* values, float* scales, int rows, int groups) {
    const int64_t group = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= int64_t(rows) * groups) return;
    const int lane = threadIdx.x % 32;
    const auto address = group * Group + lane;
    const auto row = group / groups;
    float lanes[Group / 32];
    float maximum = 0;
    #pragma unroll
    for (int part = 0; part < Group / 32; ++part) {
        const int64_t index = address + part * 32;
        if constexpr (SwiGLU) {
            const int width = groups * Group;
            const int64_t packed = index + row * width;
            const float gate = __bfloat162float(input[packed]);
            const float up = __bfloat162float(input[packed + width]);
            lanes[part] = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(gate, 1.f + expf(-gate)) * up));
        } else {
            lanes[part] = __bfloat162float(input[index]);
        }
        maximum = fmaxf(maximum, fabsf(lanes[part]));
    }
    for (int offset = 16; offset; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    const float scale = fmaxf(maximum, 1e-6f) * (1.f / 127.f);
    const auto segment = (group % groups) * rows + row;
    if (lane == 0) scales[segment] = scale;
    #pragma unroll
    for (int part = 0; part < Group / 32; ++part)
        values[segment * Group + lane + 32 * part] = max(-127, min(127, __float2int_rn(__fdiv_rn(lanes[part], scale))));
}

__device__ uint32_t load_int8x4(const int8_t* values, int row, int rows, int width, int offset) {
    return row < rows ? *reinterpret_cast<const uint32_t*>(values + int64_t(row) * width + offset) : 0;
}

template<int Group>
__global__ void pack_groups(const int8_t* weight, const float* scale, int8_t* packed, float* factors, int rows, int groups) {
    constexpr int vectors = Group / sizeof(uint4);
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= int64_t(rows) * groups * vectors) return;
    const auto segment = index / vectors;
    const auto row = segment % rows;
    const auto group = segment / rows;
    const auto source = row * groups + group;
    reinterpret_cast<uint4*>(packed)[index] = reinterpret_cast<const uint4*>(weight)[source * vectors + index % vectors];
    if (index % vectors == 0) factors[segment] = scale[source];
}

__device__ void int8_mma(int (&dot)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                        uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(dot[0]), "+r"(dot[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(dot[0]), "+r"(dot[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(dot[2]), "+r"(dot[3]) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(dot[2]), "+r"(dot[3]) : "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m8n8k16(int& d0, int& d1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_m8n8k16_zero(int& d0, int& d1, uint32_t a, uint32_t b) {
    int z = 0;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(z));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Turing W8A8 (128x128x64): BK=64 with XOR-swizzled SMEM (zero bank conflicts on both STS.128
// and ldmatrix.x4), register-double-buffered fragments, zero-init MMA, and BF16x2 vector stores.
// Bit-identical to tiled_grouped_dot; reaches 105-109 TOPS on RTX 2080 Ti (vs ~68 TOPS at BK=32).
template<int Group>
__global__ __launch_bounds__(256, 1)
void swizzled_grouped_dot(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                          const int8_t* __restrict__ weight, const float* __restrict__ weight_scale,
                          const BF16* __restrict__ bias, BF16* __restrict__ output,
                          int rows, int columns, int width) {
    constexpr int BM = 128, BN = 128, BK = 64, SUBS = Group / BK;

    __shared__ __align__(16) uint4 smem_a[2][BM][4];
    __shared__ __align__(16) uint4 smem_b[2][BN][4];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int lane_r = lane >> 2;
    const int lane_k = lane & 3;

    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int sw = (grid_m <= 17) ? grid_m : 8;
    const int panel_size = sw * grid_n;
    const int panel_id = linear / panel_size;
    const int in_panel = linear % panel_size;
    const int bm_rem = grid_m - panel_id * sw;
    const int cur_pm = bm_rem < sw ? bm_rem : sw;
    const int by = panel_id * sw + (in_panel % cur_pm);
    const int bx = in_panel / cur_pm;

    const int row_base = by * BM;
    const int col_base = bx * BN;
    const int groups = width / Group;
    const int total_steps = groups * SUBS;

    const int ld_r0 = tid >> 2;
    const int ld_r1 = ld_r0 + 64;
    const int ld_c = tid & 3;
    const int sw_c0 = ld_c ^ ((ld_r0 >> 1) & 3);
    const int sw_c1 = ld_c ^ ((ld_r1 >> 1) & 3);
    const bool va0 = (row_base + ld_r0) < rows;
    const bool va1 = (row_base + ld_r1) < rows;
    const bool vb0 = (col_base + ld_r0) < columns;
    const bool vb1 = (col_base + ld_r1) < columns;

    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int a_ld_row = warp_m * 32 + ld_mat * 8 + ld_row;
    const int b0_ld_row = warp_n * 64 + ld_mat * 8 + ld_row;
    const int b1_ld_row = warp_n * 64 + 32 + ld_mat * 8 + ld_row;
    const int a_xor = (a_ld_row >> 1) & 3;
    const int b0_xor = (b0_ld_row >> 1) & 3;
    const int b1_xor = (b1_ld_row >> 1) & 3;

    smem_a[0][ld_r0][sw_c0] = va0 ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_a[0][ld_r1][sw_c1] = va1 ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r1) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r0][sw_c0] = vb0 ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r1][sw_c1] = vb1 ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + ld_r1) * Group + ld_c * 16) : uint4{};
    if constexpr (SUBS == 1) {
        if (tid < BM) {
            const int r = row_base + tid;
            s_ascale[0][tid] = r < rows ? input_scale[r] : 0.f;
        } else {
            const int c = col_base + (tid - BM);
            s_bscale[0][tid - BM] = c < columns ? weight_scale[c] : 0.f;
        }
    }
    __syncthreads();

    float acc[4][8][2]{};
    int idot[4][8][2]{};

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int sub = (SUBS == 1) ? 0 : (step % SUBS);
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (SUBS == 1) ? 0 : ((step + 1) % SUBS);

        uint4 ra0{}, ra1{}, rb0{}, rb1{};
        float r_sc = 0.f;
        if (has_next) {
            const int ng = (SUBS == 1) ? (step + 1) : ((step + 1) / SUBS);
            const int nk = (SUBS == 1) ? 0 : (next_sub * BK);
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk + ld_c * 16;
            const int8_t* b_grp = weight + int64_t(ng) * columns * Group + nk + ld_c * 16;
            if (va0) ra0 = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r0) * Group);
            if (va1) ra1 = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r1) * Group);
            if (vb0) rb0 = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + ld_r0) * Group);
            if (vb1) rb1 = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + ld_r1) * Group);
            if (SUBS == 1 || next_sub == SUBS - 1) {
                if (tid < BM) {
                    const int r = row_base + tid;
                    r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f;
                } else {
                    const int c = col_base + (tid - BM);
                    r_sc = c < columns ? weight_scale[int64_t(ng) * columns + c] : 0.f;
                }
            }
        }

        uint32_t a[2][4], b[2][8];
        ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], &smem_a[cur][a_ld_row][0 ^ a_xor]);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem_b[cur][b0_ld_row][0 ^ b0_xor]);
        ldmatrix_x4(b[0][4], b[0][5], b[0][6], b[0][7], &smem_b[cur][b1_ld_row][0 ^ b1_xor]);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int fcur = ks & 1;
            const int fnxt = fcur ^ 1;
            if (ks < 3) {
                const int nk = ks + 1;
                ldmatrix_x4(a[fnxt][0], a[fnxt][1], a[fnxt][2], a[fnxt][3], &smem_a[cur][a_ld_row][nk ^ a_xor]);
                ldmatrix_x4(b[fnxt][0], b[fnxt][1], b[fnxt][2], b[fnxt][3], &smem_b[cur][b0_ld_row][nk ^ b0_xor]);
                ldmatrix_x4(b[fnxt][4], b[fnxt][5], b[fnxt][6], b[fnxt][7], &smem_b[cur][b1_ld_row][nk ^ b1_xor]);
            }
            const bool zero_init = (ks == 0 && sub == 0);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    if (zero_init) mma_m8n8k16_zero(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
                    else mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
                }
            }
        }

        if (SUBS == 1 || sub == SUBS - 1) {
            float a_sc[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a_sc[m] = s_ascale[cur][warp_m * 32 + m * 8 + lane_r];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col0 = warp_n * 64 + n * 8 + lane_k * 2;
                const float bs0 = s_bscale[cur][col0];
                const float bs1 = s_bscale[cur][col0 + 1];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][n][0] = fmaf(float(idot[m][n][0]), a_sc[m] * bs0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(float(idot[m][n][1]), a_sc[m] * bs1, acc[m][n][1]);
                }
            }
        }

        if (has_next) {
            smem_a[nxt][ld_r0][sw_c0] = ra0;
            smem_a[nxt][ld_r1][sw_c1] = ra1;
            smem_b[nxt][ld_r0][sw_c0] = rb0;
            smem_b[nxt][ld_r1][sw_c1] = rb1;
            if (SUBS == 1 || next_sub == SUBS - 1) {
                if (tid < BM) s_ascale[nxt][tid] = r_sc;
                else s_bscale[nxt][tid - BM] = r_sc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int r = row_base + warp_m * 32 + m * 8 + lane_r;
        if (r >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = col_base + warp_n * 64 + n * 8 + lane_k * 2;
            if (c0 + 1 < columns) {
                BF16 v0 = __float2bfloat16_rn(acc[m][n][0]);
                BF16 v1 = __float2bfloat16_rn(acc[m][n][1]);
                if (bias) { v0 = bf16_add(v0, bias[c0]); v1 = bf16_add(v1, bias[c0 + 1]); }
                __nv_bfloat162 pair(v0, v1);
                *reinterpret_cast<uint32_t*>(output + int64_t(r) * columns + c0) = *reinterpret_cast<uint32_t*>(&pair);
            } else if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
        }
    }
}

// Turing W8A8 (64x128x64, 2 blocks/SM): cuts M-tail waste and increases occupancy for medium M
// (e.g. backbone M=405, where 64x128 runs ~1.3x faster than 128x128).
template<int Group>
__global__ __launch_bounds__(256, 2)
void swizzled_grouped_dot_64x128(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                                 const int8_t* __restrict__ weight, const float* __restrict__ weight_scale,
                                 const BF16* __restrict__ bias, BF16* __restrict__ output,
                                 int rows, int columns, int width) {
    constexpr int BM = 64, BN = 128, BK = 64, SUBS = Group / BK;
    __shared__ __align__(16) uint4 smem_a[2][BM][4];
    __shared__ __align__(16) uint4 smem_b[2][BN][4];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int lane_r = lane >> 2, lane_k = lane & 3;

    const int grid_n = gridDim.x, grid_m = gridDim.y;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int sw = (grid_m <= 8) ? grid_m : 8;
    const int panel_size = sw * grid_n;
    const int panel_id = linear / panel_size, in_panel = linear % panel_size;
    const int bm_rem = grid_m - panel_id * sw;
    const int cur_pm = bm_rem < sw ? bm_rem : sw;
    const int by = panel_id * sw + (in_panel % cur_pm), bx = in_panel / cur_pm;

    const int row_base = by * BM, col_base = bx * BN;
    const int groups = width / Group, total_steps = groups * SUBS;

    const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 64, ld_c = tid & 3;
    const int sw_c0 = ld_c ^ ((ld_r0 >> 1) & 3), sw_c1 = ld_c ^ ((ld_r1 >> 1) & 3);
    const bool va0 = (row_base + ld_r0) < rows;
    const bool vb0 = (col_base + ld_r0) < columns, vb1 = (col_base + ld_r1) < columns;

    const int ld_mat = lane >> 3, ld_row = lane & 7;
    const int a_ld_row = warp_m * 32 + ld_mat * 8 + ld_row;
    const int b_ld_row = warp_n * 32 + ld_mat * 8 + ld_row;
    const int a_xor = (a_ld_row >> 1) & 3, b_xor = (b_ld_row >> 1) & 3;

    smem_a[0][ld_r0][sw_c0] = va0 ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r0][sw_c0] = vb0 ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r1][sw_c1] = vb1 ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + ld_r1) * Group + ld_c * 16) : uint4{};
    if constexpr (SUBS == 1) {
        if (tid < BM) { int r = row_base + tid; s_ascale[0][tid] = r < rows ? input_scale[r] : 0.f; }
        else if (tid < BM + BN) { int c = col_base + (tid - BM); s_bscale[0][tid - BM] = c < columns ? weight_scale[c] : 0.f; }
    }
    __syncthreads();

    float acc[4][4][2]{};
    int idot[4][4][2]{};

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sub = (SUBS == 1) ? 0 : (step % SUBS);
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (SUBS == 1) ? 0 : ((step + 1) % SUBS);

        uint4 ra0{}, rb0{}, rb1{};
        float r_sc = 0.f;
        if (has_next) {
            const int ng = (SUBS == 1) ? (step + 1) : ((step + 1) / SUBS);
            const int nk = (SUBS == 1) ? 0 : (next_sub * BK);
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk + ld_c * 16;
            const int8_t* b_grp = weight + int64_t(ng) * columns * Group + nk + ld_c * 16;
            if (va0) ra0 = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r0) * Group);
            if (vb0) rb0 = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + ld_r0) * Group);
            if (vb1) rb1 = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + ld_r1) * Group);
            if (SUBS == 1 || next_sub == SUBS - 1) {
                if (tid < BM) { int r = row_base + tid; r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f; }
                else if (tid < BM + BN) { int c = col_base + (tid - BM); r_sc = c < columns ? weight_scale[int64_t(ng) * columns + c] : 0.f; }
            }
        }

        uint32_t a[2][4], b[2][4];
        ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], &smem_a[cur][a_ld_row][0 ^ a_xor]);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem_b[cur][b_ld_row][0 ^ b_xor]);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int fcur = ks & 1, fnxt = fcur ^ 1;
            if (ks < 3) {
                const int nk = ks + 1;
                ldmatrix_x4(a[fnxt][0], a[fnxt][1], a[fnxt][2], a[fnxt][3], &smem_a[cur][a_ld_row][nk ^ a_xor]);
                ldmatrix_x4(b[fnxt][0], b[fnxt][1], b[fnxt][2], b[fnxt][3], &smem_b[cur][b_ld_row][nk ^ b_xor]);
            }
            const bool zero_init = (ks == 0 && sub == 0);
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    if (zero_init) mma_m8n8k16_zero(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
                    else mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
        }

        if (SUBS == 1 || sub == SUBS - 1) {
            float a_sc[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a_sc[m] = s_ascale[cur][warp_m * 32 + m * 8 + lane_r];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col0 = warp_n * 32 + n * 8 + lane_k * 2;
                const float bs0 = s_bscale[cur][col0], bs1 = s_bscale[cur][col0 + 1];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][n][0] = fmaf(float(idot[m][n][0]), a_sc[m] * bs0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(float(idot[m][n][1]), a_sc[m] * bs1, acc[m][n][1]);
                }
            }
        }

        if (has_next) {
            smem_a[nxt][ld_r0][sw_c0] = ra0;
            smem_b[nxt][ld_r0][sw_c0] = rb0;
            smem_b[nxt][ld_r1][sw_c1] = rb1;
            if (SUBS == 1 || next_sub == SUBS - 1) {
                if (tid < BM) s_ascale[nxt][tid] = r_sc;
                else if (tid < BM + BN) s_bscale[nxt][tid - BM] = r_sc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int r = row_base + warp_m * 32 + m * 8 + lane_r;
        if (r >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c0 = col_base + warp_n * 32 + n * 8 + lane_k * 2;
            if (c0 + 1 < columns) {
                BF16 v0 = __float2bfloat16_rn(acc[m][n][0]), v1 = __float2bfloat16_rn(acc[m][n][1]);
                if (bias) { v0 = bf16_add(v0, bias[c0]); v1 = bf16_add(v1, bias[c0 + 1]); }
                __nv_bfloat162 pair(v0, v1);
                *reinterpret_cast<uint32_t*>(output + int64_t(r) * columns + c0) = *reinterpret_cast<uint32_t*>(&pair);
            } else if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
        }
    }
}

// Turing W8A8 small-M (32x128x64): coalesced 16B weight streaming for audio/caption branches
// (M <= 64), reaching >500 GB/s (~1.65x faster than grouped_dot on RTX 2080 Ti).
template<int Group>
__global__ __launch_bounds__(256, 3)
void small_m_grouped_dot(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                         const int8_t* __restrict__ weight, const float* __restrict__ weight_scale,
                         const BF16* __restrict__ bias, BF16* __restrict__ output,
                         int rows, int columns, int width) {
    constexpr int BM = 32, BN = 128, BK = 64, SUBS = Group / BK;
    __shared__ __align__(16) uint4 smem_a[2][BM][4];
    __shared__ __align__(16) uint4 smem_b[2][BN][4];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lane_r = lane >> 2, lane_k = lane & 3;
    const int row_base = blockIdx.y * BM, col_base = blockIdx.x * BN;
    const int groups = width / Group, total_steps = groups * SUBS;

    const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 64, ld_c = tid & 3;
    const int sw_c0 = ld_c ^ ((ld_r0 >> 1) & 3), sw_c1 = ld_c ^ ((ld_r1 >> 1) & 3);
    const bool va = (ld_r0 < BM) && ((row_base + ld_r0) < rows);
    const bool vb0 = (col_base + ld_r0) < columns, vb1 = (col_base + ld_r1) < columns;

    const int ld_mat = lane >> 3, ld_row = lane & 7;
    const int a_ld_row = ld_mat * 8 + ld_row;
    const int b_ld_row = warp * 16 + (ld_mat & 1) * 8 + ld_row;
    const int a_xor = (a_ld_row >> 1) & 3, b_xor = (b_ld_row >> 1) & 3;

    if (ld_r0 < BM)
        smem_a[0][ld_r0][sw_c0] = va ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r0][sw_c0] = vb0 ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r1][sw_c1] = vb1 ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + ld_r1) * Group + ld_c * 16) : uint4{};
    if constexpr (SUBS == 1) {
        if (tid < BM) { int r = row_base + tid; s_ascale[0][tid] = r < rows ? input_scale[r] : 0.f; }
        else if (tid >= 128) { int c = col_base + (tid - 128); s_bscale[0][tid - 128] = c < columns ? weight_scale[c] : 0.f; }
    }
    __syncthreads();

    float acc[4][2][2]{};
    int idot[4][2][2]{};

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sub = (SUBS == 1) ? 0 : (step % SUBS);
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (SUBS == 1) ? 0 : ((step + 1) % SUBS);

        uint4 ra{}, rb0{}, rb1{};
        float r_sc = 0.f;
        if (has_next) {
            const int ng = (SUBS == 1) ? (step + 1) : ((step + 1) / SUBS);
            const int nk = (SUBS == 1) ? 0 : (next_sub * BK);
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk + ld_c * 16;
            const int8_t* b_grp = weight + int64_t(ng) * columns * Group + nk + ld_c * 16;
            if (va) ra = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r0) * Group);
            if (vb0) rb0 = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + ld_r0) * Group);
            if (vb1) rb1 = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + ld_r1) * Group);
            if (SUBS == 1 || next_sub == SUBS - 1) {
                if (tid < BM) { int r = row_base + tid; r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f; }
                else if (tid >= 128) { int c = col_base + (tid - 128); r_sc = c < columns ? weight_scale[int64_t(ng) * columns + c] : 0.f; }
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[4], b[2];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &smem_a[cur][a_ld_row][ks ^ a_xor]);
            ldmatrix_x2(b[0], b[1], &smem_b[cur][b_ld_row][ks ^ b_xor]);
            const bool zero_init = (ks == 0 && sub == 0);
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    if (zero_init) mma_m8n8k16_zero(idot[m][n][0], idot[m][n][1], a[m], b[n]);
                    else mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[m], b[n]);
        }

        if (SUBS == 1 || sub == SUBS - 1) {
            float a_sc[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a_sc[m] = s_ascale[cur][m * 8 + lane_r];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col0 = warp * 16 + n * 8 + lane_k * 2;
                const float bs0 = s_bscale[cur][col0], bs1 = s_bscale[cur][col0 + 1];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][n][0] = fmaf(float(idot[m][n][0]), a_sc[m] * bs0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(float(idot[m][n][1]), a_sc[m] * bs1, acc[m][n][1]);
                }
            }
        }

        if (has_next) {
            if (ld_r0 < BM) smem_a[nxt][ld_r0][sw_c0] = ra;
            smem_b[nxt][ld_r0][sw_c0] = rb0;
            smem_b[nxt][ld_r1][sw_c1] = rb1;
            if (SUBS == 1 || next_sub == SUBS - 1) {
                if (tid < BM) s_ascale[nxt][tid] = r_sc;
                else if (tid >= 128) s_bscale[nxt][tid - 128] = r_sc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int r = row_base + m * 8 + lane_r;
        if (r >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int c0 = col_base + warp * 16 + n * 8 + lane_k * 2;
            if (c0 + 1 < columns) {
                BF16 v0 = __float2bfloat16_rn(acc[m][n][0]), v1 = __float2bfloat16_rn(acc[m][n][1]);
                if (bias) { v0 = bf16_add(v0, bias[c0]); v1 = bf16_add(v1, bias[c0 + 1]); }
                __nv_bfloat162 pair(v0, v1);
                *reinterpret_cast<uint32_t*>(output + int64_t(r) * columns + c0) = *reinterpret_cast<uint32_t*>(&pair);
            } else if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
        }
    }
}

__device__ __forceinline__ uint32_t sext4x4(uint32_t nibs) {
    const uint32_t sign = nibs & 0x08080808u;
    return nibs | (((sign << 1) - (sign >> 3)) << 4);
}

__device__ __forceinline__ uint4 unpack_u2_to_s8x16(uint2 p) {
    const uint32_t lo0 = sext4x4(p.x & 0x0F0F0F0Fu);
    const uint32_t hi0 = sext4x4((p.x >> 4) & 0x0F0F0F0Fu);
    const uint32_t lo1 = sext4x4(p.y & 0x0F0F0F0Fu);
    const uint32_t hi1 = sext4x4((p.y >> 4) & 0x0F0F0F0Fu);
    return make_uint4(
        __byte_perm(lo0, hi0, 0x5140u),
        __byte_perm(lo0, hi0, 0x7362u),
        __byte_perm(lo1, hi1, 0x5140u),
        __byte_perm(lo1, hi1, 0x7362u));
}

// Turing W4A8 (128x128x64, G128): halves weight traffic vs 64x128 for large M (e.g. T5Gemma M>=512).
__global__ __launch_bounds__(256, 1)
void swizzled_w4a8_dot_128x128(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                               const uint8_t* __restrict__ weight, const __half* __restrict__ weight_scale,
                               const BF16* __restrict__ bias, BF16* __restrict__ output,
                               int rows, int columns, int width) {
    constexpr int Group = 128, BM = 128, BN = 128, BK = 64, SUBS = 2;
    __shared__ __align__(16) uint4 smem_a[2][BM][4];
    __shared__ __align__(16) uint4 smem_b[2][BN][4];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1;
    const int lane_r = lane >> 2, lane_k = lane & 3;

    const int grid_n = gridDim.x, grid_m = gridDim.y;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int sw = (grid_m <= 17) ? grid_m : 8;
    const int panel_size = sw * grid_n;
    const int panel_id = linear / panel_size, in_panel = linear % panel_size;
    const int bm_rem = grid_m - panel_id * sw;
    const int cur_pm = bm_rem < sw ? bm_rem : sw;
    const int by = panel_id * sw + (in_panel % cur_pm), bx = in_panel / cur_pm;

    const int row_base = by * BM, col_base = bx * BN;
    const int groups = width / Group, total_steps = groups * SUBS;
    const int64_t row_bytes = width >> 1;

    const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 64, ld_c = tid & 3;
    const int sw_c0 = ld_c ^ ((ld_r0 >> 1) & 3), sw_c1 = ld_c ^ ((ld_r1 >> 1) & 3);
    const bool va0 = (row_base + ld_r0) < rows, va1 = (row_base + ld_r1) < rows;
    const bool vb0 = (col_base + ld_r0) < columns, vb1 = (col_base + ld_r1) < columns;

    const int ld_mat = lane >> 3, ld_row = lane & 7;
    const int a_ld_row = warp_m * 32 + ld_mat * 8 + ld_row;
    const int b0_ld_row = warp_n * 64 + ld_mat * 8 + ld_row;
    const int b1_ld_row = warp_n * 64 + 32 + ld_mat * 8 + ld_row;
    const int a_xor = (a_ld_row >> 1) & 3, b0_xor = (b0_ld_row >> 1) & 3, b1_xor = (b1_ld_row >> 1) & 3;

    smem_a[0][ld_r0][sw_c0] = va0 ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_a[0][ld_r1][sw_c1] = va1 ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r1) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r0][sw_c0] = vb0 ? unpack_u2_to_s8x16(*reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r0) * row_bytes + ld_c * 8)) : uint4{};
    smem_b[0][ld_r1][sw_c1] = vb1 ? unpack_u2_to_s8x16(*reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r1) * row_bytes + ld_c * 8)) : uint4{};
    __syncthreads();

    float acc[4][8][2]{};
    int idot[4][8][2]{};

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sub = step & 1;
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (step + 1) & 1;

        uint4 ra0{}, ra1{};
        uint2 pb0{}, pb1{};
        float r_sc = 0.f;
        if (has_next) {
            const int ng = (step + 1) >> 1;
            const int nk = next_sub * BK;
            const int64_t k_byte_off = int64_t(ng) * 64 + next_sub * 32 + ld_c * 8;
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk + ld_c * 16;
            if (va0) ra0 = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r0) * Group);
            if (va1) ra1 = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r1) * Group);
            if (vb0) pb0 = *reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r0) * row_bytes + k_byte_off);
            if (vb1) pb1 = *reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r1) * row_bytes + k_byte_off);
            if (next_sub == 1) {
                if (tid < BM) { int r = row_base + tid; r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f; }
                else { int c = col_base + (tid - BM); r_sc = c < columns ? __half2float(weight_scale[int64_t(c) * groups + ng]) : 0.f; }
            }
        }

        uint32_t a[2][4], b[2][8];
        ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], &smem_a[cur][a_ld_row][0 ^ a_xor]);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem_b[cur][b0_ld_row][0 ^ b0_xor]);
        ldmatrix_x4(b[0][4], b[0][5], b[0][6], b[0][7], &smem_b[cur][b1_ld_row][0 ^ b1_xor]);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int fcur = ks & 1, fnxt = fcur ^ 1;
            if (ks < 3) {
                const int nk = ks + 1;
                ldmatrix_x4(a[fnxt][0], a[fnxt][1], a[fnxt][2], a[fnxt][3], &smem_a[cur][a_ld_row][nk ^ a_xor]);
                ldmatrix_x4(b[fnxt][0], b[fnxt][1], b[fnxt][2], b[fnxt][3], &smem_b[cur][b0_ld_row][nk ^ b0_xor]);
                ldmatrix_x4(b[fnxt][4], b[fnxt][5], b[fnxt][6], b[fnxt][7], &smem_b[cur][b1_ld_row][nk ^ b1_xor]);
            }
            const bool zero_init = (ks == 0 && sub == 0);
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 8; ++n)
                    if (zero_init) mma_m8n8k16_zero(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
                    else mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
        }

        if (sub == 1) {
            float a_sc[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a_sc[m] = s_ascale[cur][warp_m * 32 + m * 8 + lane_r];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col0 = warp_n * 64 + n * 8 + lane_k * 2;
                const float bs0 = s_bscale[cur][col0], bs1 = s_bscale[cur][col0 + 1];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][n][0] = fmaf(float(idot[m][n][0]), a_sc[m] * bs0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(float(idot[m][n][1]), a_sc[m] * bs1, acc[m][n][1]);
                }
            }
        }

        if (has_next) {
            smem_a[nxt][ld_r0][sw_c0] = ra0;
            smem_a[nxt][ld_r1][sw_c1] = ra1;
            smem_b[nxt][ld_r0][sw_c0] = vb0 ? unpack_u2_to_s8x16(pb0) : uint4{};
            smem_b[nxt][ld_r1][sw_c1] = vb1 ? unpack_u2_to_s8x16(pb1) : uint4{};
            if (next_sub == 1) {
                if (tid < BM) s_ascale[nxt][tid] = r_sc;
                else s_bscale[nxt][tid - BM] = r_sc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int r = row_base + warp_m * 32 + m * 8 + lane_r;
        if (r >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = col_base + warp_n * 64 + n * 8 + lane_k * 2;
            if (c0 + 1 < columns) {
                BF16 v0 = __float2bfloat16_rn(acc[m][n][0]), v1 = __float2bfloat16_rn(acc[m][n][1]);
                if (bias) { v0 = bf16_add(v0, bias[c0]); v1 = bf16_add(v1, bias[c0 + 1]); }
                __nv_bfloat162 pair(v0, v1);
                *reinterpret_cast<uint32_t*>(output + int64_t(r) * columns + c0) = *reinterpret_cast<uint32_t*>(&pair);
            } else if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
        }
    }
}

// Turing W4A8 (64x128x64, G128): consumes raw row-major packed INT4 [N, K/2] + FP16 scales [N, K/128]
// directly with zero extra weight VRAM and half the weight memory traffic of W8A8.
__global__ __launch_bounds__(256, 2)
void swizzled_w4a8_dot_64x128(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                              const uint8_t* __restrict__ weight, const __half* __restrict__ weight_scale,
                              const BF16* __restrict__ bias, BF16* __restrict__ output,
                              int rows, int columns, int width) {
    constexpr int Group = 128, BM = 64, BN = 128, BK = 64, SUBS = 2;
    __shared__ __align__(16) uint4 smem_a[2][BM][4];
    __shared__ __align__(16) uint4 smem_b[2][BN][4];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int lane_r = lane >> 2, lane_k = lane & 3;

    const int grid_n = gridDim.x, grid_m = gridDim.y;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int sw = (grid_m <= 8) ? grid_m : 8;
    const int panel_size = sw * grid_n;
    const int panel_id = linear / panel_size, in_panel = linear % panel_size;
    const int bm_rem = grid_m - panel_id * sw;
    const int cur_pm = bm_rem < sw ? bm_rem : sw;
    const int by = panel_id * sw + (in_panel % cur_pm), bx = in_panel / cur_pm;

    const int row_base = by * BM, col_base = bx * BN;
    const int groups = width / Group, total_steps = groups * SUBS;
    const int64_t row_bytes = width >> 1;

    const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 64, ld_c = tid & 3;
    const int sw_c0 = ld_c ^ ((ld_r0 >> 1) & 3), sw_c1 = ld_c ^ ((ld_r1 >> 1) & 3);
    const bool va0 = (row_base + ld_r0) < rows;
    const bool vb0 = (col_base + ld_r0) < columns, vb1 = (col_base + ld_r1) < columns;

    const int ld_mat = lane >> 3, ld_row = lane & 7;
    const int a_ld_row = warp_m * 32 + ld_mat * 8 + ld_row;
    const int b_ld_row = warp_n * 32 + ld_mat * 8 + ld_row;
    const int a_xor = (a_ld_row >> 1) & 3, b_xor = (b_ld_row >> 1) & 3;

    smem_a[0][ld_r0][sw_c0] = va0 ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r0][sw_c0] = vb0 ? unpack_u2_to_s8x16(*reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r0) * row_bytes + ld_c * 8)) : uint4{};
    smem_b[0][ld_r1][sw_c1] = vb1 ? unpack_u2_to_s8x16(*reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r1) * row_bytes + ld_c * 8)) : uint4{};
    __syncthreads();

    float acc[4][4][2]{};
    int idot[4][4][2]{};

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sub = step & 1;
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (step + 1) & 1;

        uint4 ra0{};
        uint2 pb0{}, pb1{};
        float r_sc = 0.f;
        if (has_next) {
            const int ng = (step + 1) >> 1;
            const int nk = next_sub * BK;
            const int64_t k_byte_off = int64_t(ng) * 64 + next_sub * 32 + ld_c * 8;
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk + ld_c * 16;
            if (va0) ra0 = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r0) * Group);
            if (vb0) pb0 = *reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r0) * row_bytes + k_byte_off);
            if (vb1) pb1 = *reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r1) * row_bytes + k_byte_off);
            if (next_sub == 1) {
                if (tid < BM) { int r = row_base + tid; r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f; }
                else if (tid < BM + BN) { int c = col_base + (tid - BM); r_sc = c < columns ? __half2float(weight_scale[int64_t(c) * groups + ng]) : 0.f; }
            }
        }

        uint32_t a[2][4], b[2][4];
        ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], &smem_a[cur][a_ld_row][0 ^ a_xor]);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem_b[cur][b_ld_row][0 ^ b_xor]);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int fcur = ks & 1, fnxt = fcur ^ 1;
            if (ks < 3) {
                const int nk = ks + 1;
                ldmatrix_x4(a[fnxt][0], a[fnxt][1], a[fnxt][2], a[fnxt][3], &smem_a[cur][a_ld_row][nk ^ a_xor]);
                ldmatrix_x4(b[fnxt][0], b[fnxt][1], b[fnxt][2], b[fnxt][3], &smem_b[cur][b_ld_row][nk ^ b_xor]);
            }
            const bool zero_init = (ks == 0 && sub == 0);
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    if (zero_init) mma_m8n8k16_zero(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
                    else mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[fcur][m], b[fcur][n]);
        }

        if (sub == 1) {
            float a_sc[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a_sc[m] = s_ascale[cur][warp_m * 32 + m * 8 + lane_r];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col0 = warp_n * 32 + n * 8 + lane_k * 2;
                const float bs0 = s_bscale[cur][col0], bs1 = s_bscale[cur][col0 + 1];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][n][0] = fmaf(float(idot[m][n][0]), a_sc[m] * bs0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(float(idot[m][n][1]), a_sc[m] * bs1, acc[m][n][1]);
                }
            }
        }

        if (has_next) {
            smem_a[nxt][ld_r0][sw_c0] = ra0;
            smem_b[nxt][ld_r0][sw_c0] = vb0 ? unpack_u2_to_s8x16(pb0) : uint4{};
            smem_b[nxt][ld_r1][sw_c1] = vb1 ? unpack_u2_to_s8x16(pb1) : uint4{};
            if (next_sub == 1) {
                if (tid < BM) s_ascale[nxt][tid] = r_sc;
                else if (tid < BM + BN) s_bscale[nxt][tid - BM] = r_sc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int r = row_base + warp_m * 32 + m * 8 + lane_r;
        if (r >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c0 = col_base + warp_n * 32 + n * 8 + lane_k * 2;
            if (c0 + 1 < columns) {
                BF16 v0 = __float2bfloat16_rn(acc[m][n][0]), v1 = __float2bfloat16_rn(acc[m][n][1]);
                if (bias) { v0 = bf16_add(v0, bias[c0]); v1 = bf16_add(v1, bias[c0 + 1]); }
                __nv_bfloat162 pair(v0, v1);
                *reinterpret_cast<uint32_t*>(output + int64_t(r) * columns + c0) = *reinterpret_cast<uint32_t*>(&pair);
            } else if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
        }
    }
}

// Turing W4A8 small-M (32x128x64, G128): streams raw packed INT4 weights at >500 GB/s effective
// for T5Gemma text encoder and Backbone caption/audio branches.
__global__ __launch_bounds__(256, 3)
void small_m_w4a8_dot(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                      const uint8_t* __restrict__ weight, const __half* __restrict__ weight_scale,
                      const BF16* __restrict__ bias, BF16* __restrict__ output,
                      int rows, int columns, int width) {
    constexpr int Group = 128, BM = 32, BN = 128, BK = 64, SUBS = 2;
    __shared__ __align__(16) uint4 smem_a[2][BM][4];
    __shared__ __align__(16) uint4 smem_b[2][BN][4];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lane_r = lane >> 2, lane_k = lane & 3;
    const int row_base = blockIdx.y * BM, col_base = blockIdx.x * BN;
    const int groups = width / Group, total_steps = groups * SUBS;
    const int64_t row_bytes = width >> 1;

    const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 64, ld_c = tid & 3;
    const int sw_c0 = ld_c ^ ((ld_r0 >> 1) & 3), sw_c1 = ld_c ^ ((ld_r1 >> 1) & 3);
    const bool va = (ld_r0 < BM) && ((row_base + ld_r0) < rows);
    const bool vb0 = (col_base + ld_r0) < columns, vb1 = (col_base + ld_r1) < columns;

    const int ld_mat = lane >> 3, ld_row = lane & 7;
    const int a_ld_row = ld_mat * 8 + ld_row;
    const int b_ld_row = warp * 16 + (ld_mat & 1) * 8 + ld_row;
    const int a_xor = (a_ld_row >> 1) & 3, b_xor = (b_ld_row >> 1) & 3;

    if (ld_r0 < BM)
        smem_a[0][ld_r0][sw_c0] = va ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + ld_r0) * Group + ld_c * 16) : uint4{};
    smem_b[0][ld_r0][sw_c0] = vb0 ? unpack_u2_to_s8x16(*reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r0) * row_bytes + ld_c * 8)) : uint4{};
    smem_b[0][ld_r1][sw_c1] = vb1 ? unpack_u2_to_s8x16(*reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r1) * row_bytes + ld_c * 8)) : uint4{};
    __syncthreads();

    float acc[4][2][2]{};
    int idot[4][2][2]{};

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int sub = step & 1;
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (step + 1) & 1;

        uint4 ra{};
        uint2 pb0{}, pb1{};
        float r_sc = 0.f;
        if (has_next) {
            const int ng = (step + 1) >> 1;
            const int nk = next_sub * BK;
            const int64_t k_byte_off = int64_t(ng) * 64 + next_sub * 32 + ld_c * 8;
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk + ld_c * 16;
            if (va) ra = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + ld_r0) * Group);
            if (vb0) pb0 = *reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r0) * row_bytes + k_byte_off);
            if (vb1) pb1 = *reinterpret_cast<const uint2*>(weight + int64_t(col_base + ld_r1) * row_bytes + k_byte_off);
            if (next_sub == 1) {
                if (tid < BM) { int r = row_base + tid; r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f; }
                else if (tid >= 128) { int c = col_base + (tid - 128); r_sc = c < columns ? __half2float(weight_scale[int64_t(c) * groups + ng]) : 0.f; }
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[4], b[2];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &smem_a[cur][a_ld_row][ks ^ a_xor]);
            ldmatrix_x2(b[0], b[1], &smem_b[cur][b_ld_row][ks ^ b_xor]);
            const bool zero_init = (ks == 0 && sub == 0);
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    if (zero_init) mma_m8n8k16_zero(idot[m][n][0], idot[m][n][1], a[m], b[n]);
                    else mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[m], b[n]);
        }

        if (sub == 1) {
            float a_sc[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) a_sc[m] = s_ascale[cur][m * 8 + lane_r];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col0 = warp * 16 + n * 8 + lane_k * 2;
                const float bs0 = s_bscale[cur][col0], bs1 = s_bscale[cur][col0 + 1];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][n][0] = fmaf(float(idot[m][n][0]), a_sc[m] * bs0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(float(idot[m][n][1]), a_sc[m] * bs1, acc[m][n][1]);
                }
            }
        }

        if (has_next) {
            if (ld_r0 < BM) smem_a[nxt][ld_r0][sw_c0] = ra;
            smem_b[nxt][ld_r0][sw_c0] = vb0 ? unpack_u2_to_s8x16(pb0) : uint4{};
            smem_b[nxt][ld_r1][sw_c1] = vb1 ? unpack_u2_to_s8x16(pb1) : uint4{};
            if (next_sub == 1) {
                if (tid < BM) s_ascale[nxt][tid] = r_sc;
                else if (tid >= 128) s_bscale[nxt][tid - 128] = r_sc;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int r = row_base + m * 8 + lane_r;
        if (r >= rows) continue;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int c0 = col_base + warp * 16 + n * 8 + lane_k * 2;
            if (c0 + 1 < columns) {
                BF16 v0 = __float2bfloat16_rn(acc[m][n][0]), v1 = __float2bfloat16_rn(acc[m][n][1]);
                if (bias) { v0 = bf16_add(v0, bias[c0]); v1 = bf16_add(v1, bias[c0 + 1]); }
                __nv_bfloat162 pair(v0, v1);
                *reinterpret_cast<uint32_t*>(output + int64_t(r) * columns + c0) = *reinterpret_cast<uint32_t*>(&pair);
            } else if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
        }
    }
}

// Fused RMSNorm + per-group INT8 quantization for width=4096 (Group=64 or 128).
// Eliminates the intermediate BF16 activation write/read between rms_kernel and quantize.
template<int Group, bool Fp32Scale>
__global__ void quantize_rms_w8_4096(const BF16* __restrict__ input, const void* __restrict__ rms_scale,
                                     int8_t* __restrict__ values, float* __restrict__ scales,
                                     int rows, int prefix) {
    constexpr int width = 4096;
    constexpr int groups = width / Group;
    constexpr int gpw = groups / 8;       // groups per warp (8 for G64, 4 for G128)
    constexpr int epw = Group / 32;       // elements per lane per group (2 for G64, 4 for G128)
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const BF16* row_ptr = input + int64_t(row) * width;
    float vals[16];
    float sum = 0.f;
    #pragma unroll
    for (int g = 0; g < gpw; ++g) {
        const int group = warp + g * 8;
        #pragma unroll
        for (int p = 0; p < epw; ++p) {
            const int c = group * Group + p * 32 + lane;
            const float v = __bfloat162float(row_ptr[c]);
            vals[g * epw + p] = v;
            sum += v * v;
        }
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    __shared__ float warp_sums[8];
    __shared__ float inv_rms;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? warp_sums[lane] : 0.f;
        for (int offset = 4; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) inv_rms = rsqrtf(total * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();
    const float inv = inv_rms;
    const int srow = (Fp32Scale && prefix && row >= prefix) ? 1 : 0;
    const float* fscale = Fp32Scale ? static_cast<const float*>(rms_scale) + srow * width : nullptr;
    const BF16* bscale = Fp32Scale ? nullptr : static_cast<const BF16*>(rms_scale);
    #pragma unroll
    for (int g = 0; g < gpw; ++g) {
        const int group = warp + g * 8;
        float lanes[epw];
        float maximum = 0.f;
        #pragma unroll
        for (int p = 0; p < epw; ++p) {
            const int c = group * Group + p * 32 + lane;
            float v = vals[g * epw + p] * inv;
            if constexpr (Fp32Scale) v *= fscale[c];
            else v *= __bfloat162float(bscale[c]);
            v = __bfloat162float(__float2bfloat16_rn(v));
            lanes[p] = v;
            maximum = fmaxf(maximum, fabsf(v));
        }
        for (int offset = 16; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        const float sc = fmaxf(maximum, 1e-6f) * (1.f / 127.f);
        const int64_t seg = int64_t(group) * rows + row;
        if (lane == 0) scales[seg] = sc;
        #pragma unroll
        for (int p = 0; p < epw; ++p)
            values[seg * Group + lane + 32 * p] = max(-127, min(127, __float2int_rn(__fdiv_rn(lanes[p], sc))));
    }
}

// Fused (residual + RMS(proj_out, scale1)) -> updated_out, followed by RMS(updated_out, scale2) + INT8 quantize.
template<int Group, bool Fp32Scale>
__global__ void quantize_rms_residual_w8_4096(const BF16* __restrict__ proj_out, const BF16* __restrict__ residual,
                                              const void* __restrict__ scale1, const void* __restrict__ scale2,
                                              BF16* __restrict__ updated_out,
                                              int8_t* __restrict__ values, float* __restrict__ scales,
                                              int rows, int prefix) {
    constexpr int width = 4096;
    constexpr int groups = width / Group;
    constexpr int gpw = groups / 8;
    constexpr int epw = Group / 32;
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const BF16* p_row = proj_out + int64_t(row) * width;
    const BF16* r_row = residual + int64_t(row) * width;
    BF16* u_row = updated_out + int64_t(row) * width;
    float vals[16];
    float sum1 = 0.f;
    #pragma unroll
    for (int g = 0; g < gpw; ++g) {
        const int group = warp + g * 8;
        #pragma unroll
        for (int p = 0; p < epw; ++p) {
            const int c = group * Group + p * 32 + lane;
            const float v = __bfloat162float(p_row[c]);
            vals[g * epw + p] = v;
            sum1 += v * v;
        }
    }
    for (int offset = 16; offset; offset >>= 1) sum1 += __shfl_xor_sync(0xffffffff, sum1, offset);
    __shared__ float warp_sums[8];
    __shared__ float inv_rms;
    if (lane == 0) warp_sums[warp] = sum1;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? warp_sums[lane] : 0.f;
        for (int offset = 4; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) inv_rms = rsqrtf(total * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();
    const float inv1 = inv_rms;
    const int srow = (Fp32Scale && prefix && row >= prefix) ? 1 : 0;
    const float* fs1 = Fp32Scale ? static_cast<const float*>(scale1) + srow * width : nullptr;
    const float* fs2 = Fp32Scale ? static_cast<const float*>(scale2) + srow * width : nullptr;
    const BF16* bs1 = Fp32Scale ? nullptr : static_cast<const BF16*>(scale1);
    const BF16* bs2 = Fp32Scale ? nullptr : static_cast<const BF16*>(scale2);
    float sum2 = 0.f;
    #pragma unroll
    for (int g = 0; g < gpw; ++g) {
        const int group = warp + g * 8;
        #pragma unroll
        for (int p = 0; p < epw; ++p) {
            const int c = group * Group + p * 32 + lane;
            float v = vals[g * epw + p] * inv1;
            if constexpr (Fp32Scale) v *= fs1[c];
            else v *= __bfloat162float(bs1[c]);
            const BF16 upd = bf16_add(r_row[c], __float2bfloat16_rn(v));
            u_row[c] = upd;
            const float uf = __bfloat162float(upd);
            vals[g * epw + p] = uf;
            sum2 += uf * uf;
        }
    }
    for (int offset = 16; offset; offset >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, offset);
    if (lane == 0) warp_sums[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? warp_sums[lane] : 0.f;
        for (int offset = 4; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) inv_rms = rsqrtf(total * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();
    const float inv2 = inv_rms;
    #pragma unroll
    for (int g = 0; g < gpw; ++g) {
        const int group = warp + g * 8;
        float lanes[epw];
        float maximum = 0.f;
        #pragma unroll
        for (int p = 0; p < epw; ++p) {
            const int c = group * Group + p * 32 + lane;
            float v = vals[g * epw + p] * inv2;
            if constexpr (Fp32Scale) v *= fs2[c];
            else v *= __bfloat162float(bs2[c]);
            v = __bfloat162float(__float2bfloat16_rn(v));
            lanes[p] = v;
            maximum = fmaxf(maximum, fabsf(v));
        }
        for (int offset = 16; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        const float sc = fmaxf(maximum, 1e-6f) * (1.f / 127.f);
        const int64_t seg = int64_t(group) * rows + row;
        if (lane == 0) scales[seg] = sc;
        #pragma unroll
        for (int p = 0; p < epw; ++p)
            values[seg * Group + lane + 32 * p] = max(-127, min(127, __float2int_rn(__fdiv_rn(lanes[p], sc))));
    }
}

template<int Group>
__global__ void grouped_dot(const int8_t* input, const float* input_scale, const int8_t* weight,
                            const float* weight_scale, const BF16* bias, BF16* output, int rows, int columns, int width) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first_row = (blockIdx.y * 2 + warp / 4) * 16;
    const int first_column = (blockIdx.x * 4 + warp % 4) * 8;
    if (first_row >= rows || first_column >= columns) return;
    const int fragment_row = first_row + lane / 4;
    const int fragment_column = first_column + lane / 4;
    const int column = first_column + lane % 4 * 2;
    const int groups = width / Group;
    float results[4]{};
    for (int group = 0; group < groups; ++group) {
        const auto* input_group = input + int64_t(group) * rows * Group;
        const auto* weight_group = weight + int64_t(group) * columns * Group;
        int dot[4]{};
        #pragma unroll
        for (int part = 0; part < Group / 32; ++part) {
            const int offset = part * 32 + lane % 4 * 4;
            int8_mma(dot,
                     load_int8x4(input_group, fragment_row, rows, Group, offset),
                     load_int8x4(input_group, fragment_row + 8, rows, Group, offset),
                     load_int8x4(input_group, fragment_row, rows, Group, offset + 16),
                     load_int8x4(input_group, fragment_row + 8, rows, Group, offset + 16),
                     load_int8x4(weight_group, fragment_column, columns, Group, offset),
                     load_int8x4(weight_group, fragment_column, columns, Group, offset + 16));
        }
        #pragma unroll
        for (int index = 0; index < 4; ++index) {
            const int row = fragment_row + 8 * (index / 2);
            const int col = column + index % 2;
            if (row < rows && col < columns) {
                const float scale = input_scale[int64_t(group) * rows + row] *
                                    weight_scale[int64_t(group) * columns + col];
                results[index] = fmaf(float(dot[index]), scale, results[index]);
            }
        }
    }
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        const int row = fragment_row + 8 * (index / 2);
        const int col = column + index % 2;
        if (row < rows && col < columns) {
            const auto rounded = __float2bfloat16_rn(results[index]);
            output[int64_t(row) * columns + col] = bias ? bf16_add(rounded, bias[col]) : rounded;
        }
    }
}

template<int Group, int RowTiles = 1>
__global__ void tiled_grouped_dot(const int8_t* input, const float* input_scale, const int8_t* weight,
                                 const float* weight_scale, const BF16* bias, BF16* output, int rows, int columns, int width) {
    constexpr int tile_rows = 64 * RowTiles, tile_columns = 64, packed_group = Group / 4, skew = packed_group + 4;
    constexpr int vectors_per_row = Group / sizeof(uint4);
    __shared__ __align__(16) uint32_t input_tile[tile_rows][skew], weight_tile[tile_columns][skew];
    __shared__ float activation_factors[tile_rows], weight_factors[tile_columns];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row_base = blockIdx.y * tile_rows, column_base = blockIdx.x * tile_columns;
    const int local_row = warp / 2 * 16 + lane / 4;
    const int warp_column = warp % 2 * 32;
    const int pack = lane % 4;
    const int groups = width / Group;
    float result[RowTiles][4][4]{};
    for (int group = 0; group < groups; ++group) {
        const auto* input_group = input + int64_t(group) * rows * Group;
        const auto* weight_group = weight + int64_t(group) * columns * Group;
        for (int at = threadIdx.x; at < tile_rows * vectors_per_row; at += threads) {
            const int row = at / vectors_per_row, col = at % vectors_per_row;
            const auto offset = col * sizeof(uint4);
            const uint4 activation = row_base + row < rows
                ? *reinterpret_cast<const uint4*>(input_group + int64_t(row_base + row) * Group + offset) : uint4{};
            *reinterpret_cast<uint4*>(input_tile[row] + 4 * col) = activation;
            if (row < tile_columns) {
                const uint4 parameter = column_base + row < columns
                    ? *reinterpret_cast<const uint4*>(weight_group + int64_t(column_base + row) * Group + offset)
                    : uint4{};
                *reinterpret_cast<uint4*>(weight_tile[row] + 4 * col) = parameter;
            }
        }
        if (threadIdx.x < tile_rows) {
            const int row = row_base + threadIdx.x;
            activation_factors[threadIdx.x] = row < rows ? input_scale[int64_t(group) * rows + row] : 0;
        }
        if (threadIdx.x < tile_columns) {
            const int col = column_base + threadIdx.x;
            weight_factors[threadIdx.x] = col < columns ? weight_scale[int64_t(group) * columns + col] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int tile = 0; tile < RowTiles; ++tile) {
            const int row_tile = local_row + tile * 64;
            int dot[4][4]{};
            #pragma unroll
            for (int part = 0; part < Group / 32; ++part) {
                const int at = part * 8 + pack;
                const uint32_t first = input_tile[row_tile][at], second = input_tile[row_tile + 8][at];
                const uint32_t third = input_tile[row_tile][at + 4], fourth = input_tile[row_tile + 8][at + 4];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const auto* weight_row = weight_tile[warp_column + sub * 8 + lane / 4];
                    int8_mma(dot[sub], first, second, third, fourth, weight_row[at], weight_row[at + 4]);
                }
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                #pragma unroll
                for (int cell = 0; cell < 4; ++cell) {
                    const int row = row_tile + 8 * (cell / 2);
                    const int col = warp_column + sub * 8 + pack * 2 + cell % 2;
                    result[tile][sub][cell] = fmaf(float(dot[sub][cell]), activation_factors[row] * weight_factors[col], result[tile][sub][cell]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int tile = 0; tile < RowTiles; ++tile) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            #pragma unroll
            for (int cell = 0; cell < 4; ++cell) {
                const int row = row_base + local_row + tile * 64 + 8 * (cell / 2);
                const int col = column_base + warp_column + sub * 8 + pack * 2 + cell % 2;
                if (row < rows && col < columns) {
                    const auto rounded = __float2bfloat16_rn(result[tile][sub][cell]);
                    output[int64_t(row) * columns + col] = bias ? bf16_add(rounded, bias[col]) : rounded;
                }
            }
        }
    }
}

__global__ void frame_pack(const float* input, float* output, int64_t count, int channels, int frames, int plane) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const auto frame = index / (plane * channels) % frames;
    const auto channel = index / plane % channels;
    const auto batch = index / (int64_t(plane) * channels * frames);
    output[index] = input[((batch * channels + channel) * frames + frame) * plane + index % plane];
}

__global__ void shuffle(const float* input, float* output, int64_t count, int channels, int frames, int height, int width) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const auto xpos = index % (2 * width), ypos = index / (2 * width) % (2 * height);
    const auto frame_channel = index / (4 * height * width);
    const auto frame = frame_channel % frames, channel = frame_channel / frames % channels;
    const auto batch = frame_channel / (channels * frames);
    const auto expanded = 4 * channel + 2 * (ypos % 2) + xpos % 2;
    output[index] = input[(((batch * frames + frame) * 4 * channels + expanded) * height + ypos / 2) * width + xpos / 2];
}

__global__ void bilinear_skip(const float* input, const float* skip, float* output, int64_t count, int height, int width) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float xpos = fmaxf(0.f, (index % (2 * width)) * 0.5f - 0.25f);
    const float ypos = fmaxf(0.f, (index / (2 * width) % (2 * height)) * 0.5f - 0.25f);
    const int left = int(xpos), top = int(ypos), right = min(left + 1, width - 1), bottom = min(top + 1, height - 1);
    const float horizontal = xpos - left, vertical = ypos - top;
    const auto* plane = skip + index / (4 * height * width) * height * width;
    const float upper = (1 - horizontal) * plane[top * width + left] + horizontal * plane[top * width + right];
    const float lower = (1 - horizontal) * plane[bottom * width + left] + horizontal * plane[bottom * width + right];
    output[index] = input[index] + ((1 - vertical) * upper + vertical * lower);
}
}

struct CachedBf16Plan : MatmulPlan {
    cublasLtMatmulHeuristicResult_t heuristic{};
};

constexpr size_t bf16_workspace_bytes = 4 * 1024 * 1024;

Tensor& bf16_workspace() {
    static thread_local Tensor ws({static_cast<int64_t>(bf16_workspace_bytes)}, DataType::UINT8, Backend::CUDA);
    return ws;
}

CachedBf16Plan& bf16_plan(cublasLtHandle_t handle, int rows, int columns, int width, const void* bias) {
    static thread_local std::map<std::tuple<int, int, int, bool>, std::unique_ptr<CachedBf16Plan>> plans;
    const auto key = std::make_tuple(rows, columns, width, bias != nullptr);
    if (const auto found = plans.find(key); found != plans.end()) return *found->second;
    auto plan = std::make_unique<CachedBf16Plan>();
    check_blas(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    if (bias) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    check_blas(cublasLtMatrixLayoutCreate(&plan->weight, CUDA_R_16BF, width, columns, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan->input, CUDA_R_16BF, width, rows, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan->output, CUDA_R_16BF, columns, rows, columns));
    check_blas(cublasLtMatmulPreferenceCreate(&plan->preference));
    check_blas(cublasLtMatmulPreferenceSetAttribute(plan->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &bf16_workspace_bytes, sizeof(bf16_workspace_bytes)));
    int found = 0;
    check_blas(cublasLtMatmulAlgoGetHeuristic(handle, plan->operation, plan->weight, plan->input, plan->output,
                                              plan->output, plan->preference, 1, &plan->heuristic, &found));
    if (found != 1) throw std::runtime_error("No cuBLASLt algorithm for Vidu BF16 projection");
    return *plans.emplace(key, std::move(plan)).first->second;
}

Tensor kernels::bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    int dev = 0, major = 0;
    check_cuda(cudaGetDevice(&dev));
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (major < 8) return backbone_aten::linear(input, weight, bias);
#endif
    const int rows = input.size(0), columns = weight.size(0), width = input.size(1);
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    static thread_local BlasHandle handle;
    auto& plan = bf16_plan(handle.value, rows, columns, width, bias.data());
    if (const void* pointer = bias.data()) {
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &pointer, sizeof(pointer)));
    }
    const float one = 1, zero = 0;
    check_blas(cublasLtMatmul(handle.value, plan.operation, &one, weight.data(), plan.weight, input.data(), plan.input,
        &zero, output.data(), plan.output, output.data(), plan.output, &plan.heuristic.algo,
        bf16_workspace().data(), bf16_workspace_bytes, nullptr));
    return output;
}

void unpack_int4(const void* packed, const void* scale, void* output, int64_t count, cudaStream_t stream) {
    unpack<<<blocks_for(count), threads, 0, stream>>>(static_cast<const uint8_t*>(packed),
        static_cast<const __half*>(scale), static_cast<BF16*>(output), count);
    check_cuda(cudaGetLastError());
}

void unpack_int4_fp16(const void* packed, const void* scale, void* output, int64_t count, cudaStream_t stream) {
    unpack_fp16<<<blocks_for(count), threads, 0, stream>>>(static_cast<const uint8_t*>(packed),
        static_cast<const __half*>(scale), static_cast<__half*>(output), count);
    check_cuda(cudaGetLastError());
}

void w4a8_linear_raw(const void* input_bf16, int rows, int width,
                     const void* weight_int4, const void* weight_scales_f16, const void* bias_bf16,
                     int columns, void* output_bf16, void* stream_ptr) {
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    const int groups = width / backbone_group;
    const int64_t segments = int64_t(rows) * groups;
    Tensor values({rows, width}, DataType::INT8, Backend::CUDA);
    Tensor scales({segments}, DataType::FP32, Backend::CUDA);
    quantize<backbone_group, false><<<(segments + 7) / 8, threads, 0, stream>>>(
        static_cast<const BF16*>(input_bf16),
        static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, groups);
    check_cuda(cudaGetLastError());
    int dev = 0;
    cudaGetDevice(&dev);
    if (rows >= 512) {
        swizzled_w4a8_dot_128x128<<<dim3((columns + 127) / 128, (rows + 127) / 128), threads, 0, stream>>>(
            static_cast<const int8_t*>(values.data()), static_cast<const float*>(scales.data()),
            static_cast<const uint8_t*>(weight_int4), static_cast<const __half*>(weight_scales_f16),
            static_cast<const BF16*>(bias_bf16), static_cast<BF16*>(output_bf16), rows, columns, width);
    } else if (rows < 64) {
        static std::array<bool, 16> small_w4_carveout{};
        if (dev >= 0 && dev < 16 && !small_w4_carveout[dev]) {
            cudaFuncSetAttribute(small_m_w4a8_dot, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            small_w4_carveout[dev] = true;
        }
        small_m_w4a8_dot<<<dim3((columns + 127) / 128, (rows + 31) / 32), threads, 0, stream>>>(
            static_cast<const int8_t*>(values.data()), static_cast<const float*>(scales.data()),
            static_cast<const uint8_t*>(weight_int4), static_cast<const __half*>(weight_scales_f16),
            static_cast<const BF16*>(bias_bf16), static_cast<BF16*>(output_bf16), rows, columns, width);
    } else {
        static std::array<bool, 16> med_w4_carveout{};
        if (dev >= 0 && dev < 16 && !med_w4_carveout[dev]) {
            cudaFuncSetAttribute(swizzled_w4a8_dot_64x128, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            med_w4_carveout[dev] = true;
        }
        swizzled_w4a8_dot_64x128<<<dim3((columns + 127) / 128, (rows + 63) / 64), threads, 0, stream>>>(
            static_cast<const int8_t*>(values.data()), static_cast<const float*>(scales.data()),
            static_cast<const uint8_t*>(weight_int4), static_cast<const __half*>(weight_scales_f16),
            static_cast<const BF16*>(bias_bf16), static_cast<BF16*>(output_bf16), rows, columns, width);
    }
    check_cuda(cudaGetLastError());
}

Tensor w4a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    static const bool disable_w4a8 = std::getenv("LOCAVATAR_SM75_NO_W4A8") != nullptr;
    if (!disable_w4a8 && prefers_swizzled_dot() &&
        weight.dtype() == DataType::UINT8 && scale.dtype() == DataType::FP16 &&
        input.dtype() == DataType::BF16 && input.size(1) % backbone_group == 0 &&
        weight.size(0) >= 128 && scale.size(1) == input.size(1) / backbone_group) {
        Tensor output({input.size(0), weight.size(0)}, DataType::BF16, Backend::CUDA);
        w4a8_linear_raw(input.data(), static_cast<int>(input.size(0)), static_cast<int>(input.size(1)),
                        weight.data(), scale.data(), bias.data(),
                        static_cast<int>(weight.size(0)), output.data(), nullptr);
        return output;
    }
#ifdef LOCRAFT_VIDU_USE_ATEN
    int dev = 0, major = 8;
    check_cuda(cudaGetDevice(&dev));
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    if (major < 8) return backbone_aten::linear(input, weight, bias, scale);
#endif
    Tensor unpacked({weight.size(0), input.size(1)}, DataType::BF16, Backend::CUDA);
    unpack_int4(weight.data(), scale.data(), unpacked.data(), weight.numel(), nullptr);
    return kernels::bf16_linear(input, unpacked, bias);
}

__global__ void unpack_w8_kernel(const int8_t* weight, const float* scales, BF16* output,
                                 int64_t count, int group_size) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __float2bfloat16_rn(weight[index] * scales[index / group_size]);
}

Tensor unpack_w8(const Tensor& weight, const Tensor& scale) {
    Tensor output(weight.shape(), DataType::BF16, Backend::CUDA);
    unpack_w8_kernel<<<blocks_for(weight.numel()), threads>>>(
        static_cast<const int8_t*>(weight.data()), static_cast<const float*>(scale.data()),
        static_cast<BF16*>(output.data()), weight.numel(), weight.size(1) / scale.size(1));
    check_cuda(cudaGetLastError());
    return output;
}

#if CUBLAS_VERSION >= 120800
namespace {
// cuBLASLt consumes one UE8M0 scale per 32 values along K. Its scale
// matrix is tiled in 128-row by 4-group blocks, independent of transposition.
template<DataType Source, bool SwiGLU = false>
__global__ void quantize_mxfp8(const void* source, const void* source_scales,
                               __nv_fp8_e4m3* values, uint8_t* scales,
                               int rows, int matrix_rows, int groups, int source_group) {
    const int segment = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int row = segment / groups, group = segment % groups;
    const int scale_rows = (matrix_rows + 127) / 128 * 128;
    if (row >= scale_rows) return;
    const int lane = threadIdx.x % 32;
    const int64_t index = int64_t(segment) * 32 + lane;
    float value = 0.f;
    if (row < rows) {
        if constexpr (Source == DataType::UINT8) {
            const auto pair = static_cast<const uint8_t*>(source)[index / 2];
            const int nibble = (pair >> (4 * (lane % 2))) & 15;
            value = (int(nibble ^ 8) - 8) * __half2float(static_cast<const __half*>(source_scales)[index / source_group]);
        } else if constexpr (Source == DataType::INT8) {
            value = static_cast<const int8_t*>(source)[index] * static_cast<const float*>(source_scales)[index / source_group];
        } else if constexpr (SwiGLU) {
            const int width = groups * 32;
            const auto* gate = static_cast<const BF16*>(source) + index + int64_t(row) * width;
            const float x = __bfloat162float(*gate);
            value = __bfloat162float(__float2bfloat16_rn(__fdividef(x, 1.f + __expf(-x)) * __bfloat162float(gate[width])));
        } else {
            value = __bfloat162float(static_cast<const BF16*>(source)[index]);
        }
    }
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    const auto bits = __float_as_uint(fmaxf(maximum * (1.f / 448.f), 0x1p-120f));
    const int exponent = min(max(int((bits >> 23) + ((bits & 0x7fffff) != 0)), 1), 254);
    if (lane == 0) {
        const int tile = row / 128 * (groups / 4) + group / 4;
        const int offset = (row % 32) * 16 + (row % 128 / 32) * 4 + group % 4;
        scales[tile * 512 + offset] = row < rows ? exponent : 0;
    }
    if (row < matrix_rows) {
        const float inv_scale = __uint_as_float(uint32_t(254 - exponent) << 23);
        values[index] = __nv_fp8_e4m3(value * inv_scale);
    }
}

template<DataType Source, bool SwiGLU = false>
std::pair<Tensor, Tensor> make_mxfp8(const Tensor& input, const Tensor& input_scale,
                                     int width, int source_group) {
    const int rows = input.size(0), matrix_rows = (rows + 15) / 16 * 16;
    const int scale_rows = (matrix_rows + 127) / 128 * 128;
    const int groups = width / 32;
    Tensor values({matrix_rows, width}, DataType::FP8_E4M3, Backend::CUDA);
    Tensor scales({int64_t(scale_rows) * groups}, DataType::UINT8, Backend::CUDA);
    quantize_mxfp8<Source, SwiGLU><<<blocks_for(int64_t(scale_rows) * width), threads>>>(
        input.data(), input_scale.data(), static_cast<__nv_fp8_e4m3*>(values.data()),
        static_cast<uint8_t*>(scales.data()), rows, matrix_rows, groups, source_group);
    check_cuda(cudaGetLastError());
    return {std::move(values), std::move(scales)};
}

struct MxMatmulPlan : MatmulPlan {
    cublasLtMatmulHeuristicResult_t heuristic{};
};

constexpr size_t mx_workspace_bytes = 32 * 1024 * 1024;

Tensor& mx_workspace() {
    static thread_local Tensor ws({static_cast<int64_t>(mx_workspace_bytes)}, DataType::UINT8, Backend::CUDA);
    return ws;
}

std::pair<void*, void*> mx_input_scratch(int64_t val_bytes, int64_t scale_bytes) {
    static thread_local Tensor vals, scs;
    static thread_local int64_t vcap = 0, scap = 0;
    if (val_bytes > vcap) {
        vals = Tensor({val_bytes}, DataType::UINT8, Backend::CUDA);
        vcap = val_bytes;
    }
    if (scale_bytes > scap) {
        scs = Tensor({scale_bytes}, DataType::UINT8, Backend::CUDA);
        scap = scale_bytes;
    }
    return {vals.data(), scs.data()};
}

MxMatmulPlan& mxfp8_plan(cublasLtHandle_t handle, int rows, int columns, int width, const void* bias,
                          const void* weight_ptr, const void* input_ptr, void* output_ptr,
                          const void* weight_scales, const void* input_scales) {
    static thread_local std::map<std::tuple<int, int, int, bool>, std::unique_ptr<MxMatmulPlan>> plans;
    const auto key = std::make_tuple(rows, columns, width, bias != nullptr);
    if (const auto found = plans.find(key); found != plans.end()) return *found->second;
    auto plan = std::make_unique<MxMatmulPlan>();
    check_blas(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    if (bias) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    check_blas(cublasLtMatrixLayoutCreate(&plan->weight, CUDA_R_8F_E4M3, width, columns, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan->input, CUDA_R_8F_E4M3, width, rows, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan->output, CUDA_R_16BF, columns, rows, columns));
    check_blas(cublasLtMatmulPreferenceCreate(&plan->preference));
    check_blas(cublasLtMatmulPreferenceSetAttribute(plan->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &mx_workspace_bytes, sizeof(mx_workspace_bytes)));
    constexpr int max_algos = 32;
    cublasLtMatmulHeuristicResult_t results[max_algos]{};
    int found = 0;
    check_blas(cublasLtMatmulAlgoGetHeuristic(handle, plan->operation, plan->weight, plan->input, plan->output,
                                           plan->output, plan->preference, max_algos, results, &found));
    if (found < 1) throw std::runtime_error("No cuBLASLt algorithm for Vidu MXFP8 projection");
    int best_idx = 0;
    if (found > 1) {
        cudaEvent_t ev0{}, ev1{};
        check_cuda(cudaEventCreate(&ev0));
        check_cuda(cudaEventCreate(&ev1));
        const float one = 1, zero = 0;
        void* ws_ptr = mx_workspace().data();
        float best_ms = 1e30f;
        for (int i = 0; i < found; ++i) {
            if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
            if (cublasLtMatmul(handle, plan->operation, &one, weight_ptr, plan->weight, input_ptr, plan->input,
                               &zero, output_ptr, plan->output, output_ptr, plan->output, &results[i].algo,
                               ws_ptr, mx_workspace_bytes, nullptr) != CUBLAS_STATUS_SUCCESS) continue;
            if (cublasLtMatmul(handle, plan->operation, &one, weight_ptr, plan->weight, input_ptr, plan->input,
                               &zero, output_ptr, plan->output, output_ptr, plan->output, &results[i].algo,
                               ws_ptr, mx_workspace_bytes, nullptr) != CUBLAS_STATUS_SUCCESS) continue;
            check_cuda(cudaEventRecord(ev0, nullptr));
            constexpr int reps = 5;
            bool ok = true;
            for (int r = 0; r < reps; ++r) {
                if (cublasLtMatmul(handle, plan->operation, &one, weight_ptr, plan->weight, input_ptr, plan->input,
                                   &zero, output_ptr, plan->output, output_ptr, plan->output, &results[i].algo,
                                   ws_ptr, mx_workspace_bytes, nullptr) != CUBLAS_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            check_cuda(cudaEventRecord(ev1, nullptr));
            check_cuda(cudaEventSynchronize(ev1));
            float ms = 1e30f;
            check_cuda(cudaEventElapsedTime(&ms, ev0, ev1));
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    plan->heuristic = results[best_idx];
    return *plans.emplace(key, std::move(plan)).first->second;
}
} // namespace
#endif

std::pair<Tensor, Tensor> pack_mxfp8(const Tensor& weight, const Tensor& scale) {
#if CUBLAS_VERSION >= 120800
    int device = 0, major = 0;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 10) throw std::runtime_error("Vidu MXFP8 projection requires NVIDIA Blackwell or newer");
    const bool int4 = weight.dtype() == DataType::UINT8;
    const int width = weight.size(1) * (int4 ? 2 : 1);
    if (width % 128 || weight.size(0) % 16) throw std::invalid_argument("Invalid Vidu MXFP8 projection dimensions");
    const int group = width / scale.size(1);
    return int4 ? make_mxfp8<DataType::UINT8>(weight, scale, width, group)
                : make_mxfp8<DataType::INT8>(weight, scale, width, group);
#else
    throw std::runtime_error("Vidu MXFP8 projection requires cuBLAS 12.8 or newer");
#endif
}

Tensor mxfp8_linear(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias, bool swiglu) {
#if CUBLAS_VERSION >= 120800
    const int width = weight.size(1), columns = weight.size(0);
    const int raw_rows = input.size(0);
    const int rows = (raw_rows + 15) / 16 * 16;
    const int scale_rows = (rows + 127) / 128 * 128;
    const int groups = width / 32;
    auto [val_ptr, sc_ptr] = mx_input_scratch(int64_t(rows) * width, int64_t(scale_rows) * groups);
    if (swiglu) {
        quantize_mxfp8<DataType::BF16, true><<<blocks_for(int64_t(scale_rows) * width), threads>>>(
            input.data(), nullptr, static_cast<__nv_fp8_e4m3*>(val_ptr), static_cast<uint8_t*>(sc_ptr),
            raw_rows, rows, groups, 0);
    } else {
        quantize_mxfp8<DataType::BF16, false><<<blocks_for(int64_t(scale_rows) * width), threads>>>(
            input.data(), nullptr, static_cast<__nv_fp8_e4m3*>(val_ptr), static_cast<uint8_t*>(sc_ptr),
            raw_rows, rows, groups, 0);
    }
    check_cuda(cudaGetLastError());
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    static thread_local BlasHandle handle;
    const void* weight_scales = scale.data();
    const void* input_scales = sc_ptr;
    auto& plan = mxfp8_plan(handle.value, rows, columns, width, bias.data(),
                            weight.data(), val_ptr, output.data(), weight_scales, input_scales);
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    if (const void* offset = bias.data()) {
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &offset, sizeof(offset)));
    }
    const float one = 1, zero = 0;
    check_blas(cublasLtMatmul(handle.value, plan.operation, &one, weight.data(), plan.weight, val_ptr, plan.input,
        &zero, output.data(), plan.output, output.data(), plan.output, &plan.heuristic.algo,
        mx_workspace().data(), mx_workspace_bytes, nullptr));
    return output.slice_first_dim(0, raw_rows);
#else
    throw std::runtime_error("Vidu MXFP8 projection requires cuBLAS 12.8 or newer");
#endif
}

#if CUBLAS_VERSION >= 120800
namespace {
template<bool Fp32Scale>
__global__ void quantize_rms_mxfp8_4096(const BF16* __restrict__ input, const void* __restrict__ rms_scale,
                                        __nv_fp8_e4m3* __restrict__ values, uint8_t* __restrict__ scales,
                                        int rows, int matrix_rows, int prefix) {
    // 1 block per row (up to scale_rows), 256 threads = 8 warps, width = 4096 = 128 groups of 32.
    constexpr int width = 4096;
    constexpr int groups = 128;
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int group = warp + i * 8;
            if (lane == 0) {
                const int tile = (row / 128) * (groups / 4) + (group / 4);
                const int offset = (row % 32) * 16 + ((row % 128) / 32) * 4 + (group % 4);
                scales[tile * 512 + offset] = 0;
            }
            if (row < matrix_rows) {
                values[int64_t(row) * width + group * 32 + lane] = __nv_fp8_e4m3(0.f);
            }
        }
        return;
    }
    const BF16* row_ptr = input + int64_t(row) * width;
    float vals[16];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = (warp + i * 8) * 32 + lane;
        const float v = __bfloat162float(row_ptr[c]);
        vals[i] = v;
        sum += v * v;
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    __shared__ float warp_sums[8];
    __shared__ float inv_rms;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? warp_sums[lane] : 0.f;
        for (int offset = 4; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) inv_rms = rsqrtf(total * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();
    const float inv = inv_rms;
    const int srow = (Fp32Scale && prefix && row >= prefix) ? 1 : 0;
    const float* fscale = Fp32Scale ? static_cast<const float*>(rms_scale) + srow * width : nullptr;
    const BF16* bscale = Fp32Scale ? nullptr : static_cast<const BF16*>(rms_scale);
    __nv_fp8_e4m3* out_row = values + int64_t(row) * width;
    const int tile_row_base = (row / 128) * (groups / 4);
    const int scale_row_off = (row % 32) * 16 + ((row % 128) / 32) * 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int group = warp + i * 8;
        const int c = group * 32 + lane;
        float v;
        if constexpr (Fp32Scale) {
            v = __bfloat162float(__float2bfloat16_rn(vals[i] * inv * fscale[c]));
        } else {
            v = __bfloat162float(__hmul(__float2bfloat16_rn(vals[i] * inv), bscale[c]));
        }
        float maximum = fabsf(v);
        for (int offset = 16; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        const auto bits = __float_as_uint(fmaxf(maximum * (1.f / 448.f), 0x1p-120f));
        const int exponent = min(max(int((bits >> 23) + ((bits & 0x7fffff) != 0)), 1), 254);
        if (lane == 0) {
            const int tile = tile_row_base + (group / 4);
            scales[tile * 512 + scale_row_off + (group % 4)] = exponent;
        }
        const float inv_scale = __uint_as_float(uint32_t(254 - exponent) << 23);
        out_row[c] = __nv_fp8_e4m3(v * inv_scale);
    }
}

template<bool Fp32Scale>
__global__ void quantize_rms_residual_mxfp8_4096(const BF16* __restrict__ proj_out, const BF16* __restrict__ residual,
                                                 const void* __restrict__ scale1, const void* __restrict__ scale2,
                                                 BF16* __restrict__ updated_out,
                                                 __nv_fp8_e4m3* __restrict__ values, uint8_t* __restrict__ scales,
                                                 int rows, int matrix_rows, int prefix) {
    constexpr int width = 4096;
    constexpr int groups = 128;
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int group = warp + i * 8;
            if (lane == 0) {
                const int tile = (row / 128) * (groups / 4) + (group / 4);
                const int offset = (row % 32) * 16 + ((row % 128) / 32) * 4 + (group % 4);
                scales[tile * 512 + offset] = 0;
            }
            if (row < matrix_rows) {
                values[int64_t(row) * width + group * 32 + lane] = __nv_fp8_e4m3(0.f);
            }
        }
        return;
    }
    const BF16* p_row = proj_out + int64_t(row) * width;
    const BF16* r_row = residual + int64_t(row) * width;
    BF16* u_row = updated_out + int64_t(row) * width;
    float vals[16];
    float sum1 = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = (warp + i * 8) * 32 + lane;
        const float v = __bfloat162float(p_row[c]);
        vals[i] = v;
        sum1 += v * v;
    }
    for (int offset = 16; offset; offset >>= 1) sum1 += __shfl_xor_sync(0xffffffff, sum1, offset);
    __shared__ float warp_sums[8];
    __shared__ float inv_rms;
    if (lane == 0) warp_sums[warp] = sum1;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? warp_sums[lane] : 0.f;
        for (int offset = 4; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) inv_rms = rsqrtf(total * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();
    const float inv1 = inv_rms;
    const int srow = (Fp32Scale && prefix && row >= prefix) ? 1 : 0;
    const float* fs1 = Fp32Scale ? static_cast<const float*>(scale1) + srow * width : nullptr;
    const float* fs2 = Fp32Scale ? static_cast<const float*>(scale2) + srow * width : nullptr;
    const BF16* bs1 = Fp32Scale ? nullptr : static_cast<const BF16*>(scale1);
    const BF16* bs2 = Fp32Scale ? nullptr : static_cast<const BF16*>(scale2);
    float sum2 = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = (warp + i * 8) * 32 + lane;
        BF16 scaled;
        if constexpr (Fp32Scale) {
            scaled = __float2bfloat16_rn(vals[i] * inv1 * fs1[c]);
        } else {
            scaled = __hmul(__float2bfloat16_rn(vals[i] * inv1), bs1[c]);
        }
        const BF16 upd = __hadd(r_row[c], scaled);
        u_row[c] = upd;
        const float uf = __bfloat162float(upd);
        vals[i] = uf;
        sum2 += uf * uf;
    }
    for (int offset = 16; offset; offset >>= 1) sum2 += __shfl_xor_sync(0xffffffff, sum2, offset);
    if (lane == 0) warp_sums[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? warp_sums[lane] : 0.f;
        for (int offset = 4; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) inv_rms = rsqrtf(total * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();
    const float inv2 = inv_rms;
    __nv_fp8_e4m3* out_row = values + int64_t(row) * width;
    const int tile_row_base = (row / 128) * (groups / 4);
    const int scale_row_off = (row % 32) * 16 + ((row % 128) / 32) * 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int group = warp + i * 8;
        const int c = group * 32 + lane;
        float v;
        if constexpr (Fp32Scale) {
            v = __bfloat162float(__float2bfloat16_rn(vals[i] * inv2 * fs2[c]));
        } else {
            v = __bfloat162float(__hmul(__float2bfloat16_rn(vals[i] * inv2), bs2[c]));
        }
        float maximum = fabsf(v);
        for (int offset = 16; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        const auto bits = __float_as_uint(fmaxf(maximum * (1.f / 448.f), 0x1p-120f));
        const int exponent = min(max(int((bits >> 23) + ((bits & 0x7fffff) != 0)), 1), 254);
        if (lane == 0) {
            const int tile = tile_row_base + (group / 4);
            scales[tile * 512 + scale_row_off + (group % 4)] = exponent;
        }
        const float inv_scale = __uint_as_float(uint32_t(254 - exponent) << 23);
        out_row[c] = __nv_fp8_e4m3(v * inv_scale);
    }
}
} // namespace
#endif

Tensor mxfp8_rms_linear(const Tensor& input, const Tensor& rms_scale, int prefix,
                        const Tensor& weight, const Tensor& scale, const Tensor& bias) {
#if CUBLAS_VERSION >= 120800
    const int width = weight.size(1), columns = weight.size(0);
    const int raw_rows = input.size(0);
    const int rows = (raw_rows + 15) / 16 * 16;
    const int scale_rows = (rows + 127) / 128 * 128;
    const int groups = width / 32;
    auto [val_ptr, sc_ptr] = mx_input_scratch(int64_t(rows) * width, int64_t(scale_rows) * groups);
    if (rms_scale.dtype() == DataType::FP32) {
        quantize_rms_mxfp8_4096<true><<<scale_rows, 256>>>(
            static_cast<const BF16*>(input.data()), rms_scale.data(),
            static_cast<__nv_fp8_e4m3*>(val_ptr), static_cast<uint8_t*>(sc_ptr),
            raw_rows, rows, prefix);
    } else {
        quantize_rms_mxfp8_4096<false><<<scale_rows, 256>>>(
            static_cast<const BF16*>(input.data()), rms_scale.data(),
            static_cast<__nv_fp8_e4m3*>(val_ptr), static_cast<uint8_t*>(sc_ptr),
            raw_rows, rows, 0);
    }
    check_cuda(cudaGetLastError());
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    static thread_local BlasHandle handle;
    const void* weight_scales = scale.data();
    const void* input_scales = sc_ptr;
    auto& plan = mxfp8_plan(handle.value, rows, columns, width, bias.data(),
                            weight.data(), val_ptr, output.data(), weight_scales, input_scales);
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    if (const void* offset = bias.data()) {
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &offset, sizeof(offset)));
    }
    const float one = 1, zero = 0;
    check_blas(cublasLtMatmul(handle.value, plan.operation, &one, weight.data(), plan.weight, val_ptr, plan.input,
        &zero, output.data(), plan.output, output.data(), plan.output, &plan.heuristic.algo,
        mx_workspace().data(), mx_workspace_bytes, nullptr));
    return output.slice_first_dim(0, raw_rows);
#else
    throw std::runtime_error("Vidu MXFP8 projection requires cuBLAS 12.8 or newer");
#endif
}

std::pair<Tensor, Tensor> mxfp8_rms_residual_linear(const Tensor& proj_out, const Tensor& residual,
                                                    const Tensor& scale1, const Tensor& scale2, int prefix,
                                                    const Tensor& weight, const Tensor& scale, const Tensor& bias) {
#if CUBLAS_VERSION >= 120800
    const int width = weight.size(1), columns = weight.size(0);
    const int raw_rows = proj_out.size(0);
    const int rows = (raw_rows + 15) / 16 * 16;
    const int scale_rows = (rows + 127) / 128 * 128;
    const int groups = width / 32;
    auto [val_ptr, sc_ptr] = mx_input_scratch(int64_t(rows) * width, int64_t(scale_rows) * groups);
    Tensor updated(proj_out.shape(), DataType::BF16, Backend::CUDA);
    if (scale1.dtype() == DataType::FP32) {
        quantize_rms_residual_mxfp8_4096<true><<<scale_rows, 256>>>(
            static_cast<const BF16*>(proj_out.data()), static_cast<const BF16*>(residual.data()),
            scale1.data(), scale2.data(), static_cast<BF16*>(updated.data()),
            static_cast<__nv_fp8_e4m3*>(val_ptr), static_cast<uint8_t*>(sc_ptr),
            raw_rows, rows, prefix);
    } else {
        quantize_rms_residual_mxfp8_4096<false><<<scale_rows, 256>>>(
            static_cast<const BF16*>(proj_out.data()), static_cast<const BF16*>(residual.data()),
            scale1.data(), scale2.data(), static_cast<BF16*>(updated.data()),
            static_cast<__nv_fp8_e4m3*>(val_ptr), static_cast<uint8_t*>(sc_ptr),
            raw_rows, rows, 0);
    }
    check_cuda(cudaGetLastError());
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    static thread_local BlasHandle handle;
    const void* weight_scales = scale.data();
    const void* input_scales = sc_ptr;
    auto& plan = mxfp8_plan(handle.value, rows, columns, width, bias.data(),
                            weight.data(), val_ptr, output.data(), weight_scales, input_scales);
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    if (const void* offset = bias.data()) {
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &offset, sizeof(offset)));
    }
    const float one = 1, zero = 0;
    check_blas(cublasLtMatmul(handle.value, plan.operation, &one, weight.data(), plan.weight, val_ptr, plan.input,
        &zero, output.data(), plan.output, output.data(), plan.output, &plan.heuristic.algo,
        mx_workspace().data(), mx_workspace_bytes, nullptr));
    return {std::move(updated), output.slice_first_dim(0, raw_rows)};
#else
    throw std::runtime_error("Vidu MXFP8 projection requires cuBLAS 12.8 or newer");
#endif
}

bool mxfp8_supported() {
#if CUBLAS_VERSION >= 120800
    int device = 0, major = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) return false;
    return major >= 10;
#else
    return false;
#endif
}

bool nvfp4_supported() {
    return mxfp8_supported();
}

namespace {
__device__ __forceinline__ uint8_t pack_e2m1_pair(float even, float odd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out = 0;
    asm("{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, %2, %1; cvt.u32.u8 %0, pair; }"
        : "=r"(out) : "f"(even), "f"(odd));
    return static_cast<uint8_t>(out);
#else
    auto encode_one = [](float v) -> uint8_t {
        const uint8_t sign = (signbit(v) ? 8u : 0u);
        const float m = fabsf(v);
        uint8_t code = 0;
        if (m > 5.0f) code = 7;
        else if (m >= 3.5f) code = 6;
        else if (m > 2.5f) code = 5;
        else if (m >= 1.75f) code = 4;
        else if (m > 1.25f) code = 3;
        else if (m >= 0.75f) code = 2;
        else if (m > 0.25f) code = 1;
        else code = 0;
        return static_cast<uint8_t>(sign | code);
    };
    return static_cast<uint8_t>(encode_one(even) | (encode_one(odd) << 4));
#endif
}

__device__ __forceinline__ float decode_e2m1_nibble(uint8_t code) {
    static constexpr float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float mag = lut[code & 7u];
    return (code & 8u) ? -mag : mag;
}

template<DataType Source, bool SwiGLU = false>
__device__ __forceinline__ float load_nvfp4_src(const void* source, const void* source_scales,
                                                int row, int col, int width, int source_group) {
    const int64_t index = int64_t(row) * width + col;
    if constexpr (Source == DataType::UINT8) {
        const auto pair = static_cast<const uint8_t*>(source)[index / 2];
        const int nibble = (pair >> (4 * (col & 1))) & 15;
        return (int(nibble ^ 8) - 8) * __half2float(static_cast<const __half*>(source_scales)[index / source_group]);
    } else if constexpr (Source == DataType::INT8) {
        return static_cast<const int8_t*>(source)[index] *
               static_cast<const float*>(source_scales)[index / source_group];
    } else if constexpr (SwiGLU) {
        const auto* gate = static_cast<const BF16*>(source) + index + int64_t(row) * width;
        const float x = __bfloat162float(*gate);
        return __bfloat162float(__float2bfloat16_rn(__fdividef(x, 1.f + __expf(-x)) * __bfloat162float(gate[width])));
    } else {
        return __bfloat162float(static_cast<const BF16*>(source)[index]);
    }
}

template<DataType Source, bool SwiGLU = false>
__global__ void nvfp4_absmax_kernel(const void* source, const void* source_scales,
                                    int rows, int width, int source_group, uint32_t* out_max_bits) {
    float local_max = 0.f;
    const int64_t total = int64_t(rows) * width;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / width);
        const int col = static_cast<int>(idx - int64_t(row) * width);
        local_max = fmaxf(local_max, fabsf(load_nvfp4_src<Source, SwiGLU>(source, source_scales, row, col, width, source_group)));
    }
    for (int offset = 16; offset; offset /= 2)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = 0.f;
        const int warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < warps; ++w) bmax = fmaxf(bmax, smem[w]);
        if (bmax > 0.f) atomicMax(out_max_bits, __float_as_uint(bmax));
    }
}

__global__ void nvfp4_finalize_global_scale(const uint32_t* max_bits, float* global_scale) {
    const float amax = __uint_as_float(*max_bits);
    *global_scale = fmaxf(amax / (6.0f * 448.0f), 1.0e-12f);
}

// 16 threads per 16-element NVFP4 block; scale matrix uses Blackwell SWIZZLE_32_4_4 layout.
template<DataType Source, bool SwiGLU = false>
__global__ void quantize_nvfp4_kernel(const void* source, const void* source_scales,
                                      const float* global_scale_ptr,
                                      uint8_t* values, __nv_fp8_e4m3* scales,
                                      int rows, int matrix_rows, int width,
                                      int blocks, int pad_blocks, int source_group) {
    const int seg = blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16;
    const int row = seg / pad_blocks;
    const int block = seg % pad_blocks;
    const int scale_rows = (matrix_rows + 127) / 128 * 128;
    if (row >= scale_rows) return;
    const int lane = threadIdx.x & 15;
    const int col = block * 16 + lane;
    const float gscale = *global_scale_ptr;
    float norm = 0.f;
    if (row < rows && col < width) {
        norm = load_nvfp4_src<Source, SwiGLU>(source, source_scales, row, col, width, source_group) / gscale;
    }
    float amax = fabsf(norm);
    for (int offset = 8; offset; offset /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    const float clamped = fminf(fmaxf(amax / 6.0f, 1.0e-6f), 448.0f);
    const __nv_fp8_e4m3 bscale_fp8 = (row < rows && block < blocks) ? __nv_fp8_e4m3(clamped) : __nv_fp8_e4m3(0.f);
    const float decoded = float(bscale_fp8);
    const float scaled = (decoded > 0.f) ? (norm / decoded) : 0.f;
    const float odd = __shfl_down_sync(0xffffffff, scaled, 1);
    if (lane == 0) {
        const int tile = (row / 128) * (pad_blocks / 4) + (block / 4);
        const int offset = (row % 32) * 16 + ((row % 128) / 32) * 4 + (block % 4);
        scales[tile * 512 + offset] = bscale_fp8;
    }
    if (row < matrix_rows && block < blocks && (lane & 1) == 0) {
        values[int64_t(row) * (width / 2) + block * 8 + (lane >> 1)] = pack_e2m1_pair(scaled, odd);
    }
}

__global__ void unpack_nvfp4_bf16_kernel(const uint8_t* values, const __nv_fp8_e4m3* scales,
                                         const float* global_scale_ptr, BF16* output,
                                         int rows, int width, int pad_blocks) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pairs = int64_t(rows) * (width / 2);
    if (idx >= pairs) return;
    const int row = static_cast<int>(idx / (width / 2));
    const int pair_col = static_cast<int>(idx - int64_t(row) * (width / 2));
    const int block = pair_col / 8;
    const int tile = (row / 128) * (pad_blocks / 4) + (block / 4);
    const int offset = (row % 32) * 16 + ((row % 128) / 32) * 4 + (block % 4);
    const float scale = float(scales[tile * 512 + offset]) * (*global_scale_ptr);
    const uint8_t packed = values[idx];
    const int64_t out_idx = int64_t(row) * width + pair_col * 2;
    output[out_idx] = __float2bfloat16_rn(decode_e2m1_nibble(packed & 15u) * scale);
    output[out_idx + 1] = __float2bfloat16_rn(decode_e2m1_nibble(packed >> 4) * scale);
}

template<DataType Source, bool SwiGLU = false>
std::tuple<Tensor, Tensor, Tensor> make_nvfp4(const Tensor& input, const Tensor& input_scale,
                                              int width, int source_group) {
    const int rows = static_cast<int>(input.size(0));
    const int matrix_rows = (rows + 15) / 16 * 16;
    const int scale_rows = (matrix_rows + 127) / 128 * 128;
    const int blocks = width / 16;
    const int pad_blocks = (blocks + 3) / 4 * 4;
    // Use 4 bytes for uint32_t atomicMax accumulator.
    Tensor max_buf({4}, DataType::UINT8, Backend::CUDA);
    check_cuda(cudaMemsetAsync(max_buf.data(), 0, 4, nullptr));
    Tensor global_scale({1}, DataType::FP32, Backend::CUDA);
    const int red_blocks = std::min<int>(1024, static_cast<int>((int64_t(rows) * width + threads - 1) / threads));
    if (red_blocks > 0) {
        nvfp4_absmax_kernel<Source, SwiGLU><<<red_blocks, threads>>>(
            input.data(), input_scale.data(), rows, width, source_group, static_cast<uint32_t*>(max_buf.data()));
    }
    nvfp4_finalize_global_scale<<<1, 1>>>(static_cast<const uint32_t*>(max_buf.data()),
                                          static_cast<float*>(global_scale.data()));
    Tensor values({matrix_rows, width / 2}, DataType::UINT8, Backend::CUDA);
    Tensor scales({int64_t(scale_rows) * pad_blocks}, DataType::FP8_E4M3, Backend::CUDA);
    const int64_t total_threads = int64_t(scale_rows) * pad_blocks * 16;
    quantize_nvfp4_kernel<Source, SwiGLU><<<blocks_for(total_threads), threads>>>(
        input.data(), input_scale.data(), static_cast<const float*>(global_scale.data()),
        static_cast<uint8_t*>(values.data()), static_cast<__nv_fp8_e4m3*>(scales.data()),
        rows, matrix_rows, width, blocks, pad_blocks, source_group);
    check_cuda(cudaGetLastError());
    return {std::move(values), std::move(scales), std::move(global_scale)};
}

#if CUBLAS_VERSION >= 120800
__global__ void nvfp4_mul_scalars(const float* a, const float* b, float* out) {
    *out = (*a) * (*b);
}

MxMatmulPlan& nvfp4_plan(cublasLtHandle_t handle, int rows, int columns, int width, const void* bias,
                         const void* weight_ptr, const void* input_ptr, void* output_ptr,
                         const void* weight_scales, const void* input_scales,
                         const float* alpha_dev, const float* beta_dev) {
    static thread_local std::map<std::tuple<int, int, int, bool>, std::unique_ptr<MxMatmulPlan>> plans;
    const auto key = std::make_tuple(rows, columns, width, bias != nullptr);
    if (const auto found = plans.find(key); found != plans.end()) return *found->second;
    auto plan = std::make_unique<MxMatmulPlan>();
    check_blas(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    const cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)));
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    if (bias) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        check_blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    check_blas(cublasLtMatrixLayoutCreate(&plan->weight, CUDA_R_4F_E2M1, width, columns, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan->input, CUDA_R_4F_E2M1, width, rows, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan->output, CUDA_R_16BF, columns, rows, columns));
    check_blas(cublasLtMatmulPreferenceCreate(&plan->preference));
    check_blas(cublasLtMatmulPreferenceSetAttribute(plan->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &mx_workspace_bytes, sizeof(mx_workspace_bytes)));
    constexpr int max_algos = 16;
    cublasLtMatmulHeuristicResult_t results[max_algos]{};
    int found = 0;
    check_blas(cublasLtMatmulAlgoGetHeuristic(handle, plan->operation, plan->weight, plan->input, plan->output,
                                              plan->output, plan->preference, max_algos, results, &found));
    if (found < 1) throw std::runtime_error("No cuBLASLt algorithm for Vidu NVFP4 projection");
    int best_idx = 0;
    for (int i = 0; i < found; ++i) {
        if (results[i].state == CUBLAS_STATUS_SUCCESS) { best_idx = i; break; }
    }
    plan->heuristic = results[best_idx];
    return *plans.emplace(key, std::move(plan)).first->second;
}
#endif
} // namespace

std::tuple<Tensor, Tensor, Tensor> pack_nvfp4(const Tensor& weight, const Tensor& scale) {
    const bool int4 = weight.dtype() == DataType::UINT8;
    if (!int4 && weight.dtype() != DataType::INT8)
        throw std::invalid_argument("NVFP4 weight packing expects UINT8 (INT4) or INT8 weights");
    const int width = static_cast<int>(weight.size(1) * (int4 ? 2 : 1));
    if (width % 64 || weight.size(0) % 16)
        throw std::invalid_argument("Invalid Vidu NVFP4 projection dimensions");
    const int group = width / static_cast<int>(scale.size(1));
    return int4 ? make_nvfp4<DataType::UINT8>(weight, scale, width, group)
                : make_nvfp4<DataType::INT8>(weight, scale, width, group);
}

Tensor nvfp4_unpack_bf16(const Tensor& weight, const Tensor& scale, const Tensor& global_scale) {
    if (weight.ndim() != 2 || weight.dtype() != DataType::UINT8 ||
        scale.dtype() != DataType::FP8_E4M3 || global_scale.dtype() != DataType::FP32)
        throw std::invalid_argument("Invalid NVFP4 unpack arguments");
    const int rows = static_cast<int>(weight.size(0));
    const int width = static_cast<int>(weight.size(1) * 2);
    const int pad_blocks = ((width / 16) + 3) / 4 * 4;
    Tensor output({rows, width}, DataType::BF16, Backend::CUDA);
    const int64_t pairs = int64_t(rows) * (width / 2);
    unpack_nvfp4_bf16_kernel<<<blocks_for(pairs), threads>>>(
        static_cast<const uint8_t*>(weight.data()),
        static_cast<const __nv_fp8_e4m3*>(scale.data()),
        static_cast<const float*>(global_scale.data()),
        static_cast<BF16*>(output.data()), rows, width, pad_blocks);
    check_cuda(cudaGetLastError());
    return output;
}

Tensor nvfp4_linear(const Tensor& input, const Tensor& weight, const Tensor& scale,
                    const Tensor& global_scale, const Tensor& bias, bool swiglu) {
#if CUBLAS_VERSION >= 120800
    if (!nvfp4_supported())
        throw std::runtime_error("Vidu NVFP4 projection requires NVIDIA Blackwell or newer");
    const int width = static_cast<int>(weight.size(1) * 2);
    const int columns = static_cast<int>(weight.size(0));
    const int raw_rows = static_cast<int>(input.size(0));
    const int rows = (raw_rows + 15) / 16 * 16;
    const int scale_rows = (rows + 127) / 128 * 128;
    const int blocks = width / 16;
    const int pad_blocks = (blocks + 3) / 4 * 4;
    auto [val_ptr, sc_ptr] = mx_input_scratch(int64_t(rows) * (width / 2), int64_t(scale_rows) * pad_blocks);
    static thread_local Tensor scratch_scalars;
    if (!scratch_scalars.data()) {
        scratch_scalars = Tensor({4}, DataType::FP32, Backend::CUDA); // [0]=max_bits, [1]=act_gscale, [2]=alpha, [3]=zero
        check_cuda(cudaMemsetAsync(scratch_scalars.data(), 0, 16, nullptr));
    }
    uint32_t* max_bits = static_cast<uint32_t*>(scratch_scalars.data());
    float* act_gscale = static_cast<float*>(scratch_scalars.data()) + 1;
    float* alpha_dev = static_cast<float*>(scratch_scalars.data()) + 2;
    const float* beta_dev = static_cast<const float*>(scratch_scalars.data()) + 3;
    check_cuda(cudaMemsetAsync(max_bits, 0, 4, nullptr));
    const int red_blocks = std::min<int>(1024, static_cast<int>((int64_t(raw_rows) * width + threads - 1) / threads));
    const int64_t total_threads = int64_t(scale_rows) * pad_blocks * 16;
    if (swiglu) {
        if (red_blocks > 0)
            nvfp4_absmax_kernel<DataType::BF16, true><<<red_blocks, threads>>>(input.data(), nullptr, raw_rows, width, 0, max_bits);
        nvfp4_finalize_global_scale<<<1, 1>>>(max_bits, act_gscale);
        quantize_nvfp4_kernel<DataType::BF16, true><<<blocks_for(total_threads), threads>>>(
            input.data(), nullptr, act_gscale, static_cast<uint8_t*>(val_ptr),
            static_cast<__nv_fp8_e4m3*>(sc_ptr), raw_rows, rows, width, blocks, pad_blocks, 0);
    } else {
        if (red_blocks > 0)
            nvfp4_absmax_kernel<DataType::BF16, false><<<red_blocks, threads>>>(input.data(), nullptr, raw_rows, width, 0, max_bits);
        nvfp4_finalize_global_scale<<<1, 1>>>(max_bits, act_gscale);
        quantize_nvfp4_kernel<DataType::BF16, false><<<blocks_for(total_threads), threads>>>(
            input.data(), nullptr, act_gscale, static_cast<uint8_t*>(val_ptr),
            static_cast<__nv_fp8_e4m3*>(sc_ptr), raw_rows, rows, width, blocks, pad_blocks, 0);
    }
    nvfp4_mul_scalars<<<1, 1>>>(act_gscale, static_cast<const float*>(global_scale.data()), alpha_dev);
    check_cuda(cudaGetLastError());
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    static thread_local BlasHandle handle;
    const void* weight_scales = scale.data();
    const void* input_scales = sc_ptr;
    auto& plan = nvfp4_plan(handle.value, rows, columns, width, bias.data(),
                            weight.data(), val_ptr, output.data(), weight_scales, input_scales,
                            alpha_dev, beta_dev);
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    if (const void* offset = bias.data()) {
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &offset, sizeof(offset)));
    }
    check_blas(cublasLtMatmul(handle.value, plan.operation, alpha_dev, weight.data(), plan.weight, val_ptr, plan.input,
        beta_dev, output.data(), plan.output, output.data(), plan.output, &plan.heuristic.algo,
        mx_workspace().data(), mx_workspace_bytes, nullptr));
    return output.slice_first_dim(0, raw_rows);
#else
    (void)input; (void)weight; (void)scale; (void)global_scale; (void)bias; (void)swiglu;
    throw std::runtime_error("Vidu NVFP4 projection requires cuBLAS 12.8 or newer");
#endif
}

void pack_int4_to_mxfp8_raw(const void* packed, const void* scale, void* out_fp8, void* out_scales,
                            int rows, int width, int source_group, void* stream) {
#if CUBLAS_VERSION >= 120800
    const int matrix_rows = (rows + 15) / 16 * 16;
    const int scale_rows = (matrix_rows + 127) / 128 * 128;
    const int groups = width / 32;
    quantize_mxfp8<DataType::UINT8, false><<<blocks_for(int64_t(scale_rows) * width), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        packed, scale, static_cast<__nv_fp8_e4m3*>(out_fp8), static_cast<uint8_t*>(out_scales),
        rows, matrix_rows, groups, source_group);
    check_cuda(cudaGetLastError());
#else
    throw std::runtime_error("Vidu MXFP8 projection requires cuBLAS 12.8 or newer");
#endif
}

void mxfp8_linear_raw(const void* input_bf16, int raw_rows, int width,
                      const void* weight_fp8, const void* weight_scales, int columns,
                      void* output_bf16, void* stream_ptr) {
#if CUBLAS_VERSION >= 120800
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    const int rows = (raw_rows + 15) / 16 * 16;
    const int scale_rows = (rows + 127) / 128 * 128;
    const int groups = width / 32;
    Tensor values({rows, width}, DataType::FP8_E4M3, Backend::CUDA);
    Tensor scales({int64_t(scale_rows) * groups}, DataType::UINT8, Backend::CUDA);
    quantize_mxfp8<DataType::BF16, false><<<blocks_for(int64_t(scale_rows) * width), threads, 0, stream>>>(
        input_bf16, nullptr, static_cast<__nv_fp8_e4m3*>(values.data()), static_cast<uint8_t*>(scales.data()),
        raw_rows, rows, groups, 0);
    check_cuda(cudaGetLastError());
    Tensor padded_out;
    void* out_ptr = output_bf16;
    if (rows != raw_rows) {
        padded_out = Tensor({rows, columns}, DataType::BF16, Backend::CUDA);
        out_ptr = padded_out.data();
    }
    static thread_local BlasHandle handle;
    const void* input_scales = scales.data();
    auto& plan = mxfp8_plan(handle.value, rows, columns, width, nullptr,
                            weight_fp8, values.data(), out_ptr, weight_scales, input_scales);
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weight_scales, sizeof(weight_scales)));
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &input_scales, sizeof(input_scales)));
    const float one = 1, zero = 0;
    check_blas(cublasLtMatmul(handle.value, plan.operation, &one, weight_fp8, plan.weight, values.data(), plan.input,
        &zero, out_ptr, plan.output, out_ptr, plan.output, &plan.heuristic.algo,
        mx_workspace().data(), mx_workspace_bytes, stream));
    if (rows != raw_rows) {
        check_cuda(cudaMemcpyAsync(output_bf16, out_ptr, size_t(raw_rows) * columns * sizeof(BF16),
                                   cudaMemcpyDeviceToDevice, stream));
    }
#else
    throw std::runtime_error("Vidu MXFP8 projection requires cuBLAS 12.8 or newer");
#endif
}

std::pair<Tensor, Tensor> pack_w8(const Tensor& weight, const Tensor& scale) {
    Tensor packed(weight.shape(), DataType::INT8, Backend::CUDA);
    Tensor factors(scale.shape(), DataType::FP32, Backend::CUDA);
    const int rows = weight.size(0), groups = scale.size(1);
    const auto* source = static_cast<const int8_t*>(weight.data());
    const auto* scales = static_cast<const float*>(scale.data());
    auto* destination = static_cast<int8_t*>(packed.data());
    auto* reordered = static_cast<float*>(factors.data());
    const auto blocks = blocks_for(weight.numel() / sizeof(uint4));
    if (weight.size(1) / groups == 64)
        pack_groups<64><<<blocks, threads>>>(source, scales, destination, reordered, rows, groups);
    else
        pack_groups<128><<<blocks, threads>>>(source, scales, destination, reordered, rows, groups);
    check_cuda(cudaGetLastError());
    return {std::move(packed), std::move(factors)};
}

namespace {
// Widens the backbone's G128 INT4 weights (two signed nibbles per byte, FP16 group scales) to
// INT8 in the group-major layout pack_w8 produces, so the Turing W8A8 kernels can consume them.
// Lossless: every INT4 value is exactly representable in INT8 and the scales are copied as FP32.
__global__ void pack_int4_groups(const uint8_t* __restrict__ source, const __half* __restrict__ scale,
                                 int8_t* __restrict__ packed, float* __restrict__ factors, int rows, int groups) {
    constexpr int half_group = backbone_group / 2;
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t row_bytes = int64_t(groups) * half_group;
    if (index >= int64_t(rows) * row_bytes) return;
    const int64_t row = index / row_bytes;
    const int64_t offset = index % row_bytes;
    const int group = int(offset / half_group);
    const int column = int(offset % half_group) * 2;
    const unsigned pair = source[index];
    int8_t* destination = packed + (int64_t(group) * rows + row) * backbone_group + column;
    destination[0] = int8_t(int((pair & 15) ^ 8) - 8);
    destination[1] = int8_t(int((pair >> 4) ^ 8) - 8);
    if (column == 0) factors[int64_t(group) * rows + row] = __half2float(scale[row * groups + group]);
}
}

std::pair<Tensor, Tensor> pack_int4_w8(const Tensor& weight, const Tensor& scale) {
    if (weight.dtype() != DataType::UINT8 || scale.dtype() != DataType::FP16 || weight.ndim() != 2 ||
        scale.ndim() != 2 || scale.size(0) != weight.size(0) || weight.size(1) * 2 != scale.size(1) * backbone_group)
        throw std::invalid_argument("Expected G128 INT4 weight with FP16 group scales");
    const int rows = weight.size(0), groups = scale.size(1);
    Tensor packed({weight.size(0), weight.size(1) * 2}, DataType::INT8, Backend::CUDA);
    Tensor factors(scale.shape(), DataType::FP32, Backend::CUDA);
    pack_int4_groups<<<blocks_for(weight.numel()), threads>>>(static_cast<const uint8_t*>(weight.data()),
        static_cast<const __half*>(scale.data()), static_cast<int8_t*>(packed.data()),
        static_cast<float*>(factors.data()), rows, groups);
    check_cuda(cudaGetLastError());
    return {std::move(packed), std::move(factors)};
}

template<int Group>
Tensor w8a8_gemm_dispatch(const int8_t* activation, const float* activation_scale,
                          const Tensor& weight, const Tensor& scale, const Tensor& bias,
                          int rows, int columns, int width) {
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    const auto* quantized_weight = static_cast<const int8_t*>(weight.data());
    const auto* weight_scale = static_cast<const float*>(scale.data());
    const auto* offset = static_cast<const BF16*>(bias.data());
    auto* destination = static_cast<BF16*>(output.data());
    if (prefers_swizzled_dot() && columns >= 128) {
        if (rows >= 512) {
            swizzled_grouped_dot<Group><<<dim3((columns + 127) / 128, (rows + 127) / 128), threads>>>(
                activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
        } else if (rows >= 64) {
            static std::array<bool, 16> carveout_set{};
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev >= 0 && dev < 16 && !carveout_set[dev]) {
                cudaFuncSetAttribute(swizzled_grouped_dot_64x128<Group>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                carveout_set[dev] = true;
            }
            swizzled_grouped_dot_64x128<Group><<<dim3((columns + 127) / 128, (rows + 63) / 64), threads>>>(
                activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
        } else {
            static std::array<bool, 16> small_carveout_set{};
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev >= 0 && dev < 16 && !small_carveout_set[dev]) {
                cudaFuncSetAttribute(small_m_grouped_dot<Group>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                small_carveout_set[dev] = true;
            }
            small_m_grouped_dot<Group><<<dim3((columns + 127) / 128, (rows + 31) / 32), threads>>>(
                activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
        }
        check_cuda(cudaGetLastError());
        return output;
    }
    const bool wide_tiles = (rows >= 512 && rows <= 576) || rows == 2880 || rows == 3840;
    if (wide_tiles && columns >= 128) {
        tiled_grouped_dot<Group, 3><<<dim3((columns + 63) / 64, (rows + 191) / 192), threads>>>(
            activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
    } else if (rows >= 512 && columns >= 128) {
        tiled_grouped_dot<Group, 2><<<dim3((columns + 63) / 64, (rows + 127) / 128), threads>>>(
            activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
    } else if (rows >= 128 && columns >= 128) {
        tiled_grouped_dot<Group><<<dim3((columns + 63) / 64, (rows + 63) / 64), threads>>>(
            activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
    } else {
        grouped_dot<Group><<<dim3((columns + 31) / 32, (rows + 31) / 32), threads>>>(
            activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
    }
    check_cuda(cudaGetLastError());
    return output;
}

template<int Group, bool SwiGLU = false>
Tensor w8a8_group(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    const int rows = input.size(0), columns = weight.size(0), width = weight.size(1);
    const int64_t segments = int64_t(rows) * (width / Group);
    Tensor values({rows, width}, DataType::INT8, Backend::CUDA);
    Tensor scales({segments}, DataType::FP32, Backend::CUDA);
    quantize<Group, SwiGLU><<<(segments + 7) / 8, threads>>>(static_cast<const BF16*>(input.data()),
        static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, width / Group);
    check_cuda(cudaGetLastError());
    return w8a8_gemm_dispatch<Group>(static_cast<const int8_t*>(values.data()),
                                     static_cast<const float*>(scales.data()),
                                     weight, scale, bias, rows, columns, width);
}

Tensor w8a8(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    return input.size(1) / scale.size(1) == 64 ? w8a8_group<64>(input, weight, scale, bias)
                                               : w8a8_group<128>(input, weight, scale, bias);
}

Tensor w8a8_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    // Group size from the projection itself: input is packed [gate | up], so its width is twice K.
    return (input.size(1) / 2) / scale.size(1) == 128 ? w8a8_group<128, true>(input, weight, scale, bias)
                                                     : w8a8_group<64, true>(input, weight, scale, bias);
}

template<int Group>
Tensor w8a8_rms_group(const Tensor& input, const Tensor& rms_scale, int prefix,
                      const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    const int rows = input.size(0), columns = weight.size(0), width = weight.size(1);
    const int64_t segments = int64_t(rows) * (width / Group);
    Tensor values({rows, width}, DataType::INT8, Backend::CUDA);
    Tensor scales({segments}, DataType::FP32, Backend::CUDA);
    if (rms_scale.dtype() == DataType::FP32) {
        quantize_rms_w8_4096<Group, true><<<rows, threads>>>(
            static_cast<const BF16*>(input.data()), rms_scale.data(),
            static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, prefix);
    } else {
        quantize_rms_w8_4096<Group, false><<<rows, threads>>>(
            static_cast<const BF16*>(input.data()), rms_scale.data(),
            static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, prefix);
    }
    check_cuda(cudaGetLastError());
    return w8a8_gemm_dispatch<Group>(static_cast<const int8_t*>(values.data()),
                                     static_cast<const float*>(scales.data()),
                                     weight, scale, bias, rows, columns, width);
}

Tensor w8a8_rms_linear(const Tensor& input, const Tensor& rms_scale, int prefix,
                       const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    return input.size(1) / scale.size(1) == 64
        ? w8a8_rms_group<64>(input, rms_scale, prefix, weight, scale, bias)
        : w8a8_rms_group<128>(input, rms_scale, prefix, weight, scale, bias);
}

template<int Group>
std::pair<Tensor, Tensor> w8a8_rms_residual_group(const Tensor& proj_out, const Tensor& residual,
                                                  const Tensor& scale1, const Tensor& scale2, int prefix,
                                                  const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    const int rows = proj_out.size(0), columns = weight.size(0), width = weight.size(1);
    const int64_t segments = int64_t(rows) * (width / Group);
    Tensor updated(proj_out.shape(), DataType::BF16, Backend::CUDA);
    Tensor values({rows, width}, DataType::INT8, Backend::CUDA);
    Tensor scales({segments}, DataType::FP32, Backend::CUDA);
    if (scale1.dtype() == DataType::FP32) {
        quantize_rms_residual_w8_4096<Group, true><<<rows, threads>>>(
            static_cast<const BF16*>(proj_out.data()), static_cast<const BF16*>(residual.data()),
            scale1.data(), scale2.data(), static_cast<BF16*>(updated.data()),
            static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, prefix);
    } else {
        quantize_rms_residual_w8_4096<Group, false><<<rows, threads>>>(
            static_cast<const BF16*>(proj_out.data()), static_cast<const BF16*>(residual.data()),
            scale1.data(), scale2.data(), static_cast<BF16*>(updated.data()),
            static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, prefix);
    }
    check_cuda(cudaGetLastError());
    auto out = w8a8_gemm_dispatch<Group>(static_cast<const int8_t*>(values.data()),
                                         static_cast<const float*>(scales.data()),
                                         weight, scale, bias, rows, columns, width);
    return {std::move(updated), std::move(out)};
}

std::pair<Tensor, Tensor> w8a8_rms_residual_linear(const Tensor& proj_out, const Tensor& residual,
                                                   const Tensor& scale1, const Tensor& scale2, int prefix,
                                                   const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    return proj_out.size(1) / scale.size(1) == 64
        ? w8a8_rms_residual_group<64>(proj_out, residual, scale1, scale2, prefix, weight, scale, bias)
        : w8a8_rms_residual_group<128>(proj_out, residual, scale1, scale2, prefix, weight, scale, bias);
}

Tensor frames_to_batch(const Tensor& input) {
    Tensor output({input.size(0) * input.size(2), input.size(1), input.size(3), input.size(4)}, DataType::FP32, Backend::CUDA);
    frame_pack<<<blocks_for(input.numel()), threads>>>(static_cast<const float*>(input.data()),
        static_cast<float*>(output.data()), input.numel(), input.size(1), input.size(2), input.size(3) * input.size(4));
    check_cuda(cudaGetLastError());
    return output;
}

Tensor spatial_shuffle_2x(const Tensor& input, int64_t batch, int64_t frames) {
    Tensor output({batch, input.size(1) / 4, frames, 2 * input.size(2), 2 * input.size(3)}, DataType::FP32, Backend::CUDA);
    shuffle<<<blocks_for(input.numel()), threads>>>(static_cast<const float*>(input.data()),
        static_cast<float*>(output.data()), output.numel(), output.size(1), frames, input.size(2), input.size(3));
    check_cuda(cudaGetLastError());
    return output;
}

Tensor add_bilinear_2x(const Tensor& input, const Tensor& skip) {
    Tensor output(input.shape(), DataType::FP32, Backend::CUDA);
    bilinear_skip<<<blocks_for(input.numel()), threads>>>(static_cast<const float*>(input.data()),
        static_cast<const float*>(skip.data()), static_cast<float*>(output.data()), output.numel(), skip.size(3), skip.size(4));
    check_cuda(cudaGetLastError());
    return output;
}

template <typename T>
__device__ __forceinline__ float vae_to_float(T v) {
    if constexpr (std::is_same_v<T, __half>) return __half2float(v);
    else return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T vae_from_float(float v) {
    if constexpr (std::is_same_v<T, __half>) return __float2half_rn(v);
    else return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ T vae_add(T a, T b) {
    if constexpr (std::is_same_v<T, __half>) return __hadd(a, b);
    else return bf16_add(a, b);
}

__global__ void vae_rms_norm_kernel(const BF16* __restrict__ input, const BF16* __restrict__ gamma,
                                    BF16* __restrict__ output, int outer, int channels, int spatial, bool apply_silu) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (s >= spatial || n >= outer) return;
    const int64_t base = int64_t(n) * channels * spatial + s;
    float sum = 0.f;
    for (int c = 0; c < channels; ++c) {
        const float v = __bfloat162float(input[base + int64_t(c) * spatial]);
        sum += v * v;
    }
    const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
    for (int c = 0; c < channels; ++c) {
        const int64_t idx = base + int64_t(c) * spatial;
        float v = __bfloat162float(input[idx]) * inv * __bfloat162float(gamma[c]);
        if (apply_silu) v = __fdiv_rn(v, 1.f + expf(-v));
        output[idx] = __float2bfloat16_rn(v);
    }
}

void vae_rms_norm_bf16(const void* input, const void* gamma, void* output,
                       int outer, int channels, int spatial, bool apply_silu, void* stream) {
    const dim3 grid((spatial + threads - 1) / threads, outer);
    vae_rms_norm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF16*>(input), static_cast<const BF16*>(gamma),
        static_cast<BF16*>(output), outer, channels, spatial, apply_silu);
    check_cuda(cudaGetLastError());
}

template <typename T>
__global__ void vae_rms_norm_cl_kernel(const T* __restrict__ input, const T* __restrict__ gamma,
                                       T* __restrict__ output, int64_t pixels, int channels, bool apply_silu) {
    // Channels-last [pixels, channels]; 1 warp per pixel, 8 warps per block.
    const int64_t p = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= pixels) return;
    const int lane = threadIdx.x & 31;
    const T* src = input + p * channels;
    T* dst = output + p * channels;
    if (channels <= 512) {
        float vals[16];
        float sum = 0.f;
        int n = 0;
        for (int c = lane; c < channels; c += 32, ++n) {
            const float v = vae_to_float(src[c]);
            vals[n] = v;
            sum += v * v;
        }
        for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
        const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
        n = 0;
        for (int c = lane; c < channels; c += 32, ++n) {
            float v = vals[n] * inv * vae_to_float(gamma[c]);
            if (apply_silu) v = __fdividef(v, 1.f + __expf(-v));
            dst[c] = vae_from_float<T>(v);
        }
        return;
    }
    float sum = 0.f;
    for (int c = lane; c < channels; c += 32) {
        const float v = vae_to_float(src[c]);
        sum += v * v;
    }
    for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
    for (int c = lane; c < channels; c += 32) {
        float v = vae_to_float(src[c]) * inv * vae_to_float(gamma[c]);
        if (apply_silu) v = __fdividef(v, 1.f + __expf(-v));
        dst[c] = vae_from_float<T>(v);
    }
}

void vae_rms_norm_f16_cl(const void* input, const void* gamma, void* output,
                         int64_t pixels, int channels, bool apply_silu, void* stream) {
    const int warps_per_block = threads / 32;
    const int64_t blocks = (pixels + warps_per_block - 1) / warps_per_block;
    vae_rms_norm_cl_kernel<__half><<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<const __half*>(gamma),
        static_cast<__half*>(output), pixels, channels, apply_silu);
    check_cuda(cudaGetLastError());
}

void vae_rms_norm_bf16_cl(const void* input, const void* gamma, void* output,
                          int64_t pixels, int channels, bool apply_silu, void* stream) {
    const int warps_per_block = threads / 32;
    const int64_t blocks = (pixels + warps_per_block - 1) / warps_per_block;
    vae_rms_norm_cl_kernel<BF16><<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF16*>(input), static_cast<const BF16*>(gamma),
        static_cast<BF16*>(output), pixels, channels, apply_silu);
    check_cuda(cudaGetLastError());
}

template <typename T>
__global__ void vae_temporal_unpack_cl_kernel(const T* __restrict__ input, T* __restrict__ output,
                                              int frames, int plane, int depth) {
    const int64_t total = int64_t(frames) * 2 * plane * depth;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % depth;
    const int64_t rem = idx / depth;
    const int p = rem % plane;
    const int64_t f2 = rem / plane;
    const int tr = f2 & 1;
    const int f = f2 >> 1;
    output[idx] = input[(int64_t(f) * plane + p) * (2 * depth) + tr * depth + d];
}

void vae_temporal_unpack_f16_cl(const void* input, void* output, int frames, int height, int width,
                                int depth, void* stream) {
    const int plane = height * width;
    const int64_t total = int64_t(frames) * 2 * plane * depth;
    vae_temporal_unpack_cl_kernel<__half><<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<__half*>(output), frames, plane, depth);
    check_cuda(cudaGetLastError());
}

void vae_temporal_unpack_bf16_cl(const void* input, void* output, int frames, int height, int width,
                                 int depth, void* stream) {
    const int plane = height * width;
    const int64_t total = int64_t(frames) * 2 * plane * depth;
    vae_temporal_unpack_cl_kernel<BF16><<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF16*>(input), static_cast<BF16*>(output), frames, plane, depth);
    check_cuda(cudaGetLastError());
}

template <typename T>
__global__ void vae_add_upsample_shortcut_cl_kernel(const T* __restrict__ input, T* __restrict__ dst,
                                                    int in_c, int out_c, int out_frames, int skip_frames,
                                                    int temporal, int in_h, int in_w, int repeat_factor) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    const int64_t total = int64_t(out_frames) * out_h * out_w * out_c;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = idx % out_c;
    const int64_t p = idx / out_c;
    const int ox = p % out_w;
    const int64_t p2 = p / out_w;
    const int oy = p2 % out_h;
    const int ot = p2 / out_h;
    const int tf = ot + skip_frames;
    const int it = tf / temporal;
    const int tr = tf % temporal;
    const int iy = oy >> 1, hy = oy & 1;
    const int ix = ox >> 1, wx = ox & 1;
    const int c_rep = ((d * temporal + tr) * 2 + hy) * 2 + wx;
    const int ic = c_rep / repeat_factor;
    const int64_t src_idx = ((int64_t(it) * in_h + iy) * in_w + ix) * in_c + ic;
    dst[idx] = vae_add(dst[idx], input[src_idx]);
}

void vae_add_upsample_shortcut_f16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                      int out_frames, int skip_frames, int temporal,
                                      int in_h, int in_w, void* stream) {
    const int repeat_factor = (out_channels * temporal * 4) / in_channels;
    const int64_t total = int64_t(out_frames) * (in_h * 2) * (in_w * 2) * out_channels;
    vae_add_upsample_shortcut_cl_kernel<__half><<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<__half*>(dst),
        in_channels, out_channels, out_frames, skip_frames, temporal, in_h, in_w, repeat_factor);
    check_cuda(cudaGetLastError());
}

void vae_add_upsample_shortcut_bf16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                       int in_frames, int out_frames, int skip_frames, int temporal,
                                       int in_h, int in_w, void* stream) {
    (void)in_frames;
    const int repeat_factor = (out_channels * temporal * 4) / in_channels;
    const int64_t total = int64_t(out_frames) * (in_h * 2) * (in_w * 2) * out_channels;
    vae_add_upsample_shortcut_cl_kernel<BF16><<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF16*>(input), static_cast<BF16*>(dst),
        in_channels, out_channels, out_frames, skip_frames, temporal, in_h, in_w, repeat_factor);
    check_cuda(cudaGetLastError());
}

template <typename T>
__global__ void vae_decode_finalize_cl_kernel(const T* __restrict__ input, float* __restrict__ output,
                                              int frames, int in_h, int in_w) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    const int64_t plane_out = int64_t(out_h) * out_w;
    const int64_t total_px = int64_t(frames) * plane_out;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_px) return;
    const int f = idx / plane_out;
    const int64_t p = idx % plane_out;
    const int oy = p / out_w, ox = p % out_w;
    const int iy = oy >> 1, hy = oy & 1;
    const int ix = ox >> 1, wx = ox & 1;
    const T* src = input + ((int64_t(f) * in_h + iy) * in_w + ix) * 12;
    float* dst_frame = output + int64_t(f) * 3 * plane_out + p;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = vae_to_float(src[c * 4 + wx * 2 + hy]);
        dst_frame[c * plane_out] = fminf(1.f, fmaxf(-1.f, v));
    }
}

void vae_decode_finalize_f16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w,
                                             void* stream) {
    const int64_t total_px = int64_t(frames) * (in_h * 2) * (in_w * 2);
    vae_decode_finalize_cl_kernel<__half><<<blocks_for(total_px), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), output, frames, in_h, in_w);
    check_cuda(cudaGetLastError());
}

void vae_decode_finalize_bf16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w,
                                              void* stream) {
    const int64_t total_px = int64_t(frames) * (in_h * 2) * (in_w * 2);
    vae_decode_finalize_cl_kernel<BF16><<<blocks_for(total_px), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF16*>(input), output, frames, in_h, in_w);
    check_cuda(cudaGetLastError());
}

__global__ void pixel_shuffle_2x_prelu_nhwc_kernel(const __half* __restrict__ input, const __half* __restrict__ slope,
                                                   __half* __restrict__ output, int batch, int out_c,
                                                   int in_h, int in_w, int slope_count) {
    // input is NHWC [batch, in_h, in_w, out_c * 4]
    // output is NHWC [batch, in_h * 2, in_w * 2, out_c]
    const int64_t total = int64_t(batch) * in_h * 2 * in_w * 2 * out_c;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = idx % out_c;
    const int64_t p = idx / out_c;
    const int ow = p % (in_w * 2);
    const int64_t p2 = p / (in_w * 2);
    const int oh = p2 % (in_h * 2);
    const int b = p2 / (in_h * 2);
    const int ih = oh >> 1, iw = ow >> 1;
    const int phase = ((oh & 1) << 1) | (ow & 1);
    const int ic = c * 4 + phase;
    const int64_t in_idx = ((int64_t(b) * in_h + ih) * in_w + iw) * (out_c * 4) + ic;
    if (!slope) {
        output[idx] = input[in_idx];
        return;
    }
    float v = __half2float(input[in_idx]);
    if (v < 0.f) v *= __half2float(slope[slope_count == 1 ? 0 : c]);
    output[idx] = __float2half_rn(v);
}

void pixel_shuffle_2x_prelu_nhwc_fp16(const void* input, const void* slope, void* output,
                                      int batch, int out_channels, int in_h, int in_w, int slope_count, void* stream) {
    const int64_t total = int64_t(batch) * in_h * 2 * in_w * 2 * out_channels;
    pixel_shuffle_2x_prelu_nhwc_kernel<<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<const __half*>(slope),
        static_cast<__half*>(output), batch, out_channels, in_h, in_w, slope_count);
    check_cuda(cudaGetLastError());
}

__global__ void prelu_inplace_nhwc_kernel(__half* __restrict__ data, const __half* __restrict__ slope,
                                          int64_t total_vec, int channels_vec, int slope_count) {
    // channels must be divisible by 8 (e.g. 128), data is 16-byte aligned NHWC
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    const int cv = idx % channels_vec;
    uint4 pack = reinterpret_cast<const uint4*>(data)[idx];
    __half* h = reinterpret_cast<__half*>(&pack);
    if (slope_count == 1) {
        const float s = __half2float(slope[0]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = __half2float(h[i]);
            if (v < 0.f) h[i] = __float2half_rn(v * s);
        }
    } else {
        const int c0 = cv * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = __half2float(h[i]);
            if (v < 0.f) h[i] = __float2half_rn(v * __half2float(slope[c0 + i]));
        }
    }
    reinterpret_cast<uint4*>(data)[idx] = pack;
}

void prelu_inplace_nhwc_fp16(void* data, const void* slope, int64_t pixels, int channels, int slope_count, void* stream) {
    const int channels_vec = channels / 8;
    const int64_t total_vec = pixels * channels_vec;
    prelu_inplace_nhwc_kernel<<<blocks_for(total_vec), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__half*>(data), static_cast<const __half*>(slope), total_vec, channels_vec, slope_count);
    check_cuda(cudaGetLastError());
}

__global__ void concat_nhwc_fp16_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b,
                                        uint4* __restrict__ out, int64_t pixels, int vec_c) {
    const int64_t total = pixels * (vec_c * 2);
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t p = idx / (vec_c * 2);
    const int c = idx % (vec_c * 2);
    out[idx] = (c < vec_c) ? a[p * vec_c + c] : b[p * vec_c + (c - vec_c)];
}

void concat_nhwc_fp16(const void* a, const void* b, void* out, int64_t pixels, int channels, void* stream) {
    const int vec_c = channels / 8;
    const int64_t total = pixels * (vec_c * 2);
    concat_nhwc_fp16_kernel<<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(a), static_cast<const uint4*>(b), static_cast<uint4*>(out), pixels, vec_c);
    check_cuda(cudaGetLastError());
}

__global__ void nanovsr_finalize_2x_kernel(const __half* __restrict__ conv_nhwc, const __half* __restrict__ in_nchw,
                                           float* __restrict__ out_nchw, int in_h, int in_w,
                                           int y_out_start, int y_out_count, int src_row_offset) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    const int64_t plane_out = int64_t(out_h) * out_w;
    const int64_t plane_in = int64_t(in_h) * in_w;
    const int64_t strip_pixels = int64_t(y_out_count) * out_w;
    const int64_t local_p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_p >= strip_pixels) return;
    const int local_y = local_p / out_w;
    const int ow = local_p % out_w;
    const int oh = y_out_start + local_y;
    const int64_t p = int64_t(oh) * out_w + ow;
    const float sy = fmaxf(0.f, fminf(float(in_h - 1), (oh + 0.5f) * 0.5f - 0.5f));
    const float sx = fmaxf(0.f, fminf(float(in_w - 1), (ow + 0.5f) * 0.5f - 0.5f));
    const int y0 = int(sy), x0 = int(sx);
    const int y1 = min(y0 + 1, in_h - 1), x1 = min(x0 + 1, in_w - 1);
    const float wy = sy - y0, wx = sx - x0;
    const float w00 = (1.f - wy) * (1.f - wx), w01 = (1.f - wy) * wx;
    const float w10 = wy * (1.f - wx), w11 = wy * wx;
    const int64_t i00 = int64_t(y0) * in_w + x0;
    const int64_t i01 = int64_t(y0) * in_w + x1;
    const int64_t i10 = int64_t(y1) * in_w + x0;
    const int64_t i11 = int64_t(y1) * in_w + x1;
    const __half* cptr = conv_nhwc + (int64_t(src_row_offset + local_y) * out_w + ow) * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const __half* ch = in_nchw + c * plane_in;
        const float bil = w00 * __half2float(ch[i00]) + w01 * __half2float(ch[i01]) +
                          w10 * __half2float(ch[i10]) + w11 * __half2float(ch[i11]);
        const float v = __half2float(cptr[c]) + bil;
        out_nchw[c * plane_out + p] = v * 2.f - 1.f;
    }
}

void nanovsr_finalize_2x_fp16_to_fp32_nchw(const void* conv_nhwc, const void* in_nchw, float* out_nchw,
                                           int in_h, int in_w, void* stream,
                                           int y_out_start, int y_out_count, int src_row_offset) {
    if (y_out_count < 0) y_out_count = in_h * 2;
    const int64_t strip_pixels = int64_t(y_out_count) * (in_w * 2);
    nanovsr_finalize_2x_kernel<<<blocks_for(strip_pixels), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(conv_nhwc), static_cast<const __half*>(in_nchw), out_nchw,
        in_h, in_w, y_out_start, y_out_count, src_row_offset);
    check_cuda(cudaGetLastError());
}

} // namespace vidu
