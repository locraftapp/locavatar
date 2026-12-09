#include "models/vidu_avatar.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Turing W8A8: 128x128 tile, ldmatrix fragments, 2-stage double-buffered SMEM and a
// swizzled CTA order so the weight panel stays resident in L2 across row blocks.
// Bit-identical to tiled_grouped_dot (same per-group accumulate order), 1.2-1.7x faster
// on every shape with >= 256 rows. See docs/BENCHMARKS.md.
template<int Group>
__global__ __launch_bounds__(256, 1)
void swizzled_grouped_dot(const int8_t* __restrict__ input, const float* __restrict__ input_scale,
                          const int8_t* __restrict__ weight, const float* __restrict__ weight_scale,
                          const BF16* __restrict__ bias, BF16* __restrict__ output,
                          int rows, int columns, int width) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int SKEW = 12;
    constexpr int SUBS = Group / BK;

    __shared__ __align__(16) uint32_t smem_a[2][BM][SKEW];
    __shared__ __align__(16) uint32_t smem_b[2][BN][SKEW];
    __shared__ float s_ascale[2][BM];
    __shared__ float s_bscale[2][BN];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / 2;
    const int warp_n = warp % 2;
    const int lane_r = lane / 4;
    const int lane_k = lane % 4;

    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    constexpr int SW = 8;
    const int panel_m = (grid_m < SW) ? grid_m : SW;
    const int panel_size = panel_m * grid_n;
    const int panel_id = linear / panel_size;
    const int in_panel = linear % panel_size;
    const int bm_rem = grid_m - panel_id * SW;
    const int cur_pm = bm_rem < SW ? bm_rem : SW;
    const int by = panel_id * SW + (in_panel % cur_pm);
    const int bx = in_panel / cur_pm;

    const int row_base = by * BM;
    const int col_base = bx * BN;
    const int groups = width / Group;
    const int total_steps = groups * SUBS;

    float acc[4][8][2]{};
    int idot[4][8][2]{};

    const int a_r = tid >> 1;
    const int a_c = tid & 1;
    const bool valid_a = (row_base + a_r) < rows;
    const bool valid_b = (col_base + a_r) < columns;

    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int a_ld_row = warp_m * 32 + ld_mat * 8 + ld_row;
    const int b0_ld_row = warp_n * 64 + ld_mat * 8 + ld_row;
    const int b1_ld_row = warp_n * 64 + 32 + ld_mat * 8 + ld_row;

    {
        *reinterpret_cast<uint4*>(smem_a[0][a_r] + a_c * 4) =
            valid_a ? *reinterpret_cast<const uint4*>(input + int64_t(row_base + a_r) * Group + a_c * 16) : uint4{};
        *reinterpret_cast<uint4*>(smem_b[0][a_r] + a_c * 4) =
            valid_b ? *reinterpret_cast<const uint4*>(weight + int64_t(col_base + a_r) * Group + a_c * 16) : uint4{};
    }
    __syncthreads();

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int sub = step % SUBS;

        uint4 ra{}, rb{};
        float r_sc = 0.f;
        const bool has_next = (step + 1) < total_steps;
        const int next_sub = (step + 1) % SUBS;
        if (has_next) {
            const int ng = (step + 1) / SUBS;
            const int nk = next_sub * BK;
            const int8_t* a_grp = input + int64_t(ng) * rows * Group + nk;
            const int8_t* b_grp = weight + int64_t(ng) * columns * Group + nk;
            if (valid_a) ra = *reinterpret_cast<const uint4*>(a_grp + int64_t(row_base + a_r) * Group + a_c * 16);
            if (valid_b) rb = *reinterpret_cast<const uint4*>(b_grp + int64_t(col_base + a_r) * Group + a_c * 16);
            if (next_sub == SUBS - 1) {
                if (tid < BM) {
                    const int r = row_base + tid;
                    r_sc = r < rows ? input_scale[int64_t(ng) * rows + r] : 0.f;
                } else {
                    const int c = col_base + (tid - BM);
                    r_sc = c < columns ? weight_scale[int64_t(ng) * columns + c] : 0.f;
                }
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[4], b[8];
            ldmatrix_x4(a[0], a[1], a[2], a[3], smem_a[cur][a_ld_row] + ks * 4);
            ldmatrix_x4(b[0], b[1], b[2], b[3], smem_b[cur][b0_ld_row] + ks * 4);
            ldmatrix_x4(b[4], b[5], b[6], b[7], smem_b[cur][b1_ld_row] + ks * 4);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    mma_m8n8k16(idot[m][n][0], idot[m][n][1], a[m], b[n]);
                }
            }
        }

        if (sub == SUBS - 1) {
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
                    idot[m][n][0] = 0;
                    idot[m][n][1] = 0;
                }
            }
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(smem_a[nxt][a_r] + a_c * 4) = ra;
            *reinterpret_cast<uint4*>(smem_b[nxt][a_r] + a_c * 4) = rb;
            if (next_sub == SUBS - 1) {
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
            if (c0 < columns) {
                auto v0 = __float2bfloat16_rn(acc[m][n][0]);
                output[int64_t(r) * columns + c0] = bias ? bf16_add(v0, bias[c0]) : v0;
            }
            if (c0 + 1 < columns) {
                auto v1 = __float2bfloat16_rn(acc[m][n][1]);
                output[int64_t(r) * columns + c0 + 1] = bias ? bf16_add(v1, bias[c0 + 1]) : v1;
            }
        }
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

Tensor kernels::bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    int dev = 0, major = 0;
    check_cuda(cudaGetDevice(&dev));
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (major < 8) return backbone_aten::linear(input, weight, bias);
#endif
    const int rows = input.size(0), columns = weight.size(0), width = input.size(1);
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    static thread_local std::array<cublasLtHandle_t, 16> handles{};
    if (dev < 0 || dev >= int(handles.size())) throw std::runtime_error("Unsupported CUDA device index");
    if (!handles[dev]) check_blas(cublasLtCreate(&handles[dev]));
    cublasLtHandle_t handle = handles[dev];
    MatmulPlan plan;
    check_blas(cublasLtMatmulDescCreate(&plan.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    if (bias.data()) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        const void* pointer = bias.data();
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        check_blas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &pointer, sizeof(pointer)));
    }
    check_blas(cublasLtMatrixLayoutCreate(&plan.weight, CUDA_R_16BF, width, columns, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan.input, CUDA_R_16BF, width, rows, width));
    check_blas(cublasLtMatrixLayoutCreate(&plan.output, CUDA_R_16BF, columns, rows, columns));
    check_blas(cublasLtMatmulPreferenceCreate(&plan.preference));
    constexpr size_t workspace_bytes = 4 * 1024 * 1024;
    check_blas(cublasLtMatmulPreferenceSetAttribute(plan.preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &workspace_bytes, sizeof(workspace_bytes)));
    cublasLtMatmulHeuristicResult_t heuristic{};
    int found = 0;
    check_blas(cublasLtMatmulAlgoGetHeuristic(handle, plan.operation, plan.weight, plan.input, plan.output,
                                           plan.output, plan.preference, 1, &heuristic, &found));
    if (found != 1) throw std::runtime_error("No cuBLASLt algorithm for Vidu BF16 projection");
    Tensor workspace({static_cast<int64_t>(workspace_bytes)}, DataType::UINT8, Backend::CUDA);
    const float one = 1, zero = 0;
    check_blas(cublasLtMatmul(handle, plan.operation, &one, weight.data(), plan.weight, input.data(), plan.input,
        &zero, output.data(), plan.output, output.data(), plan.output, &heuristic.algo, workspace.data(), workspace_bytes, nullptr));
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

Tensor w4a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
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

template<int Group, bool SwiGLU = false>
Tensor w8a8_group(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    const int rows = input.size(0), columns = weight.size(0), width = weight.size(1);
    const int64_t segments = int64_t(rows) * (width / Group);
    Tensor values({rows, width}, DataType::INT8, Backend::CUDA);
    Tensor scales({segments}, DataType::FP32, Backend::CUDA);
    Tensor output({rows, columns}, DataType::BF16, Backend::CUDA);
    quantize<Group, SwiGLU><<<(segments + 7) / 8, threads>>>(static_cast<const BF16*>(input.data()),
        static_cast<int8_t*>(values.data()), static_cast<float*>(scales.data()), rows, width / Group);
    check_cuda(cudaGetLastError());
    const auto* activation = static_cast<const int8_t*>(values.data());
    const auto* quantized_weight = static_cast<const int8_t*>(weight.data());
    const auto* activation_scale = static_cast<const float*>(scales.data());
    const auto* weight_scale = static_cast<const float*>(scale.data());
    const auto* offset = static_cast<const BF16*>(bias.data());
    auto* destination = static_cast<BF16*>(output.data());
    if (prefers_swizzled_dot() && rows >= 256 && columns >= 128) {
        swizzled_grouped_dot<Group><<<dim3((columns + 127) / 128, (rows + 127) / 128), threads>>>(
            activation, activation_scale, quantized_weight, weight_scale, offset, destination, rows, columns, width);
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

Tensor w8a8(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    return input.size(1) / scale.size(1) == 64 ? w8a8_group<64>(input, weight, scale, bias)
                                               : w8a8_group<128>(input, weight, scale, bias);
}

Tensor w8a8_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    return w8a8_group<64, true>(input, weight, scale, bias);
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

// ---- Video VAE channels-last FP16 helpers (sm75 path) ----

__global__ void vae_rms_norm_cl_f16_kernel(const __half* __restrict__ input, const __half* __restrict__ gamma,
                                           __half* __restrict__ output, int64_t pixels, int channels,
                                           bool apply_silu) {
    // Channels-last [pixels, channels] FP16; one warp per pixel.
    const int64_t p = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= pixels) return;
    const int lane = threadIdx.x & 31;
    const __half* src = input + p * channels;
    __half* dst = output + p * channels;
    if (channels <= 512) {
        float vals[16];
        float sum = 0.f;
        int n = 0;
        for (int c = lane; c < channels; c += 32, ++n) {
            const float v = __half2float(src[c]);
            vals[n] = v;
            sum += v * v;
        }
        for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
        const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
        n = 0;
        for (int c = lane; c < channels; c += 32, ++n) {
            float v = vals[n] * inv * __half2float(gamma[c]);
            if (apply_silu) v = __fdividef(v, 1.f + __expf(-v));
            dst[c] = __float2half_rn(v);
        }
        return;
    }
    float sum = 0.f;
    for (int c = lane; c < channels; c += 32) {
        const float v = __half2float(src[c]);
        sum += v * v;
    }
    for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
    for (int c = lane; c < channels; c += 32) {
        float v = __half2float(src[c]) * inv * __half2float(gamma[c]);
        if (apply_silu) v = __fdividef(v, 1.f + __expf(-v));
        dst[c] = __float2half_rn(v);
    }
}

void vae_rms_norm_f16_cl(const void* input, const void* gamma, void* output,
                         int64_t pixels, int channels, bool apply_silu, void* stream) {
    const int warps_per_block = threads / 32;
    const int64_t blocks = (pixels + warps_per_block - 1) / warps_per_block;
    vae_rms_norm_cl_f16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<const __half*>(gamma),
        static_cast<__half*>(output), pixels, channels, apply_silu);
    check_cuda(cudaGetLastError());
}

__global__ void vae_temporal_unpack_cl_f16_kernel(const __half* __restrict__ input, __half* __restrict__ output,
                                                  int frames, int plane, int depth) {
    // input: [frames, plane, 2, depth] NDHWC, output: [frames*2, plane, depth]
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
    vae_temporal_unpack_cl_f16_kernel<<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<__half*>(output), frames, plane, depth);
    check_cuda(cudaGetLastError());
}

__global__ void vae_add_upsample_shortcut_cl_f16_kernel(const __half* __restrict__ input, __half* __restrict__ dst,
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
    dst[idx] = __hadd(dst[idx], input[src_idx]);
}

void vae_add_upsample_shortcut_f16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                      int out_frames, int skip_frames, int temporal,
                                      int in_h, int in_w, void* stream) {
    const int repeat_factor = (out_channels * temporal * 4) / in_channels;
    const int64_t total = int64_t(out_frames) * (in_h * 2) * (in_w * 2) * out_channels;
    vae_add_upsample_shortcut_cl_f16_kernel<<<blocks_for(total), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), static_cast<__half*>(dst),
        in_channels, out_channels, out_frames, skip_frames, temporal, in_h, in_w, repeat_factor);
    check_cuda(cudaGetLastError());
}

__global__ void vae_decode_finalize_cl_f16_kernel(const __half* __restrict__ input, float* __restrict__ output,
                                                  int frames, int in_h, int in_w) {
    // input: NDHWC [frames, in_h, in_w, 12], output: NCHW [frames, 3, in_h*2, in_w*2] FP32 clamped [-1, 1]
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
    const __half* src = input + ((int64_t(f) * in_h + iy) * in_w + ix) * 12;
    float* dst_frame = output + int64_t(f) * 3 * plane_out + p;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = __half2float(src[c * 4 + wx * 2 + hy]);
        dst_frame[c * plane_out] = fminf(1.f, fmaxf(-1.f, v));
    }
}

void vae_decode_finalize_f16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w,
                                             void* stream) {
    const int64_t total_px = int64_t(frames) * (in_h * 2) * (in_w * 2);
    vae_decode_finalize_cl_f16_kernel<<<blocks_for(total_px), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(input), output, frames, in_h, in_w);
    check_cuda(cudaGetLastError());
}

} // namespace vidu
