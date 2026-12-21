#pragma once
#include "models/model_loader.h"
#include "cuda/h3_lora_merge.h"
#include <array>
#include <functional>
#include <future>
#include <unordered_map>
#include <unordered_set>

namespace h3 {

// Native Comfy-Org H3 transformer building blocks. Weights are staged per
// projection, so the full checkpoint does not need to fit in device memory.
class H3Transformer {
public:
    explicit H3Transformer(const std::string& path);
    ~H3Transformer();
    Tensor block(const Tensor& hidden, int index, const std::vector<float>& timesteps,
                 const std::vector<int>& modulation_rows, const Tensor& positions);
    Tensor refiner_block(const Tensor& hidden, int index);
    Tensor refine_text(const Tensor& embeddings);
    void load_lora(const std::string& path, float strength = 1.0f);
    bool has_dwd_head() const { return !dwd_adapter_path_.empty(); }
    const std::string& dwd_adapter_path() const { return dwd_adapter_path_; }
    void capture_dwd_features(bool enabled) { capture_dwd_ = enabled; }
    Tensor take_dwd_hidden() { auto x = dwd_hidden_; dwd_hidden_ = Tensor(); return x; }
    Tensor take_dwd_time() { auto x = dwd_time_; dwd_time_ = Tensor(); return x; }
    // Bound the expanded FFN for large source+target Remake sequences.
    void set_mlp_chunk_rows(int rows);
    void set_attention_group_heads(int heads);
    struct VisualCondition;
    // Precompute AdaLN projections for all denoise states in one batched
    // projection per block.  The cache is an opt-in performance detail of
    // the native CLI; forward() falls back to the original per-step path
    // when no matching schedule has been prepared.
    void prepare_adaln_schedule(const std::vector<float>& video_timesteps,
                                const std::vector<float>& audio_timesteps,
                                const std::vector<VisualCondition>& conditions,
                                bool has_edit_mask = false,
                                int video_prefix_frames = 0,
                                int audio_prefix_frames = 0);
    // Compact checkpoint bytes only; no precision conversion or LoRA merge.
    void set_weight_cache_budget(size_t bytes);
    void set_weight_cache_reserve(size_t bytes);
    // Restrict metadata-guided FP8 to a named projection family for quality
    // experiments; "all" preserves the checkpoint policy.
    void set_fp8_scope(const std::string& scope);
    // Optional host-side tensor cache.  This is disabled by default because
    // it trades system RAM for fewer safetensors reads/CPU decodes on GPU
    // cache misses; it never changes the device arithmetic.
    void set_host_weight_cache_budget(size_t bytes);
    // Optional separate residency reservation for compact LoRA tensors. The
    // reservation is carved out of the total DiT cache budget.
    void set_lora_weight_cache_budget(size_t bytes);
    // Read the next DiT block's CPU tensors on a background thread while the
    // current block is executing. Disabled by default; it is useful when the
    // host cache is disabled and disk/page-cache reads are visible in a trace.
    void set_async_weight_prefetch(bool enabled);
    void set_async_weight_h2d(bool enabled);
    void clear_weight_cache();
    size_t weight_cache_bytes() const { return cache_bytes_; }
    size_t weight_cache_hits() const { return cache_hits_; }
    size_t weight_cache_uploads() const { return cache_uploads_; }
    size_t weight_cache_uploaded_bytes() const { return cache_uploaded_bytes_; }
    size_t host_weight_cache_bytes() const { return host_cache_bytes_; }
    size_t host_weight_cache_hits() const { return host_cache_hits_; }
    size_t host_weight_cache_reads() const { return host_cache_reads_; }
    size_t prefault_bytes() const { return prefault_bytes_; }
    size_t prefault_jobs() const { return prefault_jobs_; }
    uint64_t prefault_checksum() const { return prefault_checksum_; }
    // Experimental read-only page prefault scheduling. Lifecycle retirement
    // remains blocking; only normal block consumption may defer its get().
    void set_prefault_ready_only(bool enabled);
    struct PrefaultReadyStats {
        bool enabled, pending;
        size_t not_ready, retired, forced;
    };
    PrefaultReadyStats prefault_ready_stats() const {
        return {prefault_ready_only_, prefault_future_.valid(),
                prefault_not_ready_, prefault_ready_retired_, prefault_forced_retired_};
    }
    void prepare_merged_qkv_weights();
    size_t merged_qkv_builds() const { return merged_qkv_builds_; }
    size_t merged_qkv_hits() const { return merged_qkv_hits_; }
    size_t merged_qkv_host_bytes() const { return merged_qkv_host_bytes_; }
    bool is_svdquant_nvfp4() const { return is_svdquant_nvfp4_; }
    int svdquant_hadamard() const { return svdquant_hadamard_; }
    std::string active_nvfp4_backend() const;
    struct Prediction {
        Tensor video; // CUDA FP32 [T,H,W,24], data-ward velocity
        Tensor audio; // CUDA FP32 [2,audio_T,32], data-ward velocity
    };
    using Progress = std::function<void(int, const Tensor&)>;
    struct VisualCondition {
        Tensor latents; // fixed, noise-augmented CUDA FP32 [T,H,W,24]
        enum class Anchor { First, Last, Reference, Guide };
        Anchor anchor = Anchor::Reference;
        float timestep = 0.999f;
        Tensor audio_latents; // optional fixed CUDA [2,T,32]; audio-only reference has empty latents
        float audio_timestep = 1.f;
        bool is_video = false;
        // Structure conditions share the target temporal clock and strided grid.
        bool aligned = false;
        int aligned_downscale_factor = 1;
        // Static image/audio conditions are reused at every denoise step.
        // Keep their projected rows after the first forward, matching the
        // macOS packed-condition path. Video references are excluded from
        // the video cache because a long clip would retain a multi-GB
        // hidden projection.
        mutable Tensor projected_video;
        mutable Tensor projected_audio;
        // Optional sorted original patch indices for a sparse target-aligned
        // guide. Empty selects all patches; positions are never renumbered.
        std::vector<int> token_indices;
    };
    // Text may be raw Qwen embeddings [N,5120] or cached refined [N,5376].
    // Fixed image conditions support first/last anchors and free references.
    Prediction forward(const Tensor& video, const Tensor& audio, const Tensor& text,
                       float video_t, float audio_t, const Progress& progress = {},
                       const std::vector<VisualCondition>& conditions = {},
                       const std::vector<int>& text_tags = {},
                       const std::vector<float>& video_edit_mask = {},
                       int video_prefix_frames = 0, int audio_prefix_frames = 0);

    // Native 17-frame causal streaming KV-cache (SenseNova-Realita protocol).
    struct KVCache {
        struct Entry {
            Tensor key;   // CUDA FP8 [56, L, 128] (pre-RoPE or post-RoPE per `roped`)
            Tensor value; // CUDA FP8 [56, L, 128]
            bool roped = false;
        };
        std::array<std::unordered_map<std::string, Entry>, 50> blocks;
        void clear() { for (auto& b : blocks) b.clear(); }
        void erase_entry(const std::string& key) { for (auto& b : blocks) b.erase(key); }
        bool has_entry(const std::string& key) const { return blocks[0].contains(key); }
        void keep_audio_slice(const std::string& src_key, const std::string& dst_key,
                              int video_rows, int audio_rows);
    };

    Tensor embed_video_patches(const Tensor& latents);
    Tensor embed_audio_patches(const Tensor& latents);

    // Prefill condition tokens ("global", "reference", or per-segment "prompt")
    // into `cache[entry_key]`, attending to `prefix_keys` + self.
    void prefill_kv(const Tensor& hidden_in, const std::vector<float>& timesteps,
                    const std::vector<int>& mod_rows, const Tensor& positions,
                    const Tensor& prefix_positions, KVCache& cache,
                    const std::string& entry_key,
                    const std::vector<std::string>& prefix_keys,
                    bool persist = true);

    // Denoise or commit one 17-frame streaming chunk [video_rows | audio_rows]
    // attending to `prefix_keys` + self. When `clean_only` is true, final_layer
    // projections are skipped and the clean chunk K/V is persisted.
    Prediction forward_chunk_kv(const Tensor& chunk_video, const Tensor& chunk_audio,
                                float video_t, float audio_t,
                                const Tensor& chunk_positions, const Tensor& prefix_positions,
                                KVCache& cache, const std::string& entry_key,
                                const std::vector<std::string>& prefix_keys,
                                bool persist, bool clean_only = false, bool persist_roped = false);
    // Reserve-guarded opportunistic in-place NVFP4 -> resident INT8 weight promotion.
    void set_allow_int8_weight_promotion(bool enabled) { allow_int8_promotion_ = enabled; }
    size_t int8_promoted_weights() const { return int8_weight_cache_.size(); }
private:
    friend struct H3ReplayAccess; // Diagnostic executable; no production math change.
    SafetensorsLoader weights_;
    std::string dwd_adapter_path_;
    bool capture_dwd_ = false;
    Tensor dwd_hidden_, dwd_time_;
    // Reuse immutable CUDA weights within one row-banded projection. They
    // are released before the next projection, outside the resident budget.
    std::unordered_map<std::string, Tensor>* band_weights_ = nullptr;
    std::unordered_map<std::string, Tensor> device_weights_;
    size_t cache_budget_ = 0, cache_bytes_ = 0;
    size_t cache_reserve_bytes_ = size_t(4) << 30;
    size_t cache_hits_ = 0, cache_uploads_ = 0, cache_uploaded_bytes_ = 0;
    size_t lora_cache_budget_ = 0, lora_cache_bytes_ = 0;
    std::unordered_map<std::string, Tensor> host_weights_;
    size_t host_cache_budget_ = 0, host_cache_bytes_ = 0;
    size_t host_cache_hits_ = 0, host_cache_reads_ = 0;
    // Tier-2 pinned host RAM warm cache + 2-slot async DMA prefetch stream for GPU-cache-overflow weights.
    std::unordered_map<std::string, Tensor> pinned_host_weights_;
    size_t pinned_host_budget_ = size_t(12) << 30;
    size_t pinned_host_bytes_ = 0, pinned_host_hits_ = 0;
    void* h2d_stream_ = nullptr;
    struct LinearPrefetchSlot {
        std::string key;
        Tensor device;
        void* ready_event = nullptr;
        bool valid = false;
    };
    std::array<LinearPrefetchSlot, 2> linear_slots_{};
    int next_linear_slot_ = 0;
    void ensure_h2d_stream();
    void clear_linear_slots();
    void prefetch_linear_weight(const std::string& key);
    // Scalar metadata is tiny but otherwise reopens the safetensors file on
    // every projection/LoRA application. Cache only validated values; this
    // does not retain model payloads or change arithmetic.
    std::unordered_map<std::string, float> scalar_metadata_;
    std::unordered_set<std::string> validated_convrot_;
    bool async_weight_prefetch_ = false;
    bool async_weight_h2d_ = false;
    std::string fp8_scope_ = "all";
    Tensor device_weight(SafetensorsLoader& source, const std::string& name,
                         const std::string& key, bool as_float = false);
    bool cache_device_weight(const std::string& key, const Tensor& device);
    struct AdapterPart {
        std::string down, up, alpha;
        int output_offset = 0;
        bool swap_swiglu = false;
    };
    struct Adapter {
        std::unique_ptr<SafetensorsLoader> weights;
        float strength;
        std::unordered_map<std::string, std::vector<AdapterPart>> projections;
        // Full Pi-H3 matrices are absolute replacements, independent of LoRA strength.
        std::unordered_map<std::string, std::string> replacements;
    };
    std::vector<Adapter> loras_;
    // Per-transformer checkpoint/adapter lifetime. load_lora and all weight
    // cache resets invalidate these host entries and matching device keys.
    struct MergedQkvHost { Tensor weight; Tensor scale; };
    std::unordered_map<std::string, MergedQkvHost> merged_qkv_host_;
    size_t merged_qkv_builds_ = 0, merged_qkv_hits_ = 0, merged_qkv_host_bytes_ = 0;
    Tensor merged_qkv_project(const Tensor& input, const std::string& prefix, bool prepare_only = false);
    int mlp_chunk_rows_ = 0;
    int attention_group_heads_ = 0;
    Tensor project_columns(const Tensor& input, const std::string& prefix,
                           int first, int count, float activation_scale);
    Tensor project(const Tensor& input, const std::string& prefix, float activation_scale = 0.f);
    void project_bands(const Tensor& input, const std::string& prefix, Tensor& destination,
                       const Tensor* mods = nullptr, const Tensor* indices = nullptr);
    Tensor normalized(const Tensor& input, const std::string& name);
    Tensor attention(const Tensor& input, const std::string& prefix, const Tensor* positions);
    Tensor grouped_attention(const Tensor& input, const std::string& prefix, const Tensor* positions);
    Tensor mlp(const Tensor& input, const std::string& prefix, Tensor* residual = nullptr,
               const Tensor* mods = nullptr, const Tensor* indices = nullptr);
    Tensor time_features(const std::vector<float>& timesteps);
    Tensor block_with_features(const Tensor& hidden, int index, const Tensor& features,
                               const Tensor& modulation_indices, const Tensor& positions,
                               const Tensor* prepared_mods = nullptr);
    Tensor block_kv_with_features(const Tensor& hidden, int index, const Tensor& features,
                                  const Tensor& modulation_indices, const Tensor& query_positions,
                                  const Tensor& key_positions, KVCache& cache,
                                  const std::string& entry_key,
                                  const std::vector<std::string>& prefix_keys, bool persist,
                                  bool persist_roped = false, bool skip_post_kv = false,
                                  const Tensor* prepared_mods = nullptr,
                                  uint64_t prefix_pos_hash = 0);
    struct Nvfp4RowScales {
        Tensor inv_row_max;
        Tensor w_row_scale;
    };
    std::unordered_map<std::string, Nvfp4RowScales> nvfp4_row_scales_;
    const Nvfp4RowScales& get_nvfp4_row_scales(const std::string& prefix,
                                               const Tensor& block_scales, float scale2);
    std::unordered_map<std::string, Tensor> nvfp4_swizzled_scales_;
    const Tensor& get_nvfp4_swizzled_scales(const std::string& prefix, const Tensor& block_scales);
    bool is_svdquant_nvfp4_ = false;
    int svdquant_hadamard_ = 0;
    std::unordered_map<std::string, Tensor> inv_smooth_scales_;
    const Tensor& get_inv_smooth_scale(const std::string& prefix);
    std::string act_dump_path_;
    struct ActStats { std::vector<double> sum_sq; std::vector<float> amax; int64_t count = 0; };
    std::unordered_map<std::string, ActStats> act_stats_;
    void dump_act_stats() const;
    bool allow_int8_promotion_ = false;
    std::unordered_map<std::string, Tensor> int8_weight_cache_;
    const Tensor* maybe_get_cached_int8_weight(const std::string& prefix, const Tensor& packed_w,
                                               const Tensor& block_scales, const Tensor& inv_row_max);
    struct KvAdalnEntry {
        std::vector<float> timesteps;
        std::array<Tensor, 50> block_mods;
        Tensor final_mods;
    };
    std::vector<KvAdalnEntry> kv_adaln_cache_;
    const KvAdalnEntry& get_or_build_kv_adaln(const std::vector<float>& timesteps);
    Tensor cached_adaln_table_;
    // Reusable scratch for zero-allocation fused KV streaming blocks
    Tensor kv_x_i8_buf_, kv_x_scale_buf_, kv_q_rot_buf_, kv_k_tmp_buf_, kv_v_tmp_buf_;
    Tensor kv_x_fp4_buf_, kv_x_fp4_scales_buf_, kv_x_bf16_buf_;
    int64_t kv_x_i8_elems_ = 0, kv_x_scale_elems_ = 0;
    int64_t kv_x_fp4_bytes_ = 0, kv_x_fp4_scales_bytes_ = 0, kv_x_bf16_elems_ = 0;
    int kv_qkv_tokens_ = 0;
    struct AdalnCacheEntry {
        std::vector<std::vector<float>> timestep_rows;
        std::vector<Tensor> block_mods;
        Tensor final_mods;
    };
    std::vector<AdalnCacheEntry> adaln_cache_;
    struct PrefetchSpec {
        SafetensorsLoader* source;
        std::string name;
        std::string key;
        bool as_float;
    };
    std::unordered_map<std::string, Tensor> prefetched_weights_;
    std::future<std::unordered_map<std::string, Tensor>> prefetch_future_;
    std::future<uint64_t> prefault_future_;
    size_t prefault_bytes_ = 0, prefault_jobs_ = 0;
    uint64_t prefault_checksum_ = 0;
    bool prefault_ready_only_ = false;
    size_t prefault_not_ready_ = 0, prefault_ready_retired_ = 0, prefault_forced_retired_ = 0;
    void finish_prefetch(bool ready_only = false);
    void launch_block_prefetch(int index);
    const AdalnCacheEntry* find_adaln_cache(const std::vector<float>& timesteps,
                                            size_t* schedule_index = nullptr) const;
    void clear_adaln_cache();
};
}
