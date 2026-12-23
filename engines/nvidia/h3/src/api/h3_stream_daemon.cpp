#include "models/h3_transformer.h"
#include "models/h3_schedule.h"
#include "models/h3_text_encoder.h"
#include "models/h3_video_vae.h"
#include "models/h3_audio_vae.h"
#include "models/h3_vision_encoder.h"
#include "models/h3_dwd.h"
#include "cuda/h3_kernels.h"
#include "cuda/h3_nvfp4_gemm.h"
#include "cuda/kernels.h"
#include "cuda/flash_attention.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#ifndef _WIN32
#include <unistd.h>
#else
#include <fcntl.h>
#include <io.h>
#endif

using namespace h3;
namespace {

// Background stdout writer so 13-25 MB per-chunk RGB pipe writes overlap with
// the GPU's next chunk instead of stalling the CUDA stream.
struct AsyncChunkWriter {
    struct Item {
        std::string header_line;
        Tensor rgb_tensor;
        std::vector<uint8_t> rgb_vec;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Item> queue;
    bool stopping = false;
    std::thread worker;

    AsyncChunkWriter() : worker([this]() { run(); }) {}
    ~AsyncChunkWriter() { finish(); }

    void push_tensor(std::string header, Tensor rgb) {
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(Item{std::move(header), std::move(rgb), {}});
        }
        cv.notify_one();
    }
    void push_vec(std::string header, std::vector<uint8_t> rgb) {
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(Item{std::move(header), Tensor(), std::move(rgb)});
        }
        cv.notify_one();
    }
    void finish() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
        }
        cv.notify_one();
        worker.join();
    }
private:
    void run() {
        auto write_all = [](const char* data, size_t len) {
#ifndef _WIN32
            size_t off = 0;
            while (off < len) {
                const ssize_t n = ::write(STDOUT_FILENO, data + off, len - off);
                if (n <= 0) break;
                off += static_cast<size_t>(n);
            }
#else
            std::cout.write(data, len);
            std::cout.flush();
#endif
        };
        while (true) {
            Item item;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return stopping || !queue.empty(); });
                if (queue.empty() && stopping) break;
                item = std::move(queue.front());
                queue.pop_front();
            }
            item.header_line.push_back('\n');
            write_all(item.header_line.data(), item.header_line.size());
            if (item.rgb_tensor.data()) {
                write_all(static_cast<const char*>(item.rgb_tensor.data()), item.rgb_tensor.size_bytes());
            } else if (!item.rgb_vec.empty()) {
                write_all(reinterpret_cast<const char*>(item.rgb_vec.data()), item.rgb_vec.size());
            }
        }
    }
};

static double h3_vram_used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return double(total_b - free_b) / (1024.0 * 1024.0);
}

static Tensor read_rgb_file(const nlohmann::json& image) {
    const int height = image.at("height"), width = image.at("width");
    const int frames = image.value("frames", 1);
    std::ifstream file(image.at("rgb").get<std::string>(), std::ios::binary | std::ios::ate);
    const size_t count = size_t(frames) * height * width * 3;
    if (!file || size_t(file.tellg()) != count)
        throw std::runtime_error("Condition RGB size mismatch");
    std::vector<uint8_t> bytes(count);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), count);
    if (!file) throw std::runtime_error("Condition RGB read failed");
    Tensor out(frames == 1 ? std::vector<int64_t>{height, width, 3}
                           : std::vector<int64_t>{frames, height, width, 3},
               DataType::FP32, Backend::CPU);
    for (size_t i = 0; i < count; ++i)
        static_cast<float*>(out.data())[i] = bytes[i] / 255.f;
    return out;
}

void write_wav_file(const std::string& path, const Tensor& pcm, int samples) {
    if (pcm.ndim() != 2 || pcm.size(0) != 2) throw std::invalid_argument("Stereo PCM expected");
    std::ofstream f(path, std::ios::binary);
    auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    f.write("RIFF", 4); u32(36 + samples * 8); f.write("WAVEfmt ", 8); u32(16);
    u16(3); u16(2); u32(32000); u32(256000); u16(8); u16(32); f.write("data", 4); u32(samples * 8);
    const auto* src = static_cast<const float*>(pcm.data());
    for (int i = 0; i < samples; ++i) {
        for (int c = 0; c < 2; ++c) {
            float v = i < pcm.size(1) ? src[c * pcm.size(1) + i] : 0.f;
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite PCM");
            f.write(reinterpret_cast<const char*>(&v), 4);
        }
    }
    if (!f) throw std::runtime_error("WAV write failed");
}

struct ChunkSpec {
    int frame_start, frame_end;
    int audio_start, audio_end;
    int video_frames; // 17 for full 5-latent chunk; 4*T - 3*((T+4)/5)
};

static int ceil_boundary(double v) {
    const double nearest = std::round(v);
    if (std::abs(v - nearest) <= 1e-9) return int(nearest);
    return int(std::ceil(v));
}

static std::vector<double> temporal_position_grid(int num_latent_frames, double origin) {
    std::vector<double> out(num_latent_frames, origin);
    double cur = origin;
    for (int i = 0; i < num_latent_frames; ++i) {
        out[i] = cur;
        cur += (5.0 / 3.0) * (i % 5 == 0 ? 1.0 : 4.0);
    }
    return out;
}

static std::vector<ChunkSpec> build_chunk_specs(int num_latent_frames, int num_audio_latents, int chunk_size = 5) {
    const auto rel = temporal_position_grid(num_latent_frames, 0.0);
    std::vector<ChunkSpec> specs;
    int fs = 0, as = 0;
    while (fs < num_latent_frames) {
        const int fe = std::min(fs + chunk_size, num_latent_frames);
        const int ae = (fe == num_latent_frames)
            ? num_audio_latents
            : std::min(ceil_boundary(rel[fe]), num_audio_latents);
        const int lt = fe - fs;
        const int nb = (lt + 4) / 5;
        specs.push_back({fs, fe, as, ae, 4 * lt - 3 * nb});
        fs = fe;
        as = ae;
    }
    return specs;
}

static Tensor build_chunk_positions(const ChunkSpec& spec, int lh, int lw, double origin, double time_shift) {
    const int lt = spec.frame_end - spec.frame_start;
    const int ph = lh / 2, pw = lw / 2;
    const int nv = lt * ph * pw;
    const int at = spec.audio_end - spec.audio_start;
    const int na = 2 * at;
    Tensor pos({nv + na, 3}, DataType::FP32, Backend::CPU);
    auto* p = static_cast<float*>(pos.data());
    std::fill(p, p + pos.numel(), 0.f);
    const double area = std::sqrt(double(lh) * lw);
    auto axis = [area](int dim, int i) { return float(((1.0 - dim / area) * 0.5 + i * 2.0 / area) * 32.0); };
    const auto ftimes = temporal_position_grid(spec.frame_end, origin);
    int row = 0;
    for (int f = spec.frame_start; f < spec.frame_end; ++f) {
        const float tval = float(ftimes[f] + time_shift);
        for (int y = 0; y < ph; ++y) {
            const float yv = axis(lh, y);
            for (int x = 0; x < pw; ++x) {
                p[row * 3 + 0] = tval;
                p[row * 3 + 1] = yv;
                p[row * 3 + 2] = axis(lw, x);
                ++row;
            }
        }
    }
    const float low = axis(lw, 0), high = axis(lw, pw - 1);
    for (int ch = 0; ch < 2; ++ch) {
        const float xval = ch ? high : low;
        for (int t = spec.audio_start; t < spec.audio_end; ++t) {
            p[row * 3 + 0] = float(origin + t + time_shift);
            p[row * 3 + 2] = xval;
            ++row;
        }
    }
    return pos;
}

static Tensor concat_positions_cpu(const std::vector<Tensor>& parts) {
    int64_t total = 0;
    for (const auto& t : parts) total += t.size(0);
    if (total == 0) return Tensor();
    Tensor out({total, 3}, DataType::FP32, Backend::CPU);
    float* dst = static_cast<float*>(out.data());
    for (const auto& t : parts) {
        std::memcpy(dst, t.data(), t.size_bytes());
        dst += t.numel();
    }
    return out;
}

static void write_tensor_bin(std::ofstream& f, const Tensor& t) {
    if (!t.data()) {
        int32_t nd = 0;
        f.write(reinterpret_cast<const char*>(&nd), sizeof(nd));
        return;
    }
    Tensor cpu = (t.backend() == Backend::CPU) ? t : t.to_cpu();
    const int32_t nd = static_cast<int32_t>(cpu.ndim());
    f.write(reinterpret_cast<const char*>(&nd), sizeof(nd));
    for (int i = 0; i < nd; ++i) {
        const int64_t d = cpu.size(i);
        f.write(reinterpret_cast<const char*>(&d), sizeof(d));
    }
    const uint64_t bytes = cpu.size_bytes();
    f.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    f.write(static_cast<const char*>(cpu.data()), bytes);
}

static bool read_tensor_bin(std::ifstream& f, Tensor& out, Backend dst_backend) {
    int32_t nd = 0;
    if (!f.read(reinterpret_cast<char*>(&nd), sizeof(nd))) return false;
    if (nd == 0) {
        out = Tensor();
        return true;
    }
    if (nd < 0 || nd > 8) return false;
    std::vector<int64_t> shape(nd);
    for (int i = 0; i < nd; ++i) {
        if (!f.read(reinterpret_cast<char*>(&shape[i]), sizeof(int64_t))) return false;
        if (shape[i] <= 0) return false;
    }
    uint64_t bytes = 0;
    if (!f.read(reinterpret_cast<char*>(&bytes), sizeof(bytes))) return false;
    Tensor cpu(shape, DataType::FP32, Backend::CPU);
    if (cpu.size_bytes() != bytes) return false;
    if (!f.read(static_cast<char*>(cpu.data()), bytes)) return false;
    out = (dst_backend == Backend::CUDA) ? cpu.to_cuda() : std::move(cpu);
    return true;
}

// Dedicated single-worker background VAE decoder running on its own
// cudaStreamNonBlocking stream so window k VAE decode overlaps concurrently
// with chunk k+1 DiT denoising on the main thread.
class AsyncVaeWorker {
public:
    struct Job {
        H3VideoVAE* vae = nullptr;
        Tensor win7;
        int win_idx = 0;
        bool is_last = false;
        int max_frames = 0;
        std::string attn_backend;
        double denoise_s = 0.0;
        double kv_commit_s = 0.0;
        bool stream_chunks = false;
        bool skip_disk_rgb = false;
        std::vector<uint8_t>* streamed_rgb = nullptr;
        double prefill_s = 0.0;
        std::chrono::steady_clock::time_point loop_t0;
    };

    AsyncVaeWorker() = default;
    ~AsyncVaeWorker() { stop(); }
    AsyncVaeWorker(const AsyncVaeWorker&) = delete;
    AsyncVaeWorker& operator=(const AsyncVaeWorker&) = delete;

    void start(int device_id) {
        if (started_) return;
        device_id_ = device_id;
        int least_prio = 0, greatest_prio = 0;
        cudaError_t st = cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        if (st == cudaSuccess && least_prio != greatest_prio) {
            st = cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, least_prio);
        } else {
            st = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        }
        if (st != cudaSuccess) {
            throw std::runtime_error("Failed to create non-blocking async VAE CUDA stream");
        }
        started_ = true;
        thread_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        if (stream_) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        started_ = false;
    }

    void reset_request_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        error_ = nullptr;
        completed_windows_.store(0, std::memory_order_relaxed);
        total_vae_s_ = 0.0;
        ttff_s_ = 0.0;
        ttff_recorded_ = false;
    }

    void submit(Job job) {
        std::unique_lock<std::mutex> lk(mu_);
        // Bound in-flight depth to 1 so VAE scratch VRAM never multiplies and
        // any error is surfaced promptly.
        done_cv_.wait(lk, [&]() { return in_flight_ < 1 || error_ != nullptr; });
        if (error_) std::rethrow_exception(error_);
        queue_.push_back(std::move(job));
        ++in_flight_;
        lk.unlock();
        cv_.notify_one();
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return in_flight_ == 0; });
        if (error_) {
            auto e = error_;
            error_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    int completed_windows() const { return completed_windows_.load(std::memory_order_acquire); }
    double total_vae_s() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_vae_s_;
    }
    bool ttff_recorded() const {
        std::lock_guard<std::mutex> lk(mu_);
        return ttff_recorded_;
    }
    double ttff_s() const {
        std::lock_guard<std::mutex> lk(mu_);
        return ttff_s_;
    }

private:
    void run_loop() {
        cudaSetDevice(device_id_);
        set_current_cuda_stream(stream_);
        Tensor overlap_gpu;
        std::string cur_attn;
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                if (cur_attn != job.attn_backend) {
                    cuda::set_attention_backend(job.attn_backend.c_str());
                    cur_attn = job.attn_backend;
                }
                cuda::set_linear_math_mode(job.vae->is_fast_decoder() ? "bf16" : "fp16");
                if (job.win_idx == 0) overlap_gpu = Tensor();
                const auto t0 = std::chrono::steady_clock::now();
                auto rgb_u8 = job.vae->decode_streaming_window_rgb24(
                    job.win7, overlap_gpu, job.is_last, job.max_frames);
                if (job.is_last) overlap_gpu = Tensor();
                const int emit_f = static_cast<int>(rgb_u8.size(0));
                const auto* rgb_ptr = static_cast<const uint8_t*>(rgb_u8.data());
                const size_t rgb_bytes = rgb_u8.size_bytes();
                if (!job.skip_disk_rgb && job.streamed_rgb) {
                    const size_t base_off = job.streamed_rgb->size();
                    job.streamed_rgb->resize(base_off + rgb_bytes);
                    std::memcpy(job.streamed_rgb->data() + base_off, rgb_ptr, rgb_bytes);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double win_dec_s = std::chrono::duration<double>(t1 - t0).count();
                if (job.stream_chunks) {
                    nlohmann::json ev = {
                        {"event", "chunk"}, {"chunk", job.win_idx}, {"frames", emit_f},
                        {"rgb_bytes", rgb_bytes}, {"denoise_s", job.denoise_s},
                        {"kv_commit_s", job.kv_commit_s}, {"decode_s", win_dec_s}
                    };
#ifndef _WIN32
                    std::string hdr = ev.dump() + "\n";
                    auto write_all = [](const char* data, size_t len) {
                        size_t off = 0;
                        while (off < len) {
                            const ssize_t n = ::write(STDOUT_FILENO, data + off, len - off);
                            if (n <= 0) break;
                            off += static_cast<size_t>(n);
                        }
                    };
                    write_all(hdr.data(), hdr.size());
                    write_all(reinterpret_cast<const char*>(rgb_ptr), rgb_bytes);
#else
                    std::cout << ev.dump() << '\n';
                    std::cout.write(reinterpret_cast<const char*>(rgb_ptr), rgb_bytes);
                    std::cout.flush();
#endif
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    total_vae_s_ += win_dec_s;
                    if (!ttff_recorded_) {
                        ttff_s_ = job.prefill_s + std::chrono::duration<double>(t1 - job.loop_t0).count();
                        ttff_recorded_ = true;
                    }
                    completed_windows_.fetch_add(1, std::memory_order_release);
                    --in_flight_;
                }
                done_cv_.notify_all();
            } catch (...) {
                overlap_gpu = Tensor();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    error_ = std::current_exception();
                    queue_.clear();
                    in_flight_ = 0;
                }
                done_cv_.notify_all();
            }
        }
        overlap_gpu = Tensor();
        set_current_cuda_stream(nullptr);
    }

    int device_id_ = 0;
    cudaStream_t stream_ = nullptr;
    bool started_ = false;
    bool stop_ = false;
    int in_flight_ = 0;
    std::atomic<int> completed_windows_{0};
    double total_vae_s_ = 0.0;
    double ttff_s_ = 0.0;
    bool ttff_recorded_ = false;
    std::exception_ptr error_;
    std::deque<Job> queue_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::thread thread_;
};

// Persistent resident engine across requests (P0 daemon + P1 17-frame streaming).
struct PersistentEngine {
    ~PersistentEngine() {
        async_vae_worker.stop();
        resident_video_vae.reset();
        resident_audio_vae.reset();
        dit.reset();
    }

    std::string dit_path;
    std::string lora_path;
    float lora_strength = 1.0f;
    std::string math_mode;
    std::string attention_backend;
    int active_cache_mib = 0;
    int active_reserve_mib = 0;
    std::unique_ptr<H3Transformer> dit;

    // Persistent resident FAST8 Video VAE (~1.02 GiB FP16) and Audio VAE (~577 MiB)
    // to eliminate per-turn disk/PCIe reload overhead and enable per-chunk streaming VAE decode.
    std::string resident_video_vae_path;
    std::unique_ptr<H3VideoVAE> resident_video_vae;
    std::string resident_audio_vae_path;
    std::unique_ptr<H3AudioVAE> resident_audio_vae;
    AsyncVaeWorker async_vae_worker;

    // Session-level portrait/prompt condition cache (avoids re-running Qwen3-VL-32B &
    // Condition VideoVAE on every live-avatar reply turn when portrait+prompt are unchanged).
    struct MotionSegment {
        int end_frame = INT32_MAX;
        Tensor refined;
        std::vector<int> tags;
    };
    std::string cached_session_key;
    Tensor cached_ref_img_latent;
    Tensor cached_ref_aud_latent;
    int cached_ref_img_h = 0;
    int cached_ref_img_w = 0;
    Tensor cached_global_refined;
    std::vector<int> cached_global_tags;
    std::vector<MotionSegment> cached_motion_segments;

    void clear_session_cache() {
        cached_session_key.clear();
        cached_ref_img_latent = Tensor();
        cached_ref_aud_latent = Tensor();
        cached_ref_img_h = 0;
        cached_ref_img_w = 0;
        cached_global_refined = Tensor();
        cached_global_tags.clear();
        cached_motion_segments.clear();
    }

    bool try_load_condition_disk(const std::string& cache_dir, const std::string& key) {
        if (cache_dir.empty() || key.empty()) return false;
        const auto path = std::filesystem::path(cache_dir) / (key + ".h3cond");
        if (!std::filesystem::is_regular_file(path)) return false;
        std::ifstream f(path, std::ios::binary);
        char magic[8] = {};
        if (!f.read(magic, 8)) return false;
        const bool is_v1 = (std::memcmp(magic, "H3CD0001", 8) == 0);
        const bool is_v2 = (std::memcmp(magic, "H3CD0002", 8) == 0);
        if (!is_v1 && !is_v2) return false;
        int32_t rh = 0, rw = 0;
        if (!f.read(reinterpret_cast<char*>(&rh), sizeof(rh)) ||
            !f.read(reinterpret_cast<char*>(&rw), sizeof(rw))) return false;
        Tensor r_img, r_aud, g_ref;
        if (!read_tensor_bin(f, r_img, Backend::CUDA) ||
            !read_tensor_bin(f, r_aud, Backend::CUDA) ||
            !read_tensor_bin(f, g_ref, Backend::CUDA)) return false;
        std::vector<int> gtags;
        std::vector<MotionSegment> msegs;
        if (is_v1) {
            Tensor m_ref;
            if (!read_tensor_bin(f, m_ref, Backend::CUDA)) return false;
            int32_t ng = 0, nm = 0;
            if (!f.read(reinterpret_cast<char*>(&ng), sizeof(ng)) || ng <= 0 || ng > 16384) return false;
            gtags.resize(ng);
            if (!f.read(reinterpret_cast<char*>(gtags.data()), size_t(ng) * sizeof(int))) return false;
            if (!f.read(reinterpret_cast<char*>(&nm), sizeof(nm)) || nm < 0 || nm > 16384) return false;
            std::vector<int> mtags(nm);
            if (nm > 0 && !f.read(reinterpret_cast<char*>(mtags.data()), size_t(nm) * sizeof(int))) return false;
            if (m_ref.data()) msegs.push_back({INT32_MAX, std::move(m_ref), std::move(mtags)});
        } else {
            int32_t ng = 0, nseg = 0;
            if (!f.read(reinterpret_cast<char*>(&ng), sizeof(ng)) || ng <= 0 || ng > 16384) return false;
            gtags.resize(ng);
            if (!f.read(reinterpret_cast<char*>(gtags.data()), size_t(ng) * sizeof(int))) return false;
            if (!f.read(reinterpret_cast<char*>(&nseg), sizeof(nseg)) || nseg < 0 || nseg > 256) return false;
            msegs.reserve(nseg);
            for (int32_t s = 0; s < nseg; ++s) {
                int32_t ef = 0, nm = 0;
                Tensor m_ref;
                if (!f.read(reinterpret_cast<char*>(&ef), sizeof(ef)) ||
                    !read_tensor_bin(f, m_ref, Backend::CUDA) ||
                    !f.read(reinterpret_cast<char*>(&nm), sizeof(nm)) || nm < 0 || nm > 16384) return false;
                std::vector<int> mtags(nm);
                if (nm > 0 && !f.read(reinterpret_cast<char*>(mtags.data()), size_t(nm) * sizeof(int))) return false;
                if (m_ref.data()) msegs.push_back({ef, std::move(m_ref), std::move(mtags)});
            }
        }

        cached_session_key = key;
        cached_ref_img_h = rh;
        cached_ref_img_w = rw;
        cached_ref_img_latent = std::move(r_img);
        cached_ref_aud_latent = std::move(r_aud);
        cached_global_refined = std::move(g_ref);
        cached_global_tags = std::move(gtags);
        cached_motion_segments = std::move(msegs);
        return true;
    }

    void save_condition_disk(const std::string& cache_dir, const std::string& key) const {
        if (cache_dir.empty() || key.empty() || !cached_global_refined.data()) return;
        try {
            std::filesystem::create_directories(cache_dir);
            const auto final_path = std::filesystem::path(cache_dir) / (key + ".h3cond");
            const auto tmp_path = std::filesystem::path(cache_dir) / (key + ".h3cond.tmp");
            std::ofstream f(tmp_path, std::ios::binary);
            if (!f) return;
            f.write("H3CD0002", 8);
            const int32_t rh = cached_ref_img_h, rw = cached_ref_img_w;
            f.write(reinterpret_cast<const char*>(&rh), sizeof(rh));
            f.write(reinterpret_cast<const char*>(&rw), sizeof(rw));
            write_tensor_bin(f, cached_ref_img_latent);
            write_tensor_bin(f, cached_ref_aud_latent);
            write_tensor_bin(f, cached_global_refined);
            const int32_t ng = static_cast<int32_t>(cached_global_tags.size());
            f.write(reinterpret_cast<const char*>(&ng), sizeof(ng));
            if (ng > 0) f.write(reinterpret_cast<const char*>(cached_global_tags.data()), size_t(ng) * sizeof(int));
            const int32_t nseg = static_cast<int32_t>(cached_motion_segments.size());
            f.write(reinterpret_cast<const char*>(&nseg), sizeof(nseg));
            for (const auto& seg : cached_motion_segments) {
                const int32_t ef = seg.end_frame;
                f.write(reinterpret_cast<const char*>(&ef), sizeof(ef));
                write_tensor_bin(f, seg.refined);
                const int32_t nm = static_cast<int32_t>(seg.tags.size());
                f.write(reinterpret_cast<const char*>(&nm), sizeof(nm));
                if (nm > 0) f.write(reinterpret_cast<const char*>(seg.tags.data()), size_t(nm) * sizeof(int));
            }
            f.flush();
            if (f) {
                f.close();
                std::filesystem::rename(tmp_path, final_path);
            }
        } catch (...) {
            // Disk cache write failure is non-fatal
        }
    }

    H3VideoVAE& get_resident_video_vae(const std::string& path, int tile_size) {
        if (!resident_video_vae || resident_video_vae_path != path) {
            resident_video_vae.reset();
            resident_video_vae = std::make_unique<H3VideoVAE>(path);
            resident_video_vae_path = path;
        }
        resident_video_vae->set_decode_tile_size(tile_size);
        return *resident_video_vae;
    }

    H3AudioVAE& get_resident_audio_vae(const std::string& path) {
        if (!resident_audio_vae || resident_audio_vae_path != path) {
            resident_audio_vae.reset();
            resident_audio_vae = std::make_unique<H3AudioVAE>(path);
            resident_audio_vae_path = path;
        }
        return *resident_audio_vae;
    }

    void ensure_loaded(const nlohmann::json& req) {
        const auto& models = req.at("models");
        const std::string want_dit = models.at("dit").get<std::string>();
        std::string want_lora;
        float want_strength = 1.0f;
        if (req.contains("loras") && !req.at("loras").empty()) {
            want_lora = req.at("loras").at(0).at("path").get<std::string>();
            want_strength = req.at("loras").at(0).value("strength", 1.0f);
        } else if (models.contains("lora")) {
            want_lora = models.at("lora").get<std::string>();
            want_strength = req.value("lora_strength", 1.0f);
        }
        const std::string want_math = req.value("math_mode", std::string("nvfp4"));
        const std::string want_attn = req.value("attention_backend", std::string("flash-bf16"));
        cuda::set_linear_math_mode(want_math.c_str());
        cuda::set_attention_backend(want_attn.c_str());

        const int cache_mib = req.value("dit_weight_cache_mib", 20480);
        const int reserve_mib = req.value("dit_weight_cache_reserve_mib", 1024);
        const int host_cache_mib = req.value("dit_host_weight_cache_mib", 14336);
        if (dit && dit_path == want_dit && lora_path == want_lora && lora_strength == want_strength) {
            if (cache_mib != active_cache_mib || reserve_mib != active_reserve_mib) {
                dit->set_allow_int8_weight_promotion(false);
                dit->set_weight_cache_budget(size_t(cache_mib) * 1024 * 1024);
                dit->set_weight_cache_reserve(size_t(reserve_mib) * 1024 * 1024);
                if (host_cache_mib > 0) dit->set_host_weight_cache_budget(size_t(host_cache_mib) * 1024 * 1024);
                active_cache_mib = cache_mib;
                active_reserve_mib = reserve_mib;
                int dev = 0; cudaMemPool_t pool = nullptr;
                if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess)
                    cudaMemPoolTrimTo(pool, 0);
            }
            dit->set_mlp_chunk_rows(req.value("mlp_chunk_rows", 0));
            return;
        }
        dit.reset();
        clear_session_cache();
        clear_h3_dwd_cache();
        dit = std::make_unique<H3Transformer>(want_dit);
        if (!want_lora.empty()) dit->load_lora(want_lora, want_strength);
        dit->set_weight_cache_budget(size_t(cache_mib) * 1024 * 1024);
        dit->set_weight_cache_reserve(size_t(reserve_mib) * 1024 * 1024);
        if (host_cache_mib > 0) dit->set_host_weight_cache_budget(size_t(host_cache_mib) * 1024 * 1024);
        dit->set_mlp_chunk_rows(req.value("mlp_chunk_rows", 0));
        active_cache_mib = cache_mib;
        active_reserve_mib = reserve_mib;
        dit_path = want_dit;
        lora_path = want_lora;
        lora_strength = want_strength;
        math_mode = want_math;
        attention_backend = want_attn;
    }

    nlohmann::json run_streaming(const nlohmann::json& req) {
        const auto wall_start = std::chrono::steady_clock::now();
        ensure_loaded(req);

        const bool stream_chunks = req.value("stream_chunks", false);
        const bool skip_disk_rgb = req.value("skip_disk_rgb", false);
        const std::string session_key = req.value("session_cache_key", std::string(""));
        const std::string condition_cache_dir = req.value("condition_cache_dir", std::string(""));
        std::ostream& log_out = stream_chunks ? std::cerr : std::cout;

        const int width = req.at("width"), height = req.at("height");
        const int lh = height / 16, lw = width / 16;
        const int steps = req.value("steps", 2);
        const uint32_t seed = req.value("seed", 42u);
        const std::string schedule = req.value("schedule", std::string("piflow"));
        const std::string sampler = req.value("sampler", std::string("euler"));
        const bool piflow = (schedule == "piflow");
        const bool renoise = (!piflow && sampler == "renoise");
        const bool driving_audio = req.value("driving_audio", false);
        const bool reuse_last_step_kv = req.value("reuse_last_step_kv", false);
        const auto& models = req.at("models");
        const std::string out_dir = req.at("output_dir").get<std::string>();
        std::filesystem::create_directories(out_dir);

        // Determine total chunks & latent frames:
        // For exact 17-frame streaming chunks with DWD, use `num_chunks * 5` latent frames
        // (17 * num_chunks video frames). For VAE mode, support standard `17*n + 5`.
        const bool use_dwd = dit->has_dwd_head() && !req.value("force_vae", false);
        const int frames = req.value("frames", 68);
        int total_lt = 0;
        int total_frames = 0;
        if (use_dwd && frames % 17 == 0 && frames >= 17) {
            total_lt = (frames / 17) * 5;
            total_frames = frames;
        } else if (frames % 17 == 5 && frames >= 22) {
            total_lt = (frames - 5) / 17 * 5 + 2;
            total_frames = frames;
        } else {
            throw std::invalid_argument("Streaming frames must be 17*k (DWD) or 17*k+5");
        }
        const int total_at = int(std::lround(double(total_frames) / 24.0 * 40.0));
        const auto specs = build_chunk_specs(total_lt, total_at, 5);
        const int num_chunks = static_cast<int>(specs.size());

        // 1 & 2. Encode (or reuse RAM / disk cached) portrait/audio conditions & Qwen3-VL text embeddings
        const auto cond_t0 = std::chrono::steady_clock::now();
        bool cache_hit = !session_key.empty() && session_key == cached_session_key && cached_global_refined.data() != nullptr;
        bool disk_cache_hit = false;
        if (!cache_hit && !session_key.empty() && !condition_cache_dir.empty()) {
            if (try_load_condition_disk(condition_cache_dir, session_key)) {
                cache_hit = true;
                disk_cache_hit = true;
                log_out << "Loaded portrait/Qwen3-VL condition cache from disk: " << session_key << ".h3cond\n" << std::flush;
            }
        }
        Tensor ref_img_latent, ref_aud_latent;
        int ref_img_h = 0, ref_img_w = 0;
        if (cache_hit) {
            ref_img_latent = cached_ref_img_latent;
            ref_aud_latent = cached_ref_aud_latent;
            ref_img_h = cached_ref_img_h;
            ref_img_w = cached_ref_img_w;
        } else {
            const std::string cond_vae_path = models.contains("condition_vae")
                ? models.at("condition_vae").get<std::string>()
                : models.at("video_vae").get<std::string>();
            if (req.contains("visual_conditions")) {
                H3VideoVAE vae_enc(cond_vae_path);
                for (const auto& entry : req.at("visual_conditions")) {
                    const std::string kind = entry.value("kind", std::string("image"));
                    if (kind != "audio") {
                        ref_img_latent = vae_enc.encode_image(read_rgb_file(entry), false);
                        ref_img_h = ref_img_latent.size(1);
                        ref_img_w = ref_img_latent.size(2);
                        const float ct = req.value("visual_cond_timestep", 0.999f);
                        std::mt19937 crng(seed);
                        std::normal_distribution<float> cnorm;
                        auto* z = static_cast<float*>(ref_img_latent.data());
                        for (int t = 0; t < ref_img_latent.size(0); ++t)
                            for (int y = 0; y < ref_img_h; y += 2)
                                for (int x = 0; x < ref_img_w; x += 2)
                                    for (int ch = 0; ch < 24; ++ch)
                                        for (int dy = 0; dy < 2; ++dy)
                                            for (int dx = 0; dx < 2; ++dx) {
                                                const int i = ((t * ref_img_h + y + dy) * ref_img_w + x + dx) * 24 + ch;
                                                z[i] = ct * z[i] + (1.f - ct) * cnorm(crng);
                                            }
                        ref_img_latent = ref_img_latent.to_cuda();
                    }
                    if (entry.contains("pcm")) {
                        const int samples = entry.at("samples");
                        Tensor pcm({2, samples}, DataType::FP32, Backend::CPU);
                        std::ifstream f(entry.at("pcm").get<std::string>(), std::ios::binary);
                        f.read(static_cast<char*>(pcm.data()), pcm.size_bytes());
                        auto& aenc = get_resident_audio_vae(models.at("audio_vae"));
                        ref_aud_latent = aenc.encode(pcm).to_cuda();
                    }
                }
            }
        }
        Tensor driving_audio_latent;
        if (driving_audio) {
            const int samples = (int(std::ceil(double(total_frames) / 24.0 * 32000.0)) + 799) / 800 * 800;
            Tensor pcm({2, samples}, DataType::FP32, Backend::CPU);
            std::ifstream f(req.at("source_audio_pcm").get<std::string>(), std::ios::binary);
            f.read(static_cast<char*>(pcm.data()), pcm.size_bytes());
            auto& aenc = get_resident_audio_vae(models.at("audio_vae"));
            driving_audio_latent = aenc.encode(pcm);
        }
        const double cond_encode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - cond_t0).count();

        // 2. Encode global + motion text via Qwen3-VL + H3 token refiner
        const auto text_t0 = std::chrono::steady_clock::now();
        std::vector<int> global_tags;
        Tensor global_refined;
        std::vector<MotionSegment> motion_segments;
        if (cache_hit) {
            global_refined = cached_global_refined;
            global_tags = cached_global_tags;
            motion_segments = cached_motion_segments;
        } else {
            std::vector<H3TextEncoder::VisualInput> visual_inputs;
            Tensor qwen_positions;
            if (req.contains("vision_spans") && req.contains("qwen_positions")) {
                H3VisionEncoder vision(models.at("text_encoder"));
                for (const auto& span : req.at("vision_spans")) {
                    const int idx = span.at("condition_index");
                    auto res = vision.encode(read_rgb_file(span.contains("rgb") ? span : req.at("visual_conditions").at(idx)));
                    H3TextEncoder::VisualInput item;
                    item.start = span.at("start");
                    item.embeddings = res.embeddings;
                    item.deepstack = res.deepstack;
                    visual_inputs.push_back(std::move(item));
                }
                const auto pos_rows = req.at("qwen_positions").get<std::vector<std::vector<float>>>();
                qwen_positions = Tensor({int64_t(pos_rows.size()), 3}, DataType::FP32, Backend::CPU);
                for (size_t i = 0; i < pos_rows.size(); ++i)
                    for (int d = 0; d < 3; ++d)
                        static_cast<float*>(qwen_positions.data())[i * 3 + d] = pos_rows[i][d];
                qwen_positions = qwen_positions.to_cuda();
            }
            const auto global_ids = req.at("tokens").get<std::vector<int>>();
            global_tags = req.value("text_tags", std::vector<int>(global_ids.size(), 1));
            {
                H3TextEncoder encoder(models.at("text_encoder"));
                encoder.set_weight_loading(req.value("qwen_weight_loading", std::string("mmap")));
                auto g_emb = encoder.encode(global_ids, {}, visual_inputs, qwen_positions.data() ? &qwen_positions : nullptr);
                global_refined = dit->refine_text(g_emb);
                if (req.contains("motion_segments") && req.at("motion_segments").is_array() &&
                    !req.at("motion_segments").empty()) {
                    for (const auto& seg_json : req.at("motion_segments")) {
                        const auto m_ids = seg_json.at("tokens").get<std::vector<int>>();
                        if (m_ids.empty()) continue;
                        MotionSegment seg;
                        seg.end_frame = seg_json.value("end_frame", INT32_MAX);
                        seg.tags.assign(m_ids.size(), 1);
                        auto m_emb = encoder.encode(m_ids);
                        seg.refined = dit->refine_text(m_emb);
                        motion_segments.push_back(std::move(seg));
                    }
                } else if (req.contains("motion_tokens")) {
                    const auto m_ids = req.at("motion_tokens").get<std::vector<int>>();
                    if (!m_ids.empty()) {
                        MotionSegment seg;
                        seg.end_frame = INT32_MAX;
                        seg.tags.assign(m_ids.size(), 1);
                        auto m_emb = encoder.encode(m_ids);
                        seg.refined = dit->refine_text(m_emb);
                        motion_segments.push_back(std::move(seg));
                    }
                }
            }
            visual_inputs.clear();
            qwen_positions = Tensor();
            if (!session_key.empty()) {
                cached_session_key = session_key;
                cached_ref_img_latent = ref_img_latent;
                cached_ref_aud_latent = ref_aud_latent;
                cached_ref_img_h = ref_img_h;
                cached_ref_img_w = ref_img_w;
                cached_global_refined = global_refined;
                cached_global_tags = global_tags;
                cached_motion_segments = motion_segments;
                if (!condition_cache_dir.empty()) {
                    save_condition_disk(condition_cache_dir, session_key);
                    log_out << "Saved portrait/Qwen3-VL condition cache to disk: " << session_key << ".h3cond\n" << std::flush;
                }
            }
        }
        const double text_encode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - text_t0).count();
        const double vram_after_cond_mib = h3_vram_used_mib();

        // 3. Prefill GLOBAL + REFERENCE + MOTION PROMPT into Causal KV-Cache (once per session!)
        const auto prefill_t0 = std::chrono::steady_clock::now();
        H3Transformer::KVCache kv_cache;
        const int n_global = static_cast<int>(global_refined.size(0));
        Tensor global_pos({n_global, 3}, DataType::FP32, Backend::CPU);
        std::memset(global_pos.data(), 0, global_pos.size_bytes());
        for (int i = 0; i < n_global; ++i) static_cast<float*>(global_pos.data())[i * 3] = float(i);
        dit->prefill_kv(global_refined, {1.0f}, global_tags, global_pos, Tensor(), kv_cache, "global", {}, true);

        // Reference block: [ref_video_rows | ref_audio_rows]
        Tensor ref_v_emb = dit->embed_video_patches(ref_img_latent);
        const int n_ref_v = static_cast<int>(ref_v_emb.size(0));
        Tensor ref_a_emb;
        int n_ref_a = 0;
        if (ref_aud_latent.data()) {
            ref_a_emb = dit->embed_audio_patches(ref_aud_latent);
            n_ref_a = static_cast<int>(ref_a_emb.size(0));
        }
        Tensor ref_hidden({n_ref_v + n_ref_a, 5376}, DataType::FP32, Backend::CUDA);
        cudaMemcpy(ref_hidden.data(), ref_v_emb.data(), ref_v_emb.size_bytes(), cudaMemcpyDeviceToDevice);
        if (n_ref_a > 0) {
            cudaMemcpy(static_cast<float*>(ref_hidden.data()) + int64_t(n_ref_v) * 5376,
                       ref_a_emb.data(), ref_a_emb.size_bytes(), cudaMemcpyDeviceToDevice);
        }
        Tensor ref_pos({n_ref_v + n_ref_a, 3}, DataType::FP32, Backend::CPU);
        std::memset(ref_pos.data(), 0, ref_pos.size_bytes());
        {
            auto* rp = static_cast<float*>(ref_pos.data());
            const double ca = std::sqrt(double(ref_img_h) * ref_img_w);
            int r = 0;
            for (int y = 0; y < ref_img_h / 2; ++y)
                for (int x = 0; x < ref_img_w / 2; ++x) {
                    rp[r * 3 + 0] = float(n_global);
                    rp[r * 3 + 1] = float(((1.0 - ref_img_h / ca) * 0.5 + y * 2.0 / ca) * 32.0);
                    rp[r * 3 + 2] = float(((1.0 - ref_img_w / ca) * 0.5 + x * 2.0 / ca) * 32.0);
                    ++r;
                }
            if (n_ref_a > 0) {
                const double ta = std::sqrt(double(lh) * lw);
                const float low = float(((1.0 - lw / ta) * 0.5) * 32.0);
                const float high = float(((1.0 - lw / ta) * 0.5 + (lw / 2 - 1) * 2.0 / ta) * 32.0);
                const int ref_at = ref_aud_latent.size(1);
                for (int ch = 0; ch < 2; ++ch)
                    for (int t = 0; t < ref_at; ++t) {
                        rp[r * 3 + 0] = float(n_global + 1 + t);
                        rp[r * 3 + 2] = ch ? high : low;
                        ++r;
                    }
            }
        }
        std::vector<float> ref_ts = {req.value("visual_cond_timestep", 0.999f), 1.0f};
        std::vector<int> ref_mods(n_ref_v + n_ref_a, 0);
        for (int i = 0; i < n_ref_a; ++i) ref_mods[n_ref_v + i] = 5; // timestep[1]=1.0, AUDIO_TAG=2
        dit->prefill_kv(ref_hidden, ref_ts, ref_mods, ref_pos, global_pos, kv_cache, "reference", {"global"}, true);

        std::vector<std::string> motion_keys;
        std::vector<Tensor> motion_pos_list;
        if (!motion_segments.empty()) {
            auto fixed_pos = concat_positions_cpu({global_pos, ref_pos});
            motion_keys.reserve(motion_segments.size());
            motion_pos_list.reserve(motion_segments.size());
            for (size_t s = 0; s < motion_segments.size(); ++s) {
                const auto& seg = motion_segments[s];
                const int nm = static_cast<int>(seg.refined.size(0));
                Tensor mpos({nm, 3}, DataType::FP32, Backend::CPU);
                std::memset(mpos.data(), 0, mpos.size_bytes());
                for (int i = 0; i < nm; ++i) static_cast<float*>(mpos.data())[i * 3] = float(20480 + i);
                const std::string key = "prompt_" + std::to_string(s);
                dit->prefill_kv(seg.refined, {1.0f}, seg.tags, mpos, fixed_pos,
                                kv_cache, key, {"global", "reference"}, true);
                motion_keys.push_back(key);
                motion_pos_list.push_back(std::move(mpos));
            }
        }
        cudaDeviceSynchronize();
        const double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_t0).count();
        const double vram_after_prefill_mib = h3_vram_used_mib();
        double vram_chunk_peak_mib = vram_after_prefill_mib;

        // 4. Streaming 17-frame causal chunk generation loop
        const float pi_max_t = req.value("pi_max_raw_t", 1.0f);
        const float pi_final = req.value("pi_final_step_size_scale", 0.5f);
        const auto sv = piflow
            ? piflow_schedule(steps, req.value("video_shift", 12.f), pi_max_t, pi_final)
            : noise_schedule(steps, req.value("video_shift", 5.f), schedule);
        const auto sa = piflow
            ? piflow_schedule(steps, req.value("audio_shift", 3.f), pi_max_t, pi_final)
            : noise_schedule(steps, req.value("audio_shift", 3.f), schedule);

        const int sink_chunk_num = std::max(0, req.value("sink_chunk_num", 1));
        const int latest_chunk_num = std::max(1, req.value("latest_chunk_num", 2));
        const int audio_latest_chunk_num = std::max(1, req.value("audio_latest_chunk_num", 7));
        constexpr int max_rope_offset = 7;
        constexpr double media_origin = 30000.0;

        std::mt19937 rng(seed);
        std::mt19937_64 renoise_rng(uint64_t(seed) ^ 0x9e3779b97f4a7c15ULL);
        std::normal_distribution<float> normal;

        Tensor all_video_latents({total_lt, lh, lw, 24}, DataType::FP32, Backend::CPU);
        Tensor all_audio_latents({2, total_at, 32}, DataType::FP32, Backend::CPU);
        std::vector<uint8_t> streamed_rgb;
        if (!skip_disk_rgb) streamed_rgb.reserve(size_t(total_frames) * height * width * 3);

        // Resident FAST8 Video VAE streaming state (bit-exact 7-latent window / 5-stride overlap blend).
        const int vae_windows = !use_dwd ? std::max(1, (total_frames - 5) / 17) : 0;
        const int vae_tile_size = req.value("video_vae_tile_size", 16);
        const bool async_vae = !use_dwd && req.value("async_vae", true);
        H3VideoVAE* active_vae = nullptr;
        if (!use_dwd) {
            active_vae = &get_resident_video_vae(models.at("video_vae"), vae_tile_size);
            // Pre-upload decoder weights & tile RoPE tables on stream 0 so the
            // async worker stream never mutates device_weights_ concurrently.
            active_vae->warmup_decoder_weights(7, std::min(lh, vae_tile_size), std::min(lw, vae_tile_size));
            if (async_vae) {
                int dev_id = 0;
                cudaGetDevice(&dev_id);
                async_vae_worker.start(dev_id);
                async_vae_worker.reset_request_stats();
            }
        }
        struct AsyncVaeDrainGuard {
            AsyncVaeWorker* w = nullptr;
            ~AsyncVaeDrainGuard() {
                if (w) {
                    try { w->wait_idle(); } catch (...) {}
                }
            }
        } vae_drain_guard{async_vae ? &async_vae_worker : nullptr};
        int vae_win_idx = 0;
        int vae_emitted = 0;
        Tensor vae_overlap;
        double vae_decode_s = 0.0;
        double vae_drain_s = 0.0;
        const size_t latent_frame_elems = size_t(lh) * lw * 24;

        const auto ftimes_all = temporal_position_grid(total_lt, media_origin);
        nlohmann::json chunk_reports = nlohmann::json::array();
        double ttff_s = 0.0;
        bool ttff_recorded = false;
        std::unique_ptr<AsyncChunkWriter> async_writer;
        if (stream_chunks) async_writer = std::make_unique<AsyncChunkWriter>();
        const auto loop_t0 = std::chrono::steady_clock::now();

        // Build official SenseNova-Realita StreamingPlan segment schedule & RoPE/sink policy.
        std::vector<int> chunk_segment(num_chunks, 0);
        std::vector<int> segment_starts;
        if (!motion_segments.empty()) {
            int pix = 0;
            for (int c = 0; c < num_chunks; ++c) {
                int seg_idx = static_cast<int>(motion_segments.size()) - 1;
                for (size_t s = 0; s < motion_segments.size(); ++s) {
                    if (pix <= motion_segments[s].end_frame) {
                        seg_idx = static_cast<int>(s);
                        break;
                    }
                }
                chunk_segment[c] = seg_idx;
                pix += specs[c].video_frames;
            }
            // Collect segment start chunk indices (matching StreamingPlan.segment_starts)
            int cur_seg = -1;
            for (int c = 0; c < num_chunks; ++c) {
                if (chunk_segment[c] != cur_seg) {
                    cur_seg = chunk_segment[c];
                    while (static_cast<int>(segment_starts.size()) <= cur_seg)
                        segment_starts.push_back(c);
                }
            }
        }
        if (segment_starts.empty()) segment_starts.push_back(0);
        const bool has_multi_segment = segment_starts.size() > 1;

        auto segment_sink_indices = [&](int seg) -> std::vector<int> {
            std::vector<int> sinks;
            if (seg <= 0) {
                const int end = (segment_starts.size() > 1) ? segment_starts[1] : num_chunks;
                for (int i = 0; i < std::min(sink_chunk_num, end); ++i) sinks.push_back(i);
            } else {
                const int start = segment_starts[std::min(seg, static_cast<int>(segment_starts.size()) - 1)];
                for (int i = std::max(0, start - sink_chunk_num); i < start; ++i) sinks.push_back(i);
            }
            return sinks;
        };

        auto rope_shift_for = [&](int chunk_idx, int current_idx) -> double {
            const int seg = chunk_segment[current_idx];
            const auto sinks = segment_sink_indices(seg);
            const int seg_start = segment_starts[std::min(seg, static_cast<int>(segment_starts.size()) - 1)];
            const int origin = sinks.empty() ? seg_start : sinks.front();
            const double segment_shift = ftimes_all[specs[0].frame_start] - ftimes_all[specs[origin].frame_start];
            const bool in_sinks = std::find(sinks.begin(), sinks.end(), chunk_idx) != sinks.end();
            if (in_sinks || (current_idx - origin) <= max_rope_offset) return segment_shift;
            const int max_slot = std::min(num_chunks - 1, origin + max_rope_offset);
            const double max_time = ftimes_all[specs[max_slot].frame_start] + segment_shift;
            const double cur_time = ftimes_all[specs[current_idx].frame_start];
            return max_time - cur_time;
        };

        for (int c = 0; c < num_chunks; ++c) {
            const auto c_t0 = std::chrono::steady_clock::now();
            const auto& sp = specs[c];
            const int clt = sp.frame_end - sp.frame_start;
            const int cat = sp.audio_end - sp.audio_start;
            const int seg = chunk_segment[c];
            const int seg_start = segment_starts[std::min(seg, static_cast<int>(segment_starts.size()) - 1)];
            const auto sinks = segment_sink_indices(seg);

            // Build history keys & positions per official SenseNova-Realita StreamingPlan policy:
            // At a segment boundary (c == seg_start), attend ONLY to the boundary sink chunk(s)
            // so the new segment cleanly initiates its own dialogue and action.
            std::set<int> full_hist, aud_hist;
            for (int i : sinks) if (i < c) full_hist.insert(i);
            if (c != seg_start) {
                for (int i = std::max(0, c - latest_chunk_num + 1); i < c; ++i) full_hist.insert(i);
                for (int i = std::max(0, c - audio_latest_chunk_num + 1); i < c; ++i) aud_hist.insert(i);
            }
            std::set<int> union_hist = full_hist;
            union_hist.insert(aud_hist.begin(), aud_hist.end());

            std::vector<std::string> clean_keys = {"global", "reference"};
            std::vector<Tensor> clean_pos_parts = {global_pos, ref_pos};
            std::vector<std::string> noisy_keys = {"global", "reference"};
            std::vector<Tensor> noisy_pos_parts = {global_pos, ref_pos};
            if (!motion_segments.empty()) {
                noisy_keys.push_back(motion_keys[seg]);
                noisy_pos_parts.push_back(motion_pos_list[seg]);
            }
            for (int h : union_hist) {
                const bool is_full = full_hist.contains(h);
                const std::string key = (is_full ? "chunk_" : "audio_chunk_") + std::to_string(h);
                auto hpos = build_chunk_positions(specs[h], lh, lw, media_origin, rope_shift_for(h, c));
                if (!is_full) {
                    const int hnv = (specs[h].frame_end - specs[h].frame_start) * (lh / 2) * (lw / 2);
                    const int hna = 2 * (specs[h].audio_end - specs[h].audio_start);
                    Tensor apos({hna, 3}, DataType::FP32, Backend::CPU);
                    std::memcpy(apos.data(), static_cast<const float*>(hpos.data()) + int64_t(hnv) * 3, apos.size_bytes());
                    hpos = std::move(apos);
                }
                clean_keys.push_back(key);
                clean_pos_parts.push_back(hpos);
                noisy_keys.push_back(key);
                noisy_pos_parts.push_back(hpos);
            }
            Tensor clean_prefix_pos = concat_positions_cpu(clean_pos_parts);
            Tensor noisy_prefix_pos = concat_positions_cpu(noisy_pos_parts);
            Tensor chunk_pos = build_chunk_positions(sp, lh, lw, media_origin, rope_shift_for(c, c));

            // Initialize chunk noise (or clean driving audio)
            Tensor cv({clt, lh, lw, 24}, DataType::FP32, Backend::CPU);
            Tensor ca({2, cat, 32}, DataType::FP32, Backend::CPU);
            for (int64_t i = 0; i < cv.numel(); ++i) static_cast<float*>(cv.data())[i] = normal(rng) * (piflow ? sv.front() : 1.0f);
            if (driving_audio) {
                for (int ch = 0; ch < 2; ++ch) {
                    const float* src = static_cast<const float*>(driving_audio_latent.data()) + (size_t(ch) * driving_audio_latent.size(1) + sp.audio_start) * 32;
                    float* dst = static_cast<float*>(ca.data()) + size_t(ch) * cat * 32;
                    std::memcpy(dst, src, size_t(cat) * 32 * sizeof(float));
                }
            } else {
                for (int64_t i = 0; i < ca.numel(); ++i) static_cast<float*>(ca.data())[i] = normal(rng) * (piflow ? sa.front() : 1.0f);
            }

            // Denoise this 17-frame chunk
            const auto d_t0 = std::chrono::steady_clock::now();
            // When multiple segments exist, segment_shift changes across segment boundaries so
            // stored KVs must stay un-RoPEd and be rotated dynamically per chunk.
            const bool can_persist_roped = !has_multi_segment && ((num_chunks <= max_rope_offset + 1) || (c == 0));
            Tensor dev_v = cv.to_cuda(), dev_a = ca.to_cuda();
            for (int s = 0; s < steps; ++s) {
                dit->capture_dwd_features(use_dwd && s == steps - 1);
                const bool persist_now = reuse_last_step_kv && (c + 1 < num_chunks) && (s == steps - 1);
                auto pred = dit->forward_chunk_kv(
                    dev_v, dev_a, 1.0f - sv[s], driving_audio ? 1.0f : (1.0f - sa[s]),
                    chunk_pos, noisy_prefix_pos, kv_cache,
                    persist_now ? ("chunk_" + std::to_string(c)) : "noisy",
                    noisy_keys, persist_now, false, persist_now ? can_persist_roped : false);
                if (renoise) {
                    const uint64_t rseed = uint64_t(seed) ^ 0x9e3779b97f4a7c15ULL;
                    cuda::h3_renoise_inplace_gpu(dev_v, pred.video, sv[s], sv[s + 1],
                                                 rseed, uint64_t(c) * 16ULL + uint64_t(s) * 2ULL);
                    if (!driving_audio) {
                        cuda::h3_renoise_inplace_gpu(dev_a, pred.audio, sa[s], sa[s + 1],
                                                     rseed, uint64_t(c) * 16ULL + uint64_t(s) * 2ULL + 1ULL);
                    }
                } else {
                    cuda::h3_euler_inplace(dev_v, pred.video, sv[s] - sv[s + 1]);
                    if (!driving_audio) cuda::h3_euler_inplace(dev_a, pred.audio, sa[s] - sa[s + 1]);
                }
            }
            cudaStreamSynchronize(nullptr);
            const double denoise_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - d_t0).count();

            // Commit clean chunk into KV-cache (skip on last chunk or when reused from final denoise step!)
            double kv_commit_s = 0.0;
            if (c + 1 < num_chunks) {
                const auto kv_t0 = std::chrono::steady_clock::now();
                if (!reuse_last_step_kv) {
                    dit->capture_dwd_features(false);
                    dit->forward_chunk_kv(dev_v, dev_a, 1.0f, 1.0f, chunk_pos, clean_prefix_pos,
                                          kv_cache, "chunk_" + std::to_string(c), clean_keys,
                                          true, true, can_persist_roped);
                }
                // Prune expired chunks for c + 1 (preserving upcoming segment boundary sinks)
                const int nxt = c + 1;
                const int nxt_seg = chunk_segment[nxt];
                std::set<int> keep_full, keep_aud;
                for (int i : segment_sink_indices(nxt_seg)) if (i < nxt) keep_full.insert(i);
                if (nxt_seg + 1 < static_cast<int>(segment_starts.size())) {
                    for (int i : segment_sink_indices(nxt_seg + 1)) if (i < nxt) keep_full.insert(i);
                }
                for (int i = std::max(0, nxt - latest_chunk_num + 1); i < nxt; ++i) keep_full.insert(i);
                for (int i = std::max(0, nxt - audio_latest_chunk_num + 1); i < nxt; ++i)
                    if (!keep_full.contains(i)) keep_aud.insert(i);
                for (int i = 0; i < nxt; ++i) {
                    const std::string ck = "chunk_" + std::to_string(i);
                    const std::string ak = "audio_chunk_" + std::to_string(i);
                    if (kv_cache.has_entry(ck) && !keep_full.contains(i)) {
                        if (keep_aud.contains(i)) {
                            const int inv = (specs[i].frame_end - specs[i].frame_start) * (lh / 2) * (lw / 2);
                            const int ina = 2 * (specs[i].audio_end - specs[i].audio_start);
                            kv_cache.keep_audio_slice(ck, ak, inv, ina);
                        } else {
                            kv_cache.erase_entry(ck);
                        }
                    }
                    if (kv_cache.has_entry(ak) && !keep_aud.contains(i)) {
                        kv_cache.erase_entry(ak);
                    }
                }
                if (!reuse_last_step_kv) cudaStreamSynchronize(nullptr);
                kv_commit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - kv_t0).count();
            }

            // Copy chunk latents into full buffers
            auto cv_done = dev_v.to_cpu(), ca_done = dev_a.to_cpu();
            std::memcpy(static_cast<float*>(all_video_latents.data()) + size_t(sp.frame_start) * latent_frame_elems,
                        cv_done.data(), cv_done.size_bytes());
            for (int ch = 0; ch < 2; ++ch) {
                std::memcpy(static_cast<float*>(all_audio_latents.data()) + (size_t(ch) * total_at + sp.audio_start) * 32,
                            static_cast<const float*>(ca_done.data()) + size_t(ch) * cat * 32,
                            size_t(cat) * 32 * sizeof(float));
            }

            // Immediate per-chunk pixel decode (DWD head OR resident streaming FAST8 VAE!)
            double decode_s = 0.0;
            if (use_dwd) {
                std::vector<uint8_t> chunk_rgb;
                const auto dec_t0 = std::chrono::steady_clock::now();
                auto h_feat = dit->take_dwd_hidden(), t_feat = dit->take_dwd_time();
                auto pixels = decode_h3_dwd(dit->dwd_adapter_path(), h_feat, t_feat, clt, lh, lw, sp.video_frames);
                const auto* vals = static_cast<const float*>(pixels.data());
                if (stream_chunks) {
                    chunk_rgb.resize(pixels.numel());
                    for (int64_t i = 0; i < pixels.numel(); ++i)
                        chunk_rgb[i] = static_cast<uint8_t>(std::clamp(vals[i] * 255.0f + 0.5f, 0.0f, 255.0f));
                }
                if (!skip_disk_rgb) {
                    const size_t base_off = streamed_rgb.size();
                    streamed_rgb.resize(base_off + pixels.numel());
                    if (!chunk_rgb.empty()) {
                        std::memcpy(streamed_rgb.data() + base_off, chunk_rgb.data(), chunk_rgb.size());
                    } else {
                        for (int64_t i = 0; i < pixels.numel(); ++i)
                            streamed_rgb[base_off + i] = static_cast<uint8_t>(std::clamp(vals[i] * 255.0f + 0.5f, 0.0f, 255.0f));
                    }
                }
                decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dec_t0).count();
                if (!ttff_recorded) {
                    ttff_s = prefill_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_t0).count();
                    ttff_recorded = true;
                }
                if (stream_chunks) {
                    nlohmann::json ev = {
                        {"event", "chunk"}, {"chunk", c}, {"frames", sp.video_frames},
                        {"rgb_bytes", chunk_rgb.size()}, {"denoise_s", denoise_s},
                        {"kv_commit_s", kv_commit_s}, {"decode_s", decode_s}
                    };
                    async_writer->push_vec(ev.dump(), std::move(chunk_rgb));
                }
            } else {
                // Streaming FAST8 VAE: emit each 7-latent window as soon as its latents are ready
                // (first 17 pixel frames emit right after chunk 1 — bit-exact with full decode()).
                const auto* all_lat = static_cast<const float*>(all_video_latents.data());
                while (vae_win_idx < vae_windows &&
                       (sp.frame_end >= vae_win_idx * 5 + 7 || c + 1 == num_chunks)) {
                    const auto dec_t0 = std::chrono::steady_clock::now();
                    Tensor win7({7, lh, lw, 24}, DataType::FP32, Backend::CPU);
                    for (int j = 0; j < 7; ++j) {
                        const int src_f = std::min(vae_win_idx * 5 + j, total_lt - 1);
                        std::memcpy(static_cast<float*>(win7.data()) + size_t(j) * latent_frame_elems,
                                    all_lat + size_t(src_f) * latent_frame_elems,
                                    latent_frame_elems * sizeof(float));
                    }
                    const bool is_last_win = (vae_win_idx + 1 == vae_windows);
                    const int max_win_f = total_frames - vae_emitted;
                    const int expect_take = std::min(17, max_win_f);
                    const int expect_tail = (is_last_win && expect_take < max_win_f) ? std::min(5, max_win_f - expect_take) : 0;
                    const int expect_emit = expect_take + expect_tail;
                    if (async_vae) {
                        AsyncVaeWorker::Job job;
                        job.vae = active_vae;
                        job.win7 = std::move(win7);
                        job.win_idx = vae_win_idx;
                        job.is_last = is_last_win;
                        job.max_frames = max_win_f;
                        job.attn_backend = attention_backend;
                        job.denoise_s = denoise_s;
                        job.kv_commit_s = kv_commit_s;
                        job.stream_chunks = stream_chunks;
                        job.skip_disk_rgb = skip_disk_rgb;
                        job.streamed_rgb = &streamed_rgb;
                        job.prefill_s = prefill_s;
                        job.loop_t0 = loop_t0;
                        async_vae_worker.submit(std::move(job));
                        const double wait_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dec_t0).count();
                        decode_s += wait_s;
                        vae_emitted += expect_emit;
                        ++vae_win_idx;
                        if (async_vae_worker.completed_windows() >= 1) {
                            dit->set_allow_int8_weight_promotion(true);
                        }
                    } else {
                        auto rgb_u8 = active_vae->decode_streaming_window_rgb24(
                            win7, vae_overlap, is_last_win, max_win_f);
                        const int emit_f = static_cast<int>(rgb_u8.size(0));
                        const auto* rgb_ptr = static_cast<const uint8_t*>(rgb_u8.data());
                        const size_t rgb_bytes = rgb_u8.size_bytes();
                        if (!skip_disk_rgb) {
                            const size_t base_off = streamed_rgb.size();
                            streamed_rgb.resize(base_off + rgb_bytes);
                            std::memcpy(streamed_rgb.data() + base_off, rgb_ptr, rgb_bytes);
                        }
                        const double win_dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dec_t0).count();
                        decode_s += win_dec_s;
                        vae_decode_s += win_dec_s;
                        if (!ttff_recorded) {
                            ttff_s = prefill_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_t0).count();
                            ttff_recorded = true;
                        }
                        if (stream_chunks) {
                            nlohmann::json ev = {
                                {"event", "chunk"}, {"chunk", vae_win_idx}, {"frames", emit_f},
                                {"rgb_bytes", rgb_bytes}, {"denoise_s", denoise_s},
                                {"kv_commit_s", kv_commit_s}, {"decode_s", win_dec_s}
                            };
                            async_writer->push_tensor(ev.dump(), std::move(rgb_u8));
                        }
                        vae_emitted += emit_f;
                        ++vae_win_idx;
                        // Once resident FAST8 VAE has completed its first window, VRAM residency is exact:
                        // enable reserve-guarded in-place NVFP4 -> INT8 promotion for subsequent chunks.
                        if (vae_win_idx == 1) dit->set_allow_int8_weight_promotion(true);
                    }
                }
            }
            const double c_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - c_t0).count();
            vram_chunk_peak_mib = std::max(vram_chunk_peak_mib, h3_vram_used_mib());
            const double fps = sp.video_frames / std::max(c_tot, 1e-6);
            log_out << "chunk " << (c + 1) << "/" << num_chunks
                    << " (" << sp.video_frames << "f): denoise=" << denoise_s
                    << "s kv=" << kv_commit_s << "s dec=" << decode_s
                    << "s total=" << c_tot << "s (" << fps << " fps)\n" << std::flush;
            chunk_reports.push_back({
                {"chunk", c}, {"frames", sp.video_frames},
                {"denoise_s", denoise_s}, {"kv_commit_s", kv_commit_s},
                {"decode_s", decode_s}, {"total_s", c_tot}, {"fps", fps}
            });
        }
        if (async_vae) {
            const auto drain_t0 = std::chrono::steady_clock::now();
            async_vae_worker.wait_idle();
            vae_drain_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - drain_t0).count();
            vae_decode_s = async_vae_worker.total_vae_s();
            if (async_vae_worker.ttff_recorded()) {
                ttff_s = async_vae_worker.ttff_s();
                ttff_recorded = true;
            }
            cudaDeviceSynchronize();
        }
        if (async_writer) async_writer->finish();
        const double stream_loop_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_t0).count();
        const double e2e_stream_fps = total_frames / std::max(stream_loop_s, 1e-6);
        kv_cache.clear();
        cuda::clear_h3_kv_workspace();
        {
            int dev = 0; cudaMemPool_t pool = nullptr;
            if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess)
                cudaMemPoolTrimTo(pool, 0);
        }

        if (!skip_disk_rgb) {
            std::ofstream raw(out_dir + "/video.rgb", std::ios::binary);
            raw.write(reinterpret_cast<const char*>(streamed_rgb.data()), streamed_rgb.size());
        }

        // Decode audio (skipped for RefA2V driving_audio!)
        double audio_decode_s = 0.0;
        if (!driving_audio && models.contains("audio_vae")) {
            const auto at0 = std::chrono::steady_clock::now();
            auto& avae = get_resident_audio_vae(models.at("audio_vae"));
            auto pcm = avae.decode(all_audio_latents);
            const int samples = int(std::lround(double(total_frames) / 24.0 * 32000.0));
            write_wav_file(out_dir + "/audio.wav", pcm, samples);
            audio_decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - at0).count();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        // Steady-state chunk average (chunks 1..N-1 if multi-chunk, else chunk 0)
        double steady_chunk_s = 0.0;
        int steady_frames = 0, steady_cnt = 0;
        for (int c = (num_chunks > 1 ? 1 : 0); c < num_chunks; ++c) {
            steady_chunk_s += chunk_reports[c]["total_s"].get<double>();
            steady_frames += chunk_reports[c]["frames"].get<int>();
            ++steady_cnt;
        }
        const double steady_fps = steady_cnt ? (steady_frames / std::max(steady_chunk_s, 1e-6)) : 0.0;

        nlohmann::json report = {
            {"event", "done"},
            {"status", "streaming_complete"},
            {"session_cache_hit", cache_hit},
            {"disk_cache_hit", disk_cache_hit},
            {"streaming_vae", !use_dwd}, {"async_vae", async_vae},
            {"width", width}, {"height", height}, {"frames", total_frames}, {"chunks", num_chunks},
            {"steps", steps}, {"math_mode", math_mode}, {"nvfp4_backend", dit->active_nvfp4_backend()},
            {"use_dwd", use_dwd}, {"driving_audio", driving_audio},
            {"condition_encode_s", cond_encode_s}, {"text_encode_s", text_encode_s},
            {"prefill_s", prefill_s}, {"ttff_s", ttff_s},
            {"vae_decode_s", vae_decode_s}, {"vae_drain_s", vae_drain_s}, {"audio_decode_s", audio_decode_s},
            {"stream_loop_s", stream_loop_s}, {"e2e_stream_fps", e2e_stream_fps},
            {"wall_s", wall_s}, {"steady_chunk_fps", steady_fps},
            {"dit_resident_gib", double(dit->weight_cache_bytes()) / (1024.0 * 1024.0 * 1024.0)},
            {"dit_cache_hits", dit->weight_cache_hits()},
            {"dit_cache_uploads", dit->weight_cache_uploads()},
            {"vram_mib", {
                {"after_cond", vram_after_cond_mib},
                {"after_prefill", vram_after_prefill_mib},
                {"chunk_peak", vram_chunk_peak_mib},
                {"peak", std::max({vram_after_cond_mib, vram_after_prefill_mib, vram_chunk_peak_mib})}
            }},
            {"chunk_reports", chunk_reports}
        };
        std::ofstream(out_dir + "/streaming_metrics.json") << report.dump(2) << '\n';
        return report;
    }
};
} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc < 2) {
        std::cerr << "usage: h3_stream_daemon [--daemon | REQUEST1.json [REQUEST2.json ...]]\n";
        return 2;
    }
    try {
        // Retain up to 512 MiB in the CUDA stream-ordered memory pool (covers FAST8 VAE
        // single-tile scratch without starving co-resident TTS/ASR or 8-chunk KV cache).
        configure_cuda_memory_pool(size_t(512) << 20);
        PersistentEngine engine;
        if (std::string(argv[1]) == "--daemon") {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                auto msg = nlohmann::json::parse(line);
                const std::string cmd = msg.value("cmd", std::string("run_request"));
                if (cmd == "quit") {
                    std::cout << nlohmann::json({{"status", "bye"}}).dump() << '\n' << std::flush;
                    break;
                }
                if (cmd == "ping") {
                    std::cout << nlohmann::json({{"status", "pong"}, {"resident_dit", engine.dit_path}}).dump() << '\n' << std::flush;
                    continue;
                }
                if (cmd == "clear_session_cache") {
                    engine.clear_session_cache();
                    std::cout << nlohmann::json({{"status", "cleared"}}).dump() << '\n' << std::flush;
                    continue;
                }
                if (cmd == "run_request") {
                    try {
                        nlohmann::json req;
                        if (msg.contains("request_path")) {
                            std::ifstream in(msg.at("request_path").get<std::string>());
                            in >> req;
                        } else {
                            req = msg.at("request");
                        }
                        auto res = engine.run_streaming(req);
                        std::cout << res.dump() << '\n' << std::flush;
                    } catch (const std::exception& err) {
                        std::cout << nlohmann::json({{"event", "error"}, {"status", "failed"}, {"error", err.what()}}).dump()
                                  << '\n' << std::flush;
                    }
                }
            }
            return 0;
        }
        for (int i = 1; i < argc; ++i) {
            std::ifstream in(argv[i]);
            nlohmann::json req;
            in >> req;
            auto res = engine.run_streaming(req);
            std::cout << "DONE [" << i << "/" << (argc - 1) << "] "
                      << res["width"] << "x" << res["height"] << " " << res["frames"] << "f"
                      << " | steady_fps=" << res["steady_chunk_fps"]
                      << " | ttff=" << res["ttff_s"] << "s"
                      << " | resident=" << res["dit_resident_gib"] << " GiB\n" << std::flush;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "h3_stream_daemon error: " << e.what() << '\n';
        return 1;
    }
}
