#include "api/vidu_native_media.h"
#include "hip/hip_ops.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace vidu::media {
namespace {
using h3::Backend;
using h3::DataType;
using h3::Tensor;
using nlohmann::json;

constexpr int rate = 48000;
constexpr int fps = 24;

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), len);
    return out;
}

std::wstring quote_win_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    for (auto it = arg.begin(); ; ++it) {
        size_t backslashes = 0;
        while (it != arg.end() && *it == L'\\') { ++it; ++backslashes; }
        if (it == arg.end()) {
            out.append(backslashes * 2, L'\\');
            break;
        } else if (*it == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

json probe(const std::filesystem::path& path, const Scratch& scratch, bool count = false) {
    auto result = scratch.path / "probe.json";
    std::vector<std::string> cmd{"ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json"};
    if (count) cmd.push_back("-count_frames");
    cmd.push_back(path.string());
    run(cmd, {}, result);
    return json::parse(read(result));
}

json find_stream(const json& data, const std::string& kind) {
    for (const auto& entry : data.at("streams"))
        if (entry.at("codec_type") == kind) return entry;
    throw std::runtime_error("Missing " + kind + " stream");
}

void write_rgb_frames(const std::filesystem::path& path, const Tensor& frames) {
    constexpr int64_t batch_frames = 8;
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open " + path.string());
    const int64_t total = frames.size(0);
    for (int64_t start = 0; start < total; start += batch_frames) {
        const int64_t cnt = std::min<int64_t>(batch_frames, total - start);
        auto rgb_cpu = h3::hip::fp32_nchw_to_rgb24_nhwc(frames.slice_first_dim(start, cnt)).to_cpu();
        file.write(static_cast<const char*>(rgb_cpu.data()), static_cast<std::streamsize>(rgb_cpu.size_bytes()));
        if (!file) throw std::runtime_error("Cannot write " + path.string());
    }
    file.close();
    if (!file) throw std::runtime_error("Cannot close " + path.string());
}

double kernel(double distance, bool bilinear) {
    const double value = std::abs(distance);
    if (bilinear) return std::max(0.0, 1.0 - value);
    if (value < 1.0) return ((1.5 * value - 2.5) * value) * value + 1.0;
    if (value < 2.0) return (((value - 5.0) * value + 8.0) * value - 4.0) * -0.5;
    return 0.0;
}

struct Coefficients {
    int start;
    std::vector<int32_t> weights;
};

std::vector<Coefficients> coefficients(int input, int output, bool bilinear) {
    constexpr int precision = 22;
    const double ratio = double(input) / output;
    const double filter_scale = std::max(1.0, ratio);
    const double support = (bilinear ? 1.0 : 2.0) * filter_scale;
    std::vector<Coefficients> result;
    result.reserve(static_cast<size_t>(output));
    for (int index = 0; index < output; ++index) {
        const double center = (index + 0.5) * ratio;
        const int start = std::max(0, int(center - support + 0.5));
        const int stop = std::min(input, int(center + support + 0.5));
        std::vector<double> values;
        double total = 0.0;
        for (int sample = start; sample < stop; ++sample) {
            values.push_back(kernel((sample + 0.5 - center) / filter_scale, bilinear));
            total += values.back();
        }
        auto& entry = result.emplace_back(Coefficients{start, {}});
        for (double value : values) entry.weights.push_back(static_cast<int32_t>(std::lround(value / total * (1 << precision))));
    }
    return result;
}

std::vector<uint8_t> resize_rgb(const std::string& pixels, int in_w, int in_h, int width, int height, bool bilinear) {
    const auto horizontal = coefficients(in_w, width, bilinear);
    const auto vertical = coefficients(in_h, height, bilinear);
    const auto sample = [](const uint8_t* data, size_t stride, const Coefficients& filter) {
        int64_t sum = 1LL << 21;
        for (size_t offset = 0; offset < filter.weights.size(); ++offset)
            sum += int64_t(data[(filter.start + offset) * stride]) * filter.weights[offset];
        return static_cast<uint8_t>(std::clamp<int64_t>(sum >> 22, 0, 255));
    };
    const auto* input = reinterpret_cast<const uint8_t*>(pixels.data());
    std::vector<uint8_t> rows(size_t(in_h) * width * 3), output(size_t(height) * width * 3);
    for (int row = 0; row < in_h; ++row)
        for (int column = 0; column < width; ++column)
            for (int channel = 0; channel < 3; ++channel)
                rows[(size_t(row) * width + column) * 3 + channel] =
                    sample(input + size_t(row) * in_w * 3 + channel, 3, horizontal[column]);
    for (int row = 0; row < height; ++row)
        for (int column = 0; column < width * 3; ++column)
            output[size_t(row) * width * 3 + column] = sample(rows.data() + column, size_t(width) * 3, vertical[row]);
    return output;
}

} // namespace

Scratch::Scratch(const std::filesystem::path& parent) {
    std::filesystem::path base = parent.empty() ? std::filesystem::temp_directory_path() : parent;
    std::filesystem::create_directories(base);
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto pid = GetCurrentProcessId();
    for (int attempt = 0; attempt < 100; ++attempt) {
        auto candidate = base / (".vidu-" + std::to_string(pid) + "-" + std::to_string(tick + attempt));
        std::error_code ec;
        if (std::filesystem::create_directory(candidate, ec) && !ec) {
            path = std::move(candidate);
            return;
        }
    }
    throw std::runtime_error("Cannot create Vidu work directory under " + base.string());
}

Scratch::~Scratch() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

std::filesystem::path exe_dir() {
    std::wstring buf(MAX_PATH, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    while (len == buf.size()) {
        buf.resize(buf.size() * 2);
        len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    }
    buf.resize(len);
    return std::filesystem::path(buf).parent_path();
}

std::string read(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), {}};
}

void write(const std::filesystem::path& path, const std::string& contents) {
    std::ofstream file(path, std::ios::binary);
    file.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!file) throw std::runtime_error("Cannot write " + path.string());
}

void run(const std::vector<std::string>& args,
         const std::filesystem::path& input,
         const std::filesystem::path& output) {
    if (args.empty()) throw std::invalid_argument("Empty command");
    std::wstring cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) cmdline.push_back(L' ');
        cmdline += quote_win_arg(utf8_to_wide(args[i]));
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_in = INVALID_HANDLE_VALUE;
    HANDLE h_out = INVALID_HANDLE_VALUE;
    HANDLE h_err = GetStdHandle(STD_ERROR_HANDLE);

    if (!input.empty()) {
        h_in = CreateFileW(input.c_str(), GENERIC_READ, FILE_SHARE_READ, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    } else {
        h_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (h_in == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open stdin for " + args.front());

    if (!output.empty()) {
        h_out = CreateFileW(output.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_out == INVALID_HANDLE_VALUE) {
            CloseHandle(h_in);
            throw std::runtime_error("Cannot open stdout file for " + args.front());
        }
    } else {
        h_out = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = h_in;
    si.hStdOutput = h_out;
    si.hStdError = h_err;

    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(h_in);
    if (h_out != INVALID_HANDLE_VALUE) CloseHandle(h_out);

    if (!ok) {
        throw std::runtime_error("CreateProcessW failed for " + args.front() + " (err=" + std::to_string(GetLastError()) + ")");
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (exit_code != 0) {
        throw std::runtime_error(args.front() + " failed with exit code " + std::to_string(exit_code));
    }
}

std::pair<int, int> image_size(const std::filesystem::path& path, const Scratch& scratch) {
    const auto video = find_stream(probe(path, scratch), "video");
    return {video.at("width").get<int>(), video.at("height").get<int>()};
}

Tensor image(const std::filesystem::path& path, int width, int height, const Scratch& scratch, bool bilinear) {
    const auto [in_w, in_h] = image_size(path, scratch);
    const auto raw = scratch.path / "image.rgb";
    run({"ffmpeg", "-v", "error", "-y", "-noautorotate", "-i", path.string(), "-frames:v", "1",
         "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", raw.string()});
    const auto source = read(raw);
    if (source.size() != size_t(in_w) * in_h * 3)
        throw std::runtime_error("Unexpected decoded image geometry");
    auto pixels = resize_rgb(source, in_w, in_h, width, height, bilinear);
    Tensor out({1, 3, 1, height, width}, DataType::FP32, Backend::CPU);
    auto* dst = static_cast<float*>(out.data());
    const int64_t plane = int64_t(height) * width;
    for (int64_t p = 0; p < plane; ++p) {
        dst[0 * plane + p] = float(pixels[p * 3 + 0]) / 127.5f - 1.f;
        dst[1 * plane + p] = float(pixels[p * 3 + 1]) / 127.5f - 1.f;
        dst[2 * plane + p] = float(pixels[p * 3 + 2]) / 127.5f - 1.f;
    }
    return out;
}

Tensor audio(const std::filesystem::path& path, int samples, const Scratch& scratch) {
    const auto track = find_stream(probe(path, scratch), "audio");
    const int source_rate = std::stoi(track.at("sample_rate").get<std::string>());
    const int channels = track.at("channels").get<int>();
    if (source_rate <= 0 || channels <= 0) throw std::runtime_error("Invalid driving audio");
    const auto raw = scratch.path / "driving.f32";
    run({"ffmpeg", "-v", "error", "-y", "-i", path.string(), "-map", "0:a:0", "-t",
         std::to_string(double(samples) / rate + (source_rate == rate ? 0.0 : 0.05)),
         "-f", "f32le", raw.string()});
    const auto bytes = read(raw);
    const int64_t length = static_cast<int64_t>(bytes.size() / (sizeof(float) * channels));
    if (!length || bytes.size() != size_t(length) * sizeof(float) * channels)
        throw std::runtime_error("Invalid driving audio PCM");
    const auto* interleaved = reinterpret_cast<const float*>(bytes.data());

    // Deinterleave to stereo [2, length]
    std::vector<float> ch0(static_cast<size_t>(length)), ch1(static_cast<size_t>(length));
    for (int64_t i = 0; i < length; ++i) {
        ch0[i] = interleaved[i * channels + 0];
        ch1[i] = (channels == 1) ? ch0[i] : interleaved[i * channels + 1];
    }

    Tensor out({1, 2, samples}, DataType::FP32, Backend::CPU);
    auto* dst = static_cast<float*>(out.data());
    if (source_rate != rate) {
        const int64_t target = std::llround(double(length) * rate / source_rate);
        if (target < samples) throw std::runtime_error("Driving audio must cover the requested duration");
        // Exact match to PyTorch upsample_linear1d(..., align_corners=false)
        const double scale = double(length) / double(target);
        for (int64_t i = 0; i < samples; ++i) {
            double src_pos = (i + 0.5) * scale - 0.5;
            src_pos = std::clamp(src_pos, 0.0, double(length - 1));
            const int64_t i0 = static_cast<int64_t>(std::floor(src_pos));
            const int64_t i1 = std::min<int64_t>(i0 + 1, length - 1);
            const float w = static_cast<float>(src_pos - i0);
            dst[0 * samples + i] = ch0[i0] * (1.f - w) + ch0[i1] * w;
            dst[1 * samples + i] = ch1[i0] * (1.f - w) + ch1[i1] * w;
        }
    } else {
        if (length < samples) throw std::runtime_error("Driving audio must cover the requested duration");
        std::memcpy(dst, ch0.data(), static_cast<size_t>(samples) * sizeof(float));
        std::memcpy(dst + samples, ch1.data(), static_cast<size_t>(samples) * sizeof(float));
    }
    return out;
}

json mux(const std::filesystem::path& path, const Tensor& frames, const Tensor& audio_cpu, const Scratch& scratch) {
    const int64_t count = frames.size(0), height = frames.size(2), width = frames.size(3);
    const auto rgb_raw = scratch.path / "frames.rgb";
    const auto pcm_raw = scratch.path / "audio.s16";
    const auto temporary = scratch.path / "output.mp4";
    write_rgb_frames(rgb_raw, frames);

    const int64_t lead = rate / fps; // 2000 samples (1 frame lead)
    const int64_t samples = count * lead;
    const int64_t src_len = audio_cpu.size(2);
    if (lead + src_len < samples) throw std::runtime_error("Audio does not cover the output timeline");
    const auto* a0 = static_cast<const float*>(audio_cpu.data());
    const auto* a1 = a0 + src_len;
    std::vector<int16_t> pcm_s16(static_cast<size_t>(samples) * 2, 0);
    for (int64_t i = lead; i < samples; ++i) {
        const float v0 = std::clamp(std::floor(a0[i - lead] * 32768.f), -32768.f, 32767.f);
        const float v1 = std::clamp(std::floor(a1[i - lead] * 32768.f), -32768.f, 32767.f);
        pcm_s16[i * 2 + 0] = static_cast<int16_t>(v0);
        pcm_s16[i * 2 + 1] = static_cast<int16_t>(v1);
    }
    {
        std::ofstream pf(pcm_raw, std::ios::binary);
        pf.write(reinterpret_cast<const char*>(pcm_s16.data()), static_cast<std::streamsize>(pcm_s16.size() * sizeof(int16_t)));
        if (!pf) throw std::runtime_error("Cannot write " + pcm_raw.string());
    }

    const auto watermark = "drawtext=text='AI-generated':fontcolor=white@0.15:fontsize=" +
                           std::to_string(std::max<int64_t>(18, width / 32)) +
                           ":x=w-tw-10:y=h-th-10:shadowcolor=black@0.10:shadowx=1:shadowy=1";
    const std::string dur_str = std::to_string(double(count) / fps);
    const std::string size_str = std::to_string(width) + "x" + std::to_string(height);

    try {
        run({"ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
             size_str, "-framerate", "24", "-i", rgb_raw.string(),
             "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", pcm_raw.string(), "-map", "0:v:0", "-map", "1:a:0",
             "-vf", watermark, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-t", dur_str, "-movflags", "+faststart", temporary.string()});
    } catch (...) {
        // Fallback without drawtext if FFmpeg lacks freetype/fontconfig on Windows.
        run({"ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
             size_str, "-framerate", "24", "-i", rgb_raw.string(),
             "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", pcm_raw.string(), "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-t", dur_str, "-movflags", "+faststart", temporary.string()});
    }

    auto metadata = probe(temporary, scratch, true);
    const auto video = find_stream(metadata, "video");
    const auto sound = find_stream(metadata, "audio");
    if (video.at("width") != width || video.at("height") != height ||
        video.at("nb_read_frames") != std::to_string(count) ||
        video.at("avg_frame_rate") != "24/1" || sound.at("sample_rate") != "48000")
        throw std::runtime_error("Unexpected encoded media geometry");
    if (std::filesystem::exists(path)) throw std::runtime_error("Output already exists: " + path.string());
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::filesystem::rename(temporary, path);
    metadata["format"]["filename"] = path.string();
    return {{"probe", metadata}, {"mux_audio_samples", samples}, {"mux_audio_lead_frames", 1}};
}

} // namespace vidu::media
