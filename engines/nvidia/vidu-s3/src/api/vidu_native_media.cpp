#include "api/vidu_native_media.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <spawn.h>
#include <system_error>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace vidu::media {
namespace {
using nlohmann::json;
constexpr int rate = 48000;
constexpr int fps = 24;

json probe(const std::filesystem::path& path, const Scratch& scratch, bool count = false) {
    auto result = scratch.path / "probe.json";
    std::vector<std::string> cmd{"ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json"};
    if (count) cmd.push_back("-count_frames");
    cmd.push_back(path.string());
    run(std::move(cmd), {}, result);
    return json::parse(read(result));
}

json stream(const json& data, const std::string& kind) {
    for (const auto& entry : data.at("streams"))
        if (entry.at("codec_type") == kind) return entry;
    throw std::runtime_error("Missing " + kind + " stream");
}

void write_tensor(const std::filesystem::path& path, const at::Tensor& tensor) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(tensor.const_data_ptr()), tensor.nbytes());
    if (!file) throw std::runtime_error("Cannot write " + path.string());
}

void write_rgb_frames(const std::filesystem::path& path, const at::Tensor& frames) {
    constexpr int64_t batch_frames = 8;
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open " + path.string());
    for (const auto& batch : frames.split(batch_frames)) {
        const auto rgb = ((batch.clamp(-1, 1) + 1) * 127.5).round().to(at::kByte)
            .permute({0, 2, 3, 1}).contiguous().cpu();
        file.write(static_cast<const char*>(rgb.const_data_ptr()), rgb.nbytes());
        if (!file) throw std::runtime_error("Cannot write " + path.string());
    }
    file.close();
    if (!file) throw std::runtime_error("Cannot close " + path.string());
}

double kernel(double distance, bool bilinear) {
    const double value = std::abs(distance);
    if (bilinear) return std::max(0.0, 1 - value);
    if (value < 1) return ((1.5 * value - 2.5) * value) * value + 1;
    if (value < 2) return (((value - 5) * value + 8) * value - 4) * -0.5;
    return 0;
}

struct Coefficients {
    int start;
    std::vector<int32_t> weights;
};

std::vector<Coefficients> coefficients(int input, int output, bool bilinear) {
    constexpr int precision = 22;
    const double ratio = double(input) / output;
    const double filter_scale = std::max(1.0, ratio);
    const double support = (bilinear ? 1 : 2) * filter_scale;
    std::vector<Coefficients> result;
    for (int index = 0; index < output; ++index) {
        const double center = (index + 0.5) * ratio;
        const int start = std::max(0, int(center - support + 0.5));
        const int stop = std::min(input, int(center + support + 0.5));
        std::vector<double> values;
        double total = 0;
        for (int sample = start; sample < stop; ++sample) {
            values.push_back(kernel((sample + 0.5 - center) / filter_scale, bilinear));
            total += values.back();
        }
        auto& entry = result.emplace_back(Coefficients{start, {}});
        for (double value : values) entry.weights.push_back(std::lround(value / total * (1 << precision)));
    }
    return result;
}

std::vector<uint8_t> resize(const std::string& pixels, int in_w, int in_h, int width, int height, bool bilinear) {
    const auto horizontal = coefficients(in_w, width, bilinear);
    const auto vertical = coefficients(in_h, height, bilinear);
    const auto sample = [](const auto* data, size_t stride, const Coefficients& filter) {
        int sum = 1 << 21;
        for (size_t offset = 0; offset < filter.weights.size(); ++offset)
            sum += data[(filter.start + offset) * stride] * filter.weights[offset];
        return uint8_t(std::clamp(sum >> 22, 0, 255));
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
            output[size_t(row) * width * 3 + column] = sample(rows.data() + column, width * 3, vertical[row]);
    return output;
}
}

Scratch::Scratch(const std::filesystem::path& parent) {
    if (!parent.empty()) std::filesystem::create_directories(parent);
    auto name = (parent / ".vidu-XXXXXX").string();
    if (!mkdtemp(name.data())) throw std::system_error(errno, std::generic_category(), "Cannot create Vidu work directory");
    path = std::move(name);
}

Scratch::~Scratch() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

std::string read(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), {}};
}

void write(const std::filesystem::path& path, const std::string& contents) {
    std::ofstream file(path, std::ios::binary);
    file << contents;
    if (!file) throw std::runtime_error("Cannot write " + path.string());
}

void run(std::vector<std::string> args, const std::filesystem::path& input, const std::filesystem::path& output) {
    const auto check = [&](int code) {
        if (code) throw std::system_error(code, std::generic_category(), args.front());
    };
    posix_spawn_file_actions_t actions;
    check(posix_spawn_file_actions_init(&actions));
    struct Cleanup {
        posix_spawn_file_actions_t* value;
        ~Cleanup() { posix_spawn_file_actions_destroy(value); }
    } cleanup{&actions};
    check(posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, input.empty() ? "/dev/null" : input.c_str(), O_RDONLY, 0));
    if (!output.empty()) check(posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600));
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t child;
    check(posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), environ));
    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) check(errno);
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)) throw std::runtime_error(args.front() + " failed");
}

std::pair<int, int> image_size(const std::filesystem::path& path, const Scratch& scratch) {
    const auto video = stream(probe(path, scratch), "video");
    return {video.at("width"), video.at("height")};
}

at::Tensor image(const std::filesystem::path& path, int width, int height, const Scratch& scratch, bool bilinear) {
    const auto [in_w, in_h] = image_size(path, scratch);
    const auto raw = scratch.path / "image.rgb";
    run({"ffmpeg", "-v", "error", "-y", "-noautorotate", "-i", path.string(), "-frames:v", "1",
         "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", raw.string()});
    const auto source = read(raw);
    if (source.size() != size_t(in_w) * in_h * 3) throw std::runtime_error("Unexpected decoded image geometry");
    auto pixels = resize(source, in_w, in_h, width, height, bilinear);
    return (at::from_blob(pixels.data(), {height, width, 3}, at::kByte).to(at::kFloat) / 127.5 - 1)
        .permute({2, 0, 1}).unsqueeze(0).unsqueeze(2).contiguous();
}

at::Tensor audio(const std::filesystem::path& path, int samples, const Scratch& scratch) {
    const auto track = stream(probe(path, scratch), "audio");
    const int source_rate = std::stoi(track.at("sample_rate").get<std::string>());
    const int channels = track.at("channels");
    if (source_rate <= 0 || channels <= 0) throw std::runtime_error("Invalid driving audio");
    const auto raw = scratch.path / "driving.f32";
    run({"ffmpeg", "-v", "error", "-y", "-i", path.string(), "-map", "0:a:0", "-t",
         std::to_string(double(samples) / rate + (source_rate == rate ? 0.0 : 0.05)), "-f", "f32le", raw.string()});
    auto bytes = read(raw);
    const int64_t length = bytes.size() / (sizeof(float) * channels);
    if (!length || bytes.size() != length * sizeof(float) * channels) throw std::runtime_error("Invalid driving audio PCM");
    auto data = at::from_blob(bytes.data(), {length, channels}, at::kFloat).transpose(0, 1).unsqueeze(0);
    data = channels == 1 ? data.repeat({1, 2, 1}) : data.slice(1, 0, 2).contiguous();
    if (source_rate != rate) {
        const int64_t target = std::llround(double(length) * rate / source_rate);
        if (target < samples) throw std::runtime_error("Driving audio must cover the requested duration");
        data = at::upsample_linear1d(data, at::IntArrayRef{target}, false, std::nullopt);
    }
    if (data.size(2) < samples) throw std::runtime_error("Driving audio must cover the requested duration");
    return data.slice(2, 0, samples).clone();
}

json mux(const std::filesystem::path& path, const at::Tensor& frames, const at::Tensor& audio, const Scratch& scratch) {
    const auto count = frames.size(0), height = frames.size(2), width = frames.size(3);
    const auto rgb_raw = scratch.path / "frames.rgb";
    const auto pcm_raw = scratch.path / "audio.s16";
    const auto temporary = scratch.path / "output.mp4";
    write_rgb_frames(rgb_raw, frames);
    const auto samples = count * (rate / fps);
    auto pcm = at::cat({at::zeros({1, 2, rate / fps}), audio}, 2).slice(2, 0, samples);
    if (pcm.size(2) != samples) throw std::runtime_error("Audio does not cover the output timeline");
    write_tensor(pcm_raw, (pcm * 32768).floor().clamp(-32768, 32767).to(at::kShort).transpose(1, 2).contiguous());
    const auto watermark = "drawtext=text='AI-generated':fontcolor=white@0.15:fontsize=" + std::to_string(std::max<int64_t>(18, width / 32)) +
        ":x=w-tw-10:y=h-th-10:shadowcolor=black@0.10:shadowx=1:shadowy=1";
    run({"ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
         std::to_string(width) + "x" + std::to_string(height), "-framerate", "24", "-i", rgb_raw.string(),
         "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", pcm_raw.string(), "-map", "0:v:0", "-map", "1:a:0",
         "-vf", watermark, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-t", std::to_string(double(count) / fps), "-movflags", "+faststart", temporary.string()});
    auto metadata = probe(temporary, scratch, true);
    const auto video = stream(metadata, "video");
    const auto sound = stream(metadata, "audio");
    if (video.at("width") != width || video.at("height") != height || video.at("nb_read_frames") != std::to_string(count) ||
        video.at("avg_frame_rate") != "24/1" || sound.at("sample_rate") != "48000") throw std::runtime_error("Unexpected encoded media geometry");
    if (std::filesystem::exists(path)) throw std::runtime_error("Output already exists: " + path.string());
    std::filesystem::rename(temporary, path);
    metadata["format"]["filename"] = path.string();
    return {{"probe", metadata}, {"mux_audio_samples", samples}, {"mux_audio_lead_frames", 1}};
}
}
