#include "models/h3_transformer.h"
#include "models/h3_schedule.h"
#include "models/h3_edit.h"
#include "models/h3_temporal.h"
#include "models/h3_text_encoder.h"
#include "models/h3_video_vae.h"
#include "models/h3_dwd.h"
#include <future>
#include "models/h3_audio_vae.h"
#include "models/h3_vision_encoder.h"
#include "cuda/h3_kernels.h"
#include "cuda/kernels.h"
#include "cuda/flash_attention.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <cuda_runtime.h>

using namespace h3;
namespace {
bool persist_intermediates = false;
Tensor read_latent_file(const std::string& path,const std::vector<int64_t>& shape){
    Tensor out(shape,DataType::FP32,Backend::CPU);
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if(!file||size_t(file.tellg())!=out.size_bytes())throw std::invalid_argument("Latent file size mismatch: "+path);
    file.seekg(0);file.read(static_cast<char*>(out.data()),out.size_bytes());
    const auto* v=static_cast<const float*>(out.data());
    if(!file||std::any_of(v,v+out.numel(),[](float x){return !std::isfinite(x);}))throw std::invalid_argument("Invalid latent: "+path);
    return out;
}
bool validated_profile_enabled() {
    const auto* value = std::getenv("H3_VALIDATED_PROFILE");
    return value && std::string(value) == "1";
}
std::string qwen_weight_loading(const nlohmann::json& request) {
    if (request.contains("qwen_weight_loading"))
        return request.at("qwen_weight_loading").get<std::string>();
    return validated_profile_enabled() ? "mmap" : "read";
}
void write_tensor(const std::string& path, const Tensor& tensor) {
    if (!persist_intermediates) return;
    auto cpu = tensor.to_cpu();
    const auto* values = static_cast<const float*>(cpu.data());
    for (int64_t i = 0; i < cpu.numel(); ++i) if (!std::isfinite(values[i])) throw std::runtime_error("Non-finite tensor: " + path);
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(cpu.data()), cpu.size_bytes());
    if (!file) throw std::runtime_error("Failed to write " + path);
}
void euler(Tensor& x, const Tensor& velocity, float delta) {
    auto cpu = velocity.to_cpu();
    auto* values = static_cast<float*>(x.data());
    const auto* v = static_cast<const float*>(cpu.data());
    for (int64_t i = 0; i < x.numel(); ++i) {
        values[i] += delta * v[i];
        if (!std::isfinite(values[i])) throw std::runtime_error("Non-finite Euler latent");
    }
}
// IC alternates several GiB allocation shapes between full forwards. Retire
// queued frees and return spare pool pages before starting the next pass.
void trim_ic_pool() {
    auto check = [](cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    int device = 0;
    cudaMemPool_t pool = nullptr;
    check(cudaStreamSynchronize(nullptr));
    check(cudaGetDevice(&device));
    check(cudaDeviceGetDefaultMemPool(&pool, device));
    check(cudaMemPoolTrimTo(pool, 0));
}
void copy_temporal_prefix_cuda(Tensor& dst, const Tensor& src, int count, bool audio) {
    if (dst.backend() != Backend::CUDA || src.backend() != Backend::CUDA ||
        dst.dtype() != DataType::FP32 || src.dtype() != DataType::FP32 || count < 1)
        throw std::invalid_argument("CUDA temporal prefix requires non-empty FP32 tensors");
    if (audio) {
        if (dst.ndim() != 3 || src.ndim() != 3 || dst.size(0) != 2 || src.size(0) != 2 ||
            dst.size(2) != 32 || src.size(2) != 32 || count > dst.size(1) || count > src.size(1))
            throw std::invalid_argument("CUDA audio prefix geometry mismatch");
        const size_t bytes = size_t(count) * 32 * sizeof(float);
        for (int channel = 0; channel < 2; ++channel) {
            auto* d = static_cast<float*>(dst.data()) + size_t(channel) * dst.size(1) * 32;
            const auto* s = static_cast<const float*>(src.data()) + size_t(channel) * src.size(1) * 32;
            const auto status = cudaMemcpy(d, s, bytes, cudaMemcpyDeviceToDevice);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
    } else {
        if (dst.ndim() != 4 || src.ndim() != 4 || dst.size(1) != src.size(1) ||
            dst.size(2) != src.size(2) || dst.size(3) != src.size(3) || count > dst.size(0) || count > src.size(0))
            throw std::invalid_argument("CUDA video prefix geometry mismatch");
        const size_t bytes = size_t(count) * dst.size(1) * dst.size(2) * dst.size(3) * sizeof(float);
        const auto status = cudaMemcpy(dst.data(), src.data(), bytes, cudaMemcpyDeviceToDevice);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
}
Tensor read_rgb(const nlohmann::json& image) {
    const int height=image.at("height"),width=image.at("width");
    if(height<32||width<32||height%32||width%32||height>2560||width>2560||int64_t(height)*width>2560*1440)
        throw std::invalid_argument("Image canvas must be positive, divisible by 32 and at most 1920x1088 pixels");
    std::ifstream file(image.at("rgb").get<std::string>(),std::ios::binary|std::ios::ate);
    const int frames=image.value("frames",1);
    if(frames<1||frames>365)throw std::invalid_argument("Reference frame limit exceeded");
    const size_t count=size_t(frames)*height*width*3;
    if(!file||size_t(file.tellg())!=count)throw std::runtime_error("Condition RGB size mismatch");
    std::vector<uint8_t> bytes(count);file.seekg(0);file.read(reinterpret_cast<char*>(bytes.data()),count);
    if(!file)throw std::runtime_error("Condition RGB read failed");
    Tensor out(frames==1?std::vector<int64_t>{height,width,3}:std::vector<int64_t>{frames,height,width,3},DataType::FP32,Backend::CPU);
    for(size_t i=0;i<count;++i)static_cast<float*>(out.data())[i]=bytes[i]/255.f;
    return out;
}
size_t available_host_memory_bytes() {
    std::ifstream file("/proc/meminfo");
    std::string key, unit;
    unsigned long long value = 0;
    while (file >> key >> value >> unit) {
        if (key == "MemAvailable:") return static_cast<size_t>(value) * 1024;
    }
    return 0;
}
void write_wav(const std::string& path,const Tensor& pcm,int samples) {
    if(pcm.ndim()!=2||pcm.size(0)!=2)throw std::invalid_argument("Stereo PCM expected");
    std::ofstream f(path,std::ios::binary);
    auto u16=[&](uint16_t v){f.write(reinterpret_cast<const char*>(&v),2);};
    auto u32=[&](uint32_t v){f.write(reinterpret_cast<const char*>(&v),4);};
    f.write("RIFF",4);u32(36+samples*8);f.write("WAVEfmt ",8);u32(16);u16(3);u16(2);u32(32000);u32(256000);u16(8);u16(32);f.write("data",4);u32(samples*8);
    const auto* src=static_cast<const float*>(pcm.data());
    for(int i=0;i<samples;++i)for(int c=0;c<2;++c){float v=i<pcm.size(1)?src[c*pcm.size(1)+i]:0;
        if(!std::isfinite(v))throw std::runtime_error("Non-finite PCM");f.write(reinterpret_cast<const char*>(&v),4);}
    if(!f)throw std::runtime_error("WAV write failed");
}
}

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: h3_generate REQUEST.json\n"; return 2; }
    try {
        std::ifstream input(argv[1]);
        nlohmann::json request; input >> request;
        persist_intermediates = request.value("keep_intermediates", false);
        cuda::set_attention_backend(request.value("attention_backend", std::string("tiled")).c_str());
        cuda::set_linear_math_mode(request.value("math_mode", std::string("fp32")).c_str());
        const int pool_mib = request.value("cuda_memory_pool_release_mib", 0);
        if (pool_mib < 0 || pool_mib > 65536) throw std::invalid_argument("CUDA memory pool release MiB must be 0..65536");
        configure_cuda_memory_pool(size_t(pool_mib) * 1024 * 1024);
        const int tensor_cache_mib = request.value("cuda_tensor_cache_mib", 0);
        if (tensor_cache_mib < 0 || tensor_cache_mib > 4096)
            throw std::invalid_argument("CUDA tensor cache MiB must be 0..4096");
        configure_cuda_tensor_cache(size_t(tensor_cache_mib) * 1024 * 1024);
        const int width = request.value("width", 832), height = request.value("height", 480), frames = request.value("frames", 22), fps = request.value("fps", 24), steps = request.value("steps", 4);
        const bool ic=request.value("ic",false);
        const int max_side=ic?2560:1920;const int64_t max_area=ic?2560*1440:1920*1088;
        if (height % 32 || height < 32 || height > max_side || width % 32 || width < 32 || width > max_side || int64_t(width)*height>max_area || frames < 5 || frames > 719 || frames % 17 != 5 || fps != 24 || steps < 1 || steps > 100)
            throw std::invalid_argument("Native canvas requires 32-aligned sides <=1920, area <=1920x1088, 17n+5 frames <=719, 24 fps, 1..100 steps");
        const bool loop=request.value("loop",false);
        const bool long_video=request.value("long_video",false)||frames>365;
        const int chunk=request.value("temporal_window",124),context=request.value("context_frames",22);
        const int pad=request.value("loop_pad_clips",1),views=request.value("loop_views",2);
        const int overlap=request.value("loop_overlap_clips",0);
        if(chunk>365)throw std::invalid_argument("Temporal window must be <=365 frames");
        if(long_video||loop)temporal::plan(frames,chunk,context);
        if(loop&&(frames<22||pad<1||pad>8||(views!=1&&views!=2)||(chunk-5)/17<=2*pad))
            throw std::invalid_argument("Loop requires >=22 frames, views 1/2, pad 1..8 and window >2*pad clips");
        if(loop&&(overlap<0||overlap>=(chunk-5)/17-2*pad))
            throw std::invalid_argument("Loop overlap must be >=0 and smaller than the core window");
        if((loop||long_video)&&(request.contains("edit")||request.contains("guide")))
            throw std::invalid_argument("Temporal sampling currently rejects guide/edit; no silent misalignment");
        if(loop&&(request.value("mode",std::string("t2va"))!="t2va"&&request.value("mode",std::string("t2va"))!="ref2va"))
            throw std::invalid_argument("Loop supports T2VA or REF2VA references, no first/last anchors");
        const auto out = request.at("output_dir").get<std::string>();
        std::filesystem::create_directories(out);
        const auto model_paths = request.at("models");
        const auto start = std::chrono::steady_clock::now();
        nlohmann::json manifest = request;
        manifest["engine"] = "locraft native C++ CUDA H3; no third-party inference executable";
        manifest["status"] = "running";
        manifest["audio_export"] = "disabled unless models.audio_vae is provided";
        manifest["cuda_memory_pool_release_mib"] = pool_mib;
        manifest["cuda_tensor_cache_mib"] = tensor_cache_mib;
        auto record = [&] {
            manifest["attention_backend"] = cuda::attention_backend();
            manifest["flash_attention_calls"] = cuda::flash_attention_calls();
            manifest["vae_fp16_gemm"] = request.value("vae_fp16_gemm", false) ||
                (std::getenv("H3_VAE_FP16_GEMM") != nullptr &&
                 std::string(std::getenv("H3_VAE_FP16_GEMM")) == "1");
            std::ofstream(out + "/generation.json") << manifest.dump(2) << '\n';
        };
        record();
        const auto mode=request.value("mode",std::string("t2va"));
        if(mode!="t2va"&&mode!="i2va"&&mode!="fl2va"&&mode!="ref2va")throw std::invalid_argument("Unknown H3 mode");
        const bool remake = request.value("remake", false);
        const bool solar = request.value("solar", false);
        const bool driving_audio = request.value("driving_audio", false);
        const bool clean_audio = remake || solar || ic || driving_audio;
        if(ic&&(mode!="ref2va"||loop||long_video||remake||solar||driving_audio||!request.contains("init_latent")||!request.contains("audio_hold")))
            throw std::invalid_argument("IC requires one REF2VA window, initial latent and held silence");
        if(solar && (mode!="ref2va" || loop || long_video || remake || driving_audio ||
            !model_paths.contains("audio_vae") || !request.contains("source_audio_pcm")))
            throw std::invalid_argument("Solar requires a single REF2VA window and encoded silence");
        if(driving_audio && (mode!="ref2va" || loop || long_video || remake || solar || ic ||
            !model_paths.contains("audio_vae") || !request.contains("source_audio_pcm")))
            throw std::invalid_argument("Driving audio (RefA2V) requires a single REF2VA window, Audio VAE, and source_audio_pcm");
        if (remake) {
            if (mode != "ref2va" || loop || long_video || request.contains("guide") ||
                request.contains("edit") || !model_paths.contains("audio_vae") ||
                !request.contains("source_audio_pcm") || request.contains("embedding_cache") ||
                request.contains("vision_spans") || request.contains("qwen_positions"))
                throw std::invalid_argument("Remake requires one reference window and text-only tokens with source PCM");
            const auto& refs = request.at("visual_conditions");
            if (!refs.is_array() || refs.size() < 2 || refs.size() > 5)
                throw std::invalid_argument("Remake requires one source video followed by 1..4 pictures");
            for (size_t i = 0; i < refs.size(); ++i) {
                const auto& ref = refs[i];
                if (ref.at("anchor") != "reference" || ref.at("kind") != (i == 0 ? "video" : "image") ||
                    ref.contains("pcm") || ref.value("frames", 1) != (i == 0 ? frames : 1))
                    throw std::invalid_argument("Invalid Remake reference order or geometry");
            }
            const auto tags = request.at("text_tags").get<std::vector<int>>();
            if (tags.empty() || tags.size() != request.at("tokens").size() ||
                std::any_of(tags.begin(), tags.end(), [](int tag){ return tag != 1; }))
                throw std::invalid_argument("Remake text tags must all be TEXT");
        }
        Tensor source_audio;
        std::vector<H3Transformer::VisualCondition> conditions;
        Tensor edit_source;
        std::vector<float> edit_mask;
        const auto condition_vae_path = model_paths.contains("condition_vae") ?
            model_paths.at("condition_vae").get<std::string>() : model_paths.at("video_vae").get<std::string>();
        const auto conditions_start=std::chrono::steady_clock::now();
        if(request.contains("visual_conditions")) {
            H3VideoVAE encoder(condition_vae_path);
            int index=0;
            for(const auto& entry:request.at("visual_conditions")) {
                H3Transformer::VisualCondition c;const auto anchor=entry.at("anchor").get<std::string>();
                if(anchor=="first")c.anchor=H3Transformer::VisualCondition::Anchor::First;
                else if(anchor=="last")c.anchor=H3Transformer::VisualCondition::Anchor::Last;
                else if(anchor=="reference")c.anchor=H3Transformer::VisualCondition::Anchor::Reference;
                else throw std::invalid_argument("Unknown image anchor");
                const auto kind=entry.value("kind",std::string("image"));
                c.is_video=kind=="video"||kind=="video_audio";
                c.aligned=entry.value("aligned",false);
                c.aligned_downscale_factor=entry.value("aligned_downscale_factor",1);
                if(c.aligned&&!solar)throw std::invalid_argument("Aligned references require Solar");
                if(kind!="audio"){
                    std::cout<<"encode "<<(c.is_video?"video":"image")<<" condition "<<index+1<<'\n'<<std::flush;
                    if(entry.contains("latent")){
                        if(!ic||!c.is_video)throw std::invalid_argument("External condition latent requires IC video");
                        const int nf=entry.at("frames"),h=entry.at("height"),w=entry.at("width");
                        if(nf<5||nf%17!=5||h%32||w%32||h<32||w<32)throw std::invalid_argument("Invalid IC reference geometry");
                        c.latents=read_latent_file(entry.at("latent"),{(nf-5)/17*5+2,h/16,w/16,24});
                    }else c.latents=c.is_video?encoder.encode_video(read_rgb(entry), remake):encoder.encode_image(read_rgb(entry), remake);
                    // A causal still retains its single latent but uses VIDEO layout.
                    if(c.aligned)c.is_video=true;
                    write_tensor(out+"/condition_"+std::to_string(index)+".f32",c.latents);
                    c.timestep=request.value("visual_cond_timestep",0.999f);
                    if(!std::isfinite(c.timestep)||c.timestep<0||c.timestep>1)throw std::invalid_argument("Invalid visual condition timestep");
                    std::mt19937 condition_rng(request.value("seed",42u));std::normal_distribution<float> condition_noise;
                    auto* z=static_cast<float*>(c.latents.data());const int h=c.latents.size(1),w=c.latents.size(2);
                    for(int t=0;t<c.latents.size(0);++t)for(int y=0;y<h;y+=2)for(int x=0;x<w;x+=2)for(int ch=0;ch<24;++ch)
                        for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){const int i=((t*h+y+dy)*w+x+dx)*24+ch;z[i]=c.timestep*z[i]+(1-c.timestep)*condition_noise(condition_rng);}
                    write_tensor(out+"/condition_"+std::to_string(index)+"_noised.f32",c.latents);c.latents=c.latents.to_cuda();
                }
                if(entry.contains("pcm")){
                    if(!model_paths.contains("audio_vae"))throw std::invalid_argument("Audio references require models.audio_vae");
                    const int samples=entry.at("samples");if(samples<1||samples>32000*30)throw std::invalid_argument("Reference audio requires 1..960000 samples");
                    Tensor pcm({2,samples},DataType::FP32,Backend::CPU);
                    std::ifstream file(entry.at("pcm").get<std::string>(),std::ios::binary|std::ios::ate);
                    if(!file||size_t(file.tellg())!=pcm.size_bytes())throw std::invalid_argument("Reference PCM size mismatch");
                    file.seekg(0);file.read(static_cast<char*>(pcm.data()),pcm.size_bytes());if(!file)throw std::runtime_error("PCM read failed");
                    std::cout<<"encode audio condition "<<index+1<<'\n'<<std::flush;
                    H3AudioVAE audio_encoder(model_paths.at("audio_vae"));c.audio_latents=audio_encoder.encode(pcm);
                    write_tensor(out+"/condition_audio_"+std::to_string(index)+".f32",c.audio_latents);c.audio_latents=c.audio_latents.to_cuda();
                }
                manifest["reference_latent_shapes"].push_back({{"video",c.latents.data()?nlohmann::json(c.latents.shape()):nlohmann::json(nullptr)},
                    {"audio",c.audio_latents.data()?nlohmann::json(c.audio_latents.shape()):nlohmann::json(nullptr)},{"kind",kind}});
                ++index;conditions.push_back(std::move(c));
            }
        }
        if (remake || solar || driving_audio) {
            const int samples = (int(std::ceil(double(frames) / fps * 32000)) + 799) / 800 * 800;
            Tensor pcm({2,samples}, DataType::FP32, Backend::CPU);
            std::ifstream file(request.at("source_audio_pcm").get<std::string>(), std::ios::binary | std::ios::ate);
            if (!file || size_t(file.tellg()) != pcm.size_bytes())
                throw std::invalid_argument("Source audio PCM must be 32 kHz planar stereo, padded to the model duration");
            file.seekg(0);
            file.read(static_cast<char*>(pcm.data()), pcm.size_bytes());
            if (!file) throw std::runtime_error("Source audio PCM read failed");
            const auto* values = static_cast<const float*>(pcm.data());
            if (std::any_of(values, values + pcm.numel(), [](float value){ return !std::isfinite(value); }))
                throw std::invalid_argument("Source audio PCM contains nonfinite samples");
            std::cout << (solar ? "encode Solar silence" : driving_audio ? "encode RefA2V driving audio" : "encode Remake source audio") << std::endl;
            H3AudioVAE encoder(model_paths.at("audio_vae"));
            source_audio = encoder.encode(pcm);
        }
        if(ic){
            SafetensorsLoader hold;if(!hold.load(request.at("audio_hold")))throw std::runtime_error("Cannot load IC silence");
            auto names=hold.list_tensors();if(names.size()!=1)throw std::invalid_argument("IC silence must have one tensor");
            auto x=hold.get_tensor_as_float(names[0]);
            if(x.ndim()!=3||x.size(0)!=2)throw std::invalid_argument("Invalid IC silence shape");
            if(x.size(2)==32)source_audio=x;
            else if(x.size(1)==32){
                source_audio=Tensor({2,x.size(2),32},DataType::FP32,Backend::CPU);
                for(int c=0;c<2;++c)for(int t=0;t<x.size(2);++t)for(int k=0;k<32;++k)
                    static_cast<float*>(source_audio.data())[(c*x.size(2)+t)*32+k]=static_cast<const float*>(x.data())[(c*32+k)*x.size(2)+t];
            }else throw std::invalid_argument("Invalid IC silence channels");
        }
        if(request.contains("guide")){
            if(mode!="ref2va")throw std::invalid_argument("Guide requires REF2VA");
            const auto& entry=request.at("guide");
            if(entry.at("width")!=width||entry.at("height")!=height||entry.at("frames")!=frames)
                throw std::invalid_argument("Guide RGB must match output geometry");
            std::cout<<"encode target-aligned video guide\n"<<std::flush;
            H3VideoVAE encoder(condition_vae_path);
            H3Transformer::VisualCondition c;c.anchor=H3Transformer::VisualCondition::Anchor::Guide;c.is_video=true;
            c.latents=encoder.encode_video(read_rgb(entry));
            write_tensor(out+"/guide_latent.f32",c.latents);
            if(entry.contains("exclude_mask")){
                const size_t n=size_t(frames)*height*width;
                std::ifstream file(entry.at("exclude_mask").get<std::string>(),std::ios::binary|std::ios::ate);
                if(!file||size_t(file.tellg())!=n)throw std::invalid_argument("Guide exclusion mask byte count mismatch");
                std::vector<uint8_t> bytes(n);file.seekg(0);file.read(reinterpret_cast<char*>(bytes.data()),n);
                if(!file)throw std::runtime_error("Guide exclusion mask read failed");
                auto excluded=edit::token_mask(bytes,frames,height,width);
                std::vector<float> keep(excluded.size());
                for(size_t i=0;i<excluded.size();++i)if(excluded[i]==0.f){c.token_indices.push_back(int(i));keep[i]=1.f;}
                if(c.token_indices.empty())throw std::invalid_argument("Guide exclusion mask removes every token");
                std::ofstream keep_out(out+"/guide_token_mask.f32",std::ios::binary);
                keep_out.write(reinterpret_cast<const char*>(keep.data()),keep.size()*sizeof(float));
                manifest["sparse_guide"]={{"retained_tokens",c.token_indices.size()},{"total_tokens",keep.size()},
                    {"policy","omit any causal/spatial token touched by exclusion; retain original positions"}};
            }
            c.latents=c.latents.to_cuda();c.timestep=0.999f;
            conditions.push_back(std::move(c));
        }
        if(request.contains("edit")){
            if(mode!="ref2va")throw std::invalid_argument("Masked edit requires REF2VA");
            const auto& entry=request.at("edit");
            if(entry.at("width")!=width||entry.at("height")!=height||entry.at("frames")!=frames)
                throw std::invalid_argument("Edit source must match output geometry");
            std::cout<<"encode masked edit source\n"<<std::flush;
            H3VideoVAE encoder(condition_vae_path);edit_source=encoder.encode_video(read_rgb(entry));
            write_tensor(out+"/edit_source_latent.f32",edit_source);
            std::ifstream mask_file(entry.at("mask").get<std::string>(),std::ios::binary|std::ios::ate);
            const size_t n=size_t(frames)*height*width;
            if(!mask_file||size_t(mask_file.tellg())!=n)throw std::invalid_argument("Edit mask byte count mismatch");
            std::vector<uint8_t> bytes(n);mask_file.seekg(0);mask_file.read(reinterpret_cast<char*>(bytes.data()),n);
            if(!mask_file)throw std::runtime_error("Edit mask read failed");
            edit_mask=edit::token_mask(bytes,frames,height,width);
            std::ofstream mask_out(out+"/edit_token_mask.f32",std::ios::binary);
            mask_out.write(reinterpret_cast<const char*>(edit_mask.data()),edit_mask.size()*sizeof(float));
            manifest["masked_edit"]={{"policy","binary white=generate; clean source pinned before/after Euler; preserved rows t=max(video_t,0.999)"},
                {"mask_mapping","per-chunk causal 1+4+4+4+4 temporal maximum and 32x32 spatial token maximum"},
                {"generated_tokens",std::count(edit_mask.begin(),edit_mask.end(),1.f)},{"total_video_tokens",edit_mask.size()}};
        }
        const auto first=H3Transformer::VisualCondition::Anchor::First,last=H3Transformer::VisualCondition::Anchor::Last,reference=H3Transformer::VisualCondition::Anchor::Reference;
        if((mode=="t2va"&&!conditions.empty())||(mode=="i2va"&&(conditions.size()!=1||conditions[0].anchor!=first))||
           (mode=="fl2va"&&(conditions.size()!=2||conditions[0].anchor!=first||conditions[1].anchor!=last))||
           (mode=="ref2va"&&(conditions.empty()||std::any_of(conditions.begin(),conditions.end(),[&](const auto& c){return c.anchor!=reference&&c.anchor!=H3Transformer::VisualCondition::Anchor::Guide;}))))
            throw std::invalid_argument("Condition anchors do not match H3 mode");
        manifest["condition_encode_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-conditions_start).count();
        if(!conditions.empty())manifest["visual_condition_augmentation"]={{"timestep",request.value("visual_cond_timestep",0.999f)},
            {"rng","std::mt19937/std::normal_distribution<float>, reset per image, channel-major patch order"}};
        const auto text_start=std::chrono::steady_clock::now();
        // Synchronization is diagnostic-only; do not benchmark these timings.
        const bool profile_text = request.value("profile_text_stages", false);
        nlohmann::json text_stages = nlohmann::json::array();
        auto stage_start = text_start;
        auto text_stage = [&](const char* name) {
            if (!profile_text) return;
            const auto status = cudaDeviceSynchronize();
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            const auto now = std::chrono::steady_clock::now();
            text_stages.push_back({{"stage", name}, {"seconds", std::chrono::duration<double>(now-stage_start).count()}});
            stage_start = now;
        };
        text_stage("preceding_condition_drain");
        std::vector<H3TextEncoder::VisualInput> visual_inputs;
        Tensor qwen_positions;
        if(!conditions.empty() && !remake) {
            if(!request.contains("vision_spans")||!request.contains("qwen_positions"))throw std::invalid_argument("Image modes require vision spans and Qwen MRoPE positions");
            H3VisionEncoder vision(model_paths.at("text_encoder"));
            int vision_index=0;
            for(const auto& span:request.at("vision_spans")) {
                const int index=span.at("condition_index");
                if(index<0||index>=int(conditions.size()))throw std::invalid_argument("Vision reference index out of bounds");
                std::cout<<"encode vision reference "<<index+1<<'\n'<<std::flush;
                auto result=vision.encode(read_rgb(span.contains("rgb")?span:request.at("visual_conditions").at(index)));
                H3TextEncoder::VisualInput item;item.start=span.at("start");item.embeddings=result.embeddings;item.deepstack=result.deepstack;
                if(result.grid_h!=span.at("grid_h").get<int>()||result.grid_w!=span.at("grid_w").get<int>())throw std::invalid_argument("Vision grid does not match presentation");
                write_tensor(out+"/vision_embedding_"+std::to_string(vision_index)+".f32",item.embeddings);
                for(int d=0;d<3;++d)write_tensor(out+"/vision_deepstack_"+std::to_string(vision_index)+"_"+std::to_string(d)+".f32",item.deepstack[d]);
                visual_inputs.push_back(std::move(item));++vision_index;
            }
            const auto positions=request.at("qwen_positions").get<std::vector<std::vector<float>>>();
            if(positions.size()!=request.at("tokens").size())throw std::invalid_argument("Qwen position count mismatch");
            qwen_positions=Tensor({int64_t(positions.size()),3},DataType::FP32,Backend::CPU);
            for(size_t i=0;i<positions.size();++i){if(positions[i].size()!=3)throw std::invalid_argument("Qwen positions must have 3 axes");for(int d=0;d<3;++d)static_cast<float*>(qwen_positions.data())[i*3+d]=positions[i][d];}
            write_tensor(out+"/qwen_positions.f32",qwen_positions);qwen_positions=qwen_positions.to_cuda();
        }
        text_stage("vision_encode_and_artifacts");
        H3Transformer transformer(model_paths.at("dit"));
        const int mlp_chunk_rows = request.value("mlp_chunk_rows", (remake || solar || ic) ? 2048 : 0);
        transformer.set_attention_group_heads(request.value("attention_group_heads",0));
        transformer.set_mlp_chunk_rows(mlp_chunk_rows);
        manifest["mlp_chunk_rows"] = mlp_chunk_rows;
        transformer.set_fp8_scope(request.value("fp8_scope", std::string("all")));
        if (request.contains("loras")) {
            if(model_paths.contains("lora"))throw std::invalid_argument("Use either loras or legacy models.lora");
            for(const auto& adapter:request.at("loras"))transformer.load_lora(adapter.at("path"),adapter.value("strength",1.f));
        } else if (model_paths.contains("lora")) transformer.load_lora(model_paths.at("lora"), request.value("lora_strength", 1.0f));
        text_stage("dit_and_lora_metadata");
        const auto ids = request.at("tokens").get<std::vector<int>>();
        const auto cache = request.value("embedding_cache", std::string());
        if(!cache.empty()&&!conditions.empty())throw std::invalid_argument("Image modes cannot bypass visual Qwen encoding with a text cache");
        std::vector<Tensor> refined_windows;
        Tensor refined;
        const bool has_window_text=request.contains("window_tokens");
        auto make_positions=[](const nlohmann::json& value) {
            const auto rows=value.get<std::vector<std::vector<float>>>();
            Tensor positions({int64_t(rows.size()),3},DataType::FP32,Backend::CPU);
            for(size_t i=0;i<rows.size();++i){if(rows[i].size()!=3)throw std::invalid_argument("Window Qwen positions must have 3 axes");for(int d=0;d<3;++d)static_cast<float*>(positions.data())[i*3+d]=rows[i][d];}
            return positions.to_cuda();
        };
        if(has_window_text){
            if(!request.contains("window_text_tags")||request.at("window_tokens").size()!=request.at("window_text_tags").size())
                throw std::invalid_argument("Window text tokens/tags mismatch");
            if(!conditions.empty()&&(!request.contains("window_qwen_positions")||request.at("window_qwen_positions").size()!=request.at("window_tokens").size()))
                throw std::invalid_argument("Window visual prompts require Qwen positions");
            H3TextEncoder encoder(model_paths.at("text_encoder"));
            encoder.set_weight_loading(qwen_weight_loading(request));
            const auto window_tokens=request.at("window_tokens").get<std::vector<std::vector<int>>>();
            const auto window_tags=request.at("window_text_tags").get<std::vector<std::vector<int>>>();
            for(size_t index=0;index<window_tokens.size();++index){
                Tensor local_positions;
                if(!conditions.empty())local_positions=make_positions(request.at("window_qwen_positions").at(index));
                auto local=encoder.encode(window_tokens[index], [&](int i, const Tensor&){ if (i % 10 == 9) std::cout << "window text " << index+1 << " layer " << i+1 << "/50\n" << std::flush; },visual_inputs,local_positions.data()?&local_positions:nullptr);
                text_stage("window_qwen_encode");
                write_tensor(out+"/text_embedding_window_"+std::to_string(index)+".f32",local);
                text_stage("window_embedding_artifact");
                refined_windows.push_back(transformer.refine_text(local));
                text_stage("window_text_refiner");
            }
            manifest["window_text_encoding"]={{"windows",window_tokens.size()},{"policy","one Qwen encode/refine per timeline window; shared model weights and visual prefix"}};
        }else{
            Tensor embedding;
            if (!cache.empty()) {
                embedding = Tensor({static_cast<int64_t>(ids.size()), 5120}, DataType::FP32, Backend::CPU);
                std::ifstream file(cache, std::ios::binary | std::ios::ate);
                if (!file || size_t(file.tellg()) != embedding.size_bytes()) throw std::runtime_error("Embedding cache size mismatch");
                file.seekg(0); file.read(static_cast<char*>(embedding.data()), embedding.size_bytes());
                if (!file) throw std::runtime_error("Embedding cache read failed");
                embedding = embedding.to_cuda();
            } else {
                H3TextEncoder encoder(model_paths.at("text_encoder"));
                encoder.set_weight_loading(qwen_weight_loading(request));
                embedding = encoder.encode(ids, [&](int i, const Tensor&) { if (i % 10 == 9) std::cout << "text " << i + 1 << "/50\n" << std::flush; },visual_inputs,qwen_positions.data()?&qwen_positions:nullptr);
                manifest["qwen_prefault"] = {{"jobs", encoder.prefault_jobs()},
                    {"page_bytes", encoder.prefault_bytes()}, {"checksum", encoder.prefault_checksum()}};
                const auto qr = encoder.qwen_ready_stats();
                if (qr.enabled) manifest["qwen_prefault_ready"] = {{"enabled", true},
                    {"pending", qr.pending}, {"not_ready", qr.not_ready},
                    {"retired", qr.retired}, {"forced", qr.forced}};
            }
            text_stage("qwen_encode_or_cache");
            write_tensor(out + "/text_embedding.f32", embedding);
            text_stage("embedding_artifact");
            refined=transformer.refine_text(embedding);
            text_stage("text_refiner");
        }
        visual_inputs.clear();qwen_positions=Tensor();
        text_stage("visual_release");
        if (profile_text) manifest["text_stage_profile"] = {{"synchronized_diagnostic", true}, {"stages", text_stages}};
        manifest["text_encode_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-text_start).count();
        const int lt = (frames - 5) / 17 * 5 + 2, lh = height / 16, lw = width / 16, at = int(std::lround(double(frames) / fps * 40));
        Tensor video({lt, lh, lw, 24}, DataType::FP32, Backend::CPU), audio({2, at, 32}, DataType::FP32, Backend::CPU);
        const uint32_t seed = request.value("seed", 42u);
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (auto* tensor : {&video, &audio}) for (int64_t i = 0; i < tensor->numel(); ++i) static_cast<float*>(tensor->data())[i] = normal(rng);
        if (clean_audio) {
            if (source_audio.size(1) < at) throw std::runtime_error("Held audio latent shorter than target");
            audio = temporal::take(source_audio, 0, at, true);
            source_audio = Tensor();
            if(remake)manifest["remake_conditioning"] = {{"vision_tower", false}, {"reference_posterior_seed", 42},
                {"reference_posterior_fp16_roundtrip", true}, {"source_audio_timestep", 1.0}};
            if(driving_audio)manifest["driving_audio_conditioning"] = {{"audio_held", true}, {"source_audio_timestep", 1.0}};
            write_tensor(out + "/source_audio_latent.f32", audio);
        }
        if(solar)manifest["solar_conditioning"]={{"structure_factor",2},{"audio_held",true},{"sampler","renoise"}};
        manifest["rng"] = "std::mt19937/std::normal_distribution<float>, channels-last order";
        write_tensor(out + "/video_noise.f32", video); write_tensor(out + "/audio_noise.f32", audio);
        const auto schedule=request.value("schedule",std::string("euler"));
        const bool piflow = schedule == "piflow";
        const bool dwd = transformer.has_dwd_head();
        if (dwd && (!piflow || !edit_mask.empty()))
            throw std::invalid_argument("DWD requires PiFlow, ordinary unmasked single-window attention");
        if (piflow && (steps != 2 && steps != 4)) throw std::invalid_argument("Pi-H3 requires 2 or 4 steps");
        const float pi_max_t = request.value("pi_max_raw_t", steps == 2 ? .93f : .96f);
        const float pi_final = request.value("pi_final_step_size_scale", .6f);
        auto sv = piflow ? piflow_schedule(steps, request.value("video_shift",12.f), pi_max_t, pi_final)
                         : noise_schedule(steps, request.value("video_shift", 12.0f),schedule);
        const auto sa = piflow ? piflow_schedule(steps, request.value("audio_shift",3.f), pi_max_t, pi_final)
                              : noise_schedule(steps, request.value("audio_shift", 3.0f),schedule);
        if (piflow) {
            if (ic || solar || loop || request.value("long_video", false))
                throw std::invalid_argument("Pi-H3 currently requires a single regular window");
            for (auto item : {std::pair<Tensor*,float>{&video, sv.front()}, {&audio, sa.front()}}) {
                if (item.first == &audio && clean_audio) continue;
                auto* x = static_cast<float*>(item.first->data());
                for (int64_t i = 0; i < item.first->numel(); ++i) x[i] *= item.second;
            }
            manifest["piflow"] = {{"max_raw_t",pi_max_t},{"final_step_size_scale",pi_final},
                {"initial_noise","sigma-scaled; zero initial latent"}};
        }
        if(ic){
            sv=request.at("video_sigmas").get<std::vector<float>>();
            if(sv.size()!=size_t(steps+1)||sv.back()!=0.f||sv.front()<=0||sv.front()>1)throw std::invalid_argument("IC sigma count/range invalid");
            for(size_t i=0;i+1<sv.size();++i)if(!std::isfinite(sv[i])||sv[i]<=sv[i+1])throw std::invalid_argument("IC sigmas must decrease to zero");
            auto init=read_latent_file(request.at("init_latent"),video.shape());auto* x=static_cast<float*>(video.data());const auto* z=static_cast<const float*>(init.data());
            for(int64_t i=0;i<video.numel();++i)x[i]=(1-sv[0])*z[i]+sv[0]*x[i];
            manifest["ic_conditioning"]={{"initial_latent_blend_sigma",sv[0]},{"audio_held",true},
                {"external_reference_latent",true},{"trim_cuda_pool_between_forwards",true}};
        }
        manifest["schedule"]=schedule;
        manifest["video_sigmas"] = sv; manifest["audio_sigmas"] = sa;
        manifest["video_latent_shape"] = video.shape(); manifest["audio_latent_shape"] = audio.shape();
        record();
        const int requested_cache_mib = request.value("dit_weight_cache_mib", 8192);
        if (requested_cache_mib < -1 || requested_cache_mib > 65536)
            throw std::invalid_argument("DiT weight cache MiB must be auto/-1 or 0..65536");
        int cache_mib = requested_cache_mib;
        bool adaptive_cache = requested_cache_mib == -1;
        size_t adaptive_free = 0, adaptive_total = 0;
        if (adaptive_cache) {
            // The 20-GiB profile is validated only for the short 832x480/56
            // workload on cards with at least 22 GiB total VRAM. Long
            // continuation windows use a bounded profile when the individual
            // window is bounded. At 768p this means a 39-frame window;
            // 832x480 can use a larger 158-frame window. A full 768p/124-frame
            // window previously reached OOM even with cache.
            const bool short_clip = !loop && !long_video && frames <= 56 &&
                int64_t(width) * height <= int64_t(832) * 480;
            const int window_frames = request.value("temporal_window", 124);
            const bool lowres_long_window = long_video && !loop &&
                window_frames <= 158 && int64_t(width) * height <= int64_t(832) * 480;
            const bool hd_long_window = long_video && !loop && window_frames <= 39 &&
                int64_t(width) * height <= int64_t(1376) * 768;
            const bool queried = cudaMemGetInfo(&adaptive_free, &adaptive_total) == cudaSuccess;
            const size_t min_total = size_t(22) << 30;
            // Conditions and the text/latent staging consume roughly 1--2
            // GiB before the cache is admitted.  The 18-GiB threshold leaves
            // room for the 20-GiB resident target plus the 1-GiB auto reserve.
            const size_t min_free = size_t(18) << 30;
            const bool large_card_headroom = queried && adaptive_total >= min_total && adaptive_free >= min_free;
            cache_mib = short_clip && large_card_headroom
                ? 20480 : (hd_long_window && large_card_headroom ? 13312 :
                    (hd_long_window ? 10240 : (short_clip || lowres_long_window ? 8192 : 0)));
        }
        if (cache_mib < 0 || cache_mib > 65536) throw std::invalid_argument("Resolved DiT weight cache MiB must be 0..65536");
        transformer.set_weight_cache_budget(size_t(cache_mib) * 1024 * 1024);
        const int lora_cache_mib = request.value("lora_weight_cache_mib", 0);
        if (lora_cache_mib < 0 || lora_cache_mib > cache_mib)
            throw std::invalid_argument("LoRA weight cache MiB must be 0..resolved DiT cache budget");
        transformer.set_lora_weight_cache_budget(size_t(lora_cache_mib) * 1024 * 1024);
        int cache_reserve_mib = request.value("dit_weight_cache_reserve_mib", 4096);
        if (cache_reserve_mib < 0 || cache_reserve_mib > 65536) throw std::invalid_argument("DiT cache reserve MiB must be 0..65536");
        if (adaptive_cache && cache_mib == 20480 && cache_reserve_mib > 1024) cache_reserve_mib = 1024;
        if (adaptive_cache && cache_mib == 13312 && cache_reserve_mib > 1024) cache_reserve_mib = 1024;
        if (adaptive_cache && cache_mib == 10240 && cache_reserve_mib > 1024) cache_reserve_mib = 1024;
        if (adaptive_cache && cache_mib == 8192 && long_video) {
            const int window_frames = request.value("temporal_window", 124);
            const bool hd_window = int64_t(width) * height > int64_t(832) * 480;
            const int safe_reserve = hd_window && window_frames <= 39 ? 1024 : 2048;
            if (cache_reserve_mib > safe_reserve) cache_reserve_mib = safe_reserve;
        }
        transformer.set_weight_cache_reserve(size_t(cache_reserve_mib) * 1024 * 1024);
        const int requested_host_cache_mib = request.value("host_weight_cache_mib", 0);
        if (requested_host_cache_mib < -1 || requested_host_cache_mib > 65536)
            throw std::invalid_argument("Host weight cache MiB must be auto/-1 or 0..65536");
        const size_t host_available_bytes = available_host_memory_bytes();
        const bool adaptive_host_cache = requested_host_cache_mib == -1;
        int host_cache_mib = requested_host_cache_mib;
        if (adaptive_host_cache) {
            // The host cache retains about 20 GiB of compact FP32/LoRA
            // tensors on the tested H3 checkpoint. Keep a conservative
            // 8-GiB system reserve and only select it for the four-step
            // image-conditioned workloads where the repeated reads are
            // measurable. One-step probes intentionally avoid the fill cost.
            const bool eligible_mode = mode == "fl2va" || mode == "ref2va";
            const bool eligible_request = !loop && steps >= 2 && eligible_mode;
            const size_t min_available = size_t(40) << 30;
            host_cache_mib = eligible_request && host_available_bytes >= min_available ? 32768 : 0;
        }
        transformer.set_host_weight_cache_budget(size_t(host_cache_mib) * 1024 * 1024);
        transformer.set_async_weight_prefetch(request.value("async_weight_prefetch", false));
        transformer.set_async_weight_h2d(request.value("async_weight_h2d", false));
        if (const char* flag = std::getenv("H3_DIT_PREFAULT_READY")) {
            const std::string value(flag);
            if (value != "0" && value != "1")
                throw std::invalid_argument("H3_DIT_PREFAULT_READY must be 0 or 1");
            if (value == "1") {
                const char* prefault = std::getenv("H3_DIT_PREFAULT_MIB");
                if (!prefault || std::string(prefault) != "512")
                    throw std::invalid_argument("Ready-only page prefault requires H3_DIT_PREFAULT_MIB=512");
                transformer.set_prefault_ready_only(true);
            }
        }
        const auto denoise_start=std::chrono::steady_clock::now();
        // Outlive the future, including its joining exceptional destruction.
        double vae_preload_prepare_seconds = 0;
        std::future<std::unique_ptr<H3VideoVAE>> prepared_video_vae;
        size_t vae_preload_budget = 0;
        if (const char* setting = std::getenv("H3_VAE_HOST_PRELOAD_MIB")) {
            const std::string text(setting);
            if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("H3_VAE_HOST_PRELOAD_MIB must be 0..6144");
            const auto mib = std::stoull(text);
            if (mib > 6144) throw std::invalid_argument("H3_VAE_HOST_PRELOAD_MIB must be 0..6144");
            vae_preload_budget = size_t(mib) << 20;
        }
        bool vae_preload_admitted = false;
        int vae_preload_trigger_step = 0;
        auto prepare_video_vae_for_last_step = [&](int step) {
            // Keep owning host weights close to consumption. Early preparation
            // left anonymous buffers idle long enough to be swapped out.
            if (step + 1 != steps || loop || long_video ||
                (mode != "fl2va" && mode != "ref2va") || !vae_preload_budget)
                return;
            // Heuristic host headroom, not a guarantee of page residency.
            if (available_host_memory_bytes() < vae_preload_budget + (size_t(8) << 30))
                return;
            vae_preload_admitted = true;
            vae_preload_trigger_step = step + 1;
            // Construct on the main thread (math policy), then give the worker
            // sole ownership. Its body uses only owning CPU reads. Future get
            // propagates errors; destruction joins even if denoising throws.
            auto decoder = std::make_unique<H3VideoVAE>(model_paths.at("video_vae"));
            prepared_video_vae = std::async(std::launch::async,
                [decoder = std::move(decoder), vae_preload_budget, &vae_preload_prepare_seconds]() mutable {
                    const auto begin = std::chrono::steady_clock::now();
                    decoder->prepare_decoder_host_weights(vae_preload_budget);
                    vae_preload_prepare_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                    return std::move(decoder);
                });
        };
        transformer.prepare_merged_qkv_weights();
        // AdaLN projections are independent of the evolving latent.  For a
        // regular (non-windowed) clip, bake all denoise states in one larger
        // GEMM per block so the FP8 conversion, cuBLASLt dispatch and weight
        // read are amortized across steps.  Windowed/loop requests have
        // different local condition layouts and intentionally use the
        // conservative per-forward fallback until their layouts are grouped.
        if (!loop && !long_video) {
            std::vector<float> adaln_video_times, adaln_audio_times;
            adaln_video_times.reserve(static_cast<size_t>(steps));
            adaln_audio_times.reserve(static_cast<size_t>(steps));
            for (int i = 0; i < steps; ++i) {
                adaln_video_times.push_back(1.0f - sv[static_cast<size_t>(i)]);
                adaln_audio_times.push_back(clean_audio ? 1.f : 1.0f - sa[static_cast<size_t>(i)]);
            }
            transformer.prepare_adaln_schedule(adaln_video_times, adaln_audio_times,
                                               conditions, !edit_mask.empty());
            const char* enable_adaln = std::getenv("LOCRAFT_H3_ENABLE_ADALN_CACHE");
            manifest["adaln_schedule_cache"] = enable_adaln != nullptr &&
                std::string(enable_adaln) != "0" &&
                std::getenv("LOCRAFT_H3_DISABLE_ADALN_CACHE") == nullptr;
        }
        const auto text_tags=request.value("text_tags",std::vector<int>());
        const auto window_text_tags=request.value("window_text_tags",std::vector<std::vector<int>>());
        auto pin_edit=[&]{if(edit_source.data())edit::pin(static_cast<float*>(video.data()),static_cast<const float*>(edit_source.data()),edit_mask,lt,lh,lw);};
        auto progress=[&](int block,const Tensor&){if(block%10==9)std::cout<<"  block "<<block+1<<"/50\n"<<std::flush;};
        Tensor loop_video,loop_audio;
        if(loop){
            const int clips=(frames-5)/17,nv=clips*5,na=temporal::audio_ticks(clips*17),pv=pad*5,pa=temporal::audio_ticks(pad*17);
            loop_video=temporal::take(video,0,nv);loop_audio=temporal::take(audio,0,na,true);
            auto swap=temporal::take(video,0,nv);
            std::mt19937 fresh_rng(seed+1);std::normal_distribution<float> fresh_normal;
            for(int64_t i=0;i<swap.numel();++i)static_cast<float*>(swap.data())[i]=fresh_normal(fresh_rng)-static_cast<const float*>(loop_video.data())[i];
            write_tensor(out+"/loop_noise_swap.f32",swap);
            const int max_clips=(chunk-5)/17-2*pad;
            const int output_frames=clips*17;
            manifest["output_frames"]=output_frames;
            manifest["loop_sampling"]={{"pad_clips",pad},{"views",views},{"max_core_clips_per_window",max_clips},
                {"policy","synchronous Euler over periodic AV core; video view 0 only; distance-weighted second audio view; fixed fresh padding noise"},
                {"video_core_shape",loop_video.shape()},{"audio_core_shape",loop_audio.shape()}};
            manifest["loop_sampling"]["overlap_clips"]=overlap;
            if(overlap&&clips>max_clips){
                manifest["loop_sampling"]["policy"]="equal-length periodic overlapping cores; normalized sine-squared velocity blend before synchronous Euler; video view0; distance-weighted second audio view; fixed fresh padding noise";
                for(auto w:temporal::ring_plan(clips,max_clips,overlap))
                    manifest["loop_sampling"]["core_windows"].push_back({{"start_clip",w.start},{"clips",w.frames}});
            }
            for(int step=0;step<steps;++step){
                std::cout<<"loop denoise step "<<step+1<<'/'<<steps<<'\n'<<std::flush;
                temporal::Predictor predict=[&](const Tensor& v,const Tensor& a,int rotation,int c,int count){
                        std::cout<<"  periodic view "<<rotation<<" clips "<<c<<".."<<c+count<<'\n'<<std::flush;
                        auto pred=transformer.forward(v.to_cuda(),a.to_cuda(),refined,1-sv[step],1-sa[step],progress,conditions,text_tags);
                        return temporal::AV{std::move(pred.video),std::move(pred.audio)};
                    };
                auto velocity=overlap&&clips>max_clips
                    ?temporal::overlapping_prediction(loop_video,loop_audio,swap,sv[step],at-na,pad,max_clips,overlap,views,predict)
                    :temporal::periodic_prediction(loop_video,loop_audio,swap,sv[step],at-na,pad,max_clips,views,predict);
                write_tensor(out+"/loop_video_velocity_step_"+std::to_string(step+1)+".f32",velocity.first);
                write_tensor(out+"/loop_audio_velocity_step_"+std::to_string(step+1)+".f32",velocity.second);
                euler(loop_video,velocity.first,sv[step]-sv[step+1]);euler(loop_audio,velocity.second,sa[step]-sa[step+1]);
                write_tensor(out+"/loop_video_step_"+std::to_string(step+1)+".f32",loop_video);
                write_tensor(out+"/loop_audio_step_"+std::to_string(step+1)+".f32",loop_audio);
            }
            video=temporal::take(loop_video,0,lt);audio=temporal::take(loop_audio,0,at,true);
        }else if(long_video){
            const auto windows=temporal::plan(frames,chunk,context);
            const bool window_gpu_euler = request.value("window_gpu_euler", false);
            manifest["window_gpu_euler"] = window_gpu_euler;
            for(size_t index=0;index<windows.size();++index){
                const auto w=windows[index];const int v0=w.start/17*5,vc=temporal::tokens(w.frames);
                const int a0=temporal::audio_ticks(w.start),ac=temporal::audio_ticks(w.start+w.frames)-a0;
                const int vp=index?temporal::tokens(context):0,ap=index?temporal::audio_ticks(w.start+context)-a0:0;
                auto v=temporal::take(video,v0,vc),a=temporal::take(audio,a0,ac,true);
                Tensor clean_v,clean_a;
                if(index){clean_v=temporal::take(v,0,vp);clean_a=temporal::take(a,0,ap,true);}
                const auto tag="window_"+std::to_string(index);
                const auto& local_text=refined_windows.empty()?refined:refined_windows.at(index);
                const auto& local_tags=window_text_tags.empty()?text_tags:window_text_tags.at(index);
                write_tensor(out+"/"+tag+"_initial_video.f32",v);write_tensor(out+"/"+tag+"_initial_audio.f32",a);
                std::vector<H3Transformer::VisualCondition> local_conditions;
                for(const auto& c:conditions){
                    if(c.anchor==first&&index!=0)continue;
                    if(c.anchor==last&&index+1!=windows.size())continue;
                    local_conditions.push_back(c);
                }
                std::cout<<"temporal window "<<index+1<<'/'<<windows.size()<<" start="<<w.start<<" frames="<<w.frames<<'\n'<<std::flush;
                if (window_gpu_euler) {
                    auto device_v = v.to_cuda(), device_a = a.to_cuda();
                    auto clean_device_v = index ? clean_v.to_cuda() : Tensor();
                    auto clean_device_a = index ? clean_a.to_cuda() : Tensor();
                    for(int step=0;step<steps;++step){
                        auto velocity=transformer.forward(device_v,device_a,local_text,1-sv[step],1-sa[step],progress,local_conditions,local_tags,{},vp,ap);
                        cuda::h3_euler_inplace(device_v,velocity.video,sv[step]-sv[step+1]);
                        cuda::h3_euler_inplace(device_a,velocity.audio,sa[step]-sa[step+1]);
                        if(index){copy_temporal_prefix_cuda(device_v,clean_device_v,vp,false);copy_temporal_prefix_cuda(device_a,clean_device_a,ap,true);}
                        write_tensor(out+"/"+tag+"_video_step_"+std::to_string(step+1)+".f32",device_v);
                        write_tensor(out+"/"+tag+"_audio_step_"+std::to_string(step+1)+".f32",device_a);
                    }
                    v = device_v.to_cpu(); a = device_a.to_cpu();
                } else {
                    for(int step=0;step<steps;++step){
                        auto velocity=transformer.forward(v.to_cuda(),a.to_cuda(),local_text,1-sv[step],1-sa[step],progress,local_conditions,local_tags,{},vp,ap);
                        euler(v,velocity.video,sv[step]-sv[step+1]);euler(a,velocity.audio,sa[step]-sa[step+1]);
                        if(index){temporal::put(v,clean_v,0,0,vp);temporal::put(a,clean_a,0,0,ap,true);}
                        write_tensor(out+"/"+tag+"_video_step_"+std::to_string(step+1)+".f32",v);
                        write_tensor(out+"/"+tag+"_audio_step_"+std::to_string(step+1)+".f32",a);
                    }
                }
                temporal::put(video,v,v0,0,vc);temporal::put(audio,a,a0,0,ac,true);
                manifest["temporal_windows"].push_back({{"start_frame",w.start},{"frames",w.frames},{"video_start",v0},{"video_count",vc},
                    {"audio_start",a0},{"audio_count",ac},{"video_prefix",vp},{"audio_prefix",ap}});record();
            }
            manifest["long_video_policy"]="single process; shared global noise; clean AV prefix t=1 pinned each Euler step; one final global VAE decode; reference blocks shared across windows";
        }else{
            // The regular path has no temporal window or masked edit. Keep
            // the evolving latents on CUDA and apply Euler in-place; the old
            // CPU reference path remains for edit/continuation semantics.
            const std::string sampler = request.value("sampler", std::string("euler"));
            if (sampler != "euler" && sampler != "renoise")
                throw std::invalid_argument("Unknown sampler: " + sampler);
            const bool renoise = solar || sampler == "renoise";
            if (renoise && piflow)
                throw std::invalid_argument("Renoise sampler cannot be combined with PiFlow");
            manifest["sampler"] = renoise ? "renoise" : "euler";
            const bool gpu_euler = !renoise && edit_mask.empty() &&
                std::getenv("LOCRAFT_H3_DISABLE_GPU_EULER") == nullptr;
            manifest["gpu_euler"] = gpu_euler;
            if (gpu_euler) {
                Tensor device_video = video.to_cuda(), device_audio = audio.to_cuda();
                for(int step=0;step<steps;++step){
                    std::cout<<"denoise step "<<step+1<<'/'<<steps<<'\n'<<std::flush;
                    if (ic) trim_ic_pool();
                    if (!dwd) prepare_video_vae_for_last_step(step);
                    transformer.capture_dwd_features(dwd && step == steps-1);
                    auto velocity=transformer.forward(device_video,device_audio,refined,1-sv[step],clean_audio?1.f:1-sa[step],progress,conditions,text_tags);
                    cuda::h3_euler_inplace(device_video,velocity.video,sv[step]-sv[step+1]);
                    if (!clean_audio) cuda::h3_euler_inplace(device_audio,velocity.audio,sa[step]-sa[step+1]);
                    write_tensor(out+"/video_latent_step_"+std::to_string(step+1)+".f32",device_video);
                }
                video = device_video.to_cpu();
                audio = device_audio.to_cpu();
            } else {
                pin_edit();
                std::mt19937_64 renoise_rng(uint64_t(seed)^0x9e3779b97f4a7c15ULL);
                std::normal_distribution<float> renoise_normal;
                for(int step=0;step<steps;++step){
                    std::cout<<"denoise step "<<step+1<<'/'<<steps<<'\n'<<std::flush;
                    if (ic) trim_ic_pool();
                    if (!dwd) prepare_video_vae_for_last_step(step);
                    transformer.capture_dwd_features(dwd && step == steps-1);
                    auto velocity=transformer.forward(video.to_cuda(),audio.to_cuda(),refined,1-sv[step],clean_audio?1.f:1-sa[step],progress,conditions,text_tags,edit_mask);
                    if(renoise){
                        auto v=velocity.video.to_cpu();auto* x=static_cast<float*>(video.data());const auto* vel=static_cast<const float*>(v.data());
                        for(int64_t k=0;k<video.numel();++k){
                            const float x0=x[k]+sv[step]*vel[k];
                            x[k]=sv[step+1]>0?(1-sv[step+1])*x0+sv[step+1]*renoise_normal(renoise_rng):x0;
                            if(!std::isfinite(x[k]))throw std::runtime_error("Nonfinite Renoise video latent");
                        }
                        if (!clean_audio) {
                            auto a=velocity.audio.to_cpu();auto* ax=static_cast<float*>(audio.data());const auto* avel=static_cast<const float*>(a.data());
                            for(int64_t k=0;k<audio.numel();++k){
                                const float x0=ax[k]+sa[step]*avel[k];
                                ax[k]=sa[step+1]>0?(1-sa[step+1])*x0+sa[step+1]*renoise_normal(renoise_rng):x0;
                                if(!std::isfinite(ax[k]))throw std::runtime_error("Nonfinite Renoise audio latent");
                            }
                        }
                    }else{
                        euler(video,velocity.video,sv[step]-sv[step+1]);
                        if (!clean_audio) euler(audio,velocity.audio,sa[step]-sa[step+1]);
                    }
                    pin_edit();
                    write_tensor(out+"/video_latent_step_"+std::to_string(step+1)+".f32",video);
                }
            }
        }
        write_tensor(out + "/video_latent.f32", video); write_tensor(out + "/audio_latent.f32", audio);
        if(request.contains("save_video_latent")){
            const bool previous=persist_intermediates;persist_intermediates=true;
            write_tensor(request.at("save_video_latent"),video);persist_intermediates=previous;
        }
        manifest["denoise_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-denoise_start).count();
        manifest["experimental_qkv_merge"] = {{"builds", transformer.merged_qkv_builds()},
            {"hits", transformer.merged_qkv_hits()}, {"host_bytes", transformer.merged_qkv_host_bytes()}};
        manifest["dit_weight_cache"] = {{"requested_budget_mib", requested_cache_mib},
            {"adaptive", adaptive_cache}, {"budget_mib", cache_mib}, {"reserve_mib", cache_reserve_mib},
            {"adaptive_free_mib", adaptive_free ? static_cast<int64_t>(adaptive_free / (size_t(1024) * 1024)) : 0},
            {"adaptive_total_mib", adaptive_total ? static_cast<int64_t>(adaptive_total / (size_t(1024) * 1024)) : 0},
            {"resident_bytes", transformer.weight_cache_bytes()},
            {"hits", transformer.weight_cache_hits()}, {"uploads", transformer.weight_cache_uploads()},
            {"uploaded_bytes", transformer.weight_cache_uploaded_bytes()},
            {"lora_budget_mib", lora_cache_mib},
            {"requested_host_budget_mib", requested_host_cache_mib},
            {"host_budget_mib", host_cache_mib},
            {"host_available_mib", host_available_bytes / (1024 * 1024)},
            {"host_policy", adaptive_host_cache ? "guarded 32GiB host profile for non-loop FL2VA/REF2VA steps>=2 with >=40GiB available; otherwise disabled"
                                                  : "explicit host weight cache budget"},
            {"host_resident_bytes", transformer.host_weight_cache_bytes()},
            {"host_hits", transformer.host_weight_cache_hits()},
            {"host_reads", transformer.host_weight_cache_reads()},
            {"prefault_bytes", transformer.prefault_bytes()},
            {"prefault_jobs", transformer.prefault_jobs()},
            {"prefault_checksum", transformer.prefault_checksum()},
            {"async_weight_prefetch", request.value("async_weight_prefetch", false)},
            {"async_weight_h2d", request.value("async_weight_h2d", false)},
            {"policy", adaptive_cache ? "guarded 20GiB short-clip profile; 13GiB 768p<=39f on >=22GiB cards, 10GiB fallback, and 8GiB 480p<=158f continuation windows; zero for larger workloads"
                                       : "bounded compact immutable weights; explicit admission reserve; release before VAE"}};
        transformer.clear_weight_cache();
        const auto ready_stats = transformer.prefault_ready_stats();
        if (ready_stats.enabled)
            manifest["prefault_ready_only"] = {{"enabled", true}, {"pending", ready_stats.pending},
                {"not_ready", ready_stats.not_ready}, {"retired", ready_stats.retired},
                {"forced", ready_stats.forced}};
        release_cuda_tensor_cache();
        conditions.clear();
        if (ic) trim_ic_pool();
        const auto video_start=std::chrono::steady_clock::now();
        Tensor pixels;
        const int output_frames=loop?frames-5:frames;
        if (dwd) {
            std::cout << "decode native DWD pixel head\n" << std::flush;
            auto hidden=transformer.take_dwd_hidden(),time=transformer.take_dwd_time();
            pixels=decode_h3_dwd(transformer.dwd_adapter_path(),hidden,time,video.size(0),height/16,width/16,frames,
                [](int layer){std::cout << "  DWD layer " << layer+1 << "/8\n" << std::flush;});
            manifest["video_decoder"]="native Pi-H3 DWD Sol pixel head (no Video VAE decode)";
            const std::string cur_math = cuda::linear_math_mode();
            manifest["dwd_quantized_linear"] = (cur_math != "fp32" && cur_math != "tf32")
                ? "H256 ConvRot dynamic per-row INT8 Tensor Core GEMM (cuBLASLt INT32 accum); BF16 FlashAttention"
                : "H256 ConvRot dequantization + TF32/FP32 GEMM; BF16 FlashAttention";
        } else {
        std::cout << "decode Video VAE\n" << std::flush;
        const auto vae_preload_wait_start = std::chrono::steady_clock::now();
        auto video_vae_owner = prepared_video_vae.valid() ? prepared_video_vae.get()
            : std::make_unique<H3VideoVAE>(model_paths.at("video_vae"));
        const double vae_preload_wait_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - vae_preload_wait_start).count();
        auto& vae = *video_vae_owner;
        const bool vae_fp16_gemm = request.value("vae_fp16_gemm", false) || validated_profile_enabled();
        vae.set_fp16_gemm(vae_fp16_gemm);
        const int video_vae_tile_size = request.value("video_vae_tile_size", 16);
        vae.set_decode_tile_size(video_vae_tile_size);
        manifest["video_vae_tile_size"] = video_vae_tile_size;
        const int decode_frames=loop?frames+2*pad*17:frames;
        auto decode_video=loop?temporal::take(loop_video,-pad*5,loop_video.size(0)+2*pad*5+2):video;
        pixels = vae.decode(decode_video, decode_frames);
        manifest["vae_host_preload"] = {{"budget_bytes", vae_preload_budget}, {"admitted", vae_preload_admitted},
            {"storage", vae.host_preload_is_mapped() ? "mapped_pages" : "owning_cpu"},
            {"mapped_page_bytes", vae.host_preload_mapped_page_bytes()},
            {"policy", "last_regular_dit_step"}, {"trigger_step", vae_preload_trigger_step},
            {"prepared_bytes", vae.host_preload_bytes()}, {"remaining_bytes", vae.host_preload_remaining_bytes()},
            {"hits", vae.host_preload_hits()}, {"prepare_seconds", vae_preload_prepare_seconds},
            {"join_or_construct_seconds", vae_preload_wait_seconds}};
        }
        const int64_t pixel_offset=loop?int64_t(pad*17)*height*width*3:0;
        const int64_t pixel_count=int64_t(output_frames)*height*width*3;
        const auto* values = static_cast<const float*>(pixels.data())+pixel_offset;
        std::vector<uint8_t> bytes(pixel_count);
        for (int64_t i = 0; i < pixel_count; ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("Non-finite decoded pixel");
            bytes[i] = static_cast<uint8_t>(std::clamp(values[i] * 255.0f + 0.5f, 0.0f, 255.0f));
        }
        std::ofstream raw(out + "/video.rgb", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        raw.close();
        if (!raw) throw std::runtime_error("Video RGB write failed");
        manifest["video_decode_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-video_start).count();
        if (remake || driving_audio) manifest["audio_export"] = "Source PCM muxed by the CLI when enabled";
        if(model_paths.contains("audio_vae") && !clean_audio) {
            const auto audio_start=std::chrono::steady_clock::now();
            std::cout<<"decode Audio VAE\n"<<std::flush;
            H3AudioVAE audio_vae(model_paths.at("audio_vae"));
            const int pa=loop?temporal::audio_ticks(pad*17):0;
            auto decode_audio=loop?temporal::take(loop_audio,-pa,loop_audio.size(1)+2*pa,true):audio;
            auto pcm=audio_vae.decode(decode_audio,[&](int stage,const Tensor&){if(stage>=0)std::cout<<"  audio stage "<<stage+1<<"/7\n"<<std::flush;});
            const int samples=int(std::lround(double(output_frames)/fps*32000));
            if(loop){
                const int available=loop_audio.size(1)*800;
                pcm=temporal::periodic_pcm(pcm,pa*800,available,samples);
                manifest["loop_audio_duration"]={{"decoded_core_samples",available},{"output_samples",samples},
                    {"policy","periodic linear resample of complete core to exact video duration; no silent padding"}};
            }
            write_wav(out+"/audio.wav",pcm,samples);
            manifest["audio_decode_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-audio_start).count();
            manifest["audio_export"]="audio.wav: stereo float32 PCM, 32000 Hz, aligned to video duration";
        }
        manifest["status"] = "rgb_complete";
        manifest["intermediates_written"] = persist_intermediates;
        manifest["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        record();
        std::cout << "Native H3 generated " << output_frames << " RGB frames at " << width << 'x' << height << " in " << manifest["seconds"] << " seconds\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
