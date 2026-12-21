#include "h3_video_vae.h"
#include "core/ops.h"
#include "hip/h3_kernels.h"
#include "hip/h3_nvfp4_gemm.h"
#include "hip/h3_conv.h"
#include "hip/kernels.h"
#include "hip/hip_compat.h"
#include "hip/hip_compat.h"
#include <random>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <limits>

namespace h3 {
namespace {
void copy_cuda(void* dst, const void* src, size_t bytes) {
    const auto status = hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice);
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
// Quant-conv output is channel-major: 24 means followed by 24 log variances.
Tensor pack_reference_moments(const Tensor& input, int t, int h, int w) {
    Tensor out({t,h,w,48}, DataType::FP32, Backend::CPU);
    const auto* source = static_cast<const float*>(input.data());
    auto* dst = static_cast<float*>(out.data());
    const int64_t voxels = int64_t(t) * h * w;
    for (int64_t i = 0; i < voxels; ++i)
        for (int c = 0; c < 48; ++c) dst[i * 48 + c] = source[c * voxels + i];
    return out;
}
}
H3VideoVAE::H3VideoVAE(const std::string& path) {
    if (!weights_.load(path) || weights_.tensor_shape("decoder.proj_out.weight") != std::vector<int64_t>{3072, 2048})
        throw std::runtime_error("Expected MiniMax H3 Video VAE or FastH3 fast-8L decoder");
    fast_decoder_ = weights_.has_tensor("decoder.proj_in.weight");
    if (fast_decoder_) {
        if (!weights_.has_tensor("decoder.transformer_blocks.7.ff.net.2.weight") ||
            weights_.tensor_shape("decoder.transformer_blocks.7.ff.net.2.weight") != std::vector<int64_t>{2048, 8192})
            throw std::runtime_error("Invalid FastH3 fast-8L decoder");
        decoder_blocks_ = 8;
    } else {
        if (!weights_.has_tensor("decoder.transformer_blocks.35.ff.w2.weight") ||
            weights_.tensor_shape("decoder.transformer_blocks.35.ff.w2.weight") != std::vector<int64_t>{2048, 8192})
            throw std::runtime_error("Expected MiniMax H3 FP16 Video VAE");
    }
    // The decoder's compact FP16 weights fit alongside activations on the
    // 4090. Retain them across spatial/time tiles, avoiding repeated PCIe IO.
    cache_weights_=std::string(cuda::linear_math_mode())!="fp32";
}
void H3VideoVAE::set_decode_tile_size(int latent_pixels) {
    if (latent_pixels < 16 || latent_pixels > 256 || latent_pixels % 16)
        throw std::invalid_argument("Video VAE decode tile size must be a 16..256 multiple of 16");
    decode_tile_size_ = latent_pixels;
}
void H3VideoVAE::prepare_decoder_host_weights(size_t budget_bytes,
        const std::function<void(size_t)>& progress) {
    if (!device_weights_.empty() || !host_weights_.empty() || host_preload_bytes_)
        throw std::logic_error("VAE host preparation requires a fresh decoder");
    if (!budget_bytes || fast_decoder_) return;
    std::vector<std::string> names = {"post_quant_conv.weight", "decoder.x_embedder.weight"};
    for (int i = 0; i < decoder_blocks_; ++i)
        for (const auto* suffix : {"attn.to_qkv.weight", "attn.to_out.weight", "ff.w1.weight", "ff.w2.weight"})
            names.push_back("decoder.transformer_blocks." + std::to_string(i) + "." + suffix);
    names.push_back("decoder.proj_out.weight");
    size_t total = 0;
    for (const auto& name : names) {
        // This experiment retains only the released raw FP16 matrices.
        if (weights_.tensor_dtype(name) != DataType::FP16) return;
        size_t bytes = 2;
        for (int64_t dim : weights_.tensor_shape(name)) {
            if (dim < 1 || bytes > std::numeric_limits<size_t>::max() / size_t(dim))
                throw std::runtime_error("VAE host preparation tensor size overflow");
            bytes *= size_t(dim);
        }
        if (bytes > budget_bytes - total) return;
        total += bytes;
    }
    const char* mapped = std::getenv("H3_VAE_MAPPED_PRELOAD");
    if (mapped && std::strcmp(mapped, "1") == 0) {
        // Keep immutable file pages instead of allocating a second 4.51 GiB
        // anonymous copy. This CPU-only worker owns the decoder exclusively;
        // the caller joins before any CUDA use. Prefault is a readiness hint,
        // not a lock or a promise that pages remain resident until upload.
        std::vector<SafetensorsLoader::MappedPages> pages;
        size_t page_bytes = 0;
        for (const auto& name : names) {
            auto view = weights_.mapped_tensor_pages(name, budget_bytes - page_bytes);
            if (!view.page_bytes()) return;
            page_bytes += view.page_bytes();
            pages.push_back(std::move(view));
        }
        std::unordered_set<std::string> prepared;
        size_t loaded = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            // Volatile page reads complete before progress/commit. Their
            // observable accesses preserve the prefault without a checksum.
            (void)pages[i].prefault();
            size_t bytes = 2;
            for (int64_t dim : weights_.tensor_shape(names[i])) bytes *= size_t(dim);
            loaded += bytes;
            prepared.insert(names[i]);
            if (progress) progress(loaded);
        }
        // A callback/read exception leaves no committed preparation. The
        // loader retains its read-only mapping through decode/destruction.
        mapped_host_weights_ = std::move(prepared);
        host_preload_mapped_ = true;
        host_preload_mapped_page_bytes_ = page_bytes;
        host_preload_bytes_ = host_preload_remaining_bytes_ = loaded;
        return;
    }
    // Commit only after all reads/callbacks succeed. A failed or interrupted
    // preparation releases its local tensors and leaves this instance reusable.
    std::unordered_map<std::string, Tensor> prepared;
    size_t loaded = 0;
    for (const auto& name : names) {
        auto value = weights_.get_tensor(name);
        loaded += value.size_bytes();
        prepared.emplace(name, std::move(value));
        if (progress) progress(loaded);
    }
    host_weights_ = std::move(prepared);
    host_preload_bytes_ = host_preload_remaining_bytes_ = loaded;
}
std::string H3VideoVAE::map_name(const std::string& name) const {
    if (!fast_decoder_) return name;
    if (name == "decoder.x_embedder.weight") return "decoder.proj_in.weight";
    if (name == "decoder.x_embedder.bias") return "decoder.proj_in.bias";
    const std::string block = "decoder.transformer_blocks.";
    if (name.rfind(block, 0) == 0) {
        const auto p = name.find('.', block.size());
        if (p != std::string::npos) {
            const std::string rest = name.substr(p + 1);
            if (rest == "attn.to_out.weight") return name.substr(0, p + 1) + "attn.to_out.0.weight";
            if (rest == "attn.to_out.bias") return name.substr(0, p + 1) + "attn.to_out.0.bias";
            if (rest == "ff.w1.weight") return name.substr(0, p + 1) + "ff.net.0.proj.weight";
            if (rest == "ff.w1.bias") return name.substr(0, p + 1) + "ff.net.0.proj.bias";
            if (rest == "ff.w2.weight") return name.substr(0, p + 1) + "ff.net.2.weight";
            if (rest == "ff.w2.bias") return name.substr(0, p + 1) + "ff.net.2.bias";
        }
    }
    return name;
}
Tensor H3VideoVAE::load_weight(const std::string& name) {
    const auto key_name = map_name(name);
    if(cache_weights_) {auto it=device_weights_.find(name);if(it!=device_weights_.end())return it->second;}
    auto mapped = mapped_host_weights_.find(key_name);
    if (mapped != mapped_host_weights_.end()) {
        // get_tensor_cuda uses the unchanged synchronous raw-byte upload.
        // Consume only after success so an exception cannot lose a weight.
        auto value = weights_.get_tensor_cuda(key_name);
        host_preload_remaining_bytes_ -= value.size_bytes();
        ++host_preload_hits_;
        mapped_host_weights_.erase(mapped);
        if (cache_weights_) device_weights_[name] = value;
        return value;
    }
    auto ready = host_weights_.find(key_name);
    auto value = ready == host_weights_.end() ? weights_.get_tensor(key_name).to_cuda() : ready->second.to_cuda();
    if (ready != host_weights_.end()) {
        host_preload_remaining_bytes_ -= ready->second.size_bytes();
        ++host_preload_hits_;
        // Original to_cuda is synchronous; its pageable source is no longer
        // needed after return. Preserve owning device cache behavior.
        host_weights_.erase(ready);
    }
    if(cache_weights_)device_weights_[name]=value;
    return value;
}
Tensor H3VideoVAE::load_float(const std::string& name) {
    const auto key=name+":float";
    if(cache_weights_) {auto it=device_weights_.find(key);if(it!=device_weights_.end())return it->second;}
    Tensor value;
    if (fast_decoder_ && (name == "latents_mean" || name == "latents_std") && !weights_.has_tensor(name)) {
        static const float mean[24] = {0.85791015625f,-0.96044921875f,1.06640625f,-0.5087890625f,-0.272705078125f,-1.3671875f,-0.25537109375f,-0.26904296875f,-0.53759765625f,-0.046417236328125f,0.66552734375f,0.1968994140625f,-0.5458984375f,-0.403564453125f,-0.23681640625f,0.25927734375f,-0.30126953125f,0.2113037109375f,-1.12109375f,0.358154296875f,-0.042236328125f,0.260498046875f,0.2286376953125f,0.70556640625f};
        static const float std[24] = {1.22265625f,1.2763671875f,1.68359375f,1.7548828125f,1.5634765625f,2.193359375f,0.96533203125f,1.056640625f,0.841796875f,0.77294921875f,1.8955078125f,0.94677734375f,0.7998046875f,0.449951171875f,0.7197265625f,0.69384765625f,2.9609375f,2.76953125f,3.048828125f,2.109375f,3.275390625f,3.162109375f,2.28125f,2.61328125f};
        value = Tensor({24}, DataType::FP32, Backend::CPU);
        std::memcpy(value.data(), name == "latents_mean" ? mean : std, sizeof(mean));
        value = value.to_cuda();
    } else value=weights_.get_tensor_as_float(map_name(name)).to_cuda();
    if(cache_weights_)device_weights_[key]=value;
    return value;
}
Tensor H3VideoVAE::project(const Tensor& x, const std::string& prefix) {
    auto weight = load_weight(prefix + ".weight");
    if (prefix == "post_quant_conv") weight = weight.reshape({24, 24});
    return ops::linear(x, weight, load_float(prefix + ".bias"));
}
Tensor H3VideoVAE::norm(const Tensor& x, const std::string& prefix) {
    return cuda::h3_rms_norm(x, load_float(prefix + ".weight"));
}

Tensor H3VideoVAE::encode_image_chunk(const Tensor& input, bool moments) {
    if(input.backend()!=Backend::CUDA||input.dtype()!=DataType::FP32||input.ndim()!=4||input.size(0)!=1||input.size(1)!=3)
        throw std::invalid_argument("Image encoder needs CUDA [1,3,H,W]");
    auto conv=[&](const Tensor& x,const std::string& prefix,int stride=1,int left=1,int right=1) {
        const auto key=prefix+":image_conv";
        Tensor spatial;
        auto cached=device_weights_.find(key);
        if(cache_weights_&&cached!=device_weights_.end())spatial=cached->second;
        else {
            auto weight=weights_.get_tensor_as_float(prefix+".weight");
            const auto shape=weight.shape();
            if(shape.size()!=5)throw std::runtime_error("Expected 3D VAE convolution");
            // T=1: causal front taps multiply zeros; only the LAST temporal tap survives.
            spatial=Tensor({shape[0],shape[1],shape[3],shape[4]},DataType::FP32,Backend::CPU);
            const size_t plane=shape[3]*shape[4];
            for(int64_t i=0;i<shape[0]*shape[1];++i)
                std::memcpy(static_cast<float*>(spatial.data())+i*plane,
                    static_cast<const float*>(weight.data())+(i*shape[2]+shape[2]-1)*plane,plane*sizeof(float));
            spatial=spatial.to_cuda();
            if(cache_weights_)device_weights_[key]=spatial;
        }
        return cuda::conv2d_reflect(x,spatial,load_float(prefix+".bias"),stride,left,right);
    };
    auto norm_act=[&](const Tensor& x,const std::string& prefix) {
        return cuda::groupnorm_silu(x,load_float(prefix+".weight"),load_float(prefix+".bias"));
    };
    auto hidden=conv(input,"encoder.conv_in");
    for(int level=0;level<6;++level) {
        for(int block=0;block<2;++block) {
            const auto prefix="encoder.down."+std::to_string(level)+".block."+std::to_string(block);
            auto branch=conv(norm_act(hidden,prefix+".norm1"),prefix+".conv1");
            branch=conv(norm_act(branch,prefix+".norm2"),prefix+".conv2");
            if(weights_.has_tensor(prefix+".nin_shortcut.weight")) hidden=conv(hidden,prefix+".nin_shortcut",1,0,0);
            hidden=ops::add(hidden,branch);
        }
        if(level<4)hidden=conv(hidden,"encoder.down."+std::to_string(level)+".downsample.conv",2,0,1);
    }
    hidden=conv(norm_act(hidden,"encoder.norm_out"),"encoder.conv_out");
    hidden=conv(hidden,"quant_conv",1,0,0).to_cpu();
    const int h=hidden.size(2),w=hidden.size(3);
    if (moments) return pack_reference_moments(hidden, 1, h, w);
    Tensor out({1,h,w,24},DataType::FP32,Backend::CPU);
    auto mean=weights_.get_tensor_as_float("latents_mean"),std=weights_.get_tensor_as_float("latents_std");
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)for(int c=0;c<24;++c)
        static_cast<float*>(out.data())[(y*w+x)*24+c]=(static_cast<const float*>(hidden.data())[(c*h+y)*w+x]-static_cast<const float*>(mean.data())[c])/static_cast<const float*>(std.data())[c];
    return out;
}

Tensor H3VideoVAE::encode_image(const Tensor& rgb, bool sample_posterior) {
    if(rgb.backend()!=Backend::CPU||rgb.dtype()!=DataType::FP32||rgb.ndim()!=3||rgb.size(2)!=3||rgb.size(0)%16||rgb.size(1)%16)
        throw std::invalid_argument("RGB must be CPU [H,W,3], dimensions divisible by 16");
    const int channels = sample_posterior ? 48 : 24;
    struct Axis {std::vector<int> starts,overlaps;};
    auto split=[](int length){Axis a;a.starts={0};if(length<=256)return a;
        int n=(length+255)/256;while(n*256-64*(n-1)<length)++n;
        a.overlaps.assign(n-1,64);int slack=(n*256-64*(n-1)-length)/16;
        for(int i=0;i<slack;++i)a.overlaps[i%(n-1)]+=16;
        for(int i=0;i<n-1;++i)a.starts.push_back(a.starts.back()+256-a.overlaps[i]);return a;};
    const int h=rgb.size(0),w=rgb.size(1),th=std::min(h,256),tw=std::min(w,256),lh=th/16,lw=tw/16;
    const auto ys=split(h),xs=split(w);
    const float means[]={.485f,.456f,.406f},stds[]={.229f,.224f,.225f};
    std::vector<Tensor> tiles;
    for(int y:ys.starts)for(int x:xs.starts){
        Tensor input({1,3,th,tw},DataType::FP32,Backend::CPU);
        for(int c=0;c<3;++c)for(int j=0;j<th;++j)for(int i=0;i<tw;++i)
            static_cast<float*>(input.data())[(c*th+j)*tw+i]=(static_cast<const float*>(rgb.data())[((y+j)*w+x+i)*3+c]-means[c])/stds[c];
        tiles.push_back(encode_image_chunk(input.to_cuda(), sample_posterior));
    }
    Tensor out({1,h/16,w/16,channels},DataType::FP32,Backend::CPU);
    for(size_t iy=0;iy<ys.starts.size();++iy)for(size_t ix=0;ix<xs.starts.size();++ix){
        const auto& source=tiles[iy*xs.starts.size()+ix];
        Tensor current(source.shape(),DataType::FP32,Backend::CPU);
        std::memcpy(current.data(),source.data(),source.size_bytes());auto* dst=static_cast<float*>(current.data());
        if(iy){int e=ys.overlaps[iy-1]/16;const auto* prev=static_cast<const float*>(tiles[(iy-1)*xs.starts.size()+ix].data());
            for(int y=0;y<e;++y)for(int x=0;x<lw;++x)for(int c=0;c<channels;++c){int i=(y*lw+x)*channels+c;float a=float(y)/e;dst[i]=prev[((lh-e+y)*lw+x)*channels+c]*(1-a)+dst[i]*a;}}
        if(ix){int e=xs.overlaps[ix-1]/16;const auto* prev=static_cast<const float*>(tiles[iy*xs.starts.size()+ix-1].data());
            for(int y=0;y<lh;++y)for(int x=0;x<e;++x)for(int c=0;c<channels;++c){int i=(y*lw+x)*channels+c;float a=float(x)/e;dst[i]=prev[(y*lw+lw-e+x)*channels+c]*(1-a)+dst[i]*a;}}
        int take_h=iy+1<ys.starts.size()?lh-ys.overlaps[iy]/16:lh,take_w=ix+1<xs.starts.size()?lw-xs.overlaps[ix]/16:lw;
        for(int y=0;y<take_h;++y)std::memcpy(static_cast<float*>(out.data())+((ys.starts[iy]/16+y)*(w/16)+xs.starts[ix]/16)*channels,dst+y*lw*channels,size_t(take_w)*channels*sizeof(float));
    }
    return sample_posterior ? sample_reference(out) : out;
}

Tensor H3VideoVAE::encode_video_chunk(const Tensor& input, bool moments) {
    if(input.backend()!=Backend::CUDA||input.dtype()!=DataType::FP32||input.ndim()!=5||input.size(0)!=1||input.size(1)!=3)
        throw std::invalid_argument("Video encoder requires CUDA [1,3,T,H,W]");
    auto conv=[&](const Tensor& x,const std::string& prefix,int st=1,int ss=1,int left=1,int right=1) {
        return cuda::conv3d_causal(x,load_float(prefix+".weight"),load_float(prefix+".bias"),st,ss,left,right);
    };
    auto act=[&](const Tensor& x,const std::string& prefix){return cuda::frame_groupnorm_silu(x,load_float(prefix+".weight"),load_float(prefix+".bias"));};
    auto hidden=conv(input,"encoder.conv_in");
    for(int level=0;level<6;++level){
        for(int block=0;block<2;++block){
            const auto prefix="encoder.down."+std::to_string(level)+".block."+std::to_string(block);
            auto branch=conv(act(hidden,prefix+".norm1"),prefix+".conv1");
            branch=conv(act(branch,prefix+".norm2"),prefix+".conv2");
            if(weights_.has_tensor(prefix+".nin_shortcut.weight"))hidden=conv(hidden,prefix+".nin_shortcut",1,1,0,0);
            hidden=ops::add(hidden,branch);
        }
        if(level<4)hidden=conv(hidden,"encoder.down."+std::to_string(level)+".downsample.conv",level==1||level==2?2:1,2,0,1);
    }
    hidden=conv(act(hidden,"encoder.norm_out"),"encoder.conv_out");
    hidden=conv(hidden,"quant_conv",1,1,0,0).to_cpu();
    const int t=hidden.size(2),h=hidden.size(3),w=hidden.size(4);
    if (moments) return pack_reference_moments(hidden, t, h, w);
    Tensor out({t,h,w,24},DataType::FP32,Backend::CPU);
    auto mean=weights_.get_tensor_as_float("latents_mean"),std=weights_.get_tensor_as_float("latents_std");
    for(int i=0;i<t;++i)for(int y=0;y<h;++y)for(int x=0;x<w;++x)for(int c=0;c<24;++c)
        static_cast<float*>(out.data())[((i*h+y)*w+x)*24+c]=(static_cast<const float*>(hidden.data())[((c*t+i)*h+y)*w+x]-static_cast<const float*>(mean.data())[c])/static_cast<const float*>(std.data())[c];
    return out;
}

Tensor H3VideoVAE::encode_video(const Tensor& rgb, bool sample_posterior) {
    if(rgb.backend()!=Backend::CPU||rgb.dtype()!=DataType::FP32||rgb.ndim()!=4||rgb.size(3)!=3||rgb.size(0)<5||rgb.size(0)%17!=5||rgb.size(1)%32||rgb.size(2)%32)
        throw std::invalid_argument("Video RGB requires CPU [17n+5,H,W,3], H/W divisible by 32");
    const int channels = sample_posterior ? 48 : 24;
    struct Axis{std::vector<int> starts,overlaps;};
    auto split=[](int length){Axis a;a.starts={0};if(length<=256)return a;
        int n=(length+255)/256;while(n*256-64*(n-1)<length)++n;
        a.overlaps.assign(n-1,64);int slack=(n*256-64*(n-1)-length)/16;
        for(int i=0;i<slack;++i)a.overlaps[i%(n-1)]+=16;
        for(int i=0;i<n-1;++i)a.starts.push_back(a.starts.back()+256-a.overlaps[i]);return a;};
    const int f=rgb.size(0),h=rgb.size(1),w=rgb.size(2),th=std::min(h,256),tw=std::min(w,256),lh=th/16,lw=tw/16;
    const auto ys=split(h),xs=split(w);const int chunks=(f+16)/17,lt=chunks*5-3;
    Tensor result({lt,h/16,w/16,channels},DataType::FP32,Backend::CPU);
    const float means[]={.485f,.456f,.406f},stds[]={.229f,.224f,.225f};
    for(int chunk=0;chunk<chunks;++chunk){
        std::vector<Tensor> tiles;
        for(int y0:ys.starts)for(int x0:xs.starts){
            Tensor input({1,3,17,th,tw},DataType::FP32,Backend::CPU);
            for(int c=0;c<3;++c)for(int i=0;i<17;++i)for(int y=0;y<th;++y)for(int x=0;x<tw;++x){
                int frame=std::min(chunk*17+i,f-1);
                static_cast<float*>(input.data())[((c*17+i)*th+y)*tw+x]=(static_cast<const float*>(rgb.data())[((frame*h+y0+y)*w+x0+x)*3+c]-means[c])/stds[c];
            }
            tiles.push_back(encode_video_chunk(input.to_cuda(), sample_posterior));
        }
        for(size_t iy=0;iy<ys.starts.size();++iy)for(size_t ix=0;ix<xs.starts.size();++ix){
            auto tile=tiles[iy*xs.starts.size()+ix];auto* dst=static_cast<float*>(tile.data());
            // Blend against original neighbours, matching the encoder reference.
            Tensor blended(tile.shape(),DataType::FP32,Backend::CPU);std::memcpy(blended.data(),dst,tile.size_bytes());dst=static_cast<float*>(blended.data());
            if(iy){int overlap=ys.overlaps[iy-1]/16;const auto* prev=static_cast<const float*>(tiles[(iy-1)*xs.starts.size()+ix].data());
                for(int t=0;t<5;++t)for(int y=0;y<overlap;++y)for(int x=0;x<lw;++x)for(int c=0;c<channels;++c){float a=float(y)/overlap;int idx=((t*lh+y)*lw+x)*channels+c;dst[idx]=prev[((t*lh+lh-overlap+y)*lw+x)*channels+c]*(1-a)+dst[idx]*a;}}
            if(ix){int overlap=xs.overlaps[ix-1]/16;const auto* prev=static_cast<const float*>(tiles[iy*xs.starts.size()+ix-1].data());
                for(int t=0;t<5;++t)for(int y=0;y<lh;++y)for(int x=0;x<overlap;++x)for(int c=0;c<channels;++c){float a=float(x)/overlap;int idx=((t*lh+y)*lw+x)*channels+c;dst[idx]=prev[((t*lh+y)*lw+lw-overlap+x)*channels+c]*(1-a)+dst[idx]*a;}}
            const int take_h=iy+1<ys.starts.size()?lh-ys.overlaps[iy]/16:lh,take_w=ix+1<xs.starts.size()?lw-xs.overlaps[ix]/16:lw;
            for(int t=0;t<5&&chunk*5+t<lt;++t)for(int y=0;y<take_h;++y)
                std::memcpy(static_cast<float*>(result.data())+(((chunk*5+t)*(h/16)+ys.starts[iy]/16+y)*(w/16)+xs.starts[ix]/16)*channels,dst+(t*lh+y)*lw*channels,size_t(take_w)*channels*sizeof(float));
        }
    }
    return sample_posterior ? sample_reference(result) : result;
}

Tensor H3VideoVAE::sample_reference(const Tensor& moments) {
    const auto t = moments.size(0), h = moments.size(1), w = moments.size(2);
    Tensor out({t,h,w,24}, DataType::FP32, Backend::CPU);
    const auto means = weights_.get_tensor_as_float("latents_mean");
    const auto stds = weights_.get_tensor_as_float("latents_std");
    const auto* mean = static_cast<const float*>(means.data());
    const auto* sd = static_cast<const float*>(stds.data());
    const auto* values = static_cast<const float*>(moments.data());
    auto* dst = static_cast<float*>(out.data());
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    auto float_to_fp16_round = [](float val) -> float {
        uint32_t f;
        std::memcpy(&f, &val, sizeof(f));
        uint32_t sign = (f >> 16) & 0x8000u;
        int32_t exp = int32_t((f >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = f & 0x007FFFFFu;
        uint16_t hbits = 0;
        if (exp <= 0) {
            if (exp < -10) { hbits = uint16_t(sign); }
            else {
                mant |= 0x00800000u;
                uint32_t shift = uint32_t(14 - exp);
                uint32_t round_bit = 1u << (shift - 1);
                hbits = uint16_t(sign | ((mant + round_bit - 1u + ((mant >> shift) & 1u)) >> shift));
            }
        } else if (exp >= 31) {
            hbits = uint16_t(sign | 0x7BFFu);
        } else {
            uint32_t rounded = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
            if (rounded >= 0x0400u) { rounded = 0; ++exp; }
            if (exp >= 31) hbits = uint16_t(sign | 0x7BFFu);
            else hbits = uint16_t(sign | (uint32_t(exp) << 10) | rounded);
        }
        return fp16_to_float(hbits);
    };
    for (int c = 0; c < 24; ++c) {
        for (int64_t i = 0; i < t*h*w; ++i) {
            const float logvar = std::clamp(values[i*48 + c + 24], -30.f, 20.f);
            const float z = values[i*48 + c] + std::exp(.5f * logvar) * normal(rng);
            dst[i*24 + c] = (float_to_fp16_round(z) - mean[c]) / sd[c];
        }
    }
    return out;
}

Tensor H3VideoVAE::decode_chunk(const Tensor& latents, const Progress& progress, bool finalize) {
    if (latents.backend() != Backend::CUDA || latents.dtype() != DataType::FP32 || latents.ndim() != 4 ||
        latents.size(3) != 24 || latents.size(0) < 1 || latents.size(1) < 1 || latents.size(2) < 1 || !latents.is_contiguous())
        throw std::invalid_argument("VAE expects CUDA FP32 [T,H,W,24] latents");
    struct MathGuard {
        std::string previous;
        bool active = false;
        explicit MathGuard(bool standard_decoder, bool request_fp16_gemm) {
            const std::string current = cuda::linear_math_mode();
            if (current == "fp32") return;
            const char* enabled = std::getenv("H3_VAE_FP16_GEMM");
            if (standard_decoder && (request_fp16_gemm || (enabled && std::string(enabled) == "1"))) {
                previous = current;
                cuda::set_linear_math_mode("fp16");
                active = true;
            } else if (!standard_decoder && current != "bf16") {
                // FastH3 fast-8L weights are native BF16; run BF16 Tensor Core GEMMs with FP32 accumulation.
                previous = current;
                cuda::set_linear_math_mode("bf16");
                active = true;
            }
        }
        ~MathGuard() { if (active) cuda::set_linear_math_mode(previous.c_str()); }
    } math_guard(!fast_decoder_, fp16_gemm_);
    const int t = latents.size(0), h = latents.size(1), w = latents.size(2), count = t * h * w;
    auto rows = latents.reshape({count, 24});
    rows = cuda::channel_affine(rows, load_float("latents_std"), load_float("latents_mean"));
    rows = project(rows, "post_quant_conv");
    rows = project(rows, "decoder.x_embedder");
    auto registers = load_float("decoder.register_tokens");
    Tensor hidden = zeros({count + 5, 2048}, DataType::FP32, Backend::CUDA);
    copy_cuda(hidden.data(), rows.data(), rows.size_bytes());
    copy_cuda(static_cast<float*>(hidden.data()) + count * 2048, registers.data(), registers.size_bytes());
    rows = Tensor(); registers = Tensor();
    const bool bf16_fast_path = fast_decoder_ && std::string(cuda::linear_math_mode()) != "fp32";
    const std::string pos_key = "pos:" + std::to_string(t) + "x" + std::to_string(h) + "x" + std::to_string(w);
    Tensor inv, positions;
    auto it_pos = cache_weights_ ? device_weights_.find(pos_key) : device_weights_.end();
    auto it_inv = cache_weights_ ? device_weights_.find("inv:vae8") : device_weights_.end();
    if (it_pos != device_weights_.end() && it_inv != device_weights_.end()) {
        positions = it_pos->second;
        inv = it_inv->second;
    } else {
        positions = zeros({count + 5, 3}, DataType::FP32, Backend::CPU);
        auto* pos = static_cast<float*>(positions.data());
        constexpr double two_pi = 6.28318530717958647692;
        for (int ft = 0; ft < t; ++ft) for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            const int row = (ft * h + y) * w + x;
            pos[row * 3] = float((2 * ((ft + 0.5) / t) - 1) * two_pi);
            pos[row * 3 + 1] = float((2 * ((y + 0.5) / h) - 1) * two_pi);
            pos[row * 3 + 2] = float((2 * ((x + 0.5) / w) - 1) * two_pi);
        }
        inv = Tensor({8}, DataType::FP32, Backend::CPU);
        for (int i = 0; i < 8; ++i) static_cast<float*>(inv.data())[i] = float(std::pow(100.0, -double(i) / 8));
        inv = inv.to_cuda(); positions = positions.to_cuda();
        if (cache_weights_) {
            device_weights_[pos_key] = positions;
            device_weights_["inv:vae8"] = inv;
        }
    }
    for (int i = 0; i < decoder_blocks_; ++i) {
        const auto prefix = "decoder.transformer_blocks." + std::to_string(i);
        if (bf16_fast_path) {
            // End-to-end BF16 activation passthrough inside FastH3-8L transformer blocks:
            // FP32 residual stream -> RMSNorm(BF16) -> QKV(BF16) -> FlashAttn(BF16) -> Out(FP32)
            // -> In-place residual -> RMSNorm(BF16) -> FF.w1(BF16) -> SwiGLU(BF16) -> FF.w2(FP32).
            const std::string w_key = prefix + ".attn.fused_qkv.weight";
            const std::string b_key = prefix + ".attn.fused_qkv.bias:float";
            Tensor qkv_w, qkv_b;
            auto wi = cache_weights_ ? device_weights_.find(w_key) : device_weights_.end();
            auto bi = cache_weights_ ? device_weights_.find(b_key) : device_weights_.end();
            if (wi != device_weights_.end() && bi != device_weights_.end()) {
                qkv_w = wi->second;
                qkv_b = bi->second;
            } else {
                auto wq = weights_.get_tensor(prefix + ".attn.to_q.weight").to_cuda();
                auto wk = weights_.get_tensor(prefix + ".attn.to_k.weight").to_cuda();
                auto wv = weights_.get_tensor(prefix + ".attn.to_v.weight").to_cuda();
                qkv_w = Tensor({wq.size(0) * 3, wq.size(1)}, wq.dtype(), Backend::CUDA);
                const size_t w_bytes = wq.size_bytes();
                copy_cuda(qkv_w.data(), wq.data(), w_bytes);
                copy_cuda(static_cast<char*>(qkv_w.data()) + w_bytes, wk.data(), w_bytes);
                copy_cuda(static_cast<char*>(qkv_w.data()) + 2 * w_bytes, wv.data(), w_bytes);
                auto bq = weights_.get_tensor_as_float(prefix + ".attn.to_q.bias").to_cuda();
                auto bk = weights_.get_tensor_as_float(prefix + ".attn.to_k.bias").to_cuda();
                auto bv = weights_.get_tensor_as_float(prefix + ".attn.to_v.bias").to_cuda();
                qkv_b = Tensor({bq.size(0) * 3}, DataType::FP32, Backend::CUDA);
                const size_t b_bytes = bq.size_bytes();
                copy_cuda(qkv_b.data(), bq.data(), b_bytes);
                copy_cuda(static_cast<char*>(qkv_b.data()) + b_bytes, bk.data(), b_bytes);
                copy_cuda(static_cast<char*>(qkv_b.data()) + 2 * b_bytes, bv.data(), b_bytes);
                if (cache_weights_) {
                    device_weights_[w_key] = qkv_w;
                    device_weights_[b_key] = qkv_b;
                }
            }
            auto norm1_bf16 = cuda::h3_rms_norm_bf16(hidden, load_float(prefix + ".norm1.weight"));
            auto qkv_bf16 = cuda::linear_bf16_cuda(norm1_bf16, qkv_w, qkv_b, /*out_bf16=*/true);
            norm1_bf16 = Tensor();
            auto attended_bf16 = cuda::transformer_attention_bf16(qkv_bf16, 32, 64, Tensor(), Tensor(), inv, &positions, false);
            qkv_bf16 = Tensor();
            auto branch = cuda::linear_bf16_cuda(attended_bf16, load_weight(prefix + ".attn.to_out.weight"), load_float(prefix + ".attn.to_out.bias"), /*out_bf16=*/false);
            attended_bf16 = Tensor();
            cuda::scaled_residual_inplace(hidden, branch, load_float(prefix + ".scale1"));
            branch = Tensor();

            auto norm2_bf16 = cuda::h3_rms_norm_bf16(hidden, load_float(prefix + ".norm2.weight"));
            auto ff_bf16 = cuda::linear_bf16_cuda(norm2_bf16, load_weight(prefix + ".ff.w1.weight"), load_float(prefix + ".ff.w1.bias"), /*out_bf16=*/true);
            norm2_bf16 = Tensor();
            auto act_bf16 = cuda::h3_swiglu_bf16(ff_bf16, true);
            ff_bf16 = Tensor();
            branch = cuda::linear_bf16_cuda(act_bf16, load_weight(prefix + ".ff.w2.weight"), load_float(prefix + ".ff.w2.bias"), /*out_bf16=*/false);
            act_bf16 = Tensor();
            cuda::scaled_residual_inplace(hidden, branch, load_float(prefix + ".scale2"));
            if (progress) progress(i, hidden);
            continue;
        }
        auto normalized_hidden = norm(hidden, prefix + ".norm1");
        Tensor qkv;
        if (fast_decoder_) {
            const std::string w_key = prefix + ".attn.fused_qkv.weight";
            const std::string b_key = prefix + ".attn.fused_qkv.bias:float";
            Tensor qkv_w, qkv_b;
            auto wi = cache_weights_ ? device_weights_.find(w_key) : device_weights_.end();
            auto bi = cache_weights_ ? device_weights_.find(b_key) : device_weights_.end();
            if (wi != device_weights_.end() && bi != device_weights_.end()) {
                qkv_w = wi->second;
                qkv_b = bi->second;
            } else {
                auto wq = weights_.get_tensor(prefix + ".attn.to_q.weight").to_cuda();
                auto wk = weights_.get_tensor(prefix + ".attn.to_k.weight").to_cuda();
                auto wv = weights_.get_tensor(prefix + ".attn.to_v.weight").to_cuda();
                qkv_w = Tensor({wq.size(0) * 3, wq.size(1)}, wq.dtype(), Backend::CUDA);
                const size_t w_bytes = wq.size_bytes();
                copy_cuda(qkv_w.data(), wq.data(), w_bytes);
                copy_cuda(static_cast<char*>(qkv_w.data()) + w_bytes, wk.data(), w_bytes);
                copy_cuda(static_cast<char*>(qkv_w.data()) + 2 * w_bytes, wv.data(), w_bytes);
                auto bq = weights_.get_tensor_as_float(prefix + ".attn.to_q.bias").to_cuda();
                auto bk = weights_.get_tensor_as_float(prefix + ".attn.to_k.bias").to_cuda();
                auto bv = weights_.get_tensor_as_float(prefix + ".attn.to_v.bias").to_cuda();
                qkv_b = Tensor({bq.size(0) * 3}, DataType::FP32, Backend::CUDA);
                const size_t b_bytes = bq.size_bytes();
                copy_cuda(qkv_b.data(), bq.data(), b_bytes);
                copy_cuda(static_cast<char*>(qkv_b.data()) + b_bytes, bk.data(), b_bytes);
                copy_cuda(static_cast<char*>(qkv_b.data()) + 2 * b_bytes, bv.data(), b_bytes);
                if (cache_weights_) {
                    device_weights_[w_key] = qkv_w;
                    device_weights_[b_key] = qkv_b;
                }
            }
            qkv = ops::linear(normalized_hidden, qkv_w, qkv_b);
        } else {
            qkv = project(normalized_hidden, prefix + ".attn.to_qkv");
        }
        normalized_hidden = Tensor();
        auto attended = cuda::transformer_attention(qkv, 32, 64, Tensor(), Tensor(), inv, &positions, fast_decoder_ ? false : true);
        qkv = Tensor();
        auto branch = project(attended, prefix + ".attn.to_out");
        attended = Tensor();
        hidden = cuda::scaled_residual(hidden, branch, load_float(prefix + ".scale1"));
        branch = Tensor();
        auto ff = project(norm(hidden, prefix + ".norm2"), prefix + ".ff.w1");
        auto activated = cuda::h3_swiglu(ff, fast_decoder_);
        ff = Tensor();
        branch = project(activated, prefix + ".ff.w2");
        hidden = cuda::scaled_residual(hidden, branch, load_float(prefix + ".scale2"));
        if (progress) progress(i, hidden);
    }
    auto normalized = ops::layer_norm(hidden, load_float("decoder.norm_out.weight"), load_float("decoder.norm_out.bias"), 1e-5f);
    hidden = Tensor();
    Tensor all_patches;
    if (bf16_fast_path) {
        const std::string po_key = "decoder.proj_out.weight:bf16";
        Tensor po_w;
        auto it = cache_weights_ ? device_weights_.find(po_key) : device_weights_.end();
        if (it != device_weights_.end()) {
            po_w = it->second;
        } else {
            auto f32_w = weights_.get_tensor_as_float("decoder.proj_out.weight");
            Tensor bf16_cpu(f32_w.shape(), DataType::BF16, Backend::CPU);
            const auto* src = static_cast<const float*>(f32_w.data());
            auto* dst = static_cast<uint16_t*>(bf16_cpu.data());
            for (int64_t idx = 0; idx < f32_w.numel(); ++idx) {
                uint32_t u = 0;
                std::memcpy(&u, &src[idx], sizeof(u));
                u += 0x7fffu + ((u >> 16) & 1u);
                dst[idx] = static_cast<uint16_t>(u >> 16);
            }
            po_w = bf16_cpu.to_cuda();
            if (cache_weights_) device_weights_[po_key] = po_w;
        }
        all_patches = cuda::linear_bf16_cuda(normalized, po_w, load_float("decoder.proj_out.bias"), /*out_bf16=*/false);
    } else {
        all_patches = project(normalized, "decoder.proj_out");
    }
    normalized = Tensor();
    Tensor patches({count, 3072}, DataType::FP32, Backend::CUDA);
    copy_cuda(patches.data(), all_patches.data(), patches.size_bytes());
    all_patches = Tensor();
    return cuda::vae_unpatchify_pixels(patches, t, h, w, finalize);
}

Tensor H3VideoVAE::decode(const Tensor& latents, int num_frames) {
    if (latents.backend() != Backend::CPU || latents.dtype() != DataType::FP32 || latents.ndim() != 4 ||
        latents.size(3) != 24 || num_frames < 5 || num_frames % 17 != 5 || latents.size(0) != ((num_frames - 5) / 17) * 5 + 2)
        throw std::invalid_argument("VAE sequence requires CPU latents matching 17n+5 pixel frames");
    const int h = latents.size(1), w = latents.size(2), chunks = std::max(1, (num_frames - 5) / 17);
    const size_t latent_frame = size_t(h) * w * 24, pixel_frame = size_t(h * 16) * (w * 16) * 3;
    Tensor result({num_frames, h * 16, w * 16, 3}, DataType::FP32, Backend::CPU);
    auto* dst = static_cast<float*>(result.data());
    const auto* src = static_cast<const float*>(latents.data());
    Tensor overlap;
    int written = 0;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        Tensor input({7, h, w, 24}, DataType::FP32, Backend::CPU);
        for (int j = 0; j < 7; ++j) {
            const int index = std::min(chunk * 5 + j, int(latents.size(0)) - 1);
            std::memcpy(static_cast<float*>(input.data()) + j * latent_frame, src + index * latent_frame, latent_frame * sizeof(float));
        }
        auto decoded = decode_tiled_chunk(input);
        auto* values = static_cast<float*>(decoded.data());
        if (overlap.data()) {
            const auto* prev = static_cast<const float*>(overlap.data());
            for (int j = 0; j < 5; ++j) {
                const float weight = float(j) / 5;
                for (size_t p = 0; p < pixel_frame; ++p) values[(j + 3) * pixel_frame + p] = prev[j * pixel_frame + p] * (1 - weight) + values[(j + 3) * pixel_frame + p] * weight;
            }
        }
        const int take = std::min(17, num_frames - written);
        std::memcpy(dst + size_t(written) * pixel_frame, values + 3 * pixel_frame, size_t(take) * pixel_frame * sizeof(float));
        written += take;
        overlap = Tensor({5, h * 16, w * 16, 3}, DataType::FP32, Backend::CPU);
        std::memcpy(overlap.data(), values + 23 * pixel_frame, overlap.size_bytes());
        if (chunk == chunks - 1 && written < num_frames) {
            const int tail = std::min(5, num_frames - written);
            std::memcpy(dst + size_t(written) * pixel_frame, overlap.data(), size_t(tail) * pixel_frame * sizeof(float));
            written += tail;
        }
    }
    if (written != num_frames) throw std::runtime_error("VAE output frame count mismatch");
    constexpr float means[] = {.485f, .456f, .406f}, stds[] = {.229f, .224f, .225f};
    for (int64_t i = 0; i < result.numel(); ++i) dst[i] = std::clamp(dst[i] * stds[i % 3] + means[i % 3], 0.0f, 1.0f);
    return result;
}

Tensor H3VideoVAE::decode_streaming_window(const Tensor& window_7, Tensor& overlap, bool is_last, int max_frames) {
    if (window_7.backend() != Backend::CPU || window_7.dtype() != DataType::FP32 || window_7.ndim() != 4 ||
        window_7.size(0) != 7 || window_7.size(3) != 24 || max_frames < 1)
        throw std::invalid_argument("decode_streaming_window expects CPU [7,H,W,24]");
    const int h = static_cast<int>(window_7.size(1));
    const int w = static_cast<int>(window_7.size(2));
    const size_t pixel_frame = size_t(h * 16) * (w * 16) * 3;
    auto decoded = decode_tiled_chunk(window_7);
    auto* values = static_cast<float*>(decoded.data());
    if (overlap.data()) {
        const auto* prev = static_cast<const float*>(overlap.data());
        for (int j = 0; j < 5; ++j) {
            const float weight = float(j) / 5.0f;
            for (size_t p = 0; p < pixel_frame; ++p)
                values[(j + 3) * pixel_frame + p] =
                    prev[j * pixel_frame + p] * (1.0f - weight) + values[(j + 3) * pixel_frame + p] * weight;
        }
    }
    const int take = std::min(17, max_frames);
    overlap = Tensor({5, h * 16, w * 16, 3}, DataType::FP32, Backend::CPU);
    std::memcpy(overlap.data(), values + 23 * pixel_frame, overlap.size_bytes());
    const int tail = (is_last && take < max_frames) ? std::min(5, max_frames - take) : 0;
    const int emit_frames = take + tail;
    Tensor out({emit_frames, h * 16, w * 16, 3}, DataType::FP32, Backend::CPU);
    auto* dst = static_cast<float*>(out.data());
    std::memcpy(dst, values + 3 * pixel_frame, size_t(take) * pixel_frame * sizeof(float));
    if (tail > 0) {
        std::memcpy(dst + size_t(take) * pixel_frame, overlap.data(), size_t(tail) * pixel_frame * sizeof(float));
    }
    constexpr float means[] = {.485f, .456f, .406f}, stds[] = {.229f, .224f, .225f};
    for (int64_t i = 0; i < out.numel(); ++i)
        dst[i] = std::clamp(dst[i] * stds[i % 3] + means[i % 3], 0.0f, 1.0f);
    return out;
}

Tensor H3VideoVAE::decode_streaming_window_rgb24(const Tensor& window_7, Tensor& overlap, bool is_last, int max_frames) {
    if (window_7.backend() != Backend::CPU || window_7.dtype() != DataType::FP32 || window_7.ndim() != 4 ||
        window_7.size(0) != 7 || window_7.size(3) != 24 || max_frames < 1)
        throw std::invalid_argument("decode_streaming_window_rgb24 expects CPU [7,H,W,24]");
    const int h = static_cast<int>(window_7.size(1));
    const int w = static_cast<int>(window_7.size(2));
    // Keep BOTH single-tile AND multi-tile decode + spatial blend + temporal overlap blend
    // + ImageNet denorm + RGB24 packing 100% on GPU, copying only compact UINT8 RGB24 to CPU!
    Tensor decoded_gpu = (h <= decode_tile_size_ && w <= decode_tile_size_)
        ? decode_chunk(window_7.to_cuda(), {}, false)
        : decode_tiled_chunk_gpu(window_7);
    auto rgb_gpu = cuda::h3_vae_stream_blend_rgb24(decoded_gpu, overlap, is_last, max_frames);
    return rgb_gpu.to_cpu();
}

Tensor H3VideoVAE::decode_tiled_chunk_gpu(const Tensor& latents) {
    if (latents.backend() != Backend::CPU || latents.dtype() != DataType::FP32 || latents.ndim() != 4 || latents.size(3) != 24)
        throw std::invalid_argument("VAE tiled decode expects CPU [T,H,W,24]");
    struct Axis { std::vector<int> starts, lengths, overlaps; };
    const int tile_size = decode_tile_size_;
    const int tile_overlap = tile_size / 4;
    auto split = [tile_size, tile_overlap](int length) {
        Axis axis;
        if (length <= tile_size) { axis.starts = {0}; axis.lengths = {length}; return axis; }
        int count = (length + tile_size - 1) / tile_size;
        while (count * tile_size - tile_overlap * (count - 1) < length) ++count;
        axis.overlaps.assign(count - 1, tile_overlap);
        const int slack = count * tile_size - tile_overlap * (count - 1) - length;
        for (int i = 0; i < slack; ++i) ++axis.overlaps[i % (count - 1)];
        axis.starts = {0}; axis.lengths.assign(count, tile_size);
        for (int i = 0; i < count - 1; ++i) axis.starts.push_back(axis.starts.back() + tile_size - axis.overlaps[i]);
        return axis;
    };
    const int t = static_cast<int>(latents.size(0));
    const int h = static_cast<int>(latents.size(1));
    const int w = static_cast<int>(latents.size(2));
    const int ot = t * 4, oh = h * 16, ow = w * 16;
    const auto ys = split(h), xs = split(w);
    const auto* src = static_cast<const float*>(latents.data());
    Tensor out_gpu({ot, oh, ow, 3}, DataType::FP32, Backend::CUDA);
    Tensor strip_gpu;
    int strip_h = 0;
    for (size_t iy = 0; iy < ys.starts.size(); ++iy) {
        const int th = ys.lengths[iy], ph = th * 16, oy = ys.starts[iy] * 16;
        const int next_h = iy + 1 < ys.starts.size() ? ys.overlaps[iy] * 16 : 0;
        Tensor next_strip_gpu;
        if (next_h > 0) next_strip_gpu = Tensor({ot, next_h, ow, 3}, DataType::FP32, Backend::CUDA);
        Tensor left_tail_gpu;
        int prev_left_w = 0;
        for (size_t ix = 0; ix < xs.starts.size(); ++ix) {
            const int tw = xs.lengths[ix], pw = tw * 16, ox = xs.starts[ix] * 16;
            const int next_left_w = ix + 1 < xs.starts.size() ? xs.overlaps[ix] * 16 : 0;
            Tensor tile({t, th, tw, 24}, DataType::FP32, Backend::CPU);
            for (int frame = 0; frame < t; ++frame) for (int y = 0; y < th; ++y) {
                std::memcpy(static_cast<float*>(tile.data()) + (size_t(frame) * th + y) * tw * 24,
                    src + ((size_t(frame) * h + y + ys.starts[iy]) * w + xs.starts[ix]) * 24, size_t(tw) * 24 * sizeof(float));
            }
            auto tile_gpu = decode_chunk(tile.to_cuda(), {}, false);
            Tensor next_left_gpu;
            if (next_left_w > 0) next_left_gpu = Tensor({ot, ph, next_left_w, 3}, DataType::FP32, Backend::CUDA);
            cuda::vae_tile_blend_scatter_gpu(
                tile_gpu,
                iy > 0 ? &strip_gpu : nullptr, strip_h,
                ix > 0 ? &left_tail_gpu : nullptr, prev_left_w,
                next_h > 0 ? &next_strip_gpu : nullptr, next_h,
                next_left_w > 0 ? &next_left_gpu : nullptr, next_left_w,
                out_gpu, oy, ox);
            left_tail_gpu = std::move(next_left_gpu);
            prev_left_w = next_left_w;
        }
        strip_gpu = std::move(next_strip_gpu);
        strip_h = next_h;
    }
    return out_gpu;
}

Tensor H3VideoVAE::decode_tiled_chunk(const Tensor& latents) {
    if (latents.backend() != Backend::CPU || latents.dtype() != DataType::FP32 || latents.ndim() != 4 || latents.size(3) != 24)
        throw std::invalid_argument("VAE tiled decode expects CPU [T,H,W,24]");
    struct Axis { std::vector<int> starts, lengths, overlaps; };
    const int tile_size = decode_tile_size_;
    const int tile_overlap = tile_size / 4;
    auto split = [tile_size, tile_overlap](int length) {
        Axis axis;
        if (length <= tile_size) { axis.starts = {0}; axis.lengths = {length}; return axis; }
        int count = (length + tile_size - 1) / tile_size;
        while (count * tile_size - tile_overlap * (count - 1) < length) ++count;
        axis.overlaps.assign(count - 1, tile_overlap);
        const int slack = count * tile_size - tile_overlap * (count - 1) - length;
        for (int i = 0; i < slack; ++i) ++axis.overlaps[i % (count - 1)];
        axis.starts = {0}; axis.lengths.assign(count, tile_size);
        for (int i = 0; i < count - 1; ++i) axis.starts.push_back(axis.starts.back() + tile_size - axis.overlaps[i]);
        return axis;
    };
    const int t = latents.size(0), h = latents.size(1), w = latents.size(2), ot = t * 4, oh = h * 16, ow = w * 16;
    const auto ys = split(h), xs = split(w);
    const auto* src = static_cast<const float*>(latents.data());
    Tensor out({ot, oh, ow, 3}, DataType::FP32, Backend::CPU);
    auto* dst = static_cast<float*>(out.data());
    std::vector<float> strip;
    int strip_h = 0;
    // Match current ComfyUI: keep blended neighbour tails, including corners.
    // Raw decoder values stay unclipped until temporal blending has finished.
    for (size_t iy = 0; iy < ys.starts.size(); ++iy) {
        const int th = ys.lengths[iy], ph = th * 16;
        const int next_h = iy + 1 < ys.starts.size() ? ys.overlaps[iy] * 16 : 0;
        std::vector<float> next_strip(size_t(ot) * next_h * ow * 3);
        std::vector<float> left_tail;
        int left_w = 0;
        for (size_t ix = 0; ix < xs.starts.size(); ++ix) {
            const int tw = xs.lengths[ix], pw = tw * 16, ox = xs.starts[ix] * 16;
            Tensor tile({t, th, tw, 24}, DataType::FP32, Backend::CPU);
            for (int frame = 0; frame < t; ++frame) for (int y = 0; y < th; ++y) {
                std::memcpy(static_cast<float*>(tile.data()) + (size_t(frame) * th + y) * tw * 24,
                    src + ((size_t(frame) * h + y + ys.starts[iy]) * w + xs.starts[ix]) * 24, size_t(tw) * 24 * sizeof(float));
            }
            auto pixels = decode_chunk(tile.to_cuda(), {}, false).to_cpu();
            auto* values = static_cast<float*>(pixels.data());
            if (iy > 0) {
                for (int frame = 0; frame < ot; ++frame) for (int y = 0; y < strip_h; ++y) {
                    const float weight = float(y) / strip_h;
                    for (int x = 0; x < pw; ++x) for (int c = 0; c < 3; ++c) {
                        const size_t i = ((size_t(frame) * ph + y) * pw + x) * 3 + c;
                        const size_t j = ((size_t(frame) * strip_h + y) * ow + ox + x) * 3 + c;
                        values[i] = strip[j] * (1 - weight) + values[i] * weight;
                    }
                }
            }
            if (ix > 0) {
                for (int frame = 0; frame < ot; ++frame) for (int y = 0; y < ph; ++y) for (int x = 0; x < left_w; ++x) {
                    const float weight = float(x) / left_w;
                    for (int c = 0; c < 3; ++c) {
                        const size_t i = ((size_t(frame) * ph + y) * pw + x) * 3 + c;
                        const size_t j = ((size_t(frame) * ph + y) * left_w + x) * 3 + c;
                        values[i] = left_tail[j] * (1 - weight) + values[i] * weight;
                    }
                }
            }
            left_w = ix + 1 < xs.starts.size() ? xs.overlaps[ix] * 16 : 0;
            left_tail.resize(size_t(ot) * ph * left_w * 3);
            const int take_w = pw - left_w, take_h = ph - next_h;
            for (int frame = 0; frame < ot; ++frame) for (int y = 0; y < ph; ++y) {
                if (left_w) std::memcpy(left_tail.data() + (size_t(frame) * ph + y) * left_w * 3,
                    values + ((size_t(frame) * ph + y) * pw + take_w) * 3, size_t(left_w) * 3 * sizeof(float));
                if (y >= take_h) {
                    std::memcpy(next_strip.data() + ((size_t(frame) * next_h + y - take_h) * ow + ox) * 3,
                        values + (size_t(frame) * ph + y) * pw * 3, size_t(take_w) * 3 * sizeof(float));
                } else {
                    std::memcpy(dst + ((size_t(frame) * oh + ys.starts[iy] * 16 + y) * ow + ox) * 3,
                        values + (size_t(frame) * ph + y) * pw * 3, size_t(take_w) * 3 * sizeof(float));
                }
            }
        }
        strip = std::move(next_strip);
        strip_h = next_h;
    }
    return out;
}
}
