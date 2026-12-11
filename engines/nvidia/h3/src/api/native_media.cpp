#include "models/h3_video_vae.h"
#include "models/h3_audio_vae.h"
#include "models/h3_vision_encoder.h"
#include "cuda/kernels.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <filesystem>

void read_exact(const char* path,void* dst,size_t bytes){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||size_t(f.tellg())!=bytes)throw std::runtime_error("Input size mismatch");f.seekg(0);f.read(static_cast<char*>(dst),bytes);if(!f)throw std::runtime_error("Input read failed");}
void save(const std::string& path,const h3::Tensor& value){auto cpu=value.to_cpu();for(int64_t i=0;i<cpu.numel();++i)if(!std::isfinite(static_cast<const float*>(cpu.data())[i]))throw std::runtime_error("Non-finite media tensor");std::ofstream f(path,std::ios::binary);f.write(static_cast<const char*>(cpu.data()),cpu.size_bytes());if(!f)throw std::runtime_error("Write failed");}
int main(int argc,char**argv){
    try {
        if(argc<7)throw std::runtime_error("usage: h3_media image MODEL INPUT.rgb HEIGHT WIDTH OUTPUT.f32 [fp32|tf32|bf16]; or audio MODEL LATENT.f32 T OUTPUT.f32 STAGE_DIR");
        if(std::string(argv[1])=="audio-encode"){
            const int length=std::stoi(argv[4]);h3::Tensor pcm({2,length},h3::DataType::FP32,h3::Backend::CPU);read_exact(argv[3],pcm.data(),pcm.size_bytes());
            h3::H3AudioVAE model(argv[2]);std::filesystem::create_directories(argv[6]);
            save(argv[5],model.encode(pcm,[&](int i,const h3::Tensor& v){save(std::string(argv[6])+"/encoder_"+std::to_string(i)+".f32",v);}));
        }else if(std::string(argv[1])=="video-encode"||std::string(argv[1])=="vision-pair"){
            if(argc<8)throw std::invalid_argument("video-encode/vision-pair MODEL RGB FRAMES H W OUTPUT [math-mode]");
            if(argc==9)h3::cuda::set_linear_math_mode(argv[8]);
            const int frames=std::stoi(argv[4]),h=std::stoi(argv[5]),w=std::stoi(argv[6]);
            std::vector<uint8_t> bytes(size_t(frames)*h*w*3);read_exact(argv[3],bytes.data(),bytes.size());
            h3::Tensor input({frames,h,w,3},h3::DataType::FP32,h3::Backend::CPU);
            for(size_t i=0;i<bytes.size();++i)static_cast<float*>(input.data())[i]=bytes[i]/255.f;
            if(std::string(argv[1])=="video-encode"){h3::H3VideoVAE model(argv[2]);save(argv[7],model.encode_video(input));}
            else{h3::H3VisionEncoder model(argv[2]);auto result=model.encode(input);std::filesystem::create_directories(argv[7]);save(std::string(argv[7])+"/embedding.f32",result.embeddings);for(int i=0;i<3;++i)save(std::string(argv[7])+"/deepstack_"+std::to_string(i)+".f32",result.deepstack[i]);}
        }else if(std::string(argv[1])=="image"||std::string(argv[1])=="vision"){
            if(argc==8)h3::cuda::set_linear_math_mode(argv[7]);
            int h=std::stoi(argv[4]),w=std::stoi(argv[5]);std::vector<uint8_t> bytes(size_t(h)*w*3);read_exact(argv[3],bytes.data(),bytes.size());
            h3::Tensor x({h,w,3},h3::DataType::FP32,h3::Backend::CPU);for(size_t i=0;i<bytes.size();++i)static_cast<float*>(x.data())[i]=bytes[i]/255.f;
            if(std::string(argv[1])=="image"){h3::H3VideoVAE vae(argv[2]);save(argv[6],vae.encode_image(x));}
            else {std::filesystem::create_directories(argv[6]);h3::H3VisionEncoder model(argv[2]);auto result=model.encode(x,[&](int i,const h3::Tensor& v){if(i==0||i==26)save(std::string(argv[6])+"/hidden_"+std::to_string(i)+".f32",v);});save(std::string(argv[6])+"/embedding.f32",result.embeddings);for(int i=0;i<3;++i)save(std::string(argv[6])+"/deepstack_"+std::to_string(i)+".f32",result.deepstack[i]);}
        }else if(std::string(argv[1])=="audio"){
            int t=std::stoi(argv[4]);h3::Tensor z({2,t,32},h3::DataType::FP32,h3::Backend::CPU);read_exact(argv[3],z.data(),z.size_bytes());
            std::filesystem::create_directories(argv[6]);h3::H3AudioVAE vae(argv[2]);auto out=vae.decode(z,[&](int i,const h3::Tensor& v){save(std::string(argv[6])+"/stage_"+std::to_string(i)+".f32",v);std::cout<<"audio stage "<<i<<'\n'<<std::flush;});save(argv[5],out);
        }else throw std::invalid_argument("Unknown media operation");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
