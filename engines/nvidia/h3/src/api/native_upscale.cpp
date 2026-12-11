#include "models/h3_latent_upscaler.h"
#include "cuda/kernels.h"
#include <fstream>
#include <filesystem>
#include <iostream>
#include <cmath>
void save(const std::string& path,const h3::Tensor& x){auto cpu=x.to_cpu();if(cpu.dtype()==h3::DataType::FP16){h3::Tensor f(cpu.shape(),h3::DataType::FP32,h3::Backend::CPU);for(int64_t i=0;i<f.numel();++i)((float*)f.data())[i]=h3::fp16_to_float(((const uint16_t*)cpu.data())[i]);cpu=std::move(f);}for(int64_t i=0;i<cpu.numel();++i)if(!std::isfinite(((const float*)cpu.data())[i]))throw std::runtime_error("Nonfinite upscaler output");std::ofstream out(path,std::ios::binary);out.write((const char*)cpu.data(),cpu.size_bytes());if(!out)throw std::runtime_error("Upscaler write failed");}
int main(int argc,char** argv){try{
 if(argc!=10&&argc!=11)throw std::invalid_argument("h3_upscale WEIGHTS VAE INPUT.f32 T H W OUT_H OUT_W OUTPUT_DIR [taps]");
 h3::cuda::set_linear_math_mode("fp32");
 const int t=std::stoi(argv[4]),h=std::stoi(argv[5]),w=std::stoi(argv[6]),oh=std::stoi(argv[7]),ow=std::stoi(argv[8]);
 if(t<1||h<1||w<1||t>1024||h>512||w>512||oh<1||ow<1||oh>512||ow>512)throw std::invalid_argument("Upscaler dimensions out of range");
 h3::Tensor x({t,h,w,24},h3::DataType::FP32,h3::Backend::CPU);std::ifstream in(argv[3],std::ios::binary|std::ios::ate);if(!in||size_t(in.tellg())!=x.size_bytes())throw std::runtime_error("Latent file size mismatch");in.seekg(0);in.read((char*)x.data(),x.size_bytes());
 const std::string out=argv[9];std::filesystem::create_directories(out);
 auto y=h3::upscale_video_latent(argv[1],argv[2],x,oh,ow,[&](const std::string& name,const h3::Tensor& v){std::cout<<name<<" complete\n"<<std::flush;if(argc==11)save(out+"/"+name+".f32",v);});save(out+"/video-latent.f32",y);return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
