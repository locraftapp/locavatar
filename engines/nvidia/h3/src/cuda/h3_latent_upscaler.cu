#include "models/h3_latent_upscaler.h"
#include "core/ops.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cudnn.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <iostream>
namespace h3 {
namespace {
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void cd(cudnnStatus_t e){if(e!=CUDNN_STATUS_SUCCESS)throw std::runtime_error(cudnnGetErrorString(e));}
__global__ void cast_float_half(const float* x,__half* y,int64_t n){for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(gridDim.x)*blockDim.x)y[i]=__float2half_rn(x[i]);}
__global__ void cast_half_float(const __half* x,float* y,int64_t n){for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(gridDim.x)*blockDim.x)y[i]=__half2float(x[i]);}
Tensor cast(const Tensor& x,DataType type){
 if(x.dtype()==type)return x;
 Tensor out(x.shape(),type,x.backend());
 if(x.backend()==Backend::CUDA){
  int blocks=int(std::min<int64_t>(65535,(x.numel()+255)/256));
  if(x.dtype()==DataType::FP32&&type==DataType::FP16)cast_float_half<<<blocks,256>>>((const float*)x.data(),(__half*)out.data(),x.numel());
  else if(x.dtype()==DataType::FP16&&type==DataType::FP32)cast_half_float<<<blocks,256>>>((const __half*)x.data(),(float*)out.data(),x.numel());
  else throw std::invalid_argument("Unsupported upscaler device cast");
  ck(cudaGetLastError());
 }else{
  for(int64_t i=0;i<x.numel();++i){
   float v=x.dtype()==DataType::FP32?((const float*)x.data())[i]:x.dtype()==DataType::FP16?fp16_to_float(((const uint16_t*)x.data())[i]):bf16_to_float(((const uint16_t*)x.data())[i]);
   if(type==DataType::FP32)((float*)out.data())[i]=v;
   else if(type==DataType::FP16)((__half*)out.data())[i]=__float2half_rn(v);
   else throw std::invalid_argument("Unsupported upscaler host cast");
  }
 }
 return out;
}
struct Handle{cudnnHandle_t h;Handle(){cd(cudnnCreate(&h));}~Handle(){cudnnDestroy(h);}};
__global__ void norm(const __half* x,__half* y,const __half* w,const __half* b,
                     const float* modulation,int pixels,int channels){
 __shared__ double sums[256];const int g=blockIdx.x,cpg=channels/32,n=pixels*cpg,tid=threadIdx.x;
 double sum=0;
 for(int i=tid;i<n;i+=256)sum+=__half2float(x[(i/cpg)*channels+g*cpg+i%cpg]);
 sums[tid]=sum;__syncthreads();for(int k=128;k;k/=2){if(tid<k)sums[tid]+=sums[tid+k];__syncthreads();}
 const float mean=float(sums[0]/n);sum=0;
 for(int i=tid;i<n;i+=256){const double d=double(__half2float(x[(i/cpg)*channels+g*cpg+i%cpg]))-mean;sum+=d*d;}
 sums[tid]=sum;__syncthreads();for(int k=128;k;k/=2){if(tid<k)sums[tid]+=sums[tid+k];__syncthreads();}
 const float inv=rsqrtf(float(sums[0]/n)+1e-5f);
 for(int i=tid;i<n;i+=256){const int c=g*cpg+i%cpg,j=(i/cpg)*channels+c;
  // Match FP16 module boundaries: GroupNorm rounds before scale/shift/SiLU.
  float v=__half2float(__float2half_rn((__half2float(x[j])-mean)*inv*__half2float(w[c])+__half2float(b[c])));
  if(modulation){v=__half2float(__float2half_rn(v*(1+modulation[c])));v=__half2float(__float2half_rn(v+modulation[channels+c]));}
  y[j]=__float2half_rn(v/(1+expf(-v)));
 }
}
__global__ void bias_add(__half* x,const __half* b,int64_t n,int c){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(blockDim.x)*gridDim.x)x[i]=__float2half_rn(__half2float(x[i])+__half2float(b[i%c]));
}
__global__ void residual(__half* x,const __half* b,int64_t n){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(blockDim.x)*gridDim.x)x[i]=__float2half_rn(__half2float(x[i])+__half2float(b[i]));
}
__global__ void temporal(const __half* x,__half* y,const __half* w,const __half* b,int t,int h,int wi,int c){
 int64_t n=int64_t(t)*h*wi*c,plane=int64_t(h)*wi*c;
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(blockDim.x)*gridDim.x){int ch=i%c,fr=i/plane;float v=__half2float(b[ch]);for(int k=0;k<5;++k){int ft=fr+k-2;if(ft>=0&&ft<t)v+=__half2float(w[ch*5+k])*__half2float(x[i+int64_t(k-2)*plane]);}y[i]=__float2half_rn(v);}
}
__global__ void resize(const __half* x,__half* y,int t,int h,int w,int oh,int ow,int c){
 int64_t n=int64_t(t)*oh*ow*c;
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(blockDim.x)*gridDim.x){int ch=i%c,xx=i/c%ow,yy=i/c/ow%oh,fr=i/c/ow/oh;
  float px=fmaxf(0,(xx+.5f)*w/ow-.5f),py=fmaxf(0,(yy+.5f)*h/oh-.5f);int x0=min(int(px),w-1),x1=min(x0+1,w-1),y0=min(int(py),h-1),y1=min(y0+1,h-1);float a=px-x0,b=py-y0;
  const __half* p=x+int64_t(fr)*h*w*c;
  float v=(__half2float(p[(y0*w+x0)*c+ch])*(1-a)+__half2float(p[(y0*w+x1)*c+ch])*a)*(1-b)+( __half2float(p[(y1*w+x0)*c+ch])*(1-a)+__half2float(p[(y1*w+x1)*c+ch])*a)*b;y[i]=__float2half_rn(v);
 }
}
__global__ void whiten(const float* x,__half* y,const float* mean,const float* sd,int64_t n){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(blockDim.x)*gridDim.x){const float m=__half2float(__float2half_rn(mean[i%24])),s=__half2float(__float2half_rn(sd[i%24]));float a=__half2float(__float2half_rn(x[i]));a=__half2float(__float2half_rn(a-m));y[i]=__float2half_rn(a/s);}
}
__global__ void unwhiten(const __half* x,float* y,const float* mean,const float* sd,int64_t n){
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=int64_t(blockDim.x)*gridDim.x){float v=__half2float(x[i]),m=__half2float(__float2half_rn(mean[i%24])),s=__half2float(__float2half_rn(sd[i%24]));y[i]=__half2float(__float2half_rn(v*s+m));}
}
int grid(int64_t n){return int(std::min<int64_t>(65535,(n+255)/256));}
class Network{
 SafetensorsLoader weights;Handle handle;
 Tensor halfweight(const std::string& key){return cast(weights.get_tensor(key),DataType::FP16).to_cuda();}
 Tensor conv(const Tensor& x,const std::string& key){
  auto host=cast(weights.get_tensor(key+".weight"),DataType::FP16);auto shape=host.shape();
  const int co=shape[0],ci=shape[1],kt=shape[2],kh=shape[3],kw=shape[4];
  Tensor reordered(shape,DataType::FP16,Backend::CPU);auto* dst=static_cast<uint16_t*>(reordered.data());const auto* src=static_cast<const uint16_t*>(host.data());
  for(int o=0;o<co;++o)for(int t=0;t<kt;++t)for(int h=0;h<kh;++h)for(int w=0;w<kw;++w)for(int c=0;c<ci;++c)dst[((((o*kt+t)*kh+h)*kw+w)*ci+c)]=src[((((o*ci+c)*kt+t)*kh+h)*kw+w)];
  auto filter=reordered.to_cuda(),bias=halfweight(key+".bias");
  const int t=x.size(0),h=x.size(1),w=x.size(2);Tensor out({t,h,w,co},DataType::FP16,Backend::CUDA);
  cudnnTensorDescriptor_t xd,yd; cudnnFilterDescriptor_t wd;cudnnConvolutionDescriptor_t cdsc;
  cd(cudnnCreateTensorDescriptor(&xd));cd(cudnnCreateTensorDescriptor(&yd));cd(cudnnCreateFilterDescriptor(&wd));cd(cudnnCreateConvolutionDescriptor(&cdsc));
  int dims[]={1,ci,t,h,w},strides[]={ci*t*h*w,1,h*w*ci,w*ci,ci};int odims[]={1,co,t,h,w},os[]={co*t*h*w,1,h*w*co,w*co,co};int fd[]={co,ci,kt,kh,kw},padding[]={kt/2,kh/2,kw/2},stride[]={1,1,1},dilation[]={1,1,1};
  cd(cudnnSetTensorNdDescriptor(xd,CUDNN_DATA_HALF,5,dims,strides));cd(cudnnSetTensorNdDescriptor(yd,CUDNN_DATA_HALF,5,odims,os));cd(cudnnSetFilterNdDescriptor(wd,CUDNN_DATA_HALF,CUDNN_TENSOR_NHWC,5,fd));
  cd(cudnnSetConvolutionNdDescriptor(cdsc,3,padding,stride,dilation,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));cd(cudnnSetConvolutionMathType(cdsc,CUDNN_TENSOR_OP_MATH));
  cudnnConvolutionFwdAlgoPerf_t perf[8];int returned=0;cd(cudnnGetConvolutionForwardAlgorithm_v7(handle.h,xd,wd,cdsc,yd,8,&returned,perf));
  auto algo=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;size_t bytes=0;
  for(int i=0;i<returned;++i)if(perf[i].status==CUDNN_STATUS_SUCCESS&&perf[i].memory<512*1024*1024){algo=perf[i].algo;break;}
  cd(cudnnGetConvolutionForwardWorkspaceSize(handle.h,xd,wd,cdsc,yd,algo,&bytes));Tensor work({int64_t(std::max<size_t>(bytes,1))},DataType::UINT8,Backend::CUDA);const float one=1,zero=0;
  auto status=cudnnConvolutionForward(handle.h,&one,xd,x.data(),wd,filter.data(),cdsc,algo,work.data(),bytes,&zero,yd,out.data());
  cudnnDestroyTensorDescriptor(xd);cudnnDestroyTensorDescriptor(yd);cudnnDestroyFilterDescriptor(wd);cudnnDestroyConvolutionDescriptor(cdsc);cd(status);
  bias_add<<<grid(out.numel()),256>>>((__half*)out.data(),(const __half*)bias.data(),out.numel(),co);ck(cudaGetLastError());return out;
 }
 Tensor normalized(const Tensor& x,const std::string& key,const Tensor& modulation={}){
  auto w=halfweight(key+".weight"),b=halfweight(key+".bias");Tensor out(x.shape(),DataType::FP16,Backend::CUDA);
  norm<<<32,256>>>((const __half*)x.data(),(__half*)out.data(),(const __half*)w.data(),(const __half*)b.data(),modulation.data()?(const float*)modulation.data():nullptr,x.numel()/x.size(3),x.size(3));ck(cudaGetLastError());return out;
 }
 Tensor linear(const Tensor& x,const std::string& key){
  auto w=weights.get_tensor_as_float(key+".weight").to_cuda(),b=weights.get_tensor_as_float(key+".bias").to_cuda();
  return cast(cast(ops::scaled_linear(x,w,1,b),DataType::FP16),DataType::FP32);
 }
 Tensor silu(const Tensor& x){auto cpu=x.to_cpu();auto* v=(float*)cpu.data();for(int64_t i=0;i<cpu.numel();++i)v[i]=v[i]/(1+std::exp(-v[i]));return cast(cast(cpu,DataType::FP16),DataType::FP32).to_cuda();}
 Tensor block(Tensor x,const Tensor& emb,const std::string& key,bool is_temporal){
  Tensor y;
  if(is_temporal){
   auto n=normalized(x,key+".norm"),w=halfweight(key+".dwconv.weight"),b=halfweight(key+".dwconv.bias");Tensor d(x.shape(),DataType::FP16,Backend::CUDA);
   temporal<<<grid(x.numel()),256>>>((const __half*)n.data(),(__half*)d.data(),(const __half*)w.data(),(const __half*)b.data(),x.size(0),x.size(1),x.size(2),x.size(3));ck(cudaGetLastError());n=Tensor();y=conv(d,key+".pwconv");
  }else{
   auto modulation=linear(silu(emb),key+".emb_layers.1");
   auto n=normalized(x,key+".in_layers.0");auto h=conv(n,key+".in_layers.2");n=Tensor();
   n=normalized(h,key+".out_norm",modulation);h=Tensor();y=conv(n,key+".out_layers.2");
  }
  residual<<<grid(x.numel()),256>>>((__half*)x.data(),(const __half*)y.data(),x.numel());ck(cudaGetLastError());return x;
 }
public:
 explicit Network(const std::string& path){if(!weights.load(path))throw std::runtime_error("Upscaler safetensors load failed");}
 Tensor run(Tensor input,int oh,int ow,const std::function<void(const std::string&,const Tensor&)>& progress){
  Tensor value({1,1},DataType::FP32,Backend::CPU);*(float*)value.data()=(float(oh)/input.size(1)+float(ow)/input.size(2))*.5f-1;
  auto emb=linear(silu(linear(value.to_cuda(),"embed.0")),"embed.2");auto x=conv(input,"conv_in");input=Tensor();
  if(progress)progress("conv_in",x);
  for(const std::string stage:{"in_blocks","out_blocks"}){
   if(stage=="out_blocks"){
    Tensor resized({x.size(0),oh,ow,x.size(3)},DataType::FP16,Backend::CUDA);
    resize<<<grid(resized.numel()),256>>>((const __half*)x.data(),(__half*)resized.data(),x.size(0),x.size(1),x.size(2),oh,ow,x.size(3));ck(cudaGetLastError());x=std::move(resized);
    if(progress)progress("resized",x);
   }
   int slot=0;
   for(int i=0;i<12;++i){x=block(x,emb,stage+"."+std::to_string(slot++),false);if(i%2==0)x=block(x,emb,stage+"."+std::to_string(slot++),true);}
   if(progress)progress(stage,x);
  }
  return conv(normalized(x,"norm_out"),"conv_out");
 }
};
}
Tensor upscale_video_latent(const std::string& weights,const std::string& vae,const Tensor& latent,int height,int width,const std::function<void(const std::string&,const Tensor&)>& progress){
 if(latent.ndim()!=4||latent.size(3)!=24||latent.dtype()!=DataType::FP32||height<1||width<1)throw std::invalid_argument("Upscaler requires THWC FP32 latent and positive target");
 SafetensorsLoader v;if(!v.load(vae))throw std::runtime_error("Upscaler VAE statistics load failed");
 auto mean=v.get_tensor_as_float("latents_mean").to_cuda(),sd=v.get_tensor_as_float("latents_std").to_cuda();
 auto input=latent.to_cuda();Tensor half(input.shape(),DataType::FP16,Backend::CUDA);
 whiten<<<grid(half.numel()),256>>>((const float*)input.data(),(__half*)half.data(),(const float*)mean.data(),(const float*)sd.data(),half.numel());ck(cudaGetLastError());input=Tensor();
 auto y=Network(weights).run(std::move(half),height,width,progress);Tensor out(y.shape(),DataType::FP32,Backend::CUDA);
 unwhiten<<<grid(out.numel()),256>>>((const __half*)y.data(),(float*)out.data(),(const float*)mean.data(),(const float*)sd.data(),out.numel());ck(cudaGetLastError());return out.to_cpu();
}
}
