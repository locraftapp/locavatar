#include "h3_conv.h"
#include "kernels.h"
#include <cudnn.h>
#include <cuda_runtime.h>
#include <array>
#include <stdexcept>
#include <string>

namespace h3::cuda {
namespace {
void check(cudnnStatus_t status) { if(status!=CUDNN_STATUS_SUCCESS) throw std::runtime_error(cudnnGetErrorString(status)); }
void finish() {
    auto e = cudaGetLastError();
    if (e == cudaSuccess && std::string(linear_math_mode()) == "fp32")
        e = cudaStreamSynchronize(nullptr);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
cudnnHandle_t current_cudnn_handle() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
        throw std::runtime_error("Invalid CUDA device for cuDNN");
    static thread_local std::array<cudnnHandle_t, 16> handles{};
    if (!handles[dev]) check(cudnnCreate(&handles[dev]));
    return handles[dev];
}
struct Descriptors {
    cudnnTensorDescriptor_t x,y; cudnnFilterDescriptor_t w; cudnnConvolutionDescriptor_t conv;
    Descriptors(){check(cudnnCreateTensorDescriptor(&x));check(cudnnCreateTensorDescriptor(&y));check(cudnnCreateFilterDescriptor(&w));check(cudnnCreateConvolutionDescriptor(&conv));}
    ~Descriptors(){cudnnDestroyTensorDescriptor(x);cudnnDestroyTensorDescriptor(y);cudnnDestroyFilterDescriptor(w);cudnnDestroyConvolutionDescriptor(conv);}
};
__global__ void add_bias(float* y,const float* b,int64_t count,int channels,int plane) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) y[i]+=b[(i/plane)%channels];
}
Tensor convolution(const Tensor& input,const Tensor& weight,const Tensor& bias,int stride,int padding,int dilation,bool transpose,bool audio) {
    if(input.backend()!=Backend::CUDA || weight.backend()!=Backend::CUDA || input.dtype()!=DataType::FP32 || weight.dtype()!=DataType::FP32 || input.ndim()!=4 || weight.ndim()!=4)
        throw std::invalid_argument("Convolution expects CUDA FP32 NCHW/OIHW");
    int n=input.size(0),ci=input.size(1),h=input.size(2),w=input.size(3),kh=weight.size(2),kw=weight.size(3);
    const int co=weight.size(transpose?1:0);
    if(ci!=weight.size(transpose?0:1))throw std::invalid_argument("Convolution channel mismatch");
    const int sh=audio?1:stride, ph=audio?0:padding, dh=audio?1:dilation;
    const int oh=transpose?(h-1)*sh-2*ph+dh*(kh-1)+1:(h+2*ph-dh*(kh-1)-1)/sh+1;
    const int ow=transpose?(w-1)*stride-2*padding+dilation*(kw-1)+1:(w+2*padding-dilation*(kw-1)-1)/stride+1;
    if(oh<1||ow<1)throw std::invalid_argument("Convolution output is empty");
    Tensor output({n,co,oh,ow},DataType::FP32,Backend::CUDA);
    cudnnHandle_t handle_h = current_cudnn_handle();
    Descriptors d;
    check(cudnnSetTensor4dDescriptor(d.x,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,n,ci,h,w));
    check(cudnnSetTensor4dDescriptor(d.y,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,n,co,oh,ow));
    check(cudnnSetFilter4dDescriptor(d.w,CUDNN_DATA_FLOAT,CUDNN_TENSOR_NCHW,weight.size(0),weight.size(1),kh,kw));
    check(cudnnSetConvolution2dDescriptor(d.conv,ph,padding,sh,stride,dh,dilation,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));
    // Audio Snake phases need FP32; image convolutions can opt into TF32.
    check(cudnnSetConvolutionMathType(d.conv,audio||std::string(linear_math_mode())=="fp32"?CUDNN_FMA_MATH:CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
    const float one=1,zero=0;
    size_t workspace_size=0;
    if(transpose) {
        const auto algo=CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
        check(cudnnGetConvolutionBackwardDataWorkspaceSize(handle_h,d.w,d.x,d.conv,d.y,algo,&workspace_size));
        Tensor workspace({int64_t(workspace_size?workspace_size:1)},DataType::UINT8,Backend::CUDA);
        check(cudnnConvolutionBackwardData(handle_h,&one,d.w,weight.data(),d.x,input.data(),d.conv,algo,workspace.data(),workspace_size,&zero,d.y,output.data()));
    } else {
        const auto algo=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
        check(cudnnGetConvolutionForwardWorkspaceSize(handle_h,d.x,d.w,d.conv,d.y,algo,&workspace_size));
        Tensor workspace({int64_t(workspace_size?workspace_size:1)},DataType::UINT8,Backend::CUDA);
        check(cudnnConvolutionForward(handle_h,&one,d.x,input.data(),d.w,weight.data(),d.conv,algo,workspace.data(),workspace_size,&zero,d.y,output.data()));
    }
    if(bias.data())add_bias<<<(output.numel()+255)/256,256>>>(static_cast<float*>(output.data()),static_cast<const float*>(bias.data()),output.numel(),co,oh*ow);
    finish();return output;
}
__global__ void reflect_pad(const float* src,float* dst,int64_t count,int h,int w,int oh,int ow,int left) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    int x=i%ow-left,y=(i/ow)%oh-left;
    if(x<0)x=-x;if(x>=w)x=2*w-2-x;if(y<0)y=-y;if(y>=h)y=2*h-2-y;
    dst[i]=src[(i/(oh*ow)*h+y)*w+x];
}
__global__ void norm_silu(const float* src,const float* weight,const float* bias,float* dst,int channels,int plane) {
    __shared__ double sums[256];
    const int group=blockIdx.x,tid=threadIdx.x,cpg=channels/32,count=cpg*plane;
    const int64_t base=int64_t(group)*count;
    double sum=0;for(int i=tid;i<count;i+=256)sum+=src[base+i];sums[tid]=sum;__syncthreads();
    for(int step=128;step;step/=2){if(tid<step)sums[tid]+=sums[tid+step];__syncthreads();}
    const float mean=float(sums[0]/count);
    sum=0;for(int i=tid;i<count;i+=256){double d=double(src[base+i])-mean;sum+=d*d;}sums[tid]=sum;__syncthreads();
    for(int step=128;step;step/=2){if(tid<step)sums[tid]+=sums[tid+step];__syncthreads();}
    const float inv=rsqrtf(float(sums[0]/count)+1e-6f);
    for(int i=tid;i<count;i+=256){int c=(group%32)*cpg+i/plane;float v=(src[base+i]-mean)*inv*weight[c]+bias[c];dst[base+i]=v/(1+expf(-v));}
}
__global__ void up_snake(const float* x,float* y,const float* alpha,const float* beta,const float* filter,int64_t count,int channels,int length) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    int pos=i%(length*2),c=(i/(length*2))%channels;int64_t row=i/(length*2);
    float sum=0;for(int k=0;k<12;++k){int p=pos+15-k;if(p%2==0){int j=p/2-5;j=max(0,min(length-1,j));sum+=x[row*length+j]*filter[k]*2;}}
    const float phase=sinf(expf(alpha[c])*sum);y[i]=sum+phase*phase/(expf(beta[c])+1e-9f);
}
__global__ void down_filter(const float* x,float* y,const float* filter,int64_t count,int length) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    int pos=i%length;int64_t row=i/length;float sum=0;
    for(int k=0;k<12;++k){int j=max(0,min(2*length-1,pos*2+k-5));sum+=x[row*(length*2)+j]*filter[k];}y[i]=sum;
}
__global__ void scale_kernel(const float* x,float* y,int64_t count,float scale,bool clamp) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count){float v=x[i]*scale;y[i]=clamp?fminf(1,fmaxf(-1,v)):v;}
}
}
Tensor conv1d(const Tensor& x,const Tensor& w,const Tensor& b,int stride,int padding,int dilation,bool transpose) {
    auto y=convolution(x.reshape({x.size(0),x.size(1),1,x.size(2)}),w.reshape({w.size(0),w.size(1),1,w.size(2)}),b,stride,padding,dilation,transpose,true);
    return y.reshape({y.size(0),y.size(1),y.size(3)});
}
Tensor conv2d_reflect(const Tensor& x,const Tensor& w,const Tensor& b,int stride,int left,int right) {
    Tensor padded=x;
    if(left||right){int h=x.size(2),wi=x.size(3),oh=h+left+right,ow=wi+left+right;
        padded=Tensor({x.size(0),x.size(1),oh,ow},DataType::FP32,Backend::CUDA);
        reflect_pad<<<(padded.numel()+255)/256,256>>>(static_cast<const float*>(x.data()),static_cast<float*>(padded.data()),padded.numel(),h,wi,oh,ow,left);finish();}
    return convolution(padded,w,b,stride,0,1,false,false);
}
Tensor conv2d_zero_pad(const Tensor& x,const Tensor& w,const Tensor& bias) {
    return convolution(x,w,bias,1,1,1,false,false);
}
Tensor groupnorm_silu(const Tensor& x,const Tensor& weight,const Tensor& bias) {
    Tensor out(x.shape(),DataType::FP32,Backend::CUDA);
    norm_silu<<<x.size(0)*32,256>>>(static_cast<const float*>(x.data()),static_cast<const float*>(weight.data()),static_cast<const float*>(bias.data()),static_cast<float*>(out.data()),x.size(1),x.size(2)*x.size(3));finish();return out;
}
Tensor alias_free_snake(const Tensor& x,const Tensor& a,const Tensor& b,const Tensor& uf,const Tensor& df) {
    if(x.ndim()!=3||uf.numel()!=12||df.numel()!=12)throw std::invalid_argument("Invalid audio activation");
    Tensor up({x.size(0),x.size(1),x.size(2)*2},DataType::FP32,Backend::CUDA),out(x.shape(),DataType::FP32,Backend::CUDA);
    up_snake<<<(up.numel()+255)/256,256>>>(static_cast<const float*>(x.data()),static_cast<float*>(up.data()),static_cast<const float*>(a.data()),static_cast<const float*>(b.data()),static_cast<const float*>(uf.data()),up.numel(),x.size(1),x.size(2));
    down_filter<<<(out.numel()+255)/256,256>>>(static_cast<const float*>(up.data()),static_cast<float*>(out.data()),static_cast<const float*>(df.data()),out.numel(),x.size(2));finish();return out;
}
Tensor scale_values(const Tensor& x,float scale,bool clamp) {
    Tensor out(x.shape(),DataType::FP32,Backend::CUDA);
    scale_kernel<<<(x.numel()+255)/256,256>>>(static_cast<const float*>(x.data()),static_cast<float*>(out.data()),x.numel(),scale,clamp);finish();return out;
}

__global__ void snake_kernel(const float* x,const float* a,float* y,int64_t count,int channels,int length) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    float alpha=a[(i/length)%channels],s=sinf(alpha*x[i]);y[i]=x[i]+s*s/(alpha+1e-9f);
}
Tensor snake1d(const Tensor& x,const Tensor& a) {
    if(x.ndim()!=3||a.numel()!=x.size(1))throw std::invalid_argument("Invalid Snake1d dimensions");
    Tensor y(x.shape(),DataType::FP32,Backend::CUDA);
    snake_kernel<<<(x.numel()+255)/256,256>>>(static_cast<const float*>(x.data()),static_cast<const float*>(a.data()),static_cast<float*>(y.data()),x.numel(),x.size(1),x.size(2));finish();return y;
}
__global__ void causal_pad3d(const float* x,float* y,int64_t count,int t,int h,int w,int pt,int ph,int pw,int front,int left) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    int xx=i%pw-left,yy=(i/pw)%ph-left,tt=(i/(int64_t(pw)*ph))%pt-front;
    if(tt<0){y[i]=0;return;}
    if(xx<0)xx=-xx;if(xx>=w)xx=2*w-2-xx;
    if(yy<0)yy=-yy;if(yy>=h)yy=2*h-2-yy;
    const int64_t nc=i/(int64_t(pt)*ph*pw);
    y[i]=x[((nc*t+tt)*h+yy)*w+xx];
}
static Tensor conv3d(const Tensor& x,const Tensor& w,const Tensor& bias,int st,int ss,int left,int right,bool causal) {
    if(x.backend()!=Backend::CUDA||w.backend()!=Backend::CUDA||x.dtype()!=DataType::FP32||w.dtype()!=DataType::FP32||x.ndim()!=5||w.ndim()!=5||x.size(1)!=w.size(1))throw std::invalid_argument("Conv3d requires CUDA FP32 NCTHW/OITHW");
    const int n=x.size(0),ci=x.size(1),t=x.size(2),h=x.size(3),wi=x.size(4),kt=w.size(2);
    const int front=causal?kt-1:0,pt=t+front,ph=causal?h+left+right:h,pw=causal?wi+left+right:wi;
    Tensor padded=x;
    if(causal) {
        padded=Tensor({n,ci,pt,ph,pw},DataType::FP32,Backend::CUDA);
        causal_pad3d<<<(padded.numel()+255)/256,256>>>(static_cast<const float*>(x.data()),static_cast<float*>(padded.data()),padded.numel(),t,h,wi,pt,ph,pw,front,left);finish();
    }
    const int pad=causal?0:1;
    const int co=w.size(0),ot=(pt+2*pad-kt)/st+1,oh=(ph+2*pad-w.size(3))/ss+1,ow=(pw+2*pad-w.size(4))/ss+1;
    Tensor y({n,co,ot,oh,ow},DataType::FP32,Backend::CUDA);
    const int xd[]={n,ci,pt,ph,pw},xs[]={ci*pt*ph*pw,pt*ph*pw,ph*pw,pw,1};
    const int yd[]={n,co,ot,oh,ow},ys[]={co*ot*oh*ow,ot*oh*ow,oh*ow,ow,1};
    const int wd[]={co,ci,kt,int(w.size(3)),int(w.size(4))},pads[]={pad,pad,pad},strides[]={st,ss,ss},dilations[]={1,1,1};
    cudnnHandle_t handle_h = current_cudnn_handle();Descriptors d;
    check(cudnnSetTensorNdDescriptor(d.x,CUDNN_DATA_FLOAT,5,xd,xs));check(cudnnSetTensorNdDescriptor(d.y,CUDNN_DATA_FLOAT,5,yd,ys));
    check(cudnnSetFilterNdDescriptor(d.w,CUDNN_DATA_FLOAT,CUDNN_TENSOR_NCHW,5,wd));
    check(cudnnSetConvolutionNdDescriptor(d.conv,3,pads,strides,dilations,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));
    check(cudnnSetConvolutionMathType(d.conv,std::string(linear_math_mode())=="fp32"?CUDNN_FMA_MATH:CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
    cudnnConvolutionFwdAlgo_t algo=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    int found=0;cudnnConvolutionFwdAlgoPerf_t candidates[8];
    check(cudnnGetConvolutionForwardAlgorithm_v7(handle_h,d.x,d.w,d.conv,d.y,8,&found,candidates));
    for(int i=0;i<found;++i)if(candidates[i].status==CUDNN_STATUS_SUCCESS&&candidates[i].memory<=256*1024*1024){algo=candidates[i].algo;break;}
    size_t size=0;check(cudnnGetConvolutionForwardWorkspaceSize(handle_h,d.x,d.w,d.conv,d.y,algo,&size));
    Tensor workspace({int64_t(size?size:1)},DataType::UINT8,Backend::CUDA);const float one=1,zero=0;
    check(cudnnConvolutionForward(handle_h,&one,d.x,padded.data(),d.w,w.data(),d.conv,algo,workspace.data(),size,&zero,d.y,y.data()));
    if(bias.data())add_bias<<<(y.numel()+255)/256,256>>>(static_cast<float*>(y.data()),static_cast<const float*>(bias.data()),y.numel(),co,ot*oh*ow);
    finish();return y;
}
Tensor conv3d_causal(const Tensor& x,const Tensor& w,const Tensor& bias,int st,int ss,int left,int right) {
    return conv3d(x,w,bias,st,ss,left,right,true);
}
Tensor conv3d_zero_pad(const Tensor& x,const Tensor& w,const Tensor& bias) {
    return conv3d(x,w,bias,1,1,0,0,false);
}

__global__ void volume_norm_kernel(const float* input, const float* weight, const float* bias,
                                   const float* residual, float* output, int channels, int volume) {
    __shared__ double reduce[256];
    const int lane = threadIdx.x, group_channels = channels / 32;
    const int count = group_channels * volume;
    const int64_t base = int64_t(blockIdx.x) * count;
    double sum = 0;
    for (int index = lane; index < count; index += 256) sum += input[base + index];
    reduce[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    const float mean = float(reduce[0] / count);
    __syncthreads();
    sum = 0;
    for (int index = lane; index < count; index += 256) {
        const double delta = double(input[base + index]) - mean;
        sum += delta * delta;
    }
    reduce[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    const float inv = rsqrtf(float(reduce[0] / count) + 1e-5f);
    for (int index = lane; index < count; index += 256) {
        const int channel = (blockIdx.x % 32) * group_channels + index / volume;
        const auto at = base + index;
        float normalized = fmaf(input[at], inv * weight[channel], fmaf(-mean, inv * weight[channel], bias[channel]));
        if (residual) normalized += residual[at];
        output[at] = normalized / (1 + expf(-normalized));
    }
}

Tensor volume_groupnorm_silu(const Tensor& x,const Tensor& w,const Tensor& b,const Tensor& residual) {
    if(x.ndim()!=5||x.size(1)%32||w.numel()!=x.size(1)||b.numel()!=x.size(1)||
       (residual.data()&&residual.shape()!=x.shape()))throw std::invalid_argument("Invalid volume GroupNorm shape");
    Tensor output(x.shape(),DataType::FP32,Backend::CUDA);
    volume_norm_kernel<<<x.size(0)*32,256>>>(static_cast<const float*>(x.data()),static_cast<const float*>(w.data()),
        static_cast<const float*>(b.data()),static_cast<const float*>(residual.data()),static_cast<float*>(output.data()),
        x.size(1),x.size(2)*x.size(3)*x.size(4));
    finish();
    return output;
}
__global__ void frame_norm_kernel(const float* x,const float* weight,const float* bias,float* y,int channels,int frames,int plane) {
    __shared__ double reduce[256];
    const int group=blockIdx.x%32,frame=(blockIdx.x/32)%frames,batch=blockIdx.x/(32*frames),tid=threadIdx.x;
    const int cpg=channels/32,count=cpg*plane;
    const int64_t base=(int64_t(batch)*channels+group*cpg)*frames*plane+frame*plane;
    double sum=0;for(int j=tid;j<count;j+=256)sum+=x[base+(j/plane)*frames*plane+j%plane];
    reduce[tid]=sum;__syncthreads();for(int s=128;s;s/=2){if(tid<s)reduce[tid]+=reduce[tid+s];__syncthreads();}
    const float mean=float(reduce[0]/count);sum=0;
    for(int j=tid;j<count;j+=256){double d=double(x[base+(j/plane)*frames*plane+j%plane])-mean;sum+=d*d;}
    reduce[tid]=sum;__syncthreads();for(int s=128;s;s/=2){if(tid<s)reduce[tid]+=reduce[tid+s];__syncthreads();}
    const float inv=rsqrtf(float(reduce[0]/count)+1e-6f);
    for(int j=tid;j<count;j+=256){int64_t i=base+(j/plane)*frames*plane+j%plane;int c=group*cpg+j/plane;float v=(x[i]-mean)*inv*weight[c]+bias[c];y[i]=v/(1+expf(-v));}
}
Tensor frame_groupnorm_silu(const Tensor& x,const Tensor& w,const Tensor& b) {
    if(x.ndim()!=5||x.size(1)%32||w.numel()!=x.size(1)||b.numel()!=x.size(1))throw std::invalid_argument("Invalid frame GroupNorm shape");
    Tensor y(x.shape(),DataType::FP32,Backend::CUDA);
    frame_norm_kernel<<<x.size(0)*x.size(2)*32,256>>>(static_cast<const float*>(x.data()),static_cast<const float*>(w.data()),static_cast<const float*>(b.data()),static_cast<float*>(y.data()),x.size(1),x.size(2),x.size(3)*x.size(4));finish();return y;
}
}
