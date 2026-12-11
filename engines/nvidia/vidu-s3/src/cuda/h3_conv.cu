#include "h3_conv.h"
#include "kernels.h"
#include <cudnn.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace h3::cuda {
namespace {
void check(cudnnStatus_t status) { if(status!=CUDNN_STATUS_SUCCESS) throw std::runtime_error(cudnnGetErrorString(status)); }
void check_cuda(cudaError_t status) { if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
void finish() {
    auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Conv2dKey {
    int n, ci, h, w, co, kh, kw, ph, pw, sh, sw, dh, dw, transpose, math;
    bool operator==(const Conv2dKey& o) const { return std::memcmp(this, &o, sizeof(*this)) == 0; }
};
static_assert(sizeof(Conv2dKey) == 15 * sizeof(int), "Conv2dKey must have no padding");

struct Conv3dKey {
    int n, ci, pt, ph, pw, co, kt, kh, kw, pad, st, ss, math;
    bool operator==(const Conv3dKey& o) const { return std::memcmp(this, &o, sizeof(*this)) == 0; }
};
static_assert(sizeof(Conv3dKey) == 13 * sizeof(int), "Conv3dKey must have no padding");

struct CudnnDeviceCtx {
    cudnnHandle_t handle = nullptr;
    cudnnTensorDescriptor_t x4 = nullptr, y4 = nullptr, x5 = nullptr, y5 = nullptr;
    cudnnFilterDescriptor_t w4 = nullptr, w5 = nullptr;
    cudnnConvolutionDescriptor_t conv2 = nullptr, conv3 = nullptr;
    void* workspace = nullptr;
    size_t workspace_cap = 0;
    std::vector<std::pair<Conv2dKey, size_t>> cache2d;
    std::vector<std::pair<Conv3dKey, std::pair<cudnnConvolutionFwdAlgo_t, size_t>>> cache3d;

    CudnnDeviceCtx() {
        check(cudnnCreate(&handle));
        check(cudnnCreateTensorDescriptor(&x4));
        check(cudnnCreateTensorDescriptor(&y4));
        check(cudnnCreateFilterDescriptor(&w4));
        check(cudnnCreateConvolutionDescriptor(&conv2));
        check(cudnnCreateTensorDescriptor(&x5));
        check(cudnnCreateTensorDescriptor(&y5));
        check(cudnnCreateFilterDescriptor(&w5));
        check(cudnnCreateConvolutionDescriptor(&conv3));
    }

    void* ensure_workspace(size_t needed) {
        if (needed == 0) return nullptr;
        if (needed > workspace_cap) {
            if (workspace) check_cuda(cudaFreeAsync(workspace, nullptr));
            workspace = nullptr;
            const size_t cap = std::max(needed, size_t{4} << 20);
            check_cuda(cudaMallocAsync(&workspace, cap, nullptr));
            workspace_cap = cap;
        }
        return workspace;
    }
};

struct CudnnPool {
    std::mutex mu;
    std::array<std::vector<CudnnDeviceCtx*>, 16> free_list;
};

CudnnPool& cudnn_pool() {
    static CudnnPool* pool = new CudnnPool();
    return *pool;
}

struct ThreadCudnnLease {
    std::array<CudnnDeviceCtx*, 16> held{};
    ~ThreadCudnnLease() {
        auto& pool = cudnn_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        for (int d = 0; d < 16; ++d) {
            if (held[d]) {
                pool.free_list[d].push_back(held[d]);
                held[d] = nullptr;
            }
        }
    }
};

CudnnDeviceCtx& current_cudnn_ctx() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
        throw std::runtime_error("Invalid CUDA device for cuDNN");
    static thread_local ThreadCudnnLease lease;
    if (!lease.held[dev]) {
        CudnnDeviceCtx* ctx = nullptr;
        {
            auto& pool = cudnn_pool();
            std::lock_guard<std::mutex> lock(pool.mu);
            if (!pool.free_list[dev].empty()) {
                ctx = pool.free_list[dev].back();
                pool.free_list[dev].pop_back();
            }
        }
        if (!ctx) ctx = new CudnnDeviceCtx();
        lease.held[dev] = ctx;
    }
    return *lease.held[dev];
}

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
    auto& ctx = current_cudnn_ctx();
    const cudnnMathType_t math_type = (audio || std::strcmp(linear_math_mode(), "fp32") == 0)
        ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
    check(cudnnSetTensor4dDescriptor(ctx.x4,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,n,ci,h,w));
    check(cudnnSetTensor4dDescriptor(ctx.y4,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,n,co,oh,ow));
    check(cudnnSetFilter4dDescriptor(ctx.w4,CUDNN_DATA_FLOAT,CUDNN_TENSOR_NCHW,weight.size(0),weight.size(1),kh,kw));
    check(cudnnSetConvolution2dDescriptor(ctx.conv2,ph,padding,sh,stride,dh,dilation,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));
    check(cudnnSetConvolutionMathType(ctx.conv2,math_type));
    Conv2dKey key{};
    key.n = n; key.ci = ci; key.h = h; key.w = w; key.co = co; key.kh = kh; key.kw = kw;
    key.ph = ph; key.pw = padding; key.sh = sh; key.sw = stride; key.dh = dh; key.dw = dilation;
    key.transpose = transpose ? 1 : 0; key.math = static_cast<int>(math_type);
    size_t workspace_size = 0;
    bool hit = false;
    for (const auto& entry : ctx.cache2d) {
        if (entry.first == key) { workspace_size = entry.second; hit = true; break; }
    }
    const float one=1,zero=0;
    if(transpose) {
        const auto algo=CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
        if (!hit) {
            check(cudnnGetConvolutionBackwardDataWorkspaceSize(ctx.handle,ctx.w4,ctx.x4,ctx.conv2,ctx.y4,algo,&workspace_size));
            ctx.cache2d.emplace_back(key, workspace_size);
        }
        void* ws = ctx.ensure_workspace(workspace_size);
        check(cudnnConvolutionBackwardData(ctx.handle,&one,ctx.w4,weight.data(),ctx.x4,input.data(),ctx.conv2,algo,ws,workspace_size,&zero,ctx.y4,output.data()));
    } else {
        const auto algo=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
        if (!hit) {
            check(cudnnGetConvolutionForwardWorkspaceSize(ctx.handle,ctx.x4,ctx.w4,ctx.conv2,ctx.y4,algo,&workspace_size));
            ctx.cache2d.emplace_back(key, workspace_size);
        }
        void* ws = ctx.ensure_workspace(workspace_size);
        check(cudnnConvolutionForward(ctx.handle,&one,ctx.x4,input.data(),ctx.w4,weight.data(),ctx.conv2,algo,ws,workspace_size,&zero,ctx.y4,output.data()));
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
    const int kh=int(w.size(3)),kw=int(w.size(4));
    const int wd[]={co,ci,kt,kh,kw},pads[]={pad,pad,pad},strides[]={st,ss,ss},dilations[]={1,1,1};
    auto& ctx = current_cudnn_ctx();
    const cudnnMathType_t math_type = (std::strcmp(linear_math_mode(), "fp32") == 0)
        ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
    check(cudnnSetTensorNdDescriptor(ctx.x5,CUDNN_DATA_FLOAT,5,xd,xs));
    check(cudnnSetTensorNdDescriptor(ctx.y5,CUDNN_DATA_FLOAT,5,yd,ys));
    check(cudnnSetFilterNdDescriptor(ctx.w5,CUDNN_DATA_FLOAT,CUDNN_TENSOR_NCHW,5,wd));
    check(cudnnSetConvolutionNdDescriptor(ctx.conv3,3,pads,strides,dilations,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));
    check(cudnnSetConvolutionMathType(ctx.conv3,math_type));
    Conv3dKey key{};
    key.n = n; key.ci = ci; key.pt = pt; key.ph = ph; key.pw = pw;
    key.co = co; key.kt = kt; key.kh = kh; key.kw = kw;
    key.pad = pad; key.st = st; key.ss = ss; key.math = static_cast<int>(math_type);
    cudnnConvolutionFwdAlgo_t algo=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    size_t size=0;
    bool hit = false;
    for (const auto& entry : ctx.cache3d) {
        if (entry.first == key) { algo = entry.second.first; size = entry.second.second; hit = true; break; }
    }
    if (!hit) {
        int found=0;cudnnConvolutionFwdAlgoPerf_t candidates[8];
        check(cudnnGetConvolutionForwardAlgorithm_v7(ctx.handle,ctx.x5,ctx.w5,ctx.conv3,ctx.y5,8,&found,candidates));
        for(int i=0;i<found;++i)if(candidates[i].status==CUDNN_STATUS_SUCCESS&&candidates[i].memory<=256*1024*1024){algo=candidates[i].algo;break;}
        check(cudnnGetConvolutionForwardWorkspaceSize(ctx.handle,ctx.x5,ctx.w5,ctx.conv3,ctx.y5,algo,&size));
        ctx.cache3d.emplace_back(key, std::make_pair(algo, size));
    }
    void* ws = ctx.ensure_workspace(size);
    const float one=1,zero=0;
    check(cudnnConvolutionForward(ctx.handle,&one,ctx.x5,padded.data(),ctx.w5,w.data(),ctx.conv3,algo,ws,size,&zero,ctx.y5,y.data()));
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
void warm_cudnn() {
    (void)current_cudnn_ctx();
}

namespace {
struct BackendDesc {
    cudnnBackendDescriptor_t d = nullptr;
    explicit BackendDesc(cudnnBackendDescriptorType_t type) {
        if (cudnnBackendCreateDescriptor(type, &d) != CUDNN_STATUS_SUCCESS) d = nullptr;
    }
    BackendDesc(BackendDesc&& o) noexcept : d(o.d) { o.d = nullptr; }
    BackendDesc(const BackendDesc&) = delete;
    ~BackendDesc() { if (d) cudnnBackendDestroyDescriptor(d); }
};

struct FusedConvPlan {
    cudnnBackendDescriptor_t plan = nullptr;
    int64_t workspace_size = 0;
    bool valid = false;
    ~FusedConvPlan() { if (plan) cudnnBackendDestroyDescriptor(plan); }
};

bool make_tensor_desc(BackendDesc& desc, int64_t uid, cudnnDataType_t dtype,
                      const int64_t dims[4], const int64_t strides[4], int64_t align, bool is_virtual) {
    if (!desc.d) return false;
    if (cudnnBackendSetAttribute(desc.d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dtype) != CUDNN_STATUS_SUCCESS) return false;
    if (cudnnBackendSetAttribute(desc.d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims) != CUDNN_STATUS_SUCCESS) return false;
    if (cudnnBackendSetAttribute(desc.d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides) != CUDNN_STATUS_SUCCESS) return false;
    if (cudnnBackendSetAttribute(desc.d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid) != CUDNN_STATUS_SUCCESS) return false;
    if (cudnnBackendSetAttribute(desc.d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &align) != CUDNN_STATUS_SUCCESS) return false;
    if (is_virtual) {
        if (cudnnBackendSetAttribute(desc.d, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &is_virtual) != CUDNN_STATUS_SUCCESS) return false;
    }
    return cudnnBackendFinalize(desc.d) == CUDNN_STATUS_SUCCESS;
}

#define FUSE_CHK(step, expr) do { \
    cudnnStatus_t _st = (expr); \
    if (_st != CUDNN_STATUS_SUCCESS) return out; \
} while (0)

std::unique_ptr<FusedConvPlan> build_fused_conv_plan(
    cudnnHandle_t handle, const void* x_ptr, const void* w_ptr, const void* b_ptr, void* y_ptr,
    int n, int ci, int co, int h, int wi, int kh, int kw, int pad, float slope, cudaStream_t stream) {
    auto out = std::make_unique<FusedConvPlan>();
    const int64_t x_dims[4] = {n, ci, h, wi};
    const int64_t x_strides[4] = {int64_t(h) * wi * ci, 1, int64_t(wi) * ci, ci};
    const int64_t w_dims[4] = {co, ci, kh, kw};
    const int64_t w_strides[4] = {int64_t(kh) * kw * ci, 1, int64_t(kw) * ci, ci};
    const int64_t b_dims[4] = {1, co, 1, 1};
    const int64_t b_strides[4] = {co, 1, 1, 1};
    const int64_t y_dims[4] = {n, co, h, wi};
    const int64_t y_strides[4] = {int64_t(h) * wi * co, 1, int64_t(wi) * co, co};

    BackendDesc x_desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR), w_desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    BackendDesc b_desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR), y_desc(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    BackendDesc c_out(CUDNN_BACKEND_TENSOR_DESCRIPTOR), b_out(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    const int64_t x_align = (ci % 8 == 0) ? 16 : 2;
    const int64_t y_align = (co % 8 == 0) ? 16 : 2;
    if (!make_tensor_desc(x_desc, 1, CUDNN_DATA_HALF, x_dims, x_strides, x_align, false)) { FUSE_CHK("x_desc", CUDNN_STATUS_BAD_PARAM); }
    if (!make_tensor_desc(w_desc, 2, CUDNN_DATA_HALF, w_dims, w_strides, x_align, false)) { FUSE_CHK("w_desc", CUDNN_STATUS_BAD_PARAM); }
    if (!make_tensor_desc(b_desc, 3, CUDNN_DATA_HALF, b_dims, b_strides, y_align, false)) { FUSE_CHK("b_desc", CUDNN_STATUS_BAD_PARAM); }
    if (!make_tensor_desc(y_desc, 4, CUDNN_DATA_HALF, y_dims, y_strides, y_align, false)) { FUSE_CHK("y_desc", CUDNN_STATUS_BAD_PARAM); }
    if (!make_tensor_desc(c_out, 5, CUDNN_DATA_FLOAT, y_dims, y_strides, 16, true)) { FUSE_CHK("c_out", CUDNN_STATUS_BAD_PARAM); }
    if (!make_tensor_desc(b_out, 6, CUDNN_DATA_FLOAT, y_dims, y_strides, 16, true)) { FUSE_CHK("b_out", CUDNN_STATUS_BAD_PARAM); }

    BackendDesc conv_desc(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
    const cudnnDataType_t comp = CUDNN_DATA_FLOAT;
    const cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
    const int64_t sdims = 2;
    const int64_t pads[2] = {pad, pad}, strides[2] = {1, 1}, dilations[2] = {1, 1};
    FUSE_CHK("conv_comp", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp));
    FUSE_CHK("conv_mode", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode));
    FUSE_CHK("conv_sdims", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &sdims));
    FUSE_CHK("conv_pre", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, 2, pads));
    FUSE_CHK("conv_post", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, 2, pads));
    FUSE_CHK("conv_str", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, 2, strides));
    FUSE_CHK("conv_dil", cudnnBackendSetAttribute(conv_desc.d, CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, 2, dilations));
    FUSE_CHK("conv_fin", cudnnBackendFinalize(conv_desc.d));

    BackendDesc op_conv(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
    const float alpha = 1.f, beta = 0.f;
    FUSE_CHK("oc_x", cudnnBackendSetAttribute(op_conv.d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x_desc.d));
    FUSE_CHK("oc_w", cudnnBackendSetAttribute(op_conv.d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &w_desc.d));
    FUSE_CHK("oc_y", cudnnBackendSetAttribute(op_conv.d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &c_out.d));
    FUSE_CHK("oc_d", cudnnBackendSetAttribute(op_conv.d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &conv_desc.d));
    FUSE_CHK("oc_a", cudnnBackendSetAttribute(op_conv.d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, 1, &alpha));
    FUSE_CHK("oc_b", cudnnBackendSetAttribute(op_conv.d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, 1, &beta));
    FUSE_CHK("oc_fin", cudnnBackendFinalize(op_conv.d));

    BackendDesc add_desc(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    const cudnnPointwiseMode_t add_mode = CUDNN_POINTWISE_ADD;
    FUSE_CHK("ad_m", cudnnBackendSetAttribute(add_desc.d, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &add_mode));
    FUSE_CHK("ad_p", cudnnBackendSetAttribute(add_desc.d, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &comp));
    FUSE_CHK("ad_fin", cudnnBackendFinalize(add_desc.d));

    BackendDesc op_bias(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    FUSE_CHK("ob_d", cudnnBackendSetAttribute(op_bias.d, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &add_desc.d));
    FUSE_CHK("ob_x", cudnnBackendSetAttribute(op_bias.d, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &c_out.d));
    FUSE_CHK("ob_b", cudnnBackendSetAttribute(op_bias.d, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b_desc.d));
    FUSE_CHK("ob_y", cudnnBackendSetAttribute(op_bias.d, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b_out.d));
    FUSE_CHK("ob_fin", cudnnBackendFinalize(op_bias.d));

    BackendDesc relu_desc(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    const cudnnPointwiseMode_t relu_mode = CUDNN_POINTWISE_RELU_FWD;
    const float lower_clip = 0.f;
    FUSE_CHK("rd_m", cudnnBackendSetAttribute(relu_desc.d, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &relu_mode));
    FUSE_CHK("rd_p", cudnnBackendSetAttribute(relu_desc.d, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &comp));
    FUSE_CHK("rd_lc", cudnnBackendSetAttribute(relu_desc.d, CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP, CUDNN_TYPE_FLOAT, 1, &lower_clip));
    FUSE_CHK("rd_sl", cudnnBackendSetAttribute(relu_desc.d, CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE, CUDNN_TYPE_FLOAT, 1, &slope));
    FUSE_CHK("rd_fin", cudnnBackendFinalize(relu_desc.d));

    BackendDesc op_relu(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    FUSE_CHK("or_d", cudnnBackendSetAttribute(op_relu.d, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &relu_desc.d));
    FUSE_CHK("or_x", cudnnBackendSetAttribute(op_relu.d, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b_out.d));
    FUSE_CHK("or_y", cudnnBackendSetAttribute(op_relu.d, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y_desc.d));
    FUSE_CHK("or_fin", cudnnBackendFinalize(op_relu.d));

    BackendDesc op_graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    cudnnBackendDescriptor_t ops[3] = {op_conv.d, op_bias.d, op_relu.d};
    FUSE_CHK("og_h", cudnnBackendSetAttribute(op_graph.d, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle));
    FUSE_CHK("og_o", cudnnBackendSetAttribute(op_graph.d, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 3, ops));
    FUSE_CHK("og_fin", cudnnBackendFinalize(op_graph.d));

    BackendDesc heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    const cudnnBackendHeurMode_t hmode = CUDNN_HEUR_MODE_A;
    FUSE_CHK("he_g", cudnnBackendSetAttribute(heur.d, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op_graph.d));
    FUSE_CHK("he_m", cudnnBackendSetAttribute(heur.d, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &hmode));
    FUSE_CHK("he_fin", cudnnBackendFinalize(heur.d));

    int64_t count = 0;
    FUSE_CHK("he_cnt", cudnnBackendGetAttribute(heur.d, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr));
    if (count < 1) return out;
    const bool autotune = std::getenv("VIDU_CUDNN_AUTOTUNE") != nullptr;
    const int64_t try_count = std::min<int64_t>(count, autotune ? 8 : 4);
    std::vector<BackendDesc> cfgs;
    cfgs.reserve(try_count);
    std::vector<cudnnBackendDescriptor_t> cfg_ptrs(try_count);
    for (int64_t i = 0; i < try_count; ++i) {
        cfgs.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        cfg_ptrs[i] = cfgs.back().d;
    }
    int64_t got = 0;
    FUSE_CHK("he_got", cudnnBackendGetAttribute(heur.d, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, try_count, &got, cfg_ptrs.data()));
    if (got < 1) return out;

    cudnnSetStream(handle, stream);
    const int64_t uids[4] = {1, 2, 3, 4};
    void* ptrs[4] = {const_cast<void*>(x_ptr), const_cast<void*>(w_ptr), const_cast<void*>(b_ptr), y_ptr};
    cudaEvent_t ev0{}, ev1{};
    if (autotune) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
    }
    float best_ms = 1e30f;
    cudnnBackendDescriptor_t best_plan = nullptr;
    int64_t best_ws = 0;

    for (int64_t i = 0; i < got; ++i) {
        cudnnBackendDescriptor_t plan = nullptr;
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan) != CUDNN_STATUS_SUCCESS) continue;
        if (cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cfg_ptrs[i]) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(plan) != CUDNN_STATUS_SUCCESS) {
            cudnnBackendDestroyDescriptor(plan);
            continue;
        }
        int64_t ws_size = 0, ws_count = 0;
        if (cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &ws_count, &ws_size) != CUDNN_STATUS_SUCCESS ||
            ws_size > 128LL * 1024 * 1024) {
            cudnnBackendDestroyDescriptor(plan);
            continue;
        }
        if (!autotune) {
            // CUDNN_HEUR_MODE_A ranks the preferred engine first; picking the first valid plan
            // avoids JIT-compiling up to 8 candidate engines per conv shape (~20 s on first pass).
            best_plan = plan;
            best_ws = ws_size;
            break;
        }
        Tensor tmp_ws;
        void* ws_ptr = nullptr;
        if (ws_size > 0) {
            tmp_ws = Tensor({ws_size}, DataType::UINT8, Backend::CUDA);
            ws_ptr = tmp_ws.data();
        }
        BackendDesc vpack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if (cudnnBackendSetAttribute(vpack.d, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 4, uids) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(vpack.d, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 4, ptrs) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(vpack.d, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &ws_ptr) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(vpack.d) != CUDNN_STATUS_SUCCESS) {
            cudnnBackendDestroyDescriptor(plan);
            continue;
        }
        if (cudnnBackendExecute(handle, plan, vpack.d) != CUDNN_STATUS_SUCCESS) {
            cudnnBackendDestroyDescriptor(plan);
            continue;
        }
        cudaEventRecord(ev0, stream);
        bool ok = true;
        for (int r = 0; r < 3; ++r) {
            if (cudnnBackendExecute(handle, plan, vpack.d) != CUDNN_STATUS_SUCCESS) { ok = false; break; }
        }
        if (!ok) { cudnnBackendDestroyDescriptor(plan); continue; }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 1e30f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms < best_ms) {
            if (best_plan) cudnnBackendDestroyDescriptor(best_plan);
            best_ms = ms;
            best_plan = plan;
            best_ws = ws_size;
        } else {
            cudnnBackendDestroyDescriptor(plan);
        }
    }
    if (autotune) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    if (best_plan) {
        out->plan = best_plan;
        out->workspace_size = best_ws;
        out->valid = true;
    }
    return out;
}
} // namespace

namespace {
// Fused-conv plans are bound to the cuDNN handle they were finalized with, and building one can
// JIT-compile a runtime-fusion engine (seconds of NVRTC per shape). Keep them, with a dedicated
// handle, per device for the life of the process rather than in thread_local storage: the
// pipeline starts fresh worker threads for every pass, which used to rebuild (and recompile)
// every NanoVSR plan inside the timed warm pass.
struct FusedConvState {
    std::mutex mu;
    cudnnHandle_t handle = nullptr;
    cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(1);
    std::map<std::tuple<int,int,int,int,int,int,int,int,uint32_t>, std::unique_ptr<FusedConvPlan>> cache;
    std::map<std::tuple<const void*,const void*,const void*,const void*,void*,void*>, std::unique_ptr<BackendDesc>> vpack_cache;
    Tensor ws;
};

FusedConvState& fused_conv_state(int device) {
    static std::mutex mu;
    static std::array<FusedConvState*, 16> states{};
    std::lock_guard<std::mutex> lock(mu);
    auto*& state = states[device];
    if (!state) {
        auto created = std::make_unique<FusedConvState>();
        check(cudnnCreate(&created->handle));
        state = created.release();
    }
    return *state;
}
}

bool cudnn_conv2d_bias_lrelu_fp16_nhwc(const void* x, const void* w, const void* b, void* y,
                                       int n, int ci, int co, int h, int wi, int kh, int kw,
                                       int pad, float slope, void* stream_ptr) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 16) return false;
    auto& state = fused_conv_state(device);
    std::lock_guard<std::mutex> guard(state.mu);
    cudnnHandle_t handle_h = state.handle;
    auto& last_stream = state.last_stream;
    auto& cache = state.cache;
    auto& vpack_cache = state.vpack_cache;
    auto& ws = state.ws;
    uint32_t slope_bits = 0;
    std::memcpy(&slope_bits, &slope, sizeof(slope_bits));
    const auto key = std::make_tuple(n, ci, co, h, wi, kh, kw, pad, slope_bits);
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    auto it = cache.find(key);
    if (it == cache.end()) {
        it = cache.emplace(key, build_fused_conv_plan(handle_h, x, w, b, y, n, ci, co, h, wi, kh, kw, pad, slope, stream)).first;
        last_stream = stream;
    }
    const auto& plan = *it->second;
    if (!plan.valid) return false;
    void* ws_ptr = nullptr;
    if (plan.workspace_size > 0) {
        if (!ws.data() || int64_t(ws.size_bytes()) < plan.workspace_size) {
            ws = Tensor({plan.workspace_size}, DataType::UINT8, Backend::CUDA);
            vpack_cache.clear();
        }
        ws_ptr = ws.data();
    }
    const auto vkey = std::make_tuple(static_cast<const void*>(plan.plan), x, w, b, y, ws_ptr);
    auto vit = vpack_cache.find(vkey);
    if (vit == vpack_cache.end()) {
        if (vpack_cache.size() >= 512) vpack_cache.clear();
        auto vp = std::make_unique<BackendDesc>(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        const int64_t uids[4] = {1, 2, 3, 4};
        void* ptrs[4] = {const_cast<void*>(x), const_cast<void*>(w), const_cast<void*>(b), y};
        if (cudnnBackendSetAttribute(vp->d, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 4, uids) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(vp->d, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 4, ptrs) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendSetAttribute(vp->d, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &ws_ptr) != CUDNN_STATUS_SUCCESS ||
            cudnnBackendFinalize(vp->d) != CUDNN_STATUS_SUCCESS) return false;
        vit = vpack_cache.emplace(vkey, std::move(vp)).first;
    }
    if (last_stream != stream) {
        cudnnSetStream(handle_h, stream);
        last_stream = stream;
    }
    return cudnnBackendExecute(handle_h, plan.plan, vit->second->d) == CUDNN_STATUS_SUCCESS;
}
}
