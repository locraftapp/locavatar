#pragma once
// Temporal geometry and CPU AV assembly. Native layouts: video [T,H,W,24], audio [2,T,32].
#include "core/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

namespace h3::temporal {
inline int tokens(int frames) { return (frames-5)/17*5+2; }
inline int audio_ticks(int frames) { return int(std::lround(frames*40./24)); }
inline int mod(int i,int n) { return (i%n+n)%n; }
struct Window { int start, frames; };
inline std::vector<Window> plan(int frames,int chunk,int context) {
    if(frames<5||frames%17!=5||chunk<22||chunk%17!=5||context<5||context%17!=5||context>=chunk)
        throw std::invalid_argument("Temporal windows require legal 17n+5 lengths and 5<=context<chunk");
    std::vector<Window> result;
    for(int start=0;;start+=chunk-context){
        const int count=std::min(chunk,frames-start);
        result.push_back({start,count});
        if(start+count==frames)break;
    }
    return result;
}
// Negative start wraps periodically. Explicit length also supports plain interval extraction.
inline Tensor take(const Tensor& x,int start,int count,bool audio=false) {
    if(x.backend()!=Backend::CPU||x.dtype()!=DataType::FP32||count<1)throw std::invalid_argument("CPU temporal take expected");
    auto shape=x.shape(); const int n=x.size(audio?1:0);shape[audio?1:0]=count;
    Tensor out(shape,DataType::FP32,Backend::CPU);
    const size_t stride=audio?32:x.numel()/n;
    const auto* p=static_cast<const float*>(x.data());auto* q=static_cast<float*>(out.data());
    for(int c=0;c<(audio?2:1);++c)for(int t=0;t<count;++t)
        std::memcpy(q+(size_t(c)*count+t)*stride,p+(size_t(c)*n+mod(start+t,n))*stride,stride*sizeof(float));
    return out;
}
inline void put(Tensor& dst,const Tensor& src,int start,int src_start,int count,bool audio=false) {
    const int n=dst.size(audio?1:0),sn=src.size(audio?1:0);
    if(start<0||src_start<0||count<0||start+count>n||src_start+count>sn)throw std::invalid_argument("Temporal copy range");
    const size_t stride=audio?32:dst.numel()/n;
    for(int c=0;c<(audio?2:1);++c)
        std::memcpy(static_cast<float*>(dst.data())+(size_t(c)*n+start)*stride,
                    static_cast<const float*>(src.data())+(size_t(c)*sn+src_start)*stride,count*stride*sizeof(float));
}
inline Tensor loop_input(const Tensor& core,const Tensor& swap,int start,int count,int padding,float sigma) {
    auto result=take(core,start-padding,count+2*padding+2);
    auto noise=take(swap,start-padding,count+2*padding+2);
    const int64_t stride=core.numel()/core.size(0);
    for(int t=0;t<result.size(0);++t)if(t<padding||t>=padding+count)
        for(int64_t i=t*stride;i<(t+1)*stride;++i)
            static_cast<float*>(result.data())[i]+=sigma*static_cast<const float*>(noise.data())[i];
    return result;
}
inline float second_view_weight(int t,int n,int joint) {
    const float p=t+.5f;
    const float d=std::min(std::fmod(p-joint+n,n),std::fmod(joint-p+n,n));
    return d/(d+std::min(p,n-p));
}
using AV = std::pair<Tensor,Tensor>;
using Predictor = std::function<AV(const Tensor&,const Tensor&,int,int,int)>;
// Equal-length windows around a ring, including a window straddling time zero.
// Distribute starts instead of leaving a short last window. Every core position
// receives a positive normalized weight, so a wrap is no longer a hard cut.
inline std::vector<Window> ring_plan(int clips,int capacity,int overlap) {
    if(clips<1||capacity<1||overlap<0||overlap>=capacity)
        throw std::invalid_argument("Invalid overlapping periodic window geometry");
    if(clips<=capacity)return {{0,clips}};
    const int n=(clips+capacity-overlap-1)/(capacity-overlap);
    std::vector<Window> result;
    for(int i=0;i<n;++i)result.push_back({i*clips/n,capacity});
    return result;
}
inline float ring_weight(int local,int count) {
    const double s=std::sin(3.14159265358979323846*(local+.5)/count);
    return float(s*s);
}
inline AV overlapping_prediction(const Tensor& video,const Tensor& audio,const Tensor& swap,
                                 float sigma,int tail,int pad,int capacity,int overlap,int views,const Predictor& predict) {
    const int nv=video.size(0),clips=nv/5,na=audio.size(1),pv=pad*5,pa=audio_ticks(pad*17);
    if(nv%5||clips<1||pad<1||tail<0||(views!=1&&views!=2))throw std::invalid_argument("Periodic overlap geometry");
    const auto windows=ring_plan(clips,capacity,overlap);
    auto view=[&](int rotation){
        const int rv=rotation*5,ra=audio_ticks(rotation*17);
        Tensor vv=zeros(video.shape(),DataType::FP32,Backend::CPU);
        Tensor av=zeros(audio.shape(),DataType::FP32,Backend::CPU);
        std::vector<float> vw(nv,0),aw(na,0);
        const int64_t stride=video.numel()/nv;
        for(auto w:windows){
            const int vc=w.frames*5,a0=audio_ticks(w.start*17),ac=audio_ticks((w.start+w.frames)*17)-a0;
            auto v=loop_input(video,swap,w.start*5-rv,vc,pv,sigma);
            auto a=take(audio,a0-pa-ra,ac+2*pa+tail,true);
            auto pred=predict(v,a,rotation,w.start,w.frames);
            auto vp=pred.first.to_cpu(),ap=pred.second.to_cpu();
            for(int t=0;t<vc;++t){
                const int dst=mod(w.start*5+t,nv);const float weight=ring_weight(t,vc);vw[dst]+=weight;
                for(int64_t d=0;d<stride;++d)static_cast<float*>(vv.data())[dst*stride+d]+=weight*static_cast<const float*>(vp.data())[(pv+t)*stride+d];
            }
            for(int t=0;t<ac;++t){
                const int dst=mod(a0+t,na);const float weight=ring_weight(t,ac);aw[dst]+=weight;
                for(int c=0;c<2;++c)for(int d=0;d<32;++d)
                    static_cast<float*>(av.data())[(c*na+dst)*32+d]+=weight*static_cast<const float*>(ap.data())[(c*ap.size(1)+pa+t)*32+d];
            }
        }
        for(int t=0;t<nv;++t){
            if(!(vw[t]>0))throw std::runtime_error("Uncovered periodic video position");
            for(int64_t d=0;d<stride;++d)static_cast<float*>(vv.data())[t*stride+d]/=vw[t];
        }
        for(int t=0;t<na;++t){
            if(!(aw[t]>0))throw std::runtime_error("Uncovered periodic audio position");
            for(int c=0;c<2;++c)for(int d=0;d<32;++d)static_cast<float*>(av.data())[(c*na+t)*32+d]/=aw[t];
        }
        return AV{take(vv,rv,nv),take(av,ra,na,true)};
    };
    auto result=view(0);
    if(views==2&&clips>1){
        const int half=clips/2;auto other=view(half);
        for(int t=0;t<na;++t){
            const float w=second_view_weight(t,na,na-audio_ticks(half*17));
            for(int c=0;c<2;++c)for(int d=0;d<32;++d){
                const int i=(c*na+t)*32+d;auto* p=static_cast<float*>(result.second.data());
                p[i]+=(static_cast<const float*>(other.second.data())[i]-p[i])*w;
            }
        }
    }
    return result;
}
// Every window reads the same current global state: no in-place window Euler updates.
inline AV periodic_prediction(const Tensor& video,const Tensor& audio,const Tensor& swap,
                              float sigma,int tail,int pad,int max_clips,int views,const Predictor& predict) {
    const int nv=video.size(0),clips=nv/5,na=audio.size(1),pv=pad*5,pa=audio_ticks(pad*17);
    if(nv%5||clips<1||max_clips<1||pad<1||tail<0||(views!=1&&views!=2))throw std::invalid_argument("Periodic predictor geometry");
    auto view=[&](int rotation){
        const int rv=rotation*5,ra=audio_ticks(rotation*17);
        Tensor vv(video.shape(),DataType::FP32,Backend::CPU),av(audio.shape(),DataType::FP32,Backend::CPU);
        for(int c=0;c<clips;c+=max_clips){
            const int count=std::min(max_clips,clips-c),vc=count*5;
            const int a0=audio_ticks(c*17),ac=audio_ticks((c+count)*17)-a0;
            auto v=loop_input(video,swap,c*5-rv,vc,pv,sigma);
            auto a=take(audio,a0-pa-ra,ac+2*pa+tail,true);
            auto result=predict(v,a,rotation,c,count);
            auto vp=result.first.to_cpu(),ap=result.second.to_cpu();
            put(vv,vp,c*5,pv,vc);put(av,ap,a0,pa,ac,true);
        }
        return AV{take(vv,rv,nv),take(av,ra,na,true)};
    };
    auto output=view(0);
    if(views==2&&clips>1){
        const int half=clips/2;auto other=view(half);
        for(int c=0;c<2;++c)for(int t=0;t<na;++t){
            const float w=second_view_weight(t,na,na-audio_ticks(half*17));
            for(int d=0;d<32;++d){const int i=(c*na+t)*32+d;auto* a=static_cast<float*>(output.second.data());
                a[i]+=(static_cast<const float*>(other.second.data())[i]-a[i])*w;}
        }
    }
    return output;
}
// Correct duration without inserting silence: retain the periodic signal at both sample boundaries.
inline Tensor periodic_pcm(const Tensor& pcm,int first,int available,int samples) {
    Tensor out({2,samples},DataType::FP32,Backend::CPU);
    if(first<0||available<1||first+available>pcm.size(1)||samples<1)throw std::invalid_argument("Periodic PCM crop");
    for(int c=0;c<2;++c)for(int i=0;i<samples;++i){
        const double p=double(i)*available/samples;const int a=int(p);const float w=float(p-a);
        const auto* data=static_cast<const float*>(pcm.data())+c*pcm.size(1)+first;
        static_cast<float*>(out.data())[c*samples+i]=data[a]*(1-w)+data[(a+1)%available]*w;
    }
    return out;
}
}
