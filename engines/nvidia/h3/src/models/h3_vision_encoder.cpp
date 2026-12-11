#include "h3_vision_encoder.h"
#include "core/ops.h"
#include "cuda/h3_kernels.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>

namespace h3 {
H3VisionEncoder::H3VisionEncoder(const std::string& path) {
    if(!weights_.load(path)||weights_.tensor_shape("visual.patch_embed.proj.weight")!=std::vector<int64_t>{1152,3,2,16,16}||
       weights_.tensor_shape("visual.blocks.26.attn.qkv.weight")!=std::vector<int64_t>{3456,1152})
        throw std::runtime_error("Expected Qwen3-VL 32B vision tower");
}
Tensor H3VisionEncoder::project(const Tensor& x,const std::string& name) {
    auto weight=weights_.get_tensor(name+".weight");
    if(name=="visual.patch_embed.proj")weight=weight.reshape({1152,1536});
    return ops::linear(x,weight.to_cuda(),weights_.get_tensor_as_float(name+".bias").to_cuda());
}
Tensor H3VisionEncoder::norm(const Tensor& x,const std::string& name) {
    return ops::layer_norm(x,weights_.get_tensor_as_float(name+".weight").to_cuda(),weights_.get_tensor_as_float(name+".bias").to_cuda(),1e-6f);
}
Tensor H3VisionEncoder::merge(const Tensor& x,const std::string& name,bool deepstack) {
    auto merged=deepstack?norm(x.reshape({x.size(0)/4,4608}),name+".norm"):norm(x,name+".norm").reshape({x.size(0)/4,4608});
    return project(cuda::gelu(project(merged,name+".linear_fc1")),name+".linear_fc2");
}
H3VisionEncoder::Result H3VisionEncoder::encode(const Tensor& rgb,const Progress& progress) {
    const bool pair=rgb.ndim()==4;
    if(rgb.backend()!=Backend::CPU||rgb.dtype()!=DataType::FP32||(pair?(rgb.size(0)!=2||rgb.size(3)!=3||rgb.size(1)%32||rgb.size(2)%32):(rgb.ndim()!=3||rgb.size(2)!=3||rgb.size(0)%32||rgb.size(1)%32)))
        throw std::invalid_argument("Vision RGB dimensions must be divisible by 32");
    const int h=rgb.size(pair?1:0),w=rgb.size(pair?2:1),gh=h/16,gw=w/16,n=gh*gw;
    Tensor patches({n,1536},DataType::FP32,Backend::CPU),positions({n,2},DataType::FP32,Backend::CPU),pos_embed({n,1152},DataType::FP32,Backend::CPU);
    const auto table=weights_.get_tensor_as_float("visual.pos_embed.weight");
    const auto* pe=static_cast<const float*>(table.data());
    const auto* source=static_cast<const float*>(rgb.data());
    int row=0;
    for(int by=0;by<gh/2;++by)for(int bx=0;bx<gw/2;++bx)for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx,++row) {
        const int y=by*2+dy,x=bx*2+dx;
        static_cast<float*>(positions.data())[row*2]=y;static_cast<float*>(positions.data())[row*2+1]=x;
        int feature=0;
        for(int c=0;c<3;++c)for(int t=0;t<2;++t)for(int py=0;py<16;++py)for(int px=0;px<16;++px)
            static_cast<float*>(patches.data())[row*1536+feature++]=source[(((pair?t:0)*h+y*16+py)*w+x*16+px)*3+c]*2-1;
        const float fy=float(y)*47/(gh-1),fx=float(x)*47/(gw-1),ay=fy-int(fy),ax=fx-int(fx);
        const int y0=int(fy),y1=std::min(y0+1,47),x0=int(fx),x1=std::min(x0+1,47);
        const int ids[]={y0*48+x0,y0*48+x1,y1*48+x0,y1*48+x1};const float coeffs[]={(1-ay)*(1-ax),(1-ay)*ax,ay*(1-ax),ay*ax};
        for(int d=0;d<1152;++d){float value=0;for(int i=0;i<4;++i)value+=pe[ids[i]*1152+d]*coeffs[i];static_cast<float*>(pos_embed.data())[row*1152+d]=value;}
    }
    auto hidden=ops::add(project(patches.to_cuda(),"visual.patch_embed.proj"),pos_embed.to_cuda());
    positions=positions.to_cuda();
    Result result;result.grid_h=gh;result.grid_w=gw;
    for(int i=0;i<27;++i) {
        const auto prefix="visual.blocks."+std::to_string(i);
        auto qkv=project(norm(hidden,prefix+".norm1"),prefix+".attn.qkv");
        hidden=ops::add(hidden,project(cuda::vision_attention(qkv,positions),prefix+".attn.proj"));
        auto ff=cuda::gelu(project(norm(hidden,prefix+".norm2"),prefix+".mlp.linear_fc1"),true);
        hidden=ops::add(hidden,project(ff,prefix+".mlp.linear_fc2"));
        if(i==8||i==16||i==24)result.deepstack.push_back(merge(hidden,"visual.deepstack_merger_list."+std::to_string(result.deepstack.size()),true));
        if(progress)progress(i,hidden);
    }
    result.embeddings=merge(hidden,"visual.merger",false);
    return result;
}
}
