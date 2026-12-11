#include "h3_audio_vae.h"
#include "cuda/h3_conv.h"
#include "core/ops.h"
#include "cuda/h3_kernels.h"
#include "cuda/kernels.h"
#include <cstring>
#include <stdexcept>

namespace h3 {
H3AudioVAE::H3AudioVAE(const std::string& path) {
    if(!weights_.load(path)||weights_.tensor_shape("dec_in_proj.weight")!=std::vector<int64_t>{2048,32,1}||
       weights_.tensor_shape("decoder.conv_post.weight")!=std::vector<int64_t>{1,8,7})
        throw std::runtime_error("Expected MiniMax H3 FP32 Audio VAE");
}
Tensor H3AudioVAE::get(const std::string& name){
    auto it = cuda_cache_.find(name);
    if (it != cuda_cache_.end()) return it->second;
    Tensor t = weights_.get_tensor_as_float(name).to_cuda();
    cuda_cache_.emplace(name, t);
    return t;
}
Tensor H3AudioVAE::conv(const Tensor& x,const std::string& name,int stride,int padding,int dilation,bool transpose) {
    Tensor bias;if(weights_.has_tensor(name+".bias"))bias=get(name+".bias");
    return cuda::conv1d(x,get(name+".weight"),bias,stride,padding,dilation,transpose);
}
Tensor H3AudioVAE::activation(const Tensor& x,const std::string& name) {
    return cuda::alias_free_snake(x,get(name+".act.alpha"),get(name+".act.beta"),
        get(name+".upsample.filter"),get(name+".downsample.lowpass.filter"));
}
Tensor H3AudioVAE::decode(const Tensor& latents,const Progress& progress) {
    if(latents.backend()!=Backend::CPU||latents.dtype()!=DataType::FP32||latents.ndim()!=3||latents.size(0)!=2||latents.size(2)!=32)
        throw std::invalid_argument("Audio VAE expects CPU [2,T,32]");
    const int t=latents.size(1);
    Tensor input({2,32,t},DataType::FP32,Backend::CPU);
    auto mean=weights_.get_tensor_as_float("latents_mean"),std=weights_.get_tensor_as_float("latents_std");
    for(int s=0;s<2;++s)for(int c=0;c<32;++c)for(int i=0;i<t;++i)
        static_cast<float*>(input.data())[(s*32+c)*t+i]=static_cast<const float*>(latents.data())[(s*t+i)*32+c]*static_cast<const float*>(std.data())[c]+static_cast<const float*>(mean.data())[c];
    auto hidden=conv(input.to_cuda(),"dec_in_proj");
    hidden=conv(hidden,"decoder.conv_pre",1,3);
    if(progress)progress(-1,hidden);
    const int rates[]={5,5,2,2,2,2,2},kernels[]={9,9,4,4,4,4,4},reskernels[]={3,7,11},dilations[]={1,3,5};
    for(int stage=0;stage<7;++stage) {
        hidden=conv(hidden,"decoder.ups."+std::to_string(stage)+".0",rates[stage],(kernels[stage]-rates[stage])/2,1,true);
        Tensor sum;
        for(int branch=0;branch<3;++branch) {
            auto x=hidden;
            const auto prefix="decoder.resblocks."+std::to_string(stage*3+branch);
            for(int j=0;j<3;++j) {
                auto y=activation(x,prefix+".activations."+std::to_string(j*2));
                y=conv(y,prefix+".convs1."+std::to_string(j),1,(reskernels[branch]*dilations[j]-dilations[j])/2,dilations[j]);
                y=activation(y,prefix+".activations."+std::to_string(j*2+1));
                y=conv(y,prefix+".convs2."+std::to_string(j),1,reskernels[branch]/2);
                x=ops::add(x,y);
            }
            sum=sum.data()?ops::add(sum,x):x;
        }
        hidden=cuda::scale_values(sum,1.f/3);
        if(progress)progress(stage,hidden);
    }
    hidden=conv(activation(hidden,"decoder.activation_post"),"decoder.conv_post",1,3);
    hidden=cuda::scale_values(hidden,1,true);
    if(hidden.size(2)!=t*800)throw std::runtime_error("Audio VAE sample count mismatch");
    return hidden.to_cpu().reshape({2,t*800});
}
Tensor H3AudioVAE::encode(const Tensor& pcm,const Progress& progress) {
    struct MathGuard{std::string mode;MathGuard():mode(cuda::linear_math_mode()){cuda::set_linear_math_mode("fp32");}~MathGuard(){cuda::set_linear_math_mode(mode.c_str());}} math_guard;
    if(pcm.backend()!=Backend::CPU||pcm.dtype()!=DataType::FP32||pcm.ndim()!=2||pcm.size(0)!=2||pcm.size(1)<1)
        throw std::invalid_argument("Audio encoder expects CPU [2,L] PCM at 32000 Hz");
    const int length=pcm.size(1),padded=(length+799)/800*800;
    auto input=zeros({2,1,padded},DataType::FP32,Backend::CPU);
    for(int s=0;s<2;++s)std::memcpy(static_cast<float*>(input.data())+s*padded,static_cast<const float*>(pcm.data())+s*length,length*sizeof(float));
    auto hidden=conv(input.to_cuda(),"encoder.block.0",1,3);
    const int rates[]={2,4,4,5,5},dilations[]={1,3,9};
    auto snake=[&](const Tensor& x,const std::string& name){return cuda::snake1d(x,get(name+".alpha"));};
    for(int stage=0;stage<5;++stage) {
        const auto prefix="encoder.block."+std::to_string(stage+1)+".block";
        for(int j=0;j<3;++j){auto name=prefix+"."+std::to_string(j)+".block";
            auto y=conv(snake(hidden,name+".0"),name+".1",1,3*dilations[j],dilations[j]);
            y=conv(snake(y,name+".2"),name+".3");hidden=ops::add(hidden,y);}
        hidden=conv(snake(hidden,prefix+".3"),prefix+".4",rates[stage],(rates[stage]+1)/2);
        if(progress)progress(stage,hidden);
    }
    hidden=conv(snake(hidden,"encoder.block.6"),"encoder.block.7",1,1);
    if(progress)progress(5,hidden);
    // The small posterior head remains F32, including its phase-sensitive inputs.
    auto cpu=hidden.to_cpu();const int t=hidden.size(2);
    Tensor rows({2*t,2048},DataType::FP32,Backend::CPU);
    for(int s=0;s<2;++s)for(int i=0;i<t;++i)for(int c=0;c<2048;++c)
        static_cast<float*>(rows.data())[(s*t+i)*2048+c]=static_cast<const float*>(cpu.data())[(s*2048+c)*t+i];
    rows=rows.to_cuda();hidden=Tensor();cpu=Tensor();
    auto norm=[&](const Tensor& x,const std::string& name){return ops::layer_norm(x,get(name+".weight"),get(name+".bias"),1e-5f);};
    auto linear=[&](const Tensor& x,const std::string& name){Tensor bias;if(weights_.has_tensor(name+".bias"))bias=get(name+".bias");return ops::linear(x,get(name+".weight"),bias);};
    auto qkv=linear(norm(rows,"pre_block.norm1"),"pre_block.attn.qkv");
    Tensor qkv_bias({6144},DataType::FP32,Backend::CPU);
    for(int part=0;part<3;++part){auto b=weights_.get_tensor_as_float(std::string("pre_block.attn.")+(part==0?"q_bias":part==1?"zero_k_bias":"v_bias"));std::memcpy(static_cast<float*>(qkv_bias.data())+part*2048,b.data(),2048*sizeof(float));}
    qkv=cuda::channel_affine(qkv,ones({6144},DataType::FP32,Backend::CUDA),qkv_bias.to_cuda());
    auto attention=linear(cuda::audio_posterior_attention(qkv.reshape({2,t,6144})),"pre_block.attn.proj");
    if(progress)progress(6,attention);
    auto z=ops::add(linear(norm(rows,"pre_block.norm3"),"pre_block.proj"),attention);
    if(progress)progress(7,z);
    auto m=norm(norm(z,"pre_block.norm2"),"pre_block.mlp.norm");
    auto product=ops::mul(cuda::gelu(linear(m,"pre_block.mlp.w0"),true),linear(m,"pre_block.mlp.w1"));
    z=ops::add(z,linear(product,"pre_block.mlp.w2")).to_cpu();
    if(progress)progress(8,z);
    Tensor ncl({2,32,t},DataType::FP32,Backend::CPU);
    for(int s=0;s<2;++s)for(int c=0;c<32;++c)for(int i=0;i<t;++i)
        static_cast<float*>(ncl.data())[(s*32+c)*t+i]=static_cast<const float*>(z.data())[(s*t+i)*32+c];
    auto posterior=conv(ncl.to_cuda(),"mean_proj").to_cpu();
    auto mean=weights_.get_tensor_as_float("latents_mean"),std=weights_.get_tensor_as_float("latents_std");
    Tensor out({2,t,32},DataType::FP32,Backend::CPU);
    for(int s=0;s<2;++s)for(int i=0;i<t;++i)for(int c=0;c<32;++c)
        static_cast<float*>(out.data())[(s*t+i)*32+c]=(static_cast<const float*>(posterior.data())[(s*32+c)*t+i]-static_cast<const float*>(mean.data())[c])/static_cast<const float*>(std.data())[c];
    return out;
}
}
