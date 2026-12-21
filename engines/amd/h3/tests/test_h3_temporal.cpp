#include "models/h3_temporal.h"
#include <nlohmann/json.hpp>
#include <iostream>
using namespace h3;
nlohmann::json values(const Tensor& t){
    const auto* p=static_cast<const float*>(t.data());
    return {{"shape",t.shape()},{"values",std::vector<float>(p,p+t.numel())}};
}
int main(){
    Tensor v({15,2,2,24},DataType::FP32,Backend::CPU),a({2,85,32},DataType::FP32,Backend::CPU);
    Tensor swap(v.shape(),DataType::FP32,Backend::CPU);
    for(int64_t i=0;i<v.numel();++i){static_cast<float*>(v.data())[i]=std::sin(i*.013f);static_cast<float*>(swap.data())[i]=std::cos(i*.021f);}
    for(int64_t i=0;i<a.numel();++i)static_cast<float*>(a.data())[i]=std::sin(i*.017f);
    nlohmann::json j;
    j["video"]=values(v);j["audio"]=values(a);j["swap"]=values(swap);
    j["padded"]=values(temporal::loop_input(v,swap,-5,15,10,.73f));
    j["audio_padded"]=values(temporal::take(a,-56,200,true));
    auto short_v=temporal::take(v,0,5),short_swap=temporal::take(swap,0,5),short_a=temporal::take(a,0,28,true);
    j["short_padded"]=values(temporal::loop_input(short_v,short_swap,0,5,15,.73f));
    j["short_audio_padded"]=values(temporal::take(short_a,-227,482,true));
    j["video_rotated"]=values(temporal::take(v,-5,15));
    // Nonlinear mock predictor with local neighbour dependence: exposes rotation/crop/merge errors.
    auto predictor=[](const Tensor& v,const Tensor& a,int,int,int){
        auto filter=[](const Tensor& x,bool audio){
            auto prev=temporal::take(x,-1,x.size(audio?1:0),audio);
            Tensor out(x.shape(),DataType::FP32,Backend::CPU);
            const int n=x.size(audio?1:0);const int64_t stride=audio?32:x.numel()/n;
            for(int64_t i=0;i<x.numel();++i){float p=static_cast<const float*>(x.data())[i],q=static_cast<const float*>(prev.data())[i];
                // Deliberately view-dependent: a translation-invariant mock cannot detect a missing audio blend.
                const float position=float((i/stride)%n)*.01f;
                static_cast<float*>(out.data())[i]=p*p*.25f+q*.75f+position;}
            return out;
        };
        return temporal::AV{filter(v,false),filter(a,true)};
    };
    for(int views:{1,2})for(int limit:{2,3}){
        auto result=temporal::periodic_prediction(v,a,swap,.73f,8,1,limit,views,predictor);
        std::string key="prediction_"+std::to_string(views)+"_"+std::to_string(limit);
        j[key+"_video"]=values(result.first);j[key+"_audio"]=values(result.second);
    }
    for(int views:{1,2}){
        auto result=temporal::overlapping_prediction(v,a,swap,.73f,8,1,2,1,views,predictor);
        std::string key="overlap_"+std::to_string(views);
        j[key+"_video"]=values(result.first);j[key+"_audio"]=values(result.second);
    }
    // Production-size circular plans; every legal length and capacity/overlap.
    for(int clips=1;clips<=42;++clips)for(int cap:{1,2,7,19})for(int ov=0;ov<cap;++ov){
        nlohmann::json row={{"clips",clips},{"capacity",cap},{"overlap",ov}};
        for(auto w:temporal::ring_plan(clips,cap,ov))row["windows"].push_back({w.start,w.frames});
        j["ring_plans"].push_back(row);
    }
    std::vector<float> weights;for(int t=0;t<85;++t)weights.push_back(temporal::second_view_weight(t,85,57));j["weights"]=weights;
    Tensor pcm({2,5200},DataType::FP32,Backend::CPU);
    for(int64_t i=0;i<pcm.numel();++i)static_cast<float*>(pcm.data())[i]=std::sin(i*.037f);
    j["pcm"]=values(pcm);j["resampled"]=values(temporal::periodic_pcm(pcm,800,4000,3997));
    for(int f=5;f<=719;f+=17){
        auto windows=temporal::plan(f,124,22);nlohmann::json row={{"frames",f}};
        for(auto w:windows)row["windows"].push_back({w.start,w.frames});j["plans"].push_back(row);
    }
    for(int chunk:{124,158,226,362})for(int context=5;context<chunk;context+=17)for(int f=5;f<=719;f+=17){
        nlohmann::json row={{"frames",f},{"context",context},{"chunk",chunk}};
        for(auto w:temporal::plan(f,chunk,context))row["windows"].push_back({w.start,w.frames});
        j["context_plans"].push_back(row);
    }
    int rejected=0;for(auto bad:std::vector<std::vector<int>>{{56,56,56},{57,124,22},{56,123,22},{56,124,0}})
        try{temporal::plan(bad[0],bad[1],bad[2]);}catch(const std::invalid_argument&){++rejected;}
    j["rejected_invalid_plans"]=rejected;
    std::cout<<j.dump()<<'\n';
}
