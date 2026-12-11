#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace h3::edit {
// Binary white=generate. Pool each causal 1+4+4+4+4 frame chunk and 32px
// spatial token. This is deliberately conservative at temporal/spatial borders.
inline std::vector<float> token_mask(const std::vector<uint8_t>& pixels, int frames, int height, int width) {
    if(frames<5||frames%17!=5||height<32||width<32||height%32||width%32||
       pixels.size()!=size_t(frames)*height*width)throw std::invalid_argument("Edit mask geometry mismatch");
    const int lt=(frames-5)/17*5+2,ph=height/32,pw=width/32;
    std::vector<float> result(size_t(lt)*ph*pw);
    for(int t=0;t<lt;++t){
        const int chunk=t/5,local=t%5;
        const int first=chunk*17+(local?1+(local-1)*4:0);
        const int end=std::min(frames,first+(local?4:1));
        for(int f=first;f<end;++f)for(int y=0;y<height;++y)for(int x=0;x<width;++x)
            if(pixels[(size_t(f)*height+y)*width+x])result[(size_t(t)*ph+y/32)*pw+x/32]=1.f;
    }
    return result;
}

inline void pin(float* value,const float* source,const std::vector<float>& mask,int lt,int height,int width) {
    if(mask.size()!=size_t(lt)*(height/2)*(width/2))throw std::invalid_argument("Edit token mask size mismatch");
    for(int t=0;t<lt;++t)for(int y=0;y<height;++y)for(int x=0;x<width;++x){
        if(mask[(size_t(t)*(height/2)+y/2)*(width/2)+x/2]!=0.f)continue;
        const size_t start=((size_t(t)*height+y)*width+x)*24;
        std::copy(source+start,source+start+24,value+start);
    }
}
}
