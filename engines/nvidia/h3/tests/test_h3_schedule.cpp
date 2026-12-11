#include "models/h3_schedule.h"
#include <iostream>
int main(){
    for(float shift:{3.f,12.f})for(const std::string kind:{"euler","picked50"}){
        const int steps=kind=="euler"?2:3;
        auto s=h3::noise_schedule(steps,shift,kind);
        if(s.size()!=size_t(steps+1)||s.front()!=1.f||s.back()!=0.f)return 1;
        for(size_t i=1;i<s.size();++i)if(s[i]>=s[i-1])return 2;
        // Selected 50-point source grid has unshifted values 33/49,16/49.
        if(kind=="picked50"){
            for(int j:{1,2}){
                const double b=(j==1?33.:16.)/49.;
                if(std::abs(s[j]-shift*b/(1+(shift-1)*b))>1e-7)return 3;
            }
        }
        std::cout<<kind<<' '<<shift;
        for(float v:s)std::cout<<' '<<v;
        std::cout<<'\n';
    }
    try{h3::noise_schedule(2,12,"picked50");return 4;}catch(const std::invalid_argument&){}
    try{h3::noise_schedule(3,12,"unknown");return 5;}catch(const std::invalid_argument&){}
    // Independently calculated piFlow oracle: raw max to max*.6/(n-1+.6).
    for (int n : {2,4}) for (float shift : {3.f,12.f}) {
        const double top = n == 2 ? .93 : .96;
        auto s = h3::piflow_schedule(n, shift, float(top));
        if (s.size() != size_t(n+1) || s.back() != 0.f) return 6;
        for (int i=0;i<n;++i) {
            const double t = top + (top*.6/(n-1+.6)-top)*i/(n-1);
            const double expected = shift*t/(1+(shift-1)*t);
            if (std::abs(s[i]-expected)>2e-7 || s[i]<=s[i+1]) return 7;
        }
    }
    for (float bad : {0.f,-1.f}) {
        try {h3::piflow_schedule(2,12,.93,bad);return 8;}catch(const std::invalid_argument&){}
    }
    return 0;
}
