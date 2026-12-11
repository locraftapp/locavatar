#include "models/h3_edit.h"
#include <iostream>

void require(bool value){if(!value)throw std::runtime_error("Edit invariant failed");}
int main(){try{
    // Impulses straddling causal chunk boundaries must affect only their token.
    std::vector<uint8_t> mask(56*64*64);
    for(int f:{0,4,17,21,55})mask[(f*64+40)*64+40]=255;
    auto tokens=h3::edit::token_mask(mask,56,64,64);
    require(tokens.size()==17*4);
    for(int t=0;t<17;++t)for(int p=0;p<4;++p)
        require(tokens[t*4+p]==float(p==3&&(t==0||t==1||t==5||t==6||t==16)));
    std::vector<float> value(17*4*4*24,7.f),source(value.size(),-3.f);
    h3::edit::pin(value.data(),source.data(),tokens,17,4,4);
    for(int t=0;t<17;++t)for(int y=0;y<4;++y)for(int x=0;x<4;++x)for(int c=0;c<24;++c)
        require(value[((t*4+y)*4+x)*24+c]==(tokens[t*4+(y/2)*2+x/2]?7.f:-3.f));
    bool rejected=false;try{h3::edit::token_mask(mask,55,64,64);}catch(const std::invalid_argument&){rejected=true;}require(rejected);
    std::cout<<"Causal/token boundaries and exact outside-mask latent preservation passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
