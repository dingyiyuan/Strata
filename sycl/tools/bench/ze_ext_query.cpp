// ze_ext_query.cpp - does this driver expose the memory-compression extension? (no GPU work, no allocations)
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstring>
int main(){
    if(zeInit(0)!=ZE_RESULT_SUCCESS){ std::printf("zeInit failed\n"); return 1; }
    uint32_t nd=0; zeDriverGet(&nd,nullptr); ze_driver_handle_t d[4]; nd=4; zeDriverGet(&nd,d);
    for(uint32_t i=0;i<nd;++i){
        uint32_t ne=0; if(zeDriverGetExtensionProperties(d[i],&ne,nullptr)!=ZE_RESULT_SUCCESS) continue;
        ze_driver_extension_properties_t* e=new ze_driver_extension_properties_t[ne];
        zeDriverGetExtensionProperties(d[i],&ne,e);
        std::printf("driver %u: %u extensions\n",i,ne);
        for(uint32_t k=0;k<ne;++k) if(std::strstr(e[k].name,"compress")||std::strstr(e[k].name,"matrix")) std::printf("   %s (v%u)\n",e[k].name,e[k].version);
        delete[] e;
    }
    return 0;
}
