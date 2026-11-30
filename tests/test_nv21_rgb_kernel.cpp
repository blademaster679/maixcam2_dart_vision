#include "dart/nv21_rgb_kernel.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <time.h>

namespace {
void check(bool value,const char *message){if(!value)throw std::runtime_error(message);}
// An independent floor division reference also covers negative intermediate
// values; replacing signed shift with truncating division would be incorrect.
uint8_t channel(int value){
    const int shifted=value>=0?value/256:-((-value+255)/256);
    return static_cast<uint8_t>(std::max(0,std::min(255,shifted)));
}
void reference_pixel(int y,int v,int u,uint8_t *out){
    const int light=298*(y-16),red=v-128,blue=u-128;
    out[0]=channel(light+409*red+128);
    out[1]=channel(light-100*blue-208*red+128);
    out[2]=channel(light+516*blue+128);
}
void reference_region(const uint8_t *y,const uint8_t *vu,int ys,int vs,
    int x,int top,int w,int h,int step,uint8_t *out){
    for(int row=top;row<top+h;row+=step)for(int col=x;col<x+w;col+=step){
        const auto *pair=vu+(row/2)*vs+(col&~1);
        reference_pixel(y[row*ys+col],pair[0],pair[1],out);out+=3;
    }
}
// The exact pre-change scalar loop is the timing baseline. Keep the independent
// division reference above out of timing: its purpose is correctness only.
void original_region(const uint8_t *y,const uint8_t *vu,int ys,int vs,
    int x,int top,int w,int h,int step,uint8_t *out){
    for(int row=top;row<top+h;row+=step)for(int col=x;col<x+w;col+=step){
        const auto *pair=vu+(row/2)*vs+(col&~1);
        const int c=298*(y[row*ys+col]-16),v=pair[0]-128,u=pair[1]-128;
        *out++=static_cast<uint8_t>(std::clamp((c+409*v+128)>>8,0,255));
        *out++=static_cast<uint8_t>(std::clamp((c-100*u-208*v+128)>>8,0,255));
        *out++=static_cast<uint8_t>(std::clamp((c+516*u+128)>>8,0,255));
    }
}
uint32_t random_state=0x6e763231;
uint32_t random_value(){random_state^=random_state<<13;random_state^=random_state>>17;return random_state^=random_state<<5;}
void regions(){
    for(int trial=0;trial<1200;++trial){
        const int width=32+2*(random_value()%200),height=16+2*(random_value()%100);
        const int ys=width+random_value()%33,vs=width+random_value()%29;
        std::vector<uint8_t> y(ys*height),vu(vs*(height/2));
        for(auto &v:y)v=random_value();
        for(auto &v:vu)v=random_value();
        const int step=1+trial%4,x=random_value()%(width-step),top=random_value()%(height-step);
        const int w=step*(1+random_value()%((width-x)/step)),h=step*(1+random_value()%((height-top)/step));
        const std::size_t bytes=3*(w/step)*(h/step),guard=19;
        std::vector<uint8_t> actual(bytes+2*guard,0xa5),expected(bytes);
        reference_region(y.data(),vu.data(),ys,vs,x,top,w,h,step,expected.data());
        dart::detail::nv21_rgb_region_to_buffer(y.data(),vu.data(),ys,vs,x,top,w,h,step,actual.data()+guard);
        check(std::memcmp(actual.data()+guard,expected.data(),bytes)==0,"ROI/stride/step pixel mismatch");
        for(std::size_t i=0;i<guard;++i)check(actual[i]==0xa5 && actual[guard+bytes+i]==0xa5,"destination guard overwritten");
    }
}
void exhaustive(){
    std::array<uint8_t,256> y{},vu{};std::array<uint8_t,768> actual{},expected{};
    for(int i=0;i<256;++i)y[i]=i;
    for(int v=0;v<256;++v)for(int u=0;u<256;++u){
        for(int pair=0;pair<256;pair+=2){vu[pair]=v;vu[pair+1]=u;}
        dart::detail::nv21_rgb_row(y.data(),vu.data(),256,false,actual.data());
        for(int light=0;light<256;++light)reference_pixel(light,v,u,expected.data()+3*light);
        check(actual==expected,"exhaustive YUV pixel mismatch");
    }
}
uint64_t thread_ns(){timespec t{};check(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)==0,"thread clock failed");return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
volatile uint64_t checksum_sink=0;
void benchmark(bool optimized,int side,int pass){
    const int stride=1344,rows=760,x=133,top=151,iterations=160;
    // Both source planes and reusable output are anonymous, populated, and
    // touched before timing. No mmap/file decode/allocation is in the region.
    std::vector<uint8_t> y(stride*rows),vu(stride*(rows/2)),out(3*side*side);
    for(auto &v:y)v=random_value();
    for(auto &v:vu)v=random_value();
    auto run=[&]{if(optimized)dart::detail::nv21_rgb_region_to_buffer(y.data(),vu.data(),stride,stride,x,top,side,side,1,out.data());
        else original_region(y.data(),vu.data(),stride,stride,x,top,side,side,1,out.data());};
    for(int i=0;i<4;++i)run();
    rusage before{},after{};check(getrusage(RUSAGE_SELF,&before)==0,"rusage failed");
    const auto cpu=thread_ns();const auto start=std::chrono::steady_clock::now();
    for(int i=0;i<iterations;++i){run();checksum_sink+=out[(i*997)%out.size()];}
    const double wall_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    const double cpu_us=(thread_ns()-cpu)/1000.;check(getrusage(RUSAGE_SELF,&after)==0,"rusage failed");
    std::cout<<"{\"kind\":\"benchmark\",\"implementation\":\""<<(optimized?"candidate":"original_scalar")
        <<"\",\"side\":"<<side<<",\"odd_x\":true,\"pass\":"<<pass<<",\"iterations\":"<<iterations
        <<",\"wall_us_per_call\":"<<wall_us/iterations<<",\"thread_cpu_us_per_call\":"<<cpu_us/iterations
        <<",\"minor_faults\":"<<after.ru_minflt-before.ru_minflt<<",\"major_faults\":"<<after.ru_majflt-before.ru_majflt<<"}\n";
}
}
int main(int argc,char **argv){
    try{
        const bool bench=argc==2 && std::string(argv[1])=="--benchmark";
        regions();exhaustive();
        std::cout<<"{\"kind\":\"correctness\",\"yuv_combinations\":16777216,\"random_regions\":1200,\"neon\":"
#if defined(__aarch64__) && defined(__ARM_NEON)
            <<"true"
#else
            <<"false"
#endif
            <<",\"passed\":true}\n";
        if(bench)for(int side:{128,384})for(int pass=0;pass<4;++pass)benchmark(pass==0 || pass==3,side,pass);
        return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
