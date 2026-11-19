#pragma once
#include <array>
#include <cstring>
// Only planar, full-range BT.601 -> limited-range BT.601 NV21, with no resize.
// Derive byte mappings from the loaded libswscale, then exhaustively compare
// all 256^3 Y/U/V triples at the actual replay dimensions. Fail closed on any
// discrepancy; this is a replay conversion optimization, not a detector change.
class VerifiedRangeLut {
    std::array<uint8_t,256> y_,u_,v_;
    static SwsContext *context(int width,int height) {
        auto *s=sws_getContext(width,height,AV_PIX_FMT_YUVJ420P,width,height,AV_PIX_FMT_NV21,SWS_BILINEAR,nullptr,nullptr,nullptr);
        if(!s)throw std::runtime_error("range LUT context allocation failed");
        av_check(sws_setColorspaceDetails(s,sws_getCoefficients(SWS_CS_ITU601),1,
            sws_getCoefficients(SWS_CS_ITU601),0,0,1<<16,1<<16),"range LUT colorspace");
        return s;
    }
    static void reference(SwsContext *s,const uint8_t *const src[4],const int strides[4],uint8_t *dst,int w,int h) {
        uint8_t *out[4]={dst,dst+w*h,nullptr,nullptr};int lines[4]={w,w,0,0};
        if(sws_scale(s,src,strides,0,h,out,lines)!=h)throw std::runtime_error("range LUT reference failed");
    }
public:
    VerifiedRangeLut() {
        std::array<uint8_t,1536> src{},dst{};
        for(int i=0;i<1024;++i)src[i]=i%256;
        for(int i=0;i<256;++i)src[1024+i]=src[1280+i]=i;
        const uint8_t *planes[4]={src.data(),src.data()+1024,src.data()+1280,nullptr};int strides[4]={512,256,256,0};
        auto *s=context(512,2);reference(s,planes,strides,dst.data(),512,2);sws_freeContext(s);
        for(int i=0;i<256;++i){y_[i]=dst[i];v_[i]=dst[1024+2*i];u_[i]=dst[1025+2*i];}
        constexpr int w=1344,h=760,n=w*h,cells=n/4;
        std::vector<uint8_t> source(n*3/2),expected(source.size()),actual(source.size());
        const uint8_t *p[4]={source.data(),source.data()+n,source.data()+n+n/4,nullptr};int stride[4]={w,w/2,w/2,0};
        s=context(w,h);
        for(uint64_t base=0;base<(1u<<22);base+=cells){
            for(int i=0;i<cells;++i){
                const uint64_t id=(base+i)&((1u<<22)-1);const int x=2*(i%(w/2)),y=2*(i/(w/2));
                const int a=(id&63)*4;source[y*w+x]=a;source[y*w+x+1]=a+1;
                source[(y+1)*w+x]=a+2;source[(y+1)*w+x+1]=a+3;
                source[n+i]=(id>>6)&255;source[n+n/4+i]=(id>>14)&255;
            }
            reference(s,p,stride,expected.data(),w,h);apply(p,stride,actual.data(),w,h);
            if(expected!=actual){sws_freeContext(s);throw std::runtime_error("range LUT exhaustive comparison failed; use original converter");}
        }
        sws_freeContext(s);
    }
    void apply(const uint8_t *const src[4],const int stride[4],uint8_t *dst,int w,int h) const {
        for(int y=0;y<h;++y)for(int x=0;x<w;++x)dst[y*w+x]=y_[src[0][y*stride[0]+x]];
        for(int y=0;y<h/2;++y)for(int x=0;x<w/2;++x){
            dst[w*h+y*w+2*x]=v_[src[2][y*stride[2]+x]];
            dst[w*h+y*w+2*x+1]=u_[src[1][y*stride[1]+x]];
        }
    }
    void convert(const AVFrame &src,CachedFrame &dst) const {
        if((src.format!=AV_PIX_FMT_YUVJ420P && src.format!=AV_PIX_FMT_YUV420P) || src.color_range!=AVCOL_RANGE_JPEG ||
            (src.colorspace!=AVCOL_SPC_BT470BG && src.colorspace!=AVCOL_SPC_SMPTE170M))
            throw std::runtime_error("range LUT input contract changed");
        apply(src.data,src.linesize,dst.data.data(),src.width,src.height);
    }
};
