#pragma once
#include <algorithm>
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace dart::detail {
// Keep the deployed integer conversion exactly, including Y values below 16.
inline void nv21_rgb_pixel(int y,int v,int u,uint8_t *out) {
    const int c=298*(y-16);u-=128;v-=128;
    out[0]=static_cast<uint8_t>(std::clamp((c+409*v+128)>>8,0,255));
    out[1]=static_cast<uint8_t>(std::clamp((c-100*u-208*v+128)>>8,0,255));
    out[2]=static_cast<uint8_t>(std::clamp((c+516*u+128)>>8,0,255));
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline uint16x4_t nv21_rgb_narrow(int32x4_t value) {
    return vqmovun_s32(vshrq_n_s32(vaddq_s32(value,vdupq_n_s32(128)),8));
}
inline void nv21_rgb_eight(const uint8_t *y,const uint8_t *vu,uint8_t *out) {
    static constexpr uint8_t repeat_v[8]={0,0,2,2,4,4,6,6};
    static constexpr uint8_t repeat_u[8]={1,1,3,3,5,5,7,7};
    const uint8x8_t chroma=vld1_u8(vu);
    const int16x8_t yy=vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(y))),vdupq_n_s16(16));
    const int16x8_t vv=vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vtbl1_u8(chroma,vld1_u8(repeat_v)))),vdupq_n_s16(128));
    const int16x8_t uu=vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vtbl1_u8(chroma,vld1_u8(repeat_u)))),vdupq_n_s16(128));
    const int32x4_t lo=vmull_n_s16(vget_low_s16(yy),298),hi=vmull_n_s16(vget_high_s16(yy),298);
    uint8x8x3_t packed;
    packed.val[0]=vqmovn_u16(vcombine_u16(
        nv21_rgb_narrow(vmlal_n_s16(lo,vget_low_s16(vv),409)),
        nv21_rgb_narrow(vmlal_n_s16(hi,vget_high_s16(vv),409))));
    packed.val[1]=vqmovn_u16(vcombine_u16(
        nv21_rgb_narrow(vmlal_n_s16(vmlal_n_s16(lo,vget_low_s16(uu),-100),vget_low_s16(vv),-208)),
        nv21_rgb_narrow(vmlal_n_s16(vmlal_n_s16(hi,vget_high_s16(uu),-100),vget_high_s16(vv),-208))));
    packed.val[2]=vqmovn_u16(vcombine_u16(
        nv21_rgb_narrow(vmlal_n_s16(lo,vget_low_s16(uu),516)),
        nv21_rgb_narrow(vmlal_n_s16(hi,vget_high_s16(uu),516))));
    vst3_u8(out,packed);
}
#endif

// y points at the first requested pixel; vu points at its even chroma pair.
inline void nv21_rgb_row(const uint8_t *y,const uint8_t *vu,int width,bool odd_x,uint8_t *out) {
    if(odd_x && width) {
        nv21_rgb_pixel(*y,vu[0],vu[1],out);
        ++y;vu+=2;out+=3;--width;
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    for(;width>=8;width-=8,y+=8,vu+=8,out+=24)nv21_rgb_eight(y,vu,out);
#endif
    for(int x=0;x<width;++x)nv21_rgb_pixel(y[x],vu[x&~1],vu[(x&~1)+1],out+3*x);
}

// Layout/ROI validation belongs to the public conversion entry. The scalar
// step>1 path preserves the original sample coordinates and chroma lookup.
inline void nv21_rgb_region_to_buffer(const uint8_t *y,const uint8_t *vu,
    int y_stride,int vu_stride,int x,int top,int width,int height,int step,uint8_t *out) {
    if(step==1) {
        for(int row=top;row<top+height;++row) {
            nv21_rgb_row(y+row*y_stride+x,vu+(row/2)*vu_stride+(x&~1),width,x%2,out);
            out+=3*width;
        }
        return;
    }
    for(int row=top;row<top+height;row+=step)for(int col=x;col<x+width;col+=step) {
        const auto *pair=vu+(row/2)*vu_stride+(col&~1);
        nv21_rgb_pixel(y[row*y_stride+col],pair[0],pair[1],out);out+=3;
    }
}
} // namespace dart::detail
