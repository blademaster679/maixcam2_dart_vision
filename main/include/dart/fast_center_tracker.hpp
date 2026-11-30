#pragma once
#include "dart/position_fusion.hpp"
#include "dart/async_frame.hpp"

namespace dart {
class FastFullVerificationSchedule {
    uint64_t generation_=0,last_full_source_=0,interval_us_=33334;
public:
    explicit FastFullVerificationSchedule(uint64_t interval_us=33334):interval_us_(interval_us) {
        if(!interval_us_)throw std::invalid_argument("full verification period must be positive");
    }
    bool due(uint64_t source_us,uint64_t generation) {
        if(generation!=generation_){generation_=generation;last_full_source_=0;}
        if(last_full_source_ && source_us<last_full_source_)throw std::invalid_argument("full verification source regressed");
        return !last_full_source_ || source_us-last_full_source_>=interval_us_;
    }
    void completed(uint64_t source_us,uint64_t generation) {
        (void)due(source_us,generation);last_full_source_=source_us;
    }
};
struct FastCenterSelection {
    bool eligible=false;
    CandidateRoi roi;
    float anchor_x=0,anchor_y=0,gate=0;
};
// An immutable SOURCE prefix is mandatory. This chooses an association crop;
// it does not supply a measurement or extend the model's original identity.
inline FastCenterSelection select_fast_center(const PositionFusion &prefix,
    uint64_t source_us,uint64_t now,uint64_t source_generation,uint64_t current_generation,
    bool full_verification_due) {
    FastCenterSelection result;
    if(full_verification_due || source_generation!=current_generation || now<source_us ||
       now-source_us>100000 || !prefix.has_track(now))return result;
    const auto predicted=prefix.estimate(source_us);
    if(!predicted.valid || predicted.missed_frames)return result;
    const float extent=std::max(predicted.apparent_size,prefix.last_reliable_size(source_us));
    result.gate=std::clamp(.5f*extent+6.f,8.f,24.f);
    const int side=static_cast<int>(std::lround(std::clamp(2.f*extent+2.f*result.gate,128.f,256.f)));
    // Keep the crop implementation identical to source_roi without requiring
    // the pipeline SDK translation unit in deterministic policy tests.
    const int x=static_cast<int>(std::clamp(std::floor(predicted.center_x-side/2),0.f,1344.f-side));
    const int y=static_cast<int>(std::clamp(std::floor(predicted.center_y-side/2),0.f,760.f-side));
    result.roi={x,y,side,side};result.anchor_x=predicted.center_x-x;result.anchor_y=predicted.center_y-y;
    result.eligible=true;return result;
}
}
