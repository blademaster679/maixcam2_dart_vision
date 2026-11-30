#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace dart {
enum class CoastMethod { Hold, Linear, Damped };
enum class ContinuityState { Lost, Tracking, Coasting };
inline const char *continuity_state_name(ContinuityState s) {
    return s==ContinuityState::Tracking?"TRACKING":s==ContinuityState::Coasting?"COASTING":"LOST";
}
struct TrackContinuityConfig {
    bool enabled=false;
    CoastMethod method=CoastMethod::Damped;
    uint64_t fresh_us=35000,max_age_us=60000,model_max_age_us=100000;
    uint64_t velocity_window_us=60000,decay_us=20000,no_velocity_extra_us=10000;
    double max_extra_displacement_px=12,max_fit_rms_px=3;
    int width=1344,height=760;
};
// An already-published FILTERED STATE, never a raw image observation. The
// continuity layer does not update a Kalman filter, detector, ROI, or hit count.
struct ContinuityInput {
    uint64_t timestamp_us=0,generation=0,position_sequence=0,position_us=0,model_us=0;
    bool strict_valid=false,position_valid=false,model_confirmed=false;
    double x=0,y=0,size=0;
};
struct TrackContinuityEstimate {
    bool enabled=false,available=false,predicted=false,velocity_valid=false;
    ContinuityState state=ContinuityState::Lost;
    uint64_t timestamp_us=0,generation=0,track_id=0,source_sequence=0,source_us=0;
    uint64_t measurement_age_us=0,anchor_output_us=0,prediction_gap_us=0,expires_at_us=0;
    double x=0,y=0,vx=0,vy=0,fit_rms_px=0;
    const char *reason="disabled";
};
class TrackContinuity {
    struct Sample {uint64_t t=0;double x=0,y=0;};
    TrackContinuityConfig config_;
    ContinuityInput latest_,anchor_;
    std::array<Sample,6> samples_{};
    unsigned count_=0;
    uint64_t epoch_=0,last_seen_=0,sample_source_=0;
    bool live_=false,velocity_valid_=false;
    double vx_=0,vy_=0,rms_=0;
    bool in_image(double x,double y) const {
        return std::isfinite(x)&&std::isfinite(y)&&x>=0&&y>=0&&x<config_.width&&y<config_.height;
    }
    void clear() {live_=false;count_=0;sample_source_=0;velocity_valid_=false;vx_=vy_=rms_=0;}
    void fit(const ContinuityInput &p) {
        if(p.position_us<=sample_source_)return; // Held/predicted outputs are not new samples.
        sample_source_=p.position_us;
        unsigned begin=0;
        while(begin<count_ && p.timestamp_us-samples_[begin].t>config_.velocity_window_us)++begin;
        if(begin){for(unsigned i=begin;i<count_;++i)samples_[i-begin]=samples_[i];count_-=begin;}
        if(count_==samples_.size()){for(unsigned i=1;i<count_;++i)samples_[i-1]=samples_[i];--count_;}
        samples_[count_++]={p.timestamp_us,p.x,p.y};
        velocity_valid_=false;
        if(count_<3 || samples_[count_-1].t-samples_[0].t<10000)return;
        double mt=0,mx=0,my=0;
        for(unsigned i=0;i<count_;++i){mt+=(double(samples_[i].t)-double(p.timestamp_us))*1e-6;mx+=samples_[i].x;my+=samples_[i].y;}
        mt/=count_;mx/=count_;my/=count_;
        double tt=0,tx=0,ty=0;
        for(unsigned i=0;i<count_;++i){const double t=(double(samples_[i].t)-double(p.timestamp_us))*1e-6-mt;tt+=t*t;tx+=t*(samples_[i].x-mx);ty+=t*(samples_[i].y-my);}
        if(tt<=0)return;
        vx_=tx/tt;vy_=ty/tt;double residual=0;
        for(unsigned i=0;i<count_;++i){const double t=(double(samples_[i].t)-double(p.timestamp_us))*1e-6-mt;
            residual+=std::pow(samples_[i].x-mx-vx_*t,2)+std::pow(samples_[i].y-my-vy_*t,2);}
        rms_=std::sqrt(residual/count_);
        velocity_valid_=std::isfinite(vx_)&&std::isfinite(vy_)&&rms_<=config_.max_fit_rms_px;
    }
public:
    explicit TrackContinuity(TrackContinuityConfig config={}):config_(config) {
        if(!config_.fresh_us || config_.max_age_us<config_.fresh_us || config_.max_age_us>config_.model_max_age_us ||
           !config_.decay_us || !config_.velocity_window_us || !std::isfinite(config_.max_extra_displacement_px) ||
           config_.max_extra_displacement_px<=0 || !std::isfinite(config_.max_fit_rms_px) || config_.max_fit_rms_px<=0 ||
           config_.width<=0 || config_.height<=0)throw std::invalid_argument("invalid track continuity configuration");
    }
    void ingest(const ContinuityInput &p) {
        if(p.timestamp_us<=last_seen_)throw std::invalid_argument("continuity output time must increase");
        last_seen_=p.timestamp_us;
        if(!config_.enabled)return;
        if(live_ && (p.generation!=anchor_.generation || p.timestamp_us-anchor_.position_us>config_.max_age_us))clear();
        latest_=p;
        if(!p.generation || !p.position_valid || !p.model_confirmed || !p.position_us ||
           p.position_us>p.timestamp_us || !p.model_us || p.model_us>p.timestamp_us ||
           p.timestamp_us-p.model_us>config_.model_max_age_us || !in_image(p.x,p.y)) {clear();return;}
        if(!p.strict_valid || p.timestamp_us-p.position_us>config_.fresh_us)return;
        if(!p.position_sequence){clear();return;}
        if(live_ && p.position_us<anchor_.position_us){clear();return;}
        // A discontinuity is a new segment, not a line connecting two targets.
        if(live_) {
            const double dt=(p.timestamp_us-anchor_.timestamp_us)*1e-6;
            const double gate=std::clamp(std::max(p.size,anchor_.size)*.5,24.0,64.0);
            if(std::hypot(p.x-anchor_.x-(velocity_valid_?vx_*dt:0),p.y-anchor_.y-(velocity_valid_?vy_*dt:0))>gate)clear();
        }
        if(!live_){live_=true;++epoch_;}
        fit(p);anchor_=p;
    }
    TrackContinuityEstimate at(uint64_t now) const {
        TrackContinuityEstimate r;r.enabled=config_.enabled;r.timestamp_us=now;
        if(!config_.enabled)return r;
        r.reason="no_confirmed_anchor";
        if(!live_)return r;
        if(now<latest_.timestamp_us)throw std::invalid_argument("continuity query precedes output");
        r.generation=anchor_.generation;r.track_id=epoch_;r.source_sequence=anchor_.position_sequence;r.source_us=anchor_.position_us;
        r.measurement_age_us=now-anchor_.position_us;r.anchor_output_us=anchor_.timestamp_us;
        r.prediction_gap_us=now-anchor_.timestamp_us;r.expires_at_us=std::min(anchor_.position_us+config_.max_age_us,latest_.model_us+config_.model_max_age_us);
        r.velocity_valid=velocity_valid_;r.vx=velocity_valid_?vx_:0;r.vy=velocity_valid_?vy_:0;r.fit_rms_px=rms_;
        if(now>r.expires_at_us){r.reason="source_age_limit";return r;}
        if(latest_.strict_valid && now-latest_.position_us<=config_.fresh_us) {
            r.available=true;r.state=ContinuityState::Tracking;r.x=latest_.x;r.y=latest_.y;
            r.predicted=now>latest_.position_us;r.reason="strict_filtered_output";return r;
        }
        double travel=r.prediction_gap_us*1e-6;
        if(!velocity_valid_) {
            r.expires_at_us=std::min(r.expires_at_us,anchor_.position_us+config_.fresh_us+config_.no_velocity_extra_us);
            if(now>r.expires_at_us){r.reason="velocity_unreliable";return r;}
            travel=0;
        } else if(config_.method==CoastMethod::Hold)travel=0;
        else if(config_.method==CoastMethod::Damped) {
            const double tau=config_.decay_us*1e-6;travel=tau*(-std::expm1(-travel/tau));
        }
        const double dx=velocity_valid_?vx_*travel:0,dy=velocity_valid_?vy_*travel:0;
        if(std::hypot(dx,dy)>config_.max_extra_displacement_px){r.reason="displacement_limit";return r;}
        r.x=anchor_.x+dx;r.y=anchor_.y+dy;
        if(!in_image(r.x,r.y)){r.reason="outside_image";return r;}
        r.available=r.predicted=true;r.state=ContinuityState::Coasting;r.reason="bounded_prediction_not_detection";return r;
    }
};
} // namespace dart
