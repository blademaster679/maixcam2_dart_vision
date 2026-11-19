#pragma once
#include "dart/center_kalman.hpp"
#include "dart/green_detector.hpp"
#include <deque>
#include <iterator>
#include <stdexcept>

namespace dart {
// Position-only, source-time fusion. Delayed model results replace the
// observation on their ORIGINAL frame, then replay a bounded history. A model
// center never supplies a fictitious lamp diameter or a current-frame hit.
class PositionFusion {
    struct State {
        CenterKalman filter;
        bool initialized=false, from_model=false, fused=false;
        int hits=0, misses=0;
        uint64_t measured=0, sequence=0, model_time=0, size_time=0;
        float size=0, confidence=0;
    };
    struct Frame {
        uint64_t sequence=0, time=0;
        Point2f traditional, model;
        float size=0, confidence=0;
        State after;
    };
    DetectorConfig config_;
    State base_, state_;
    std::deque<Frame> history_;
    static bool point_ok(const Point2f &p) {
        return p.valid && std::isfinite(p.x) && std::isfinite(p.y);
    }
    void step(State &s, const Frame &f) const {
        auto prediction=s.filter.predict_at(f.time);
        const bool model=point_ok(f.model);
        const bool identity=s.model_time && f.time>=s.model_time && f.time-s.model_time<=100000;
        const bool traditional=point_ok(f.traditional) && s.initialized && identity && prediction.valid &&
            std::hypot(f.traditional.x-prediction.x,f.traditional.y-prediction.y)<=std::max(24.f,2*s.size);
        if(!model && !traditional) { if(s.initialized)++s.misses; return; }
        Point2f p=model?f.model:f.traditional;
        // Blend only actual centers of the SAME source image and object.
        const bool fused=model && point_ok(f.traditional) &&
            std::hypot(f.model.x-f.traditional.x,f.model.y-f.traditional.y)<=4.f;
        if(fused){p.x=(f.model.x+f.traditional.x)*.5f;p.y=(f.model.y+f.traditional.y)*.5f;}
        if(s.initialized && (f.time-s.measured>100000 || (model && prediction.valid &&
           std::hypot(p.x-prediction.x,p.y-prediction.y)>std::max(40.f,4*s.size))))s=State{};
        if(!s.initialized && !model)return; // Traditional observations cannot invent identity.
        const bool size_measured=point_ok(f.traditional) && f.size>0 &&
            (!model || std::hypot(p.x-f.traditional.x,p.y-f.traditional.y)<=std::max(4.f,f.size*.5f));
        if(size_measured){s.size=f.size;s.size_time=f.time;}
        if(model)s.model_time=f.time;
        s.filter.update(true,p.x,p.y,s.size,f.time,1);
        s.initialized=true; ++s.hits; s.misses=0;
        s.measured=f.time;s.sequence=f.sequence;s.from_model=model;s.fused=fused;
        if(model)s.confidence=f.confidence;
    }
    void replay_from(std::deque<Frame>::iterator first) {
        state_=first==history_.begin()?base_:std::prev(first)->after;
        for(auto it=first;it!=history_.end();++it){step(state_,*it);it->after=state_;}
    }
public:
    explicit PositionFusion(const DetectorConfig &config=DetectorConfig()):config_(config){}
    void reset(){base_=State{};state_=State{};history_.clear();}
    void add_frame(uint64_t sequence,uint64_t time,Point2f traditional,float size) {
        if(!time || (!history_.empty() && time<=history_.back().time))
            throw std::invalid_argument("position history requires increasing source time");
        while(!history_.empty() && (history_.size()>=64 || time-history_.front().time>200000)) {
            base_=history_.front().after;history_.pop_front();
        }
        Frame f;f.sequence=sequence;f.time=time;f.traditional=traditional;f.size=size;
        // Only a delayed model arrival changes an already processed prefix.
        step(state_,f);f.after=state_;history_.push_back(f);
    }
    bool add_model(uint64_t sequence,uint64_t time,Point2f center,float confidence) {
        if(!point_ok(center))return false;
        for(auto it=history_.begin();it!=history_.end();++it)if(it->sequence==sequence && it->time==time) {
            auto &f=*it;
            if(f.model.valid)return false; // Never count the same model frame twice.
            f.model=center;f.confidence=confidence;replay_from(it);return true;
        }
        return false; // Expired or unknown source frame.
    }
    bool has_track(uint64_t now) const {
        return state_.initialized && now>=state_.measured && now-state_.measured<=100000 &&
            now>=state_.model_time && now-state_.model_time<=100000;
    }
    bool initialized() const {return state_.initialized;}
    uint64_t measurement_sequence() const {return state_.sequence;}
    uint64_t measurement_time() const {return state_.measured;}
    bool measurement_from_model() const {return state_.from_model;}
    bool measurement_fused() const {return state_.fused;}
    std::size_t history_size() const {return history_.size();}
    GreenLightDetection estimate(uint64_t now) const {
        GreenLightDetection g;g.timestamp_us=now;
        if(!state_.initialized || now<state_.measured)return g;
        const auto p=state_.filter.predict_at(now);
        g.center_x=p.x;g.center_y=p.y;
        g.measurement_age_us=now-state_.measured;g.missed_frames=state_.misses;
        g.predicted=now!=state_.measured;
        const bool confirmed=state_.hits>=config_.confirm_hits;
        g.state=confirmed?TrackState::Tracking:TrackState::Candidate;
        g.valid=p.valid && has_track(now) && confirmed && p.x>=0 && p.x<1344 && p.y>=0 && p.y<760;
        g.confidence=state_.confidence;
        if(state_.size_time && now>=state_.size_time && now-state_.size_time<=100000)
            g.apparent_size=state_.size;
        // A center model did not measure a bounding box. Leave it unknown.
        return g;
    }
};
} // namespace dart
