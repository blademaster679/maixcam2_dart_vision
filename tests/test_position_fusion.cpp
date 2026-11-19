#include "dart/position_fusion.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    dart::DetectorConfig config;config.confirm_hits=3;
    dart::PositionFusion chronological(config),delayed(config);
    // No traditional hit, size, bounding box, or label is needed for model acquisition.
    for(uint64_t i=1;i<=3;++i) {
        auto ts=1000000+i*10000;
        chronological.add_frame(i,ts,{},0);
        assert(chronological.add_model(i,ts,{float(100+i),200,true},.9f));
        assert(!chronological.add_model(i,ts,{float(100+i),200,true},.9f));
        delayed.add_frame(i,ts,{},0);
    }
    auto acquired=chronological.estimate(1030000);
    assert(acquired.valid && !acquired.predicted && acquired.apparent_size==0 && acquired.bbox_w==0);
    assert(!delayed.estimate(1030000).valid);
    for(uint64_t i=1;i<=3;++i)assert(delayed.add_model(i,1000000+i*10000,{float(100+i),200,true},.9f));
    auto replayed=delayed.estimate(1030000);
    assert(replayed.valid && std::abs(replayed.center_x-acquired.center_x)<1e-5);
    // Delayed arrival updates source time, not arrival time; newer real frames
    // are replayed, and missing frames remain predictions.
    delayed.add_frame(4,1040000,{},0);
    auto prediction=delayed.estimate(1040000);
    assert(prediction.predicted && prediction.measurement_age_us==10000);
    assert(delayed.measurement_time()==1030000 && delayed.measurement_sequence()==3);
    assert(!delayed.estimate(1140000).valid);
    // A traditional-only stream cannot create a model-confirmed track.
    dart::PositionFusion traditional(config);
    for(uint64_t i=1;i<10;++i)traditional.add_frame(i,2000000+i*5556,{100,200,true},12);
    assert(!traditional.estimate(2050004).valid && !traditional.initialized());
    // Bound memory, refuse expired/unknown source events, and clear on reset.
    for(uint64_t i=4;i<200;++i)chronological.add_frame(i,1000000+i*10000,{},0);
    assert(chronological.history_size()<=64);
    assert(!chronological.add_model(1,1010000,{101,200,true},.9f));
    chronological.reset();assert(!chronological.estimate(4000000).valid);
    // Same-source agreement blends actual centers; disagreement does not create
    // a midpoint between objects. First observations make the check independent
    // of temporal smoothing.
    dart::PositionFusion blend(config),disagree(config);
    blend.add_frame(1,5000000,{100,200,true},10);
    assert(blend.add_model(1,5000000,{102,202,true},.8f));
    auto b=blend.estimate(5000000);
    assert(std::abs(b.center_x-101)<1e-5 && std::abs(b.center_y-201)<1e-5);
    assert(blend.measurement_fused() && blend.measurement_from_model());
    disagree.add_frame(1,5000000,{100,200,true},10);
    assert(disagree.add_model(1,5000000,{150,250,true},.8f));
    auto d=disagree.estimate(5000000);
    assert(d.center_x==150 && d.center_y==250 && !disagree.measurement_fused());
    assert(d.apparent_size==0); // Unrelated traditional size cannot label this target.
    // Chronological versus delayed source replay remains equivalent across
    // pruning, intermittent models, missing frames, and a moving measurement.
    dart::PositionFusion ordered(config),lagged(config);
    for(uint64_t i=1;i<=180;++i) {
        const auto ts=6000000+i*5556;
        dart::Point2f t{float(300+i*.25),400.f,i%7!=0};
        ordered.add_frame(i,ts,t,8);lagged.add_frame(i,ts,t,8);
        if(i%3==1)assert(ordered.add_model(i,ts,{float(301+i*.25),401,true},.9f));
        if(i>2 && (i-2)%3==1)assert(lagged.add_model(i-2,6000000+(i-2)*5556,{float(301+(i-2)*.25),401,true},.9f));
        if(i%3==0) {
            const auto a=ordered.estimate(ts),b=lagged.estimate(ts);
            assert(std::abs(a.center_x-b.center_x)<1e-5 && std::abs(a.center_y-b.center_y)<1e-5);
            assert(a.valid==b.valid && a.measurement_age_us==b.measurement_age_us);
            assert(ordered.measurement_sequence()==lagged.measurement_sequence());
        }
    }
    std::cout<<"model-only acquisition, unknown size, delayed source replay, deduplication, expiry and bounded history passed\n";
}
