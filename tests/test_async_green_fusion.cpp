#include "dart/async_green_fusion.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <future>
#include <iostream>

using namespace dart;
static FrameMetadata source(uint64_t seq,uint64_t time) {return {seq,seq*5556,time};}
static FusionModelEvent model(FrameMetadata src,uint64_t generation,bool valid=true,float x=100) {
    FusionModelEvent e;e.source=src;e.generation=generation;e.valid=valid;
    e.center={x,200,valid};e.confidence=.9f;e.inference_started_us=src.received_us+100;
    e.inference_completed_us=src.received_us+1000;return e;
}
static FusionTraditionalEvent traditional(FrameMetadata src,uint64_t generation,bool valid=true,float x=100,float size=10) {
    FusionTraditionalEvent e;e.source=src;e.generation=generation;e.center={x,200,valid};e.size=size;
    e.source_target.classical_detection_ran=true;return e;
}

int main() {
    // Registering a source is not a failed measurement. Delayed completion and
    // model+traditional from one image must not spend/count that image twice.
    DetectorConfig detector;detector.confirm_hits=3;
    PositionFusion chronological(detector),delayed(detector);
    for(uint64_t i=1;i<=3;++i) {
        const auto t=1000000+i*10000;
        chronological.add_frame(i,t,{100,200,true},10);
        assert(chronological.add_model(i,t,{102,200,true},.9f));
        delayed.register_frame(i,t);
        assert(delayed.add_model(i,t,{102,200,true},.9f));
        assert(delayed.estimate(t).missed_frames==0);
        if(i<3)assert(!delayed.estimate(t).valid);
    }
    assert(delayed.estimate(1030000).valid);
    for(uint64_t i=3;i>=1;--i) {
        assert(delayed.add_traditional(i,1000000+i*10000,{100,200,true},10));
        assert(!delayed.add_traditional(i,1000000+i*10000,{100,200,true},10));
    }
    const auto a=chronological.estimate(1030000),b=delayed.estimate(1030000);
    assert(std::abs(a.center_x-b.center_x)<1e-5 && a.valid==b.valid);
    assert(delayed.measurement_fused() && delayed.measurement_time()==1030000);
    delayed.register_frame(4,1040000);
    assert(delayed.estimate(1040000).missed_frames==0);
    assert(delayed.add_traditional(4,1040000,{},0));
    assert(delayed.estimate(1040000).missed_frames==1);
    assert(delayed.add_model(4,1040000,{103,200,true},.9f));
    assert(delayed.estimate(1040000).missed_frames==0);
    // The scheduling hint may retain a recent larger measured body, while the
    // actual current size and measurement timestamps remain source-bound.
    delayed.add_frame(5,1050000,{103,200,true},40);
    delayed.add_frame(6,1060000,{103,200,true},8);
    assert(delayed.estimate(1060000).apparent_size==8);
    assert(delayed.last_reliable_size(1060000)==40);

    DetectorConfig hint_config;hint_config.confirm_hits=1;
    PositionFusion size_hint(hint_config);
    size_hint.add_frame(1,1100000,{100,200,true},40);
    assert(size_hint.add_model(1,1100000,{100,200,true},.9f));
    for(uint64_t i=2;i<=7;++i) {
        const auto time=1100000+(i-1)*50000;
        size_hint.add_frame(i,time,{},0);
        assert(size_hint.add_model(i,time,{100,200,true},.9f));
    }
    assert(size_hint.estimate(1400000).valid && size_hint.estimate(1400000).apparent_size==0);
    assert(size_hint.last_reliable_size(1400000)==40);
    assert(size_hint.measurement_time()==1400000);
    assert(size_hint.last_reliable_size(1500001)==0);

    // Model and classical producers can run at different speeds. An earlier
    // classical record must use a retained SOURCE prefix, not estimate an old
    // frame from a filter that has already consumed future source images.
    DetectorConfig prefix_config;prefix_config.confirm_hits=1;
    PositionFusion source_prefix(prefix_config);
    source_prefix.register_frame(1,1600000);
    assert(source_prefix.add_model(1,1600000,{100,200,true},.9f));
    source_prefix.register_frame(2,1610000);
    source_prefix.register_frame(3,1620000);
    assert(source_prefix.add_model(3,1620000,{150,200,true},.9f));
    assert(source_prefix.measurement_time()==1620000);
    const auto past=source_prefix.source_snapshot(1610000);
    assert(past.source_snapshot_available(1610000) && past.measurement_time()==1600000);
    assert(past.model_source_time()==1600000 && past.model_source_sequence()==1);
    assert(past.estimate(1610000).center_x==100 && past.estimate(1610000).missed_frames==0);
    assert(source_prefix.measurement_time()==1620000); // Pure copy/query.
    assert(source_prefix.add_model(2,1610000,{101,200,true},.9f));
    const auto delayed_prefix=source_prefix.source_snapshot(1610000);
    assert(delayed_prefix.measurement_time()==1610000 && delayed_prefix.measurement_sequence()==2);
    assert(delayed_prefix.model_source_time()==1610000 && delayed_prefix.model_source_sequence()==2);
    assert(delayed_prefix.estimate(1610000).center_x<102);
    assert(source_prefix.measurement_time()==1620000);
    assert(!source_prefix.source_snapshot_available(1599999));
    const auto absent_prefix=source_prefix.source_snapshot(1599999);
    assert(!absent_prefix.initialized() && absent_prefix.history_size()==0);

    // A 180Hz stream of registrations alone never invents 180 misses or hits.
    auto pending_config=prefix_config;pending_config.confirm_hits=3;
    PositionFusion pending_stream(pending_config);
    pending_stream.add_frame(1,1700000,{},0);
    assert(pending_stream.add_model(1,1700000,{100,200,true},.9f));
    for(uint64_t i=2;i<=18;++i)pending_stream.register_frame(i,1700000+(i-1)*5556);
    assert(pending_stream.estimate(1794452).missed_frames==0);
    assert(!pending_stream.estimate(1794452).valid);
    const auto pending_prefix=pending_stream.source_snapshot(1705556);
    assert(pending_prefix.measurement_sequence()==1 && pending_prefix.estimate(1705556).missed_frames==0);
    assert(pending_stream.add_traditional(2,1705556,{},0));
    assert(pending_stream.estimate(1794452).missed_frames==1);
    for(uint64_t i=19;i<=60;++i)pending_stream.register_frame(i,1700000+(i-1)*5556);
    assert(!pending_stream.source_snapshot_available(1705556));
    assert(!pending_stream.source_snapshot(1705556).initialized());

    ApplicationConfig config;config.detector.confirm_hits=1;
    const auto s1=source(1,2000000);
    AsyncGreenFusionCore core(config);
    assert(core.register_frame(s1,2000000));
    auto positive=core.model(model(s1,1),2002000);
    assert(positive.accepted && positive.position_applied && positive.consumed_us==2002000);
    assert(core.generation()==2);
    auto first=core.snapshot(2003000);
    assert(first.target.valid && first.target.predicted && first.target.measurement_age_us==3000);
    assert(first.target.position_source_received_us==2000000 && first.target.model_source_received_us==2000000);
    assert(!first.target.safe_for_control && !first.target.angles_valid);
    // The exact acquisition image may finish its traditional branch after the
    // model changed generation. It keeps its original token and source time.
    assert(core.traditional(traditional(s1,1),2004000));
    assert(!core.traditional(traditional(s1,1),2004500));
    assert(core.snapshot(2004500).target.position_measurement_fused);
    auto over35=core.snapshot(2035001);
    assert(over35.target.green.valid && over35.target.model_confirmed && !over35.target.valid);
    assert(over35.target.position_source_received_us==2000000);

    const auto s2=source(2,2010000);
    assert(core.register_frame(s2,2011000));
    assert(core.snapshot(2011000).target.green.missed_frames==0);
    auto negative=core.model(model(s2,2,false),2012000);
    assert(negative.accepted && negative.identity_retained && !negative.position_applied);
    assert(core.snapshot(2013000).target.position_source_received_us==2000000);
    assert(core.snapshot(2013000).target.model_source_received_us==2000000);
    assert(!core.model(model(s2,2,false),2014000).accepted);
    assert(core.traditional(traditional(s2,2),2015000));
    assert(core.snapshot(2015000).target.position_source_received_us==2010000);

    // Model completion before a same-generation traditional result merges in
    // that original source slot; out-of-order traditional completion is causal.
    const auto s3=source(3,2020000),s4=source(4,2030000);
    assert(core.register_frame(s3,2020000));
    assert(core.register_frame(s4,2030000));
    assert(core.model(model(s3,2,true,102),2031000).position_applied);
    assert(core.traditional(traditional(s4,2,true,103),2032000));
    assert(core.traditional(traditional(s3,2,true,102),2033000));
    assert(core.snapshot(2033000).target.position_source_received_us==2030000);
    assert(core.snapshot(2033000).target.source_sequence==4);
    auto future=model(s4,2);future.inference_completed_us=2040001;
    assert(!core.model(future,2040000).accepted);
    assert(!core.register_frame(s3,2040000));
    assert(!core.model(model(source(99,2040000),2),2042000).accepted);
    // Actual consumption, not the old source-frame reference, expires a model.
    auto stale=core.model(model(s4,2),2130001);
    assert(!stale.accepted && stale.rejection_reason=="actual_consumption_age");
    const auto new_generation=core.generation();assert(new_generation>2);
    const auto s5=source(5,2140000);
    assert(core.register_frame(s5,2140000));
    assert(!core.model(model(s5,2),2142000).accepted);
    assert(core.model(model(s5,new_generation),2143000).position_applied);
    assert(core.snapshot(2143000).target.position_source_sequence==5);

    // The exception is not permission for another pending old-ROI job. The
    // anchor contributes once, and its ordinary geometry gates still apply.
    ApplicationConfig anchor_config;anchor_config.detector.confirm_hits=3;
    AsyncGreenFusionCore anchor(anchor_config);
    const auto a1=source(1,2200000),a2=source(2,2201000),a3=source(3,2210000);
    assert(anchor.register_frame(a1,2200000));assert(anchor.register_frame(a2,2201000));
    assert(anchor.model(model(a1,1),2202000).position_applied);
    assert(anchor.generation()==2);
    assert(!anchor.traditional(traditional(a2,1),2203000));
    auto wrong_time=a1;++wrong_time.received_us;
    assert(!anchor.traditional(traditional(wrong_time,1),2203500));
    assert(!anchor.traditional(traditional(a1,9),2203500));
    assert(anchor.traditional(traditional(a1,1,true,102,10),2204000));
    assert(anchor.snapshot(2204000).target.green.apparent_size==10);
    assert(anchor.snapshot(2204000).target.position_measurement_fused);
    assert(!anchor.snapshot(2204000).target.green.valid);
    assert(!anchor.model(model(a2,1),2205000).accepted);
    assert(anchor.register_frame(a3,2210000));
    assert(anchor.model(model(a3,2,true,102),2212000).position_applied);
    assert(anchor.traditional(traditional(a3,2,true,102),2213000));
    assert(!anchor.snapshot(2213000).target.green.valid); // Only two source images.

    AsyncGreenFusionCore outlier(anchor_config);
    assert(outlier.register_frame(a1,2200000));assert(outlier.model(model(a1,1),2202000).position_applied);
    assert(outlier.traditional(traditional(a1,1,true,500,100),2203000));
    const auto isolated=outlier.snapshot(2203000);
    assert(isolated.target.green.center_x==100 && isolated.target.green.apparent_size==0);
    assert(!isolated.target.position_measurement_fused && !isolated.target.green.valid);
    assert(outlier.register_frame(a2,2204000));
    assert(outlier.model(model(a2,2,true,500),2205000).position_applied);
    assert(outlier.generation()==3);
    assert(!outlier.traditional(traditional(a1,1),2206000));
    assert(outlier.traditional(traditional(a2,2,true,502,10),2207000));
    assert(!outlier.snapshot(2207000).target.green.valid);

    // Earlier traditional completion can change the replayed origin at a later
    // already-applied model. That also invalidates old pending generations.
    AsyncGreenFusionCore prefix(anchor_config);
    const auto p1=source(1,2300000),p2=source(2,2310000),p3=source(3,2320000);
    assert(prefix.register_frame(p1,2300000));assert(prefix.model(model(p1,1),2302000).position_applied);
    assert(prefix.register_frame(p2,2310000));assert(prefix.register_frame(p3,2320000));
    assert(prefix.model(model(p3,2),2322000).position_applied);
    assert(prefix.generation()==2);
    assert(prefix.traditional(traditional(p2,2,true,123,10),2323000));
    assert(prefix.snapshot(2323000).position.identity_origin_sequence()==3 && prefix.generation()==3);
    assert(!prefix.traditional(traditional(p1,1),2324000));
    assert(prefix.traditional(traditional(p3,2),2325000));
    assert(!prefix.snapshot(2325000).target.green.valid);

    // Filter parameters survive a source-time reset and delayed replay.
    config.detector.center_filter.process_acceleration=1000000;
    PositionFusion configured(config.detector),explicit_config(config.detector,config.detector.center_filter);
    for(uint64_t i=1;i<=8;++i) {
        auto t=3000000+i*10000;const Point2f p{float(100+i*i),200,true};
        configured.add_frame(i,t,p,6);explicit_config.add_frame(i,t,p,6);
        assert(configured.add_model(i,t,p,.9f));assert(explicit_config.add_model(i,t,p,.9f));
    }
    assert(std::abs(configured.estimate(3085000).center_x-explicit_config.estimate(3085000).center_x)<1e-6);
    configured.reset();explicit_config.reset();
    for(uint64_t i=1;i<=4;++i) {
        auto t=4000000+i*10000;Point2f p{float(200+i*i),200,true};
        configured.add_frame(i,t,p,6);explicit_config.add_frame(i,t,p,6);
        assert(configured.add_model(i,t,p,.9f));assert(explicit_config.add_model(i,t,p,.9f));
    }
    assert(std::abs(configured.estimate(4045000).center_x-explicit_config.estimate(4045000).center_x)<1e-6);

    // The real wrapper has one state owner. Barriers drain only queued events,
    // do not wait for any inference, and shutdown drains already accepted work.
    std::atomic<uint64_t> clock{5000000};std::atomic<unsigned> observed{0};
    AsyncGreenFusion async(config,[&]{return clock.load();},[&](const FusionModelEvent &e){assert(e.consumed_us>=e.source.received_us);++observed;});
    auto q1=source(1,5000000);assert(async.register_frame(q1));assert(async.synchronize());
    clock=5002000;assert(async.submit_model(model(q1,1)));assert(async.synchronize());
    assert(observed==1 && async.latest()->generation==2);
    auto q2=source(2,5010000);clock=5011000;
    assert(async.register_frame(q2));assert(async.submit_traditional(traditional(q2,2)));assert(async.flush());
    assert(async.latest()->target.position_source_sequence==2);
    auto q3=source(3,5020000);clock=5021000;
    assert(async.register_frame(q3));assert(async.submit_traditional(traditional(q3,2)));async.finish();
    assert(!async.failed() && async.latest()->target.source_sequence==3);
    assert(!async.register_frame(source(4,5030000)));

    // Queue overload is a visible failure; it must never silently erase an
    // already-completed positive or negative measurement.
    std::promise<void> entered,release;auto released=release.get_future().share();
    std::atomic<uint64_t> overload_clock{6000000};
    AsyncGreenFusion bounded(config,[&]{return overload_clock.load();},[&](const FusionModelEvent &){entered.set_value();released.wait();},1);
    auto r1=source(1,6000000);assert(bounded.register_frame(r1));assert(bounded.flush());
    overload_clock=6002000;assert(bounded.submit_model(model(r1,1)));entered.get_future().wait();
    overload_clock=6010000;assert(bounded.register_frame(source(2,6010000)));
    assert(!bounded.register_frame(source(3,6010001)));assert(bounded.failed());
    release.set_value();bounded.finish();assert(!bounded.flush());
    std::cout<<"async single-owner fusion, source-time replay, pending registration, generation, actual TTL, barriers and bounded shutdown passed\n";
}
