#include "dart/track_continuity.hpp"
#include <cassert>
#include <iostream>
using namespace dart;
static ContinuityInput point(uint64_t t,double x,double y,uint64_t generation=7) {
    return {t,generation,t/1000,t-10000,t-10000,true,true,true,x,y,10};
}
static void seed(TrackContinuity &tracker) {
    // Independent known trajectory: x=100+100*t, y=200-50*t (t in seconds).
    for(uint64_t t=100000;t<=140000;t+=10000)
        tracker.ingest(point(t,100+(t-100000)*.0001,200-(t-100000)*.00005));
}
int main() {
    TrackContinuityConfig c;c.enabled=true;
    {
        TrackContinuity disabled;disabled.ingest(point(100000,100,100));assert(!disabled.at(100000).enabled);
        TrackContinuity tracker(c);seed(tracker);const auto id=tracker.at(140000).track_id;
        auto absent=point(170000,107,196.5);absent.strict_valid=false;absent.position_us=130000;absent.position_sequence=140;
        tracker.ingest(absent);
        auto r=tracker.at(175000);
        assert(r.available && r.state==ContinuityState::Coasting && r.predicted);
        assert(r.track_id==id && r.source_us==130000 && r.measurement_age_us==45000);
        assert(r.expires_at_us==190000 && r.prediction_gap_us==35000);
        assert(r.velocity_valid && std::abs(r.vx-100)<1e-9 && std::abs(r.vy+50)<1e-9);
        // A bounded prediction remains close to this independently defined motion.
        assert(std::hypot(r.x-107.5,r.y-196.25)<2.1);
        assert(!absent.strict_valid); // Prediction never changes the detector's result.
        assert(tracker.at(190000).available);assert(!tracker.at(190001).available);
        auto found=point(195000,109.5,195.25);tracker.ingest(found);
        assert(tracker.at(195000).track_id!=id); // Expired coast cannot join a new segment.
    }
    {
        TrackContinuity tracker(c);seed(tracker);
        auto held=point(160000,106,197);held.position_us=130000;held.position_sequence=140;
        tracker.ingest(held);assert(tracker.at(160000).state==ContinuityState::Tracking);
        held.timestamp_us=170000;held.strict_valid=false;tracker.ingest(held);
        assert(tracker.at(170000).source_us==130000);assert(!tracker.at(190001).available);
        // Same real source and repeated predicted outputs cannot extend expiry.
    }
    {
        TrackContinuity tracker(c);seed(tracker);
        auto p=point(150000,105,197.5,8);p.strict_valid=false;tracker.ingest(p);
        assert(!tracker.at(150000).available); // No coast across identity generations.
        p.timestamp_us=160000;p.strict_valid=true;p.position_us=150000;p.position_sequence=160;tracker.ingest(p);
        assert(tracker.at(160000).available);
        p.timestamp_us=170000;p.strict_valid=false;p.model_confirmed=false;tracker.ingest(p);
        assert(!tracker.at(170000).available);
    }
    {
        TrackContinuity tracker(c);tracker.ingest(point(100000,100,100));
        auto p=point(130000,100,100);p.strict_valid=false;p.position_us=90000;p.position_sequence=100;tracker.ingest(p);
        assert(tracker.at(135000).available && !tracker.at(135000).velocity_valid);assert(!tracker.at(135001).available);
        // Without a reliable velocity, hold for at most10ms beyond strict freshness.
        TrackContinuity no_anchor(c);no_anchor.ingest(p);assert(!no_anchor.at(130000).available);
    }
    {
        TrackContinuity tracker(c);seed(tracker);auto id=tracker.at(140000).track_id;
        tracker.ingest(point(150000,700,500));auto r=tracker.at(150000);
        assert(r.available && r.track_id!=id); // A wrong/new target must not create a connecting trail.
    }
    {
        TrackContinuity tracker(c);
        for(uint64_t t=100000;t<=140000;t+=10000)tracker.ingest(point(t,100+(t-100000)*.002,200));
        auto p=point(170000,240,200);p.strict_valid=false;p.position_us=130000;p.position_sequence=140;tracker.ingest(p);
        assert(!tracker.at(175000).available); // Do not extrapolate high-speed motion without a bound.
    }
    {
        TrackContinuityConfig linear=c;linear.method=CoastMethod::Linear;
        TrackContinuity tracker(linear);
        for(uint64_t t=100000;t<=140000;t+=10000)tracker.ingest(point(t,1330+(t-100000)*.00025,200));
        auto p=point(170000,1343,200);p.strict_valid=false;p.position_us=130000;p.position_sequence=140;tracker.ingest(p);
        assert(!tracker.at(175000).available); // A prediction exiting the image is lost.
    }
    {
        bool rejected=false;try{auto bad=c;bad.max_age_us=350001;TrackContinuity t(bad);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
        TrackContinuity tracker(c);seed(tracker);rejected=false;
        try{tracker.ingest(point(140000,104,198));}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
        auto future=point(150000,105,197);future.position_us=150001;tracker.ingest(future);assert(!tracker.at(150000).available);
    }
    std::cout<<"track continuity: bounded causal prediction and identity/measurement invariants passed\n";
}
