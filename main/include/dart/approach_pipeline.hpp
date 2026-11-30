#pragma once
#include "dart/nv21_pipeline.hpp"

namespace dart {
// Keep undelivered classical observations independent of registration/model
// snapshots. Parent source metadata identifies the newly delivered raw point;
// final positions always retain their own position_source_* metadata.
class ApproachPixelDelivery {
    LatestFrameSlot<TargetEstimate> pending_;
    PixelMeasurementDelivery delivery_;
public:
    bool publish(const TargetEstimate &raw) {
        const auto &p=raw.pixel_measurement;
        if(!raw.classical_detection_ran || !p.valid || !p.new_measurement ||
           !p.tracker_confirmed || p.selected_count!=1)return false;
        return pending_.publish(std::make_shared<TargetEstimate>(raw));
    }
    bool transfer(TargetEstimate &output,uint64_t now) {
        auto raw=pending_.take();if(!raw)return false;
        auto forwarded=output;
        if(!delivery_.transfer(forwarded,*raw,now,true))return false;
        forwarded.source_metadata_valid=raw->source_metadata_valid;
        forwarded.source_sequence=raw->source_sequence;
        forwarded.source_pts_raw=raw->source_pts_raw;
        forwarded.source_received_us=raw->source_received_us;
        output=std::move(forwarded);return true;
    }
    void close(){pending_.close();}
    auto stats() const{return pending_.stats();}
};
// Two measurement producers, one source-time fusion owner. Capture and output
// clocks stay independent of either detector's completion rate.
class ApproachPipeline {
public:
    ApproachPipeline(const ApplicationConfig &, bool idle, bool stress,
                     PipelineInputSource, std::shared_ptr<TargetPoseValidator>);
    ~ApproachPipeline();
    void submit(std::shared_ptr<Nv21Frame>);
    void finish();
    bool failed() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
