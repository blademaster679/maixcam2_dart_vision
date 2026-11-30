#pragma once
#include "dart/async_frame.hpp"
#include "dart/green_detector.hpp"
#include "dart/position_fusion.hpp"
#include <atomic>
#include <thread>
#include <fstream>

namespace dart {
struct Nv21View {
    const uint8_t *y=nullptr, *vu=nullptr;
    int width=0, height=0, y_stride=0, vu_stride=0;
    void validate() const;
};
// Lease owns DMA storage and mappings until the last reader finishes.
class Nv21Frame {
public:
    FrameMetadata metadata;
    virtual Nv21View map() = 0;
    virtual ~Nv21Frame() = default;
};
CandidateRoi source_roi(float x, float y, int size, int width, int height);
std::vector<Point2f> nv21_green_proposals(const Nv21View &view);
std::unique_ptr<maix::image::Image> nv21_rgb_region(const Nv21View &view,
                                                  const CandidateRoi &roi, int step=1);
void invalidate_uncalibrated(TargetEstimate &target);
TargetEstimate predict_full180_output(const TargetEstimate &source,
    detail::TemporalTracker tracker, const ApplicationConfig &config, uint64_t now,
    const PositionFusion *position=nullptr);
// Forward a new confirmed source point once. Predicted output ticks neither
// refresh its timestamp nor redeliver a consumed/duplicate source frame.
// No maximum age is imposed here: consumers must apply their own age gate.
// Reconstruct this state and its pipeline after a camera stream restart.
// Confirmation belongs to the classical observation. V1 may subsequently
// replace source.green with its independent model/fusion result.
class PixelMeasurementDelivery {
public:
    bool transfer(TargetEstimate &output, const TargetEstimate &source,
                  uint64_t now, bool new_snapshot);
private:
    bool delivered_ = false;
    uint64_t last_sequence_ = 0, last_timestamp_ = 0;
};
enum class PipelineInputSource { Vin, CachedVideo };
class ApproachPipeline;
class HighFpsPipeline {
public:
    explicit HighFpsPipeline(const ApplicationConfig &config, bool idle=false, bool stress=false,
                             PipelineInputSource source=PipelineInputSource::Vin,
                             std::shared_ptr<TargetPoseValidator> validator=nullptr);
    ~HighFpsPipeline();
    // Single producer only, as in the VIN entry. Multiple callers must
    // externally serialize the entire call, including publication. The stats
    // mutex alone does not order publication or provide multi-producer safety.
    void submit(std::shared_ptr<Nv21Frame> frame);
    void finish();
    bool failed() const;
private:
    std::unique_ptr<ApproachPipeline> approach_;
    struct Snapshot {
        TargetEstimate target;
        detail::TemporalTracker tracker;
        PositionFusion position;
        explicit Snapshot(const DetectorConfig &c):tracker(c),position(c){}
    };
    ApplicationConfig config_;
    bool idle_, stress_;
    PipelineInputSource input_source_;
    std::shared_ptr<TargetPoseValidator> validator_;
    LatestFrameSlot<Nv21Frame> frames_;
    LatestFrameSlot<Snapshot> estimates_;
    std::atomic<bool> stopped_{false}, failed_{false};
    struct MotionFrame { std::shared_ptr<maix::image::Image> image; uint64_t timestamp=0; };
    LatestFrameSlot<MotionFrame> motion_frames_;
    LatestFrameSlot<MotionPrior> motion_results_;
    std::thread vision_, control_, motion_;
    std::mutex stats_mutex_;
    SequenceStats sequence_;
    bool have_accepted_source_ = false;
    uint64_t last_accepted_source_sequence_ = 0, last_accepted_received_us_ = 0;
    uint64_t rejected_source_frames_ = 0;
    uint64_t first_received_=0, last_received_=0;
    uint64_t vision_count_=0, green_count_=0, output_count_=0;
    uint64_t model_submissions_=0, model_completions_=0, model_rejected_=0;
    std::atomic<uint64_t> scheduled_skipped_{0};
    bool finished_=false;
    void vision_loop();
    void control_loop();
    void motion_loop();
};
} // namespace dart
