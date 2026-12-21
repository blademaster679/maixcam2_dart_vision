#pragma once
#include "dart/nv21_pipeline.hpp"
#include "dart/roi_scheduler.hpp"
#include "dart/latest_worker.hpp"
#include <functional>
#include <optional>
#include <ostream>

namespace dart {
enum class ModelExecution { Asynchronous, SynchronousReference };

struct NativeModelEvent {
    FrameMetadata source;
    uint64_t generation = 0;
    CandidateRoi roi;
    PoseValidation measurement; // Point 0 is in source pixels, at source.received_us.
    bool position_consistent = false;
    bool accepted = false;
    bool position_applied = false;
    bool identity_retained = false; // Does not refresh the previous identity's timestamp.
    float elapsed_ms = 0;
};

struct HighFpsGreenFrame {
    TargetEstimate target;
    GreenLightDetection tracking_prediction;
    Point2f traditional_measurement;
    float traditional_size = 0;
    CandidateRoi roi;
    bool search_ran = false;
    bool model_submitted = false;
    bool model_crop_reused = false;
    float search_ms = 0, convert_ms = 0, detection_ms = 0;
    uint64_t generation = 0;
    bool candidate_diagnostics_sampled = false;
    GreenDetectorDiagnostics detector_diagnostics;
    std::vector<GreenLightCandidateDebug> candidate_diagnostics;
    std::vector<NativeModelEvent> model_results;
};
void write_native_model_event_json(std::ostream &, const NativeModelEvent &);
void write_highfps_green_frame_json(std::ostream &, const HighFpsGreenFrame &);

// Shared by VIN scheduling and camera-free replay. Each call consumes its actual
// source frame; no implicit 180->60 decimation. Async jobs own an RGB crop, never
// a borrowed DMA lease. Offline reference waits for inference and is NOT a
// realtime throughput measurement.
class HighFpsGreen {
public:
    HighFpsGreen(const ApplicationConfig &config,
                std::shared_ptr<TargetPoseValidator> validator = nullptr,
                ModelExecution execution = ModelExecution::Asynchronous);
    HighFpsGreenFrame process(const Nv21View &view, const FrameMetadata &source,
                             const MotionPrior *motion = nullptr);
    detail::TemporalTracker tracker_snapshot() const { return detector_.tracker_snapshot(); }
    PositionFusion position_snapshot() const { return position_; }
    uint64_t model_submissions() const { return submissions_; }
    uint64_t model_completions() const { return completions_; }
    uint64_t rejected_results() const { return rejected_results_; }
private:
    struct ModelJob {
        std::shared_ptr<maix::image::Image> image;
        FrameMetadata source;
        uint64_t generation;
        CandidateRoi roi;
        Point2f expected_center;
        float expected_size;
    };
    ApplicationConfig config_;
    GreenLightDetector detector_;
    PositionFusion position_;
    RoiScheduler roi_scheduler_;
    TimestampSchedule search_schedule_;
    std::shared_ptr<TargetPoseValidator> validator_;
    ModelExecution execution_;
    // Destroy/join worker before its captured model and configuration.
    std::unique_ptr<LatestWorker<ModelJob, NativeModelEvent>> worker_;
    std::vector<Point2f> proposals_;
    std::optional<NativeModelEvent> confirmation_;
    uint64_t generation_ = 1, last_submitted_ = 0, last_applied_ = 0, last_frame_ = 0;
    uint64_t submissions_ = 0, completions_ = 0, rejected_results_ = 0;
    bool force_search_ = true;
    NativeModelEvent infer(ModelJob job);
    void accept(NativeModelEvent event, uint64_t now, HighFpsGreenFrame &frame);
    void reset_identity();
};
} // namespace dart
