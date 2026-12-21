#include "dart/highfps_green.hpp"
#include "dart/target_json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace dart {
namespace {
using Clock = std::chrono::steady_clock;
float elapsed(Clock::time_point start) {
    return std::chrono::duration<float, std::milli>(Clock::now() - start).count();
}
bool fresh(uint64_t now, uint64_t then) {
    return then > 0 && now >= then && now - then <= 100000;
}
}

HighFpsGreen::HighFpsGreen(const ApplicationConfig &config,
                         std::shared_ptr<TargetPoseValidator> validator,
                         ModelExecution execution)
    : config_(config), detector_(config.detector, {}, config.target_geometry), position_(config.detector),
      roi_scheduler_(config.detector, config.highfps.green_hz),
      search_schedule_(config.highfps.search_hz), validator_(std::move(validator)),
      execution_(execution) {
    if (config.camera.width != 1344 || config.camera.height != 760 ||
        config.camera.fps != 180 || config.detector.classical_interval_frames != 1 ||
        config.target_geometry.pose_enabled)
        throw std::invalid_argument("highfps green requires source-native full180 and per-observation detection");
    if (config.npu.enabled && (!validator_ || !config.npu.center_only || config.npu.input_size != 320))
        throw std::invalid_argument("full180 NPU requires an injected 320 center-only validator");
    if(config.npu.interval_ms<0 || (config.npu.independent_position && !config.npu.enabled))
        throw std::invalid_argument("independent position requires NPU; submission interval must be nonnegative");
    if (config.npu.enabled && execution_ == ModelExecution::Asynchronous)
        worker_ = std::make_unique<LatestWorker<ModelJob, NativeModelEvent>>(
            [this](ModelJob job) { return infer(std::move(job)); });
}

NativeModelEvent HighFpsGreen::infer(ModelJob job) {
    NativeModelEvent event;
    event.source = job.source; event.generation = job.generation; event.roi = job.roi;
    const auto started = Clock::now();
    event.measurement = validator_->validate(*job.image, {0, 0, job.image->width(), job.image->height()});
    event.elapsed_ms = elapsed(started);
    auto &center = event.measurement.keypoints[0];
    event.measurement.valid = event.measurement.valid && center.valid &&
        std::isfinite(center.x) && std::isfinite(center.y) &&
        center.x >= 0 && center.y >= 0 && center.x < job.roi.width && center.y < job.roi.height;
    if (event.measurement.valid) {
        center.x += job.roi.x; center.y += job.roi.y;
        event.position_consistent = !job.expected_center.valid ||
            std::hypot(center.x - job.expected_center.x, center.y - job.expected_center.y) <=
                std::max(24.f, 2.f * job.expected_size);
    } else center = Point2f{};
    for (std::size_t i = 1; i < event.measurement.keypoints.size(); ++i)
        event.measurement.keypoints[i] = Point2f{};
    return event;
}

void HighFpsGreen::reset_identity() {
    ++generation_; confirmation_.reset(); last_applied_ = 0; force_search_ = true; position_.reset();
}

void HighFpsGreen::accept(NativeModelEvent event, uint64_t now, HighFpsGreenFrame &frame) {
    ++completions_;
    event.accepted = event.generation == generation_ &&
        event.source.received_us > last_applied_ && fresh(now, event.source.received_us);
    if (event.accepted) {
        last_applied_ = event.source.received_us;
        if (event.measurement.valid && (config_.npu.independent_position || event.position_consistent)) {
            if(config_.npu.independent_position) {
                const bool acquiring=!position_.has_track(now);
                event.position_applied=position_.add_model(event.source.sequence,event.source.received_us,
                    event.measurement.keypoints[0],event.measurement.confidence);
                if(!event.position_applied) {event.accepted=false;++rejected_results_;}
                else if(acquiring) {
                    // Pending search jobs may refer to other lamps. They must
                    // not revoke or move a newly acquired target.
                    ++generation_;detector_.reset();
                }
            }
            if(event.accepted){confirmation_=event;confirmation_->generation=generation_;}
        }
        else if(config_.npu.independent_position) {
            // A missed crop is no new measurement. Keep a fresh identity only
            // until its ORIGINAL expiry; retain the 35ms/2-miss output limits.
            event.identity_retained=confirmation_.has_value() && position_.has_track(now) &&
                fresh(now,confirmation_->source.received_us);
            if(!event.identity_retained) {
                detector_.reset();confirmation_.reset();
                // Already searching: preserve history for in-flight results
                // instead of invalidating every queued job via a new generation.
            }
        }
        else {
            // A current rejection revokes identity immediately. Preserve the
            // ROI scheduler's visited proposals, so the next search can move on.
            detector_.reset(); reset_identity();
        }
    } else ++rejected_results_;
    frame.model_results.push_back(std::move(event));
}

HighFpsGreenFrame HighFpsGreen::process(const Nv21View &view, const FrameMetadata &source,
                                      const MotionPrior *motion) {
    view.validate();
    if (view.width != 1344 || view.height != 760 || source.received_us == 0 ||
        (last_frame_ && source.received_us <= last_frame_))
        throw std::invalid_argument("invalid full180 source dimensions or non-increasing timestamp");
    last_frame_ = source.received_us;
    HighFpsGreenFrame result;
    if (worker_) if (auto event = worker_->take()) accept(std::move(*event), source.received_us, result);
    if(config_.npu.independent_position && position_.initialized() && !position_.has_track(source.received_us)) {
        detector_.reset();reset_identity();
    }

    auto prediction = detector_.tracker_snapshot();
    prediction.predict(source.received_us);
    if (motion) prediction.apply_motion_prior(*motion);
    result.tracking_prediction = prediction.update(nullptr, source.received_us, config_.detector.camera_model, false);
    if(config_.npu.independent_position)result.tracking_prediction=position_.estimate(source.received_us);
    const auto search_started = Clock::now();
    const bool scheduled_search = search_schedule_.due(source.received_us);
    if(config_.npu.independent_position) {
        const bool needs_search=!position_.has_track(source.received_us) ||
            result.tracking_prediction.missed_frames>0;
        result.search_ran=force_search_ || (needs_search && scheduled_search);
    } else result.search_ran = force_search_ || scheduled_search ||
        roi_scheduler_.needs_global_search(source.received_us, prediction);
    if (result.search_ran) proposals_ = nv21_green_proposals(view);
    force_search_ = false;
    result.search_ms = elapsed(search_started);
    RoiSelection selection;
    if(config_.npu.independent_position && position_.has_track(source.received_us)) {
        const auto &p=result.tracking_prediction;
        // Track only the lamp. The old 12-diameter crop covered armor bars and
        // made near-field detection expensive; model context is sized separately.
        const int size=p.apparent_size>0 ? static_cast<int>(std::clamp(p.apparent_size*2.f,128.f,384.f)) :
            std::max(96,config_.npu.min_roi_size_px);
        selection.roi=source_roi(p.center_x,p.center_y,size,view.width,view.height);
    } else if(config_.npu.independent_position) {
        // Search remains image-driven. No traditional hit is needed to run the
        // model, and no model center is passed off as a traditional candidate.
        detail::TemporalTracker empty(config_.detector);
        selection=roi_scheduler_.select(proposals_,empty,source.received_us,view.width,view.height);
    } else selection=roi_scheduler_.select(proposals_, prediction, source.received_us, view.width, view.height);
    if (selection.reset_tracker) { detector_.reset(); reset_identity(); }
    result.roi = selection.roi;
    auto start = Clock::now();
    auto image = nv21_rgb_region(view, result.roi);
    result.convert_ms = elapsed(start);
    start = Clock::now();
    result.target = detector_.process_region(*image, result.roi, view.width, view.height, source.received_us, motion);
    result.detection_ms = elapsed(start);
    roi_scheduler_.observe(result.target.green, source.received_us, result.target.classical_detection_ran);
    for (const auto &candidate : detector_.last_candidates()) if (candidate.selected) {
        result.traditional_measurement = {candidate.center_x, candidate.center_y, true};
        result.traditional_size = candidate.apparent_size;
        break;
    }
    const int candidate_diagnostics_interval = config_.debug.json_log_every_n_frames;
    if (config_.debug.log_candidates && candidate_diagnostics_interval > 0 &&
        source.sequence % static_cast<uint64_t>(candidate_diagnostics_interval) == 0) {
        result.candidate_diagnostics_sampled = true;
        result.detector_diagnostics = detector_.last_diagnostics();
        result.detector_diagnostics.source_frame = source.sequence;
        if (result.detector_diagnostics.detection_ran) {
            result.candidate_diagnostics = detector_.last_candidates();
        }
    }
    if(config_.npu.independent_position)
        position_.add_frame(source.sequence,source.received_us,result.traditional_measurement,result.traditional_size);

    const bool due = !last_submitted_ || source.received_us - last_submitted_ >=
        static_cast<uint64_t>(config_.npu.interval_ms) * 1000;
    if (config_.npu.enabled && due) {
        // A global-search ROI may still be tested when the traditional appearance
        // filter found no measurement. This is a current model observation, never
        // a fabricated traditional observation or a size measurement.
        const bool has_proposal = result.traditional_measurement.valid || !proposals_.empty() ||
            (config_.npu.independent_position && position_.has_track(source.received_us));
        if (has_proposal) {
            CandidateRoi model_roi = result.roi;
            const auto position=position_.estimate(source.received_us);
            if (result.traditional_measurement.valid && (!config_.npu.independent_position ||
                !position_.has_track(source.received_us) ||
                std::hypot(position.center_x-result.traditional_measurement.x,position.center_y-result.traditional_measurement.y)<=
                    std::max(24.f,2*result.traditional_size))) {
                const int side = static_cast<int>(std::lround(std::clamp(
                    config_.npu.roi_size_factor * result.traditional_size,
                    static_cast<float>(config_.npu.min_roi_size_px),
                    static_cast<float>(config_.npu.max_roi_size_px))));
                model_roi = source_roi(result.traditional_measurement.x, result.traditional_measurement.y,
                                       side, view.width, view.height);
            }
            result.model_crop_reused=model_roi.x==result.roi.x && model_roi.y==result.roi.y &&
                model_roi.width==result.roi.width && model_roi.height==result.roi.height;
            // Traditional detection has finished using its owned RGB pixels.
            // The worker can take ownership if it needs the identical crop.
            std::shared_ptr<maix::image::Image> model_image=result.model_crop_reused ?
                std::shared_ptr<maix::image::Image>(std::move(image)) :
                std::shared_ptr<maix::image::Image>(nv21_rgb_region(view,model_roi));
            ModelJob job{std::move(model_image),
                         source, generation_, model_roi, result.traditional_measurement, result.traditional_size};
            ++submissions_; result.model_submitted = true; last_submitted_ = source.received_us;
            if (worker_) worker_->submit(std::move(job));
            else accept(infer(std::move(job)), source.received_us, result);
        }
    }
    auto &target = result.target;
    if(config_.npu.independent_position) {
        target.green=position_.estimate(source.received_us);
        target.position_only_tracking=true;
        target.position_source_sequence=position_.measurement_sequence();
        target.position_source_received_us=position_.measurement_time();
        target.position_measurement_from_model=position_.measurement_from_model();
        target.position_measurement_fused=position_.measurement_fused();
        target.timestamp_us=source.received_us;target.measurement_age_us=target.green.measurement_age_us;
        target.predicted=target.green.predicted;
        target.state=target.green.state==TrackState::Candidate ? SteeringTrackState::Acquiring :
            (target.green.valid ? (target.green.predicted?SteeringTrackState::Coasting:SteeringTrackState::Tracking) : SteeringTrackState::Search);
    }
    target.source_metadata_valid = true; target.source_sequence = source.sequence;
    target.source_pts_raw = source.pts_raw; target.source_received_us = source.received_us;
    stamp_pixel_measurement_source(target,source.sequence,source.pts_raw,source.received_us,
        "FrameMetadata.sequence","FrameMetadata.received_us",false);
    bool identity = !config_.npu.enabled;
    if (confirmation_ && confirmation_->generation == generation_ && fresh(source.received_us, confirmation_->source.received_us)) {
        const auto &point = confirmation_->measurement.keypoints[0];
        identity = config_.npu.independent_position ? position_.has_track(source.received_us) :
            (target.green.valid && std::hypot(point.x - target.green.center_x, point.y - target.green.center_y) <=
                std::max(24.f, 2.f * target.green.apparent_size));
        target.model_source_received_us = confirmation_->source.received_us;
        target.model_source_sequence = confirmation_->source.sequence;
    }
    target.model_confirmed = config_.npu.enabled && identity;
    // Async completion belongs to its original frame; do not call it inference
    // on the current image. Complete source-bound measurements are logged apart.
    target.model_ran = false; target.model_inference_ms = 0;
    for (const auto &event : result.model_results) if (event.source.sequence == source.sequence) {
        target.model_ran = true; target.model_inference_ms = event.elapsed_ms;
    }
    const bool fresh_prediction = !target.green.predicted ||
        (target.green.measurement_age_us <= static_cast<uint64_t>(config_.detector.control_prediction_max_age_ms) * 1000 &&
         target.green.missed_frames <= config_.detector.control_prediction_max_frames);
    target.valid = target.green.valid && identity && fresh_prediction;
    target.align_point = {target.green.center_x, target.green.center_y, target.valid};
    target.confidence = target.valid ? target.green.confidence : 0;
    invalidate_uncalibrated(target);
    result.generation = generation_;
    return result;
}
void write_native_model_event_json(std::ostream &out, const NativeModelEvent &e) {
    out << std::boolalpha << "{\"source_sequence\":" << e.source.sequence
        << ",\"source_pts_raw\":" << e.source.pts_raw << ",\"source_us\":" << e.source.received_us
        << ",\"generation\":" << e.generation << ",\"valid\":" << e.measurement.valid
        << ",\"x\":" << e.measurement.keypoints[0].x << ",\"y\":" << e.measurement.keypoints[0].y
        << ",\"confidence\":" << e.measurement.confidence << ",\"consistent\":" << e.position_consistent
        << ",\"accepted\":" << e.accepted << ",\"inference_ms\":" << e.elapsed_ms
        << ",\"position_applied\":" << e.position_applied
        << ",\"identity_retained\":" << e.identity_retained
        << ",\"roi\":[" << e.roi.x << ',' << e.roi.y << ',' << e.roi.width << ',' << e.roi.height << "]}";
}
void write_highfps_green_frame_json(std::ostream &out, const HighFpsGreenFrame &f) {
    out << std::boolalpha << "{\"sequence\":" << f.target.source_sequence
        << ",\"source_us\":" << f.target.source_received_us << ",\"generation\":" << f.generation
        << ",\"traditional\":{\"valid\":" << f.traditional_measurement.valid
        << ",\"x\":" << f.traditional_measurement.x << ",\"y\":" << f.traditional_measurement.y
        << ",\"size\":" << f.traditional_size << "},\"prior_prediction\":";
    write_green_detection_json(out,f.tracking_prediction);
    out << ",\"roi\":[" << f.roi.x << ',' << f.roi.y << ',' << f.roi.width << ',' << f.roi.height
        << "],\"search_ran\":" << f.search_ran << ",\"model_submitted\":" << f.model_submitted
        << ",\"model_crop_reused\":" << f.model_crop_reused
        << ",\"search_ms\":" << f.search_ms << ",\"convert_ms\":" << f.convert_ms
        << ",\"detection_ms\":" << f.detection_ms << ",\"target\":";
    if (f.candidate_diagnostics_sampled)
        write_target_estimate_json(out, f.target, &f.candidate_diagnostics, {},
                                   &f.detector_diagnostics);
    else
        write_target_estimate_json(out, f.target);
    out << '}';
}
} // namespace dart
