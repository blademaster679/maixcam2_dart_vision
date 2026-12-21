#include "dart/green_detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace dart {
namespace {

float clamp01(float value)
{
    return std::max(0.0F, std::min(1.0F, value));
}

float distance(const Point2f &a, const Point2f &b)
{
    return std::hypot(a.x - b.x, a.y - b.y);
}

Point2f point(float x, float y)
{
    return {x, y, true};
}

CandidateRoi make_roi(float center_x,
                      float center_y,
                      float apparent_size,
                      int image_width,
                      int image_height,
                      const NpuConfig &config)
{
    const int side = std::max(
        config.min_roi_size_px,
        std::min(config.max_roi_size_px,
                 static_cast<int>(std::lround(
                     config.roi_size_factor * std::max(1.0F, apparent_size)))));
    const int width = std::min(side, image_width);
    const int height = std::min(side, image_height);
    const int x = std::max(0, std::min(image_width - width,
        static_cast<int>(std::lround(center_x - 0.5F * width))));
    const int y = std::max(0, std::min(image_height - height,
        static_cast<int>(std::lround(center_y - 0.5F * height))));
    return {x, y, width, height};
}

}  // namespace

TargetEstimate GreenLightDetector::process_region(
    maix::image::Image &roi, const CandidateRoi &region, int width, int height,
    uint64_t timestamp, const MotionPrior *motion, bool /* legacy_force_armor_scan */, bool /* legacy_run_armor_scan */)
{
    if (region.x < 0 || region.y < 0 || region.width != roi.width() ||
        region.height != roi.height() || region.width <= 0 || region.height <= 0 ||
        region.x > width - region.width || region.y > height - region.height)
        throw std::invalid_argument("invalid source ROI");
    if (npu_config_.enabled)
        throw std::invalid_argument("ROI NPU adapter is not integrated; use the explicit model validation entry");
    region_active_ = true; region_ = region; source_width_ = width; source_height_ = height;
    try {
        auto result = process(roi, timestamp, motion);
        region_active_ = false;
        return result;
    } catch (...) { region_active_ = false; throw; }
}

TargetEstimate GreenLightDetector::process(
    maix::image::Image &frame,
    uint64_t timestamp_us,
    const MotionPrior *motion_prior)
{
    TargetEstimate result;
    result.timestamp_us = timestamp_us;
    result.green = process_green(frame, timestamp_us, motion_prior);
    result.classical_detection_ran = last_classical_detection_ran_;
    result.classical_detection_ms = last_classical_detection_ms_;
    result.measurement_age_us = result.green.measurement_age_us;
    result.predicted = result.green.predicted;

    // Keep detector measurement and temporal posterior as separate products.
    // Debug coordinates were already rebased from ROI to source pixels.
    if (result.classical_detection_ran && result.green.valid &&
        !result.green.predicted) {
        const GreenLightCandidateDebug *selected = nullptr;
        unsigned count = 0;
        for (const auto &candidate : last_candidates_) {
            if (candidate.selected) { selected = &candidate; ++count; }
        }
        const int width = region_active_ ? source_width_ : frame.width();
        const int height = region_active_ ? source_height_ : frame.height();
        if (count == 1 && selected && std::isfinite(selected->center_x) &&
            std::isfinite(selected->center_y) && selected->center_x >= 0 &&
            selected->center_x < width && selected->center_y >= 0 &&
            selected->center_y < height) {
            auto &measurement = result.pixel_measurement;
            measurement.valid = measurement.new_measurement =
                measurement.tracker_confirmed = true;
            measurement.selected_count = count;
            measurement.center = {selected->center_x, selected->center_y, true};
            measurement.bbox_x = selected->bbox_x;
            measurement.bbox_y = selected->bbox_y;
            measurement.bbox_w = selected->bbox_w;
            measurement.bbox_h = selected->bbox_h;
            measurement.source_width = width; measurement.source_height = height;
            measurement.timestamp_us = timestamp_us;
            measurement.candidate_score = selected->score;
            measurement.density = selected->density;
            measurement.appearance_score = selected->appearance_score;
            // No candidate covariance is supplied by the detector. In
            // particular, neither track covariance nor scores are substitutes.
        }
    }

    const int effective_classical_interval = npu_config_.enabled
        ? std::max(2, config_.classical_interval_frames)
        : config_.classical_interval_frames;
    if (pose_validator_ != nullptr && npu_config_.enabled &&
        (effective_classical_interval <= 1 ||
         !last_classical_detection_ran_) &&
        !last_candidates_.empty() &&
        (last_model_timestamp_us_ == 0 ||
         timestamp_us - last_model_timestamp_us_ >=
             static_cast<uint64_t>(npu_config_.interval_ms) * 1000U)) {
        std::size_t candidate_index = 0;
        if (!tracker_.tracking_confirmed()) {
            const std::size_t candidate_limit = std::min(
                last_candidates_.size(),
                static_cast<std::size_t>(npu_config_.search_candidates));
            candidate_index = search_model_cursor_ % std::max<std::size_t>(1, candidate_limit);
            ++search_model_cursor_;
        } else {
            for (std::size_t index = 0; index < last_candidates_.size(); ++index) {
                if (last_candidates_[index].selected) {
                    candidate_index = index;
                    break;
                }
            }
        }
        auto &candidate = last_candidates_[candidate_index];
        const CandidateRoi roi = make_roi(
            candidate.center_x, candidate.center_y,
            candidate.apparent_size, frame.width(), frame.height(), npu_config_);
        const auto model_started = std::chrono::steady_clock::now();
        last_pose_validation_ = pose_validator_->validate(frame, roi);
        // The five-point tensor layout is unchanged; only point 0 is supervised.
        for (std::size_t index = 1; index < last_pose_validation_.keypoints.size(); ++index)
            last_pose_validation_.keypoints[index] = Point2f{};
        const auto model_finished = std::chrono::steady_clock::now();
        last_model_inference_ms_ = static_cast<float>(
            std::chrono::duration<double, std::milli>(
                model_finished - model_started).count());
        result.model_ran = true;
        result.model_inference_ms = last_model_inference_ms_;
        last_model_roi_ = roi;
        last_model_timestamp_us_ = timestamp_us;
        candidate.model_validated = last_pose_validation_.valid;
        candidate.model_score = last_pose_validation_.confidence;
        if (last_pose_validation_.valid) {
            last_model_positive_timestamp_us_ = timestamp_us;
        }
    }

    const bool model_lamp_consistent = result.green.valid &&
        last_pose_validation_.keypoints[0].valid &&
        distance(last_pose_validation_.keypoints[0],
                 point(result.green.center_x, result.green.center_y)) <=
            std::max(12.0F, 2.0F * result.green.apparent_size);
    const bool model_is_recent = last_pose_validation_.valid &&
        last_model_positive_timestamp_us_ > 0 &&
        timestamp_us >= last_model_positive_timestamp_us_ &&
        timestamp_us - last_model_positive_timestamp_us_ <= 100000U &&
        model_lamp_consistent;
    switch (result.green.state) {
    case TrackState::Candidate:
        result.state = SteeringTrackState::Acquiring;
        break;
    case TrackState::Tracking:
        if (!result.green.valid) {
            result.state = SteeringTrackState::Reacquire;
        } else {
            result.state = result.green.predicted
                               ? SteeringTrackState::Coasting
                               : SteeringTrackState::Tracking;
        }
        break;
    case TrackState::Lost:
        result.state = last_output_timestamp_us_ > 0 &&
                               timestamp_us - last_output_timestamp_us_ < 500000U
                           ? SteeringTrackState::Reacquire
                           : SteeringTrackState::Search;
        break;
    }

    result.valid = result.green.valid;
    const bool prediction_is_control_fresh =
        !result.green.predicted ||
        (result.green.missed_frames <= config_.control_prediction_max_frames &&
         result.green.measurement_age_us <=
             static_cast<uint64_t>(config_.control_prediction_max_age_ms) * 1000U);
    const bool model_gate = !npu_config_.enabled ||
        (pose_validator_ != nullptr &&
         model_is_recent);
    result.safe_for_control = result.green.valid &&
                              prediction_is_control_fresh && model_gate;

    if (result.green.valid) {
        result.align_point = point(result.green.center_x, result.green.center_y);
    }
    std::array<float, 2> align_angles{};
    if (result.align_point.valid) {
        align_angles = detail::pixel_to_angles(
            result.align_point.x, result.align_point.y, config_.camera_model);
        result.yaw_rad = align_angles[0];
        result.pitch_rad = align_angles[1];
        const float ray_x = std::tan(result.yaw_rad);
        const float ray_y = -std::tan(result.pitch_rad);
        const float ray_norm = std::sqrt(ray_x * ray_x + ray_y * ray_y + 1.0F);
        result.line_of_sight_camera = {ray_x / ray_norm, ray_y / ray_norm,
                                       1.0F / ray_norm};
    }
    result.line_of_sight_rate_rad_s = tracker_.line_of_sight_rate();
    result.angular_covariance = tracker_.angular_covariance();
    // The reported point is always the green lamp, including predictions.
    // Legacy armor/pose output fields remain default-invalid for log readers.
    result.confidence = clamp01(result.green.confidence);

    if (result.green.valid) {
        last_output_timestamp_us_ = timestamp_us;
    }
    if (last_output_timestamp_us_ > 0 && timestamp_us > last_output_timestamp_us_ &&
        result.state == SteeringTrackState::Reacquire &&
        timestamp_us - last_output_timestamp_us_ >= 500000U) {
        result.state = SteeringTrackState::Search;
    }
    return result;
}

TargetEstimate GreenLightDetector::process_target(
    maix::image::Image &frame,
    uint64_t timestamp_us,
    const MotionPrior *motion_prior)
{
    return process(frame, timestamp_us, motion_prior);
}

void stamp_pixel_measurement_source(TargetEstimate &target, uint64_t sequence,
    uint64_t pts_raw, uint64_t received_us, const std::string &sequence_source,
    const std::string &timestamp_source, bool pts_valid)
{
    auto &measurement = target.pixel_measurement;
    if (!measurement.valid) return;
    if (received_us != measurement.timestamp_us || sequence_source.empty() ||
        timestamp_source.empty())
        throw std::invalid_argument("Pixel measurement provenance must identify the same input frame");
    measurement.source_sequence = sequence;
    measurement.source_pts_raw = pts_raw;
    measurement.source_metadata_valid = true;
    measurement.source_pts_valid = pts_valid;
    measurement.sequence_source = sequence_source;
    measurement.timestamp_source = timestamp_source;
    // SDK PTS payload validity does not establish an exposure event or its scale.
    measurement.exposure_timestamp_valid = false;
}

void set_pixel_measurement_covariance(TargetEstimate &target,
    const std::array<float,4> &covariance_px2, const std::string &model_source)
{
    if (!target.pixel_measurement.valid)
        throw std::invalid_argument("Cannot attach covariance to an invalid image measurement");
    for (float value : covariance_px2)
        if (!std::isfinite(value)) throw std::invalid_argument("Pixel covariance must be finite");
    // Products of finite floats are representable in double without the
    // absolute tolerance that could otherwise accept small indefinite input.
    // Reject rather than silently symmetrizing or projecting the caller's R.
    const double diagonal_product = static_cast<double>(covariance_px2[0])*covariance_px2[3];
    const double offdiagonal_square = static_cast<double>(covariance_px2[1])*covariance_px2[1];
    if (model_source.empty() || covariance_px2[0] < 0 || covariance_px2[3] < 0 ||
        covariance_px2[1] != covariance_px2[2] || offdiagonal_square > diagonal_product)
        throw std::invalid_argument("Pixel covariance must be symmetric positive semidefinite with a declared model source");
    target.pixel_measurement.position_covariance_px2 = covariance_px2;
    target.pixel_measurement.position_covariance_valid = true;
    target.pixel_measurement.covariance_source = model_source;
}

}  // namespace dart
