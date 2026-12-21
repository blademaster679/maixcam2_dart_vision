#include "dart/green_detector.hpp"
#include "dart/highfps_green.hpp"
#include "dart/target_json.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string &message)
{
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void check_json_member(const std::string &json, const std::string &member,
                       const std::string &description)
{
    check(json.find(member) != std::string::npos, description);
}

maix::image::Image green_blob_image_at(int x, int y, int width, int height)
{
    maix::image::Image image(96, 72);
    image.fill_rect(0, 0, 96, 72, 20, 20, 20);
    image.fill_rect(x, y, width, height, 10, 250, 15);
    const float center_x = x + 0.5F * width;
    const float center_y = y + 0.5F * height;
    const maix::image::Blob halo(x, y, width, height, center_x, center_y,
                                 width * height, 0.9F);
    const int core_width = width / 2 > 0 ? width / 2 : 1;
    const int core_height = height / 2 > 0 ? height / 2 : 1;
    const maix::image::Blob core(x + (width - core_width) / 2,
                                 y + (height - core_height) / 2,
                                 core_width, core_height, center_x, center_y,
                                 core_width * core_height, 0.9F);
    image.set_blobs({halo}, {core});
    return image;
}

maix::image::Image green_blob_image()
{
    return green_blob_image_at(44, 32, 8, 8);
}

maix::image::Image sparse_green_blob_image()
{
    maix::image::Image image(96, 72);
    image.fill_rect(0, 0, 96, 72, 20, 20, 20);
    image.fill_rect(47, 32, 2, 8, 10, 250, 15);
    image.fill_rect(44, 35, 8, 2, 10, 250, 15);
    const maix::image::Blob sparse_halo(44, 32, 8, 8, 48.0F, 36.0F,
                                        28, 0.3F);
    image.set_blobs({sparse_halo}, {});
    return image;
}

dart::DetectorConfig legacy_test_config()
{
    dart::DetectorConfig config;
    config.enable_normalized_multiscale = false;
    config.enable_capture_cone = false;
    config.min_candidate_score = 0.0F;
    config.min_tracking_score = 0.0F;
    return config;
}

std::string diagnostics_json(
    const dart::GreenLightDetector &detector,
    const dart::GreenDetectorDiagnostics &diagnostics)
{
    const dart::TargetEstimate target;
    return dart::target_estimate_json(
        target, &detector.last_candidates(), {}, &diagnostics);
}

void check_diagnostic_json(const std::string &json,
                           const std::string &field,
                           std::uint32_t value,
                           const std::string &description)
{
    check(!json.empty() && json.front() == '{' && json.back() == '}',
          description + " remains a JSON object");
    check_json_member(json, "\"" + field + "\":" + std::to_string(value),
                      description + " count is serialized");
}

void test_candidate_sources_and_appearance_json()
{
    dart::TargetEstimate target;
    std::vector<dart::GreenLightCandidateDebug> candidates(4);
    candidates[0].source = dart::GreenCandidateSource::Unknown;
    candidates[1].source = dart::GreenCandidateSource::Halo;
    candidates[2].source = dart::GreenCandidateSource::SaturatedCore;
    candidates[3].source = dart::GreenCandidateSource::NormalizedResponse;
    candidates[0].appearance_score = 0.123456F;
    candidates[0].radial_support = 0.654321F;
    candidates[0].axis_ratio = 1.876543F;

    const std::string json = dart::target_estimate_json(target, &candidates);
    check(json.front() == '{' && json.back() == '}',
          "candidate output keeps the existing JSON object shape");
    check_json_member(json, R"("source":"unknown")",
                      "unknown candidate source is serialized");
    check_json_member(json, R"("source":"halo")",
                      "halo candidate source is serialized");
    check_json_member(json, R"("source":"saturated_core")",
                      "saturated-core candidate source is serialized");
    check_json_member(json, R"("source":"normalized_response")",
                      "normalized-response candidate source is serialized");
    check_json_member(json, R"("appearance_score":0.123456)",
                      "candidate appearance score is serialized");
    check_json_member(json, R"("radial_support":0.654321)",
                      "candidate radial support is serialized");
    check_json_member(json, R"("axis_ratio":1.876543)",
                      "candidate axis ratio is serialized");
}

void test_all_diagnostic_fields_are_forwarded_to_json()
{
    dart::TargetEstimate target;
    dart::GreenDetectorDiagnostics diagnostics;
    diagnostics.source_frame = 123456789;
    diagnostics.detection_ran = true;
    diagnostics.seeds_examined = 17;
    diagnostics.candidates_accepted = 16;
    diagnostics.rejected_no_seed = 15;
    diagnostics.rejected_size = 14;
    diagnostics.rejected_color_contrast = 13;
    diagnostics.rejected_shape_support = 12;
    diagnostics.rejected_score = 11;
    diagnostics.rejected_capture_cone = 10;
    diagnostics.rejected_association = 9;
    diagnostics.rejected_confirmation = 8;

    const std::string json =
        dart::target_estimate_json(target, nullptr, {}, &diagnostics);
    check_json_member(json, R"("detector_diagnostics":{)",
                      "diagnostics argument is forwarded to target JSON");
    check_json_member(json, R"("source_frame":123456789)",
                      "diagnostic source frame is serialized");
    check_json_member(json, R"("detection_ran":true)",
                      "diagnostic detection flag is serialized");
    check_json_member(json, R"("seeds_examined":17)",
                      "seed count is serialized");
    check_json_member(json, R"("candidates_accepted":16)",
                      "accepted candidate count is serialized");
    check_json_member(json, R"("rejected_no_seed":15)",
                      "no-seed rejection count is serialized");
    check_json_member(json, R"("rejected_size":14)",
                      "size rejection count is serialized");
    check_json_member(json, R"("rejected_color_contrast":13)",
                      "color-contrast rejection count is serialized");
    check_json_member(json, R"("rejected_shape_support":12)",
                      "shape-support rejection count is serialized");
    check_json_member(json, R"("rejected_score":11)",
                      "score rejection count is serialized");
    check_json_member(json, R"("rejected_capture_cone":10)",
                      "capture-cone rejection count is serialized");
    check_json_member(json, R"("rejected_association":9)",
                      "association rejection count is serialized");
    check_json_member(json, R"("rejected_confirmation":8)",
                      "confirmation rejection count is serialized");
}

void test_default_json_has_no_diagnostic_section()
{
    const dart::TargetEstimate target;
    const std::string json = dart::target_estimate_json(target);
    check(json.find(R"("detector_diagnostics")") == std::string::npos,
          "default target JSON remains diagnostic-free");
}

void test_highfps_disabled_logging_omits_new_fields()
{
    dart::ApplicationConfig config;
    config.camera.width = 1344;
    config.camera.height = 760;
    config.camera.fps = 180;
    config.highfps.green_hz = 180;
    config.npu.enabled = false;
    config.debug.log_candidates = false;
    config.debug.json_log_every_n_frames = 1;

    std::vector<std::uint8_t> pixels(1344 * 760 * 3 / 2, 128);
    std::fill(pixels.begin(), pixels.begin() + 1344 * 760, 32);
    const dart::Nv21View view{
        pixels.data(), pixels.data() + 1344 * 760, 1344, 760, 1344, 1344};

    dart::HighFpsGreen disabled(config);
    const auto disabled_frame = disabled.process(view, {1, 0, 1000000});
    std::ostringstream disabled_output;
    dart::write_highfps_green_frame_json(disabled_output, disabled_frame);
    const std::string disabled_json = disabled_output.str();

    check(!disabled_frame.candidate_diagnostics_sampled,
          "disabled board diagnostics are not sampled");
    check_json_member(disabled_json, R"("target":{)",
                      "board output retains the existing target object");
    check(disabled_json.find(R"("detector_diagnostics":)") == std::string::npos,
          "disabled board output has no aggregate diagnostics");
    check(disabled_json.find(R"("candidate_count":)") == std::string::npos,
          "disabled board output has no candidate count");
    check(disabled_json.find(R"("candidates":)") == std::string::npos,
          "disabled board output has no candidate list");

    config.debug.log_candidates = true;
    dart::HighFpsGreen enabled(config);
    const auto enabled_frame = enabled.process(view, {1, 0, 1000000});
    std::ostringstream enabled_output;
    dart::write_highfps_green_frame_json(enabled_output, enabled_frame);
    check(enabled_frame.candidate_diagnostics_sampled,
          "enabled board diagnostics are sampled");
    check_json_member(enabled_output.str(), R"("detector_diagnostics":{)",
                      "enabled board output includes aggregate diagnostics");
    check_json_member(enabled_output.str(), R"("candidate_count":)",
                      "enabled board output includes candidate count");
}

void test_synthetic_frames_count_real_rejections()
{
    dart::DetectorConfig empty_config;
    empty_config.enable_normalized_multiscale = false;
    maix::image::Image empty(96, 72);
    empty.fill_rect(0, 0, 96, 72, 0, 0, 0);
    empty.set_blobs({}, {});
    dart::GreenLightDetector empty_detector(empty_config);
    const auto empty_target = empty_detector.process(empty, 1000000, nullptr);
    const auto empty_diagnostics = empty_detector.last_diagnostics();
    check(empty_diagnostics.detection_ran,
          "empty synthetic frame runs detection");
    check(empty_diagnostics.seeds_examined == 0,
          "empty synthetic frame has no green seeds");
    check(empty_diagnostics.rejected_no_seed == 1,
          "empty synthetic frame records the no-seed rejection");
    check(empty_diagnostics.candidates_accepted == 0,
          "empty synthetic frame accepts no candidates");
    const std::string empty_json = dart::target_estimate_json(
        empty_target, &empty_detector.last_candidates(), {}, &empty_diagnostics);
    check_json_member(empty_json, R"("rejected_no_seed":1)",
                      "real no-seed rejection reaches serialized diagnostics");

    dart::DetectorConfig score_config;
    score_config.enable_normalized_multiscale = false;
    score_config.enable_saturated_core_candidates = false;
    score_config.enable_capture_cone = false;
    score_config.min_candidate_score = 1.1F;
    score_config.min_tracking_score = 1.1F;
    auto candidate_image = green_blob_image();
    dart::GreenLightDetector score_detector(score_config);
    const auto candidate_target =
        score_detector.process(candidate_image, 2000000, nullptr);
    const auto score_diagnostics = score_detector.last_diagnostics();
    check(score_diagnostics.seeds_examined > 0,
          "green synthetic frame examines at least one seed");
    check(score_diagnostics.candidates_accepted > 0,
          "green synthetic frame generates a candidate before score filtering");
    check(score_diagnostics.rejected_score ==
              score_diagnostics.candidates_accepted,
          "score threshold above the score range rejects every generated candidate");
    const std::string score_json = dart::target_estimate_json(
        candidate_target, &score_detector.last_candidates(), {},
        &score_diagnostics);
    check_json_member(
        score_json,
        "\"rejected_score\":" +
            std::to_string(score_diagnostics.rejected_score),
        "real score rejection count reaches serialized diagnostics");
}

void test_real_size_color_and_shape_rejections()
{
    {
        auto config = legacy_test_config();
        config.min_halo_size_px = 9.0F;
        auto image = green_blob_image();
        dart::GreenLightDetector detector(config);
        detector.process(image, 1000000);
        const auto diagnostics = detector.last_diagnostics();
        check(diagnostics.detection_ran && diagnostics.seeds_examined == 1,
              "size fixture reaches the legacy halo candidate branch");
        check(diagnostics.rejected_size == 1,
              "undersized synthetic lamp takes the size rejection branch");
        check_diagnostic_json(
            diagnostics_json(detector, diagnostics), "rejected_size",
            diagnostics.rejected_size, "real size rejection");
    }

    {
        auto config = legacy_test_config();
        config.min_tracking_local_contrast = 0.99F;
        auto image = green_blob_image();
        dart::GreenLightDetector detector(config);
        detector.process(image, 1000000);
        const auto diagnostics = detector.last_diagnostics();
        check(diagnostics.detection_ran && diagnostics.seeds_examined == 1,
              "color fixture reaches the legacy halo candidate branch");
        check(diagnostics.rejected_color_contrast == 1,
              "green lamp below the configured local-contrast gate is rejected");
        check_diagnostic_json(
            diagnostics_json(detector, diagnostics), "rejected_color_contrast",
            diagnostics.rejected_color_contrast, "real color-contrast rejection");
    }

    {
        auto config = legacy_test_config();
        config.min_density = 0.5F;
        auto image = sparse_green_blob_image();
        dart::GreenLightDetector detector(config);
        detector.process(image, 1000000);
        const auto diagnostics = detector.last_diagnostics();
        check(diagnostics.detection_ran && diagnostics.seeds_examined == 1,
              "sparse fixture reaches the legacy halo candidate branch");
        check(diagnostics.rejected_shape_support == 1,
              "sparse connected green shape takes the support rejection branch");
        check_diagnostic_json(
            diagnostics_json(detector, diagnostics), "rejected_shape_support",
            diagnostics.rejected_shape_support, "real shape-support rejection");
    }
}

void test_real_capture_cone_association_and_confirmation_rejections()
{
    {
        auto config = legacy_test_config();
        config.enable_capture_cone = true;
        config.capture_cone_deg = 1.0F;
        config.camera_model.fx = 400.0F;
        config.camera_model.fy = 400.0F;
        config.camera_model.principal_x = 48.0F;
        config.camera_model.principal_y = 36.0F;
        auto image = green_blob_image_at(78, 33, 5, 5);
        dart::GreenLightDetector detector(config);
        detector.process(image, 1000000);
        const auto diagnostics = detector.last_diagnostics();
        check(diagnostics.detection_ran && diagnostics.rejected_capture_cone == 1,
              "off-axis candidate takes the capture-cone rejection branch");
        check(detector.last_candidates().size() == 1 &&
                  !detector.last_candidates().front().inside_capture_cone,
              "capture-cone rejection retains the candidate as out-of-cone evidence");
        check_diagnostic_json(
            diagnostics_json(detector, diagnostics), "rejected_capture_cone",
            diagnostics.rejected_capture_cone, "real capture-cone rejection");
    }

    {
        auto config = legacy_test_config();
        config.confirm_window = 1;
        config.confirm_hits = 1;
        config.gate_min_px = 1.0F;
        config.gate_max_px = 1.0F;
        config.gate_size_factor = 0.0F;
        auto first_image = green_blob_image();
        dart::GreenLightDetector detector(config);
        const auto first = detector.process(first_image, 1000000);
        check(first.valid && first.state == dart::TrackState::Tracking,
              "first real candidate confirms the association fixture track");

        auto far_image = green_blob_image_at(70, 32, 8, 8);
        detector.process(far_image, 1016667);
        const auto diagnostics = detector.last_diagnostics();
        check(diagnostics.detection_ran && diagnostics.rejected_association == 1,
              "distant candidate takes the confirmed-track association rejection branch");
        check(diagnostics.candidates_accepted == 0,
              "association rejection prevents the distant candidate from reaching score selection");
        check_diagnostic_json(
            diagnostics_json(detector, diagnostics), "rejected_association",
            diagnostics.rejected_association, "real association rejection");
    }

    {
        auto config = legacy_test_config();
        auto image = green_blob_image();
        dart::GreenLightDetector detector(config);
        const auto result = detector.process(image, 1000000);
        const auto diagnostics = detector.last_diagnostics();
        check(result.state == dart::TrackState::Candidate && !result.valid,
              "single real hit remains an unconfirmed candidate");
        check(diagnostics.candidates_accepted == 1 &&
                  diagnostics.rejected_confirmation == 1,
              "unconfirmed selected candidate takes the confirmation rejection branch");
        check(!detector.last_candidates().empty() &&
                  detector.last_candidates().front().selected,
              "confirmation rejection follows actual candidate selection");
        check_diagnostic_json(
            diagnostics_json(detector, diagnostics), "rejected_confirmation",
            diagnostics.rejected_confirmation, "real confirmation rejection");
    }
}

void test_skipped_detection_clears_diagnostics()
{
    auto config = legacy_test_config();
    config.classical_interval_frames = 2;
    config.min_halo_size_px = 9.0F;
    dart::GreenLightDetector detector(config);

    auto first_image = green_blob_image();
    detector.process(first_image, 1000000);
    const auto first = detector.last_diagnostics();
    check(first.source_frame == 0 && first.detection_ran &&
              first.rejected_size == 1,
          "first scheduled frame records its real size rejection");

    auto skipped_image = green_blob_image();
    detector.process(skipped_image, 1016667);
    const auto skipped = detector.last_diagnostics();
    check(skipped.source_frame == 1 && !skipped.detection_ran,
          "interleaved frame is reported as a scheduled detection skip");
    check(skipped.seeds_examined == 0 && skipped.candidates_accepted == 0 &&
              skipped.rejected_no_seed == 0 && skipped.rejected_size == 0 &&
              skipped.rejected_color_contrast == 0 &&
              skipped.rejected_shape_support == 0 &&
              skipped.rejected_score == 0 &&
              skipped.rejected_capture_cone == 0 &&
              skipped.rejected_association == 0 &&
              skipped.rejected_confirmation == 0,
          "skipped frame clears every per-detection diagnostic counter");
    check_diagnostic_json(
        diagnostics_json(detector, skipped), "rejected_size", 0,
        "skipped-frame diagnostics");

    auto third_image = green_blob_image();
    detector.process(third_image, 1033334);
    const auto third = detector.last_diagnostics();
    check(third.source_frame == 2 && third.detection_ran &&
              third.rejected_size == 1,
          "next scheduled frame starts a fresh diagnostic count");
}

}  // namespace

int main()
{
    test_candidate_sources_and_appearance_json();
    test_highfps_disabled_logging_omits_new_fields();
    test_all_diagnostic_fields_are_forwarded_to_json();
    test_default_json_has_no_diagnostic_section();
    test_synthetic_frames_count_real_rejections();
    test_real_size_color_and_shape_rejections();
    test_real_capture_cone_association_and_confirmation_rejections();
    test_skipped_detection_clears_diagnostics();
    if (failures != 0) {
        std::cerr << failures << " candidate diagnostics failures\n";
        return 1;
    }
    std::cout << "Candidate diagnostics contract tests passed\n";
    return 0;
}
