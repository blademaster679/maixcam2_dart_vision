#include "dart/green_detector.hpp"
#include "dart/target_json.hpp"
#include <sstream>
#include <stdexcept>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

namespace {
constexpr float pi = 3.14159265358979323846F;
int failures = 0;
void check(bool condition, const std::string &message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; ++failures; }
}

dart::DetectorConfig green_config() {
    dart::DetectorConfig config;
    config.enable_normalized_multiscale = false;
    config.enable_capture_cone = false;
    config.confirm_hits = 1;
    config.min_candidate_score = 0.1F;
    config.min_tracking_score = 0.1F;
    config.prediction_max_age_ms = 110;
    return config;
}
dart::ArmorConfig armor_config() {
    dart::ArmorConfig config;
    config.min_green_size_px = 1;
    // Exercise exposure scaling above the configurable sensor-noise floor.
    config.min_brightness = 0.025F;
    config.align_blend_ms = 0;
    return config;
}

void paint_bar(maix::image::Image &image, float cx, float cy,
               float angle, float length, float width, float exposure) {
    const float dx = std::sin(angle), dy = std::cos(angle);
    const float rx = dy, ry = -dx;
    const int radius = static_cast<int>(std::ceil((length + width) / 2)) + 1;
    for (int y = static_cast<int>(cy) - radius; y <= cy + radius; ++y)
        for (int x = static_cast<int>(cx) - radius; x <= cx + radius; ++x) {
            const float px = x - cx, py = y - cy;
            if (std::fabs(px * dx + py * dy) <= length / 2 &&
                std::fabs(px * rx + py * ry) <= width / 2)
                image.set_pixel(x, y, static_cast<uint8_t>(240 * exposure),
                    static_cast<uint8_t>(24 * exposure), static_cast<uint8_t>(15 * exposure));
        }
}

// Known green blobs isolate removed armor behavior from green candidate extraction.
// The separate lamp_appearance tests exercise the production RGB frontend.
maix::image::Image scene(float degrees = 0, float scale = 1, float exposure = 1,
                         bool bars = true, bool lamp = true,
                         int size = 320, float gx = 160, float gy = 160) {
    maix::image::Image image(size, size);
    const auto background = static_cast<uint8_t>(6 * exposure);
    image.fill_rect(0, 0, size, size, background, background, background);
    const float angle = degrees * pi / 180;
    const float dx = std::sin(angle), dy = std::cos(angle);
    const float rx = dy, ry = -dx;
    const float cx = gx - 58 * scale * dx, cy = gy - 58 * scale * dy;
    if (bars) for (float side : {-1.0F, 1.0F})
        paint_bar(image, cx + side * 26 * scale * rx, cy + side * 26 * scale * ry,
                  angle, 32 * scale, 5 * scale, exposure);
    if (lamp) {
        const int radius = std::max(2, static_cast<int>(4 * scale));
        image.fill_rect(static_cast<int>(gx) - radius, static_cast<int>(gy) - radius,
                        2 * radius, 2 * radius, 5, 245, 8);
        image.set_blobs({maix::image::Blob(static_cast<int>(gx) - radius,
            static_cast<int>(gy) - radius, 2 * radius, 2 * radius, gx, gy)}, {});
    }
    return image;
}

dart::TargetEstimate region(dart::GreenLightDetector &detector, maix::image::Image &image,
                            uint64_t timestamp, bool scan = true) {
    return detector.process_region(image, {0, 0, image.width(), image.height()},
        image.width(), image.height(), timestamp, nullptr, false, scan);
}


void require_green_only(const dart::TargetEstimate &t) {
    check(!t.armor_detection_ran && !t.armor.valid && !t.pose.valid &&
          t.armor_source_received_us == 0, "no measured or inferred armor is emitted");
    check(t.steering_mode == dart::SteeringMode::LampApproach, "align never changes target type");
    if (t.green.valid) {
        check(t.align_point.valid && t.align_point.x == t.green.center_x &&
              t.align_point.y == t.green.center_y, "align stays on the green tracking output");
        check(t.confidence == t.green.confidence, "confidence has no absent armor penalty");
    }
}

void test_bars_cannot_move_align_or_change_green_tracking() {
    for (float angle : {0.f, 45.f, 90.f, 180.f}) {
        auto cfg = green_config();
        dart::GreenLightDetector full(cfg, armor_config());
        dart::GreenLightDetector green(cfg);
        for (int n = 0; n < 12; ++n) {
            auto image = scene(angle, 1.f, 1.f, n % 3 != 0, n < 8, 320, 150.f + n, 160.f);
            const uint64_t timestamp = 1000000 + n * 11112;
            const auto reference = green.process(image, timestamp);
            const auto output = full.process(image, timestamp, nullptr);
            require_green_only(output);
            check(output.green.center_x == reference.center_x &&
                  output.green.center_y == reference.center_y &&
                  output.green.valid == reference.valid &&
                  output.green.predicted == reference.predicted &&
                  output.green.measurement_age_us == reference.measurement_age_us,
                  "removing bars preserves actual green measurements and prediction lifecycle");
        }
    }
}

void test_legacy_force_scan_and_roi_translation() {
    auto cfg=green_config();
    dart::GreenLightDetector detector(cfg, armor_config());
    auto image=scene();
    for (int n=0;n<8;++n) {
        auto t=detector.process_region(image,{400,200,320,320},1344,760,
                                      1000000+n*11112,nullptr,true,true);
        require_green_only(t);
        check(t.green.valid && std::abs(t.green.center_x-560)<1 &&
              std::abs(t.green.center_y-360)<1,
              "forced legacy flags cannot revive bars; ROI output remains in source pixels");
    }
    auto bars_only=scene(0,1,1,true,false);
    detector.reset();
    require_green_only(region(detector,bars_only,2000000));
    check(!region(detector,bars_only,2011112).valid,"bars without a lamp cannot form a target");
}

class Model final : public dart::TargetPoseValidator {
public:
    bool positive=true;
    dart::PoseValidation validate(maix::image::Image &,const dart::CandidateRoi &) override {
        dart::PoseValidation result;result.valid=positive;result.confidence=.95f;
        result.keypoints={{{160,160,true},{134,86,true},{134,118,true},
                           {186,86,true},{186,118,true}}};
        return result;
    }
};

void test_model_confirmation_has_no_armor_bypass() {
    auto model=std::make_shared<Model>();
    auto cfg=green_config();dart::NpuConfig npu;npu.enabled=true;npu.center_only=true;
    auto legacy=armor_config();legacy.expected_color=dart::ArmorColor::Unknown;
    dart::GreenLightDetector detector(cfg,legacy,{},npu,model);
    auto image=scene();dart::TargetEstimate t;
    for (int n=0;n<10;++n) {
        t=detector.process(image,1000000+n*16667,nullptr);require_green_only(t);
    }
    check(t.safe_for_control,"lamp identity does not require a legacy armor color");
    model->positive=false;
    for (int n=10;n<14;++n) {
        t=detector.process(image,1000000+n*16667,nullptr);require_green_only(t);
    }
    check(t.green.valid && !t.safe_for_control,"visible bars cannot bypass rejected model identity");
    std::ostringstream output;dart::write_target_estimate_json(output,t);
    check(output.str().find("\"target_kind\":\"green_lamp\"")!=std::string::npos &&
          output.str().find("\"align_reference\":\"green_lamp\"")!=std::string::npos &&
          output.str().find("\"armor_detection_ran\":false")!=std::string::npos,
          "serialized output identifies a green lamp and retains invalid compatibility fields");
}

void test_unsupported_pose_is_explicit() {
    dart::TargetGeometryConfig geometry;geometry.pose_enabled=true;
    bool rejected=false;
    try {dart::GreenLightDetector detector(green_config(),{},geometry);}
    catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"removed pose cannot be silently enabled");
    dart::NpuConfig npu;npu.enabled=true;npu.center_only=false;rejected=false;
    try {dart::GreenLightDetector detector(green_config(),{}, {},npu);}
    catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"unsupervised model endpoints cannot be enabled");
}
} // namespace
int main() {
    test_bars_cannot_move_align_or_change_green_tracking();
    test_legacy_force_scan_and_roi_translation();
    test_model_confirmation_has_no_armor_bypass();
    test_unsupported_pose_is_explicit();
    if(failures){std::cerr<<failures<<" failures\n";return 1;}
    std::cout<<"green-only tests passed\n";
}
