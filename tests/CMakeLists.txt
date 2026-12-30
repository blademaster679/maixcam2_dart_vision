cmake_minimum_required(VERSION 3.13)
project(dart_green_detector_host_tests LANGUAGES CXX)

enable_testing()

# Several tests do their work inside assert(); keep it active in Release builds.
add_compile_options(-UNDEBUG)

set(HOST_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/host_sources")
file(MAKE_DIRECTORY "${HOST_SOURCE_DIR}")
configure_file(../main/src/config.cpp "${HOST_SOURCE_DIR}/config.cpp" COPYONLY)
configure_file(../main/src/green_detector.cpp "${HOST_SOURCE_DIR}/green_detector.cpp" COPYONLY)
configure_file(../main/src/green_detector_core.cpp "${HOST_SOURCE_DIR}/green_detector_core.cpp" COPYONLY)
configure_file(../main/src/target_fusion.cpp "${HOST_SOURCE_DIR}/target_fusion.cpp" COPYONLY)
configure_file(../main/src/target_json.cpp "${HOST_SOURCE_DIR}/target_json.cpp" COPYONLY)
configure_file(../main/src/visual_motion.cpp "${HOST_SOURCE_DIR}/visual_motion.cpp" COPYONLY)

add_executable(green_detector_tests
    test_green_detector.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(green_detector_tests PRIVATE cxx_std_17)
target_include_directories(green_detector_tests PRIVATE
    stubs
    ../main/include
)
target_compile_definitions(green_detector_tests PRIVATE
    TEST_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)

if(MSVC)
    target_compile_options(green_detector_tests PRIVATE /W4)
else()
    target_compile_options(green_detector_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME green_detector_tests COMMAND green_detector_tests)

find_package(Threads REQUIRED)
add_executable(async_frame_tests test_async_frame.cpp)
target_compile_features(async_frame_tests PRIVATE cxx_std_17)
target_include_directories(async_frame_tests PRIVATE ../main/include)
target_link_libraries(async_frame_tests PRIVATE Threads::Threads)
add_test(NAME async_frame_tests COMMAND async_frame_tests)

target_link_libraries(green_detector_tests PRIVATE Threads::Threads)

add_executable(roi_scheduler_tests
    test_roi_scheduler.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(roi_scheduler_tests PRIVATE cxx_std_17)
target_include_directories(roi_scheduler_tests PRIVATE stubs ../main/include)
target_link_libraries(roi_scheduler_tests PRIVATE Threads::Threads)
add_test(NAME roi_scheduler_tests COMMAND roi_scheduler_tests)

add_executable(green_only_tests
    test_green_only.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(green_only_tests PRIVATE cxx_std_17)
target_include_directories(green_only_tests PRIVATE stubs ../main/include)
target_link_libraries(green_only_tests PRIVATE Threads::Threads)
add_test(NAME green_only_tests COMMAND green_only_tests)

# Optional vendor ABI mocks; no board libraries are linked or executed.
set(AX_SDK_INCLUDE "" CACHE PATH "Device-matched MSP public include directory")
if(AX_SDK_INCLUDE)
    add_executable(vin_nv21_frame_tests test_vin_nv21_frame.cpp)
    target_compile_features(vin_nv21_frame_tests PRIVATE cxx_std_17)
    target_include_directories(vin_nv21_frame_tests PRIVATE stubs ../main/include "${AX_SDK_INCLUDE}")
    target_link_libraries(vin_nv21_frame_tests PRIVATE Threads::Threads)
    add_test(NAME vin_nv21_frame_tests COMMAND vin_nv21_frame_tests)
endif()

add_executable(async_log_tests test_async_log.cpp)
target_compile_features(async_log_tests PRIVATE cxx_std_17)
target_include_directories(async_log_tests PRIVATE ../main/include)
target_link_libraries(async_log_tests PRIVATE Threads::Threads)
add_test(NAME async_log_tests COMMAND async_log_tests)

add_executable(lamp_appearance_tests
    test_lamp_appearance.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(lamp_appearance_tests PRIVATE cxx_std_17)
target_include_directories(lamp_appearance_tests PRIVATE stubs ../main/include)
target_link_libraries(lamp_appearance_tests PRIVATE Threads::Threads)
add_test(NAME lamp_appearance_tests COMMAND lamp_appearance_tests)

add_executable(nv21_proposals_tests
    test_nv21_proposals.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(nv21_proposals_tests PRIVATE cxx_std_17)
target_include_directories(nv21_proposals_tests PRIVATE stubs ../main/include)
target_link_libraries(nv21_proposals_tests PRIVATE Threads::Threads)
add_test(NAME nv21_proposals_tests COMMAND nv21_proposals_tests)

add_executable(highfps_model_tests
    test_highfps_model.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(highfps_model_tests PRIVATE cxx_std_17)
target_include_directories(highfps_model_tests PRIVATE stubs ../main/include)
target_link_libraries(highfps_model_tests PRIVATE Threads::Threads)
add_test(NAME highfps_model_tests COMMAND highfps_model_tests)

add_executable(position_fusion_tests test_position_fusion.cpp)
target_compile_features(position_fusion_tests PRIVATE cxx_std_17)
target_include_directories(position_fusion_tests PRIVATE stubs ../main/include)
add_test(NAME position_fusion_tests COMMAND position_fusion_tests)

add_executable(async_green_fusion_tests test_async_green_fusion.cpp)
target_compile_features(async_green_fusion_tests PRIVATE cxx_std_17)
target_include_directories(async_green_fusion_tests PRIVATE stubs ../main/include)
target_link_libraries(async_green_fusion_tests PRIVATE Threads::Threads)
add_test(NAME async_green_fusion_tests COMMAND async_green_fusion_tests)

add_executable(fast_center_measurement_tests test_fast_center_measurement.cpp)
target_compile_features(fast_center_measurement_tests PRIVATE cxx_std_17)
target_include_directories(fast_center_measurement_tests PRIVATE ../main/include)
add_test(NAME fast_center_measurement_tests COMMAND fast_center_measurement_tests)

add_executable(latest_worker_tests test_latest_worker.cpp)
target_compile_features(latest_worker_tests PRIVATE cxx_std_17)
target_include_directories(latest_worker_tests PRIVATE ../main/include)
target_link_libraries(latest_worker_tests PRIVATE Threads::Threads)
add_test(NAME latest_worker_tests COMMAND latest_worker_tests)

add_executable(center_kalman_tests test_center_kalman.cpp)
target_compile_features(center_kalman_tests PRIVATE cxx_std_17)
target_include_directories(center_kalman_tests PRIVATE ../main/include)
add_test(NAME center_kalman_tests COMMAND center_kalman_tests)

add_executable(predictive_center_tests test_predictive_center.cpp)
target_compile_features(predictive_center_tests PRIVATE cxx_std_17)
target_include_directories(predictive_center_tests PRIVATE ../main/include)
add_test(NAME predictive_center_tests COMMAND predictive_center_tests)

add_executable(model_confirmation_gate_tests test_model_confirmation_gate.cpp)
target_compile_features(model_confirmation_gate_tests PRIVATE cxx_std_17)
target_include_directories(model_confirmation_gate_tests PRIVATE ../main/include)
add_test(NAME model_confirmation_gate_tests COMMAND model_confirmation_gate_tests)

add_executable(pixel_measurement_tests
    test_pixel_measurement.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(pixel_measurement_tests PRIVATE cxx_std_17)
target_include_directories(pixel_measurement_tests PRIVATE stubs ../main/include)
target_link_libraries(pixel_measurement_tests PRIVATE Threads::Threads)
add_test(NAME pixel_measurement_tests COMMAND pixel_measurement_tests)

add_executable(center_continuity_tests test_center_continuity.cpp)
target_compile_features(center_continuity_tests PRIVATE cxx_std_17)
target_include_directories(center_continuity_tests PRIVATE ../main/include)
add_test(NAME center_continuity_tests COMMAND center_continuity_tests)

add_executable(approach_pipeline_tests
    test_approach_pipeline.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp"
)
target_compile_features(approach_pipeline_tests PRIVATE cxx_std_17)
target_include_directories(approach_pipeline_tests PRIVATE stubs ../main/include)
target_link_libraries(approach_pipeline_tests PRIVATE Threads::Threads)
add_test(NAME approach_pipeline_tests COMMAND approach_pipeline_tests)

add_executable(nv21_rgb_kernel_tests test_nv21_rgb_kernel.cpp)
target_compile_features(nv21_rgb_kernel_tests PRIVATE cxx_std_17)
target_include_directories(nv21_rgb_kernel_tests PRIVATE ../main/include)
add_test(NAME nv21_rgb_kernel_tests COMMAND nv21_rgb_kernel_tests)

add_executable(fast_center_policy_tests test_fast_center_policy.cpp)
target_compile_features(fast_center_policy_tests PRIVATE cxx_std_17)
target_include_directories(fast_center_policy_tests PRIVATE stubs ../main/include)
target_link_libraries(fast_center_policy_tests PRIVATE Threads::Threads)
add_test(NAME fast_center_policy_tests COMMAND fast_center_policy_tests)

add_executable(fast_center_pipeline_tests
    test_fast_center_pipeline.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/config.cpp"
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp")
target_compile_features(fast_center_pipeline_tests PRIVATE cxx_std_17)
target_include_directories(fast_center_pipeline_tests PRIVATE stubs ../main/include)
target_link_libraries(fast_center_pipeline_tests PRIVATE Threads::Threads)
add_test(NAME fast_center_pipeline_tests COMMAND fast_center_pipeline_tests)

add_executable(track_continuity_tests test_track_continuity.cpp)
target_compile_features(track_continuity_tests PRIVATE cxx_std_17)
target_include_directories(track_continuity_tests PRIVATE ../main/include)
add_test(NAME track_continuity_tests COMMAND track_continuity_tests)
add_executable(candidate_diagnostics_tests
    test_candidate_diagnostics.cpp
    ../main/src/nv21_pipeline.cpp
    ../main/src/approach_pipeline.cpp
    ../main/src/highfps_green.cpp
    "${HOST_SOURCE_DIR}/green_detector.cpp"
    "${HOST_SOURCE_DIR}/green_detector_core.cpp"
    "${HOST_SOURCE_DIR}/target_fusion.cpp"
    "${HOST_SOURCE_DIR}/target_json.cpp"
    "${HOST_SOURCE_DIR}/visual_motion.cpp")
target_compile_features(candidate_diagnostics_tests PRIVATE cxx_std_17)
target_include_directories(candidate_diagnostics_tests PRIVATE stubs ../main/include)
target_link_libraries(candidate_diagnostics_tests PRIVATE Threads::Threads)
add_test(NAME candidate_diagnostics_tests COMMAND candidate_diagnostics_tests)
