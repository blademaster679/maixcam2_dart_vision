#include "dart/approach_pipeline.hpp"
#include "dart/async_green_fusion.hpp"
#include "dart/async_log.hpp"
#include "dart/highfps_green.hpp"
#include "dart/roi_scheduler.hpp"
#include "dart/target_json.hpp"
#include "dart/visual_motion.hpp"
#include "dart/fast_center_measurement.hpp"
#include "dart/fast_center_tracker.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

namespace dart {
namespace {
uint64_t clock_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
float ms_since(uint64_t start) {return (clock_us()-start)/1000.f;}
void require(bool value,const char *message) {if(!value)throw std::runtime_error(message);}
// VIN's lazy mapping is not itself a multi-reader operation. Cache either the
// one completed mapping or its exception, with the original DMA lease retained.
class ConcurrentNv21Lease final:public Nv21Frame {
    std::shared_ptr<Nv21Frame> source_;
    std::once_flag once_;
    Nv21View view_;
    std::exception_ptr error_;
public:
    explicit ConcurrentNv21Lease(std::shared_ptr<Nv21Frame> source):source_(std::move(source)) {
        metadata=source_->metadata;
    }
    Nv21View map() override {
        std::call_once(once_,[this]{try{view_=source_->map();view_.validate();
            require(view_.width==1344 && view_.height==760,"unexpected native NV21 dimensions");
        }catch(...){error_=std::current_exception();}});
        if(error_)std::rethrow_exception(error_);
        return view_;
    }
};
}

struct ApproachPipeline::Impl {
    struct ModelJob {
        std::shared_ptr<maix::image::Image> image;
        FrameMetadata source;
        uint64_t generation=0;
        CandidateRoi roi;
    };
    struct MotionFrame {std::shared_ptr<maix::image::Image> image;uint64_t timestamp=0;};
    ApplicationConfig config;
    bool idle,stress;
    PipelineInputSource input_source;
    std::shared_ptr<TargetPoseValidator> validator;
    LatestFrameSlot<Nv21Frame> frames,model_frames;
    LatestFrameSlot<MotionFrame> motion_frames;
    LatestFrameSlot<MotionPrior> motion_results;
    // New registrations and model snapshots must not erase an undelivered
    // real classical point. Its original source identity travels with it.
    ApproachPixelDelivery pixel_sources;
    AsyncLog models;
    std::unique_ptr<AsyncGreenFusion> fusion;
    std::thread vision,output,motion,inference;
    std::atomic<bool> stopped{false},failed_flag{false};
    std::mutex stats_mutex;
    SequenceStats sequence;
    uint64_t first_received=0,last_received=0,last_accepted_seq=0,last_accepted_time=0;
    uint64_t rejected_sources=0;
    std::atomic<uint64_t> vision_count{0},skipped{0},outputs{0},submissions{0},completions{0},rejections{0};
    std::atomic<uint64_t> obsolete_context{0},model_skipped{0},model_stale_crop{0};
    std::atomic<uint64_t> fast_attempts{0},fast_measurements{0},full_verifications{0};
    bool finished=false;

    Impl(const ApplicationConfig &c,bool i,bool s,PipelineInputSource source,
         std::shared_ptr<TargetPoseValidator> model)
        :config(c),idle(i),stress(s),input_source(source),validator(std::move(model)),
         models("models.jsonl") {
        require(config.camera.width==1344 && config.camera.height==760 && config.camera.fps==180 &&
            config.npu.enabled && config.npu.independent_position && config.npu.center_only &&
            config.npu.input_size==320 && validator && !config.target_geometry.pose_enabled &&
            config.detector.classical_interval_frames==1,"invalid independent fusion pipeline configuration");
        fusion=std::make_unique<AsyncGreenFusion>(config,AsyncGreenFusion::Clock{},
            [this](const FusionModelEvent &event){model_observation(event);});
        try {
            vision=std::thread([this]{vision_loop();});
            output=std::thread([this]{output_loop();});
            motion=std::thread([this]{motion_loop();});
            inference=std::thread([this]{model_loop();});
        } catch(...) {
            stopped=true;frames.close();model_frames.close();motion_frames.close();
            if(vision.joinable())vision.join();
            if(output.joinable())output.join();
            if(motion.joinable())motion.join();
            if(inference.joinable())inference.join();
            fusion->finish();throw;
        }
    }
    ~Impl(){finish();}
    bool failed() const {return failed_flag || fusion->failed();}
    void fail(const char *where,const std::exception &error) {
        std::cerr<<where<<": "<<error.what()<<'\n';
        failed_flag=true;stopped=true;frames.close();model_frames.close();motion_frames.close();
    }
    FusionModelEvent infer(ModelJob job) {
        FusionModelEvent event;
        event.source=job.source;event.generation=job.generation;event.roi=job.roi;
        event.inference_started_us=clock_us();
        auto result=validator->validate(*job.image,{0,0,job.image->width(),job.image->height()});
        event.inference_completed_us=clock_us();
        event.inference_ms=(event.inference_completed_us-event.inference_started_us)/1000.f;
        const auto &p=result.keypoints[0];
        event.valid=result.valid && p.valid && std::isfinite(p.x) && std::isfinite(p.y) &&
            p.x>=0 && p.y>=0 && p.x<job.roi.width && p.y<job.roi.height;
        event.confidence=result.confidence;
        if(event.valid)event.center={p.x+job.roi.x,p.y+job.roi.y,true};
        return event;
    }
    void model_observation(const FusionModelEvent &e) {
        ++completions;if(!e.accepted)++rejections;
        const auto snapshot=fusion->latest();
        models<<std::boolalpha<<"{\"source_sequence\":"<<e.source.sequence
            <<",\"source_pts_raw\":"<<e.source.pts_raw<<",\"source_us\":"<<e.source.received_us
            <<",\"generation\":"<<e.generation<<",\"valid\":"<<e.valid
            <<",\"x\":"<<e.center.x<<",\"y\":"<<e.center.y<<",\"confidence\":"<<e.confidence
            <<",\"consistent\":false,\"consistency_available\":false,\"accepted\":"<<e.accepted<<",\"inference_ms\":"<<e.inference_ms
            <<",\"position_applied\":"<<e.position_applied<<",\"identity_retained\":"<<e.identity_retained
            <<",\"inference_started_us\":"<<e.inference_started_us
            <<",\"inference_completed_us\":"<<e.inference_completed_us
            <<",\"consumed_us\":"<<e.consumed_us<<",\"admission_now_us\":"<<e.consumed_us
            <<",\"consumer_source_sequence\":"<<snapshot->target.source_sequence
            <<",\"consume_phase\":\"fusion_owner\",\"rejection_reason\":\""<<e.rejection_reason
            <<"\",\"roi\":["<<e.roi.x<<','<<e.roi.y<<','<<e.roi.width<<','<<e.roi.height<<"]}\n";
        require(bool(models),"model observation log failed");
    }
    void submit(std::shared_ptr<Nv21Frame> frame) {
        require(bool(frame),"null capture frame");
        bool accept;
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            const auto &m=frame->metadata;
            if(!sequence.received)first_received=m.received_us;
            last_received=m.received_us;sequence.observe(m);
            accept=m.received_us && (!last_accepted_time ||
                (m.received_us>last_accepted_time && m.sequence>last_accepted_seq));
            if(accept){last_accepted_seq=m.sequence;last_accepted_time=m.received_us;}
            else ++rejected_sources;
        }
        if(accept) {
            require(fusion->register_frame(frame->metadata),"source registration queue failed");
            auto lease=std::make_shared<ConcurrentNv21Lease>(std::move(frame));
            frames.publish(lease);model_frames.publish(std::move(lease));
        }
    }
    void vision_loop() {
        try {
            GreenLightDetector detector(config.detector,{},config.target_geometry);
            RoiScheduler scheduler(config.detector,config.highfps.green_hz);
            FrameMeasurementSchedule measurement(config.highfps.green_hz,config.camera.fps);
            TimestampSchedule search(config.highfps.search_hz),motion_schedule(config.highfps.motion_hz);
            FastFullVerificationSchedule full_verification(static_cast<uint64_t>(
                std::llround(config.highfps.fast_full_verification_ms*1000.0)));
            AsyncLog trace("measurements.jsonl",8*1024*1024),log("vision.csv");
            log<<"sequence,pts_raw,received_us,started_us,finished_us,search_ran,search_us,roi_convert_us,detect_us,motion_ran,model_submitted,model_confirmed,valid\n";
            std::vector<Point2f> proposals;
            uint64_t generation=0;
            bool force_search=true;
            while(auto frame=frames.wait()) {
                if(stopped)break;
                require(!fusion->failed(),"fusion owner failed");
                const auto started=clock_us();const auto source=frame->metadata;
                if(idle || !measurement.due(source)){++skipped;continue;}
                const auto view=frame->map();view.validate();
                // Resolve expiry before selecting a crop. This waits only for
                // the small owner transaction, never for model inference.
                require(fusion->synchronize(),"source registration transaction failed");
                const auto previous=fusion->latest();
                if(previous->generation!=generation) {
                    generation=previous->generation;detector.reset();
                    scheduler=RoiScheduler(config.detector,config.highfps.green_hz);force_search=true;
                }
                const auto source_position=previous->position.source_snapshot(source.received_us);
                if(!previous->position.source_snapshot_available(source.received_us) ||
                    (previous->position.has_track(clock_us()) && source_position.identity_origin_sequence()!=previous->position.identity_origin_sequence())) {
                    ++skipped;++obsolete_context;continue;
                }
                const auto prediction=source_position.estimate(source.received_us);
                const bool tracked=source_position.has_track(source.received_us);
                const float extent=std::max(prediction.apparent_size,previous->roi_size_hint);
                const auto search_started=clock_us();
                const bool scheduled=search.due(source.received_us);
                const bool search_ran=(force_search && !tracked) ||
                    ((!tracked || prediction.missed_frames>0) && scheduled);
                if(search_ran)proposals=nv21_green_proposals(view);
                force_search=false;
                const float search_ms=ms_since(search_started);
                CandidateRoi roi;
                if(tracked) {
                    const int side=static_cast<int>(std::clamp(extent*2.f,128.f,384.f));
                    roi=source_roi(prediction.center_x,prediction.center_y,side,view.width,view.height);
                } else {
                    detail::TemporalTracker empty(config.detector);
                    roi=scheduler.select(proposals,empty,source.received_us,view.width,view.height).roi;
                }
                // The independent model consumer prepares its own current
                // frame. This loop never schedules or waits for inference.
                const bool submitted=false;const uint64_t submitted_us=0;
                const float model_convert_ms=0;
                MotionPrior prior;
                if(auto ready=motion_results.take())if(ready->timestamp_us<=source.received_us &&
                    source.received_us-ready->timestamp_us<=50000)prior=*ready;
                const bool motion_ran=config.visual_motion.enabled &&
                    (!config.visual_motion.tracking_only || tracked || stress) && motion_schedule.due(source.received_us);
                if(motion_ran) {
                    auto job=std::make_shared<MotionFrame>();job->timestamp=source.received_us;
                    job->image=std::make_shared<maix::image::Image>(view.width/8,view.height/8,maix::image::Format::FMT_RGB888);
                    auto *dest=static_cast<uint8_t*>(job->image->data());
                    for(int y=0;y<view.height;y+=8)for(int x=0;x<view.width;x+=8) {
                        const auto value=static_cast<uint8_t>(std::clamp((298*(view.y[y*view.y_stride+x]-16)+128)>>8,0,255));
                        *dest++=value;*dest++=value;*dest++=value;
                    }
                    motion_frames.publish(job);
                }
                const bool full_verify_due=config.highfps.fast_center && full_verification.due(source.received_us,generation);
                const auto fast_selection=config.highfps.fast_center?
                    select_fast_center(source_position,source.received_us,clock_us(),generation,previous->generation,full_verify_due):FastCenterSelection{};
                bool fast_attempted=false,fast_valid=false;float fast_ms=0,fast_convert_ms=0,convert_ms=0;
                Point2f point;float size=0;TargetEstimate raw;
                const char *measurement_kind="full_v1";
                if(fast_selection.eligible) {
                    fast_attempted=true;++fast_attempts;const auto converted=clock_us();
                    auto image=nv21_rgb_region(view,fast_selection.roi);
                    fast_convert_ms=ms_since(converted);convert_ms+=fast_convert_ms;
                    const auto measuring=clock_us();const auto measured=measure_fast_green(
                        static_cast<const uint8_t*>(image->data()),image->width(),image->height(),
                        fast_selection.anchor_x,fast_selection.anchor_y,fast_selection.gate);
                    fast_ms=ms_since(measuring);fast_valid=measured.valid;
                    if(fast_valid) {
                        ++fast_measurements;
                        point={measured.x+fast_selection.roi.x,measured.y+fast_selection.roi.y,true};
                        raw.timestamp_us=source.received_us;raw.classical_detection_ran=true;
                        raw.classical_detection_ms=fast_ms;raw.pixel_measurement={};
                        measurement_kind="fast_component";roi=fast_selection.roi;
                    } else measurement_kind="full_v1_fallback";
                }
                std::unique_ptr<maix::image::Image> full_image;
                if(!fast_valid) {
                    ++full_verifications;
                    const auto converted=clock_us();full_image=nv21_rgb_region(view,roi);
                    convert_ms+=ms_since(converted);
                }
                frame.reset(); // RGB and motion copies now own all required pixels.
                const auto detection=clock_us();
                if(!fast_valid) {
                    raw=detector.process_region(*full_image,roi,view.width,view.height,source.received_us,prior.valid?&prior:nullptr);
                    full_verification.completed(source.received_us,generation);
                    scheduler.observe(raw.green,source.received_us,raw.classical_detection_ran);
                    for(const auto &candidate:detector.last_candidates())if(candidate.selected) {
                        point={candidate.center_x,candidate.center_y,true};size=candidate.apparent_size;break;
                    }
                }
                const float detection_ms=ms_since(detection)+fast_ms;const auto traditional_finished=clock_us();
                stamp_pixel_measurement_source(raw,source.sequence,source.pts_raw,source.received_us,
                    input_source==PipelineInputSource::Vin?"VIN_SDK_sequence":"cached_video_sequence",
                    input_source==PipelineInputSource::Vin?"VIN_receive_host_monotonic":"cached_video_submit_host_monotonic",true);
                raw.source_metadata_valid=true;raw.source_sequence=source.sequence;
                raw.source_pts_raw=source.pts_raw;raw.source_received_us=source.received_us;
                invalidate_uncalibrated(raw);
                require(fusion->submit_traditional({source,generation,point,size,raw}),"traditional event queue failed");
                require(fusion->synchronize(),"fusion transaction failed");
                const auto snapshot=fusion->latest();
                auto target=snapshot->target;
                // Retrospective source-time estimate is logged separately from
                // the actual wall-clock publications written by output_loop.
                target.source_sequence=source.sequence;target.source_pts_raw=source.pts_raw;
                target.source_received_us=source.received_us;target.source_metadata_valid=true;
                target.timestamp_us=source.received_us;
                const auto prefix=snapshot->position.source_snapshot(source.received_us);
                target.green=prefix.estimate(source.received_us);
                target.position_source_sequence=prefix.measurement_sequence();
                target.position_source_received_us=prefix.measurement_time();
                target.position_measurement_from_model=prefix.measurement_from_model();
                target.position_measurement_fused=prefix.measurement_fused();
                target.model_source_sequence=prefix.model_source_sequence();
                target.model_source_received_us=prefix.model_source_time();
                target.measurement_age_us=target.green.measurement_age_us;target.predicted=target.green.predicted;
                target.model_confirmed=target.model_source_received_us && source.received_us>=target.model_source_received_us &&
                    source.received_us-target.model_source_received_us<=100000 && prefix.has_track(source.received_us);
                const bool fresh=!target.predicted || (target.measurement_age_us<=
                    static_cast<uint64_t>(config.detector.control_prediction_max_age_ms)*1000 &&
                    target.green.missed_frames<=config.detector.control_prediction_max_frames);
                target.valid=target.green.valid && target.model_confirmed && fresh;
                target.state=target.green.state==TrackState::Candidate?SteeringTrackState::Acquiring:
                    (target.green.valid?(target.predicted?SteeringTrackState::Coasting:SteeringTrackState::Tracking):SteeringTrackState::Search);
                target.classical_detection_ran=raw.classical_detection_ran;
                target.classical_detection_ms=raw.classical_detection_ms;
                target.pixel_measurement=raw.pixel_measurement;
                target.align_point={target.green.center_x,target.green.center_y,target.valid};
                target.confidence=target.valid?target.green.confidence:0;
                invalidate_uncalibrated(target);
                pixel_sources.publish(raw);
                const auto finished_at=clock_us();++vision_count;
                trace<<std::boolalpha<<"{\"sequence\":"<<source.sequence<<",\"source_us\":"<<source.received_us
                    <<",\"generation\":"<<snapshot->generation<<",\"traditional\":{\"valid\":"<<point.valid
                    <<",\"x\":"<<point.x<<",\"y\":"<<point.y<<",\"size\":"<<size<<"},\"prior_prediction\":";
                write_green_detection_json(trace,prediction);
                trace<<",\"roi\":["<<roi.x<<','<<roi.y<<','<<roi.width<<','<<roi.height
                    <<"],\"search_ran\":"<<search_ran<<",\"model_submitted\":"<<submitted
                    <<",\"model_crop_reused\":false,\"search_ms\":"<<search_ms<<",\"convert_ms\":"<<convert_ms
                    <<",\"model_convert_ms\":"<<model_convert_ms<<",\"detection_ms\":"<<detection_ms
                    <<",\"measurement_kind\":\""<<measurement_kind<<"\",\"full_verification_ran\":"<<!fast_valid
                    <<",\"full_verify_due\":"<<full_verify_due<<",\"fast_attempted\":"<<fast_attempted
                    <<",\"fast_valid\":"<<fast_valid<<",\"fast_cost_ms\":"<<fast_ms<<",\"fast_convert_ms\":"<<fast_convert_ms
                    <<",\"process_started_us\":"<<started<<",\"traditional_finished_us\":"<<traditional_finished
                    <<",\"model_submitted_us\":"<<submitted_us<<",\"target\":";
                write_target_estimate_json(trace,target);trace<<"}\n";
                log<<source.sequence<<','<<source.pts_raw<<','<<source.received_us<<','<<started<<','<<finished_at
                    <<','<<search_ran<<','<<search_ms*1000<<','<<convert_ms*1000<<','<<detection_ms*1000
                    <<','<<motion_ran<<','<<submitted<<','<<target.model_confirmed<<','<<target.valid<<'\n';
                require(bool(trace)&&bool(log),"vision log failed");
            }
            trace.finish();log.finish();require(bool(trace)&&bool(log),"vision log flush failed");
        }catch(const std::exception &e){fail("approach vision",e);}
    }
    void model_loop() {
        try {
            RoiScheduler scheduler(config.detector,config.camera.fps);
            TimestampSchedule search(config.highfps.search_hz);
            std::vector<Point2f> proposals;
            uint64_t generation=0,last_source=0;
            bool force_search=true;
            while(auto frame=model_frames.wait()) {
                if(stopped)break;
                if(idle){++model_skipped;continue;}
                require(!fusion->failed(),"model fusion owner failed");
                require(fusion->synchronize(),"model source registration failed");
                // Re-take the newest image after waiting for a small owner
                // transaction. The sensor clock never waits for this consumer.
                if(auto newer=model_frames.take()) {
                    frame=std::move(newer);
                    require(fusion->synchronize(),"newest model source registration failed");
                }
                const auto source=frame->metadata;
                if(last_source && source.received_us-last_source<static_cast<uint64_t>(config.npu.interval_ms)*1000U) {
                    ++model_skipped;continue;
                }
                const auto snapshot=fusion->latest();
                const auto position=snapshot->position.source_snapshot(source.received_us);
                if(!snapshot->position.source_snapshot_available(source.received_us) ||
                    (snapshot->position.has_track(clock_us()) && position.identity_origin_sequence()!=snapshot->position.identity_origin_sequence())) {
                    ++model_skipped;continue;
                }
                if(generation!=snapshot->generation) {
                    generation=snapshot->generation;scheduler=RoiScheduler(config.detector,config.camera.fps);force_search=true;
                }
                const auto view=frame->map();
                const auto predicted=position.estimate(source.received_us);
                const bool tracked=position.has_track(source.received_us);
                const bool scheduled=search.due(source.received_us);
                if(!tracked && (force_search || scheduled))proposals=nv21_green_proposals(view);
                force_search=false;
                if(!tracked && proposals.empty()){++model_skipped;continue;}
                CandidateRoi roi;
                if(tracked) {
                    const float size=std::max(predicted.apparent_size,snapshot->roi_size_hint);
                    const int side=static_cast<int>(std::lround(std::clamp(config.npu.roi_size_factor*std::max(1.f,size),
                        static_cast<float>(config.npu.min_roi_size_px),static_cast<float>(config.npu.max_roi_size_px))));
                    roi=source_roi(predicted.center_x,predicted.center_y,side,view.width,view.height);
                } else {
                    detail::TemporalTracker empty(config.detector);
                    roi=scheduler.select(proposals,empty,source.received_us,view.width,view.height).roi;
                }
                auto image=std::shared_ptr<maix::image::Image>(nv21_rgb_region(view,roi));
                frame.reset(); // Release the borrowed DMA/source before SDK inference.
                if(clock_us()-source.received_us>100000){++model_skipped;++model_stale_crop;continue;}
                last_source=source.received_us;++submissions;
                auto event=infer({std::move(image),source,generation,roi});
                require(fusion->submit_model(std::move(event)),"model result delivery failed");
            }
        }catch(const std::exception &e){fail("approach model",e);}
    }
    void motion_loop() {
        try {
            VisualMotionEstimator estimator(config.visual_motion);uint64_t previous=0;
            AsyncLog log("motion.csv",256*1024);log<<"timestamp_us,started_us,finished_us,valid\n";
            while(auto job=motion_frames.wait()) {
                if(stopped)break;
                if(previous && job->timestamp-previous>100000)estimator.reset();
                previous=job->timestamp;
                const auto started=clock_us();
                auto prior=std::make_shared<MotionPrior>(estimator.update(*job->image,job->timestamp));
                prior->image_dx_px*=8;prior->image_dy_px*=8;motion_results.publish(prior);
                log<<job->timestamp<<','<<started<<','<<clock_us()<<','<<prior->valid<<'\n';
            }
            log.finish();require(bool(log),"motion log flush failed");
        }catch(const std::exception &e){fail("approach motion",e);}
    }
    void output_loop() {
        try {
            AsyncLog log("targets.jsonl",8*1024*1024);
            detail::TemporalTracker unused(config.detector);
            TrackContinuityConfig continuity_config;
            if(config.highfps.track_continuity) {
                continuity_config.enabled=true;
                continuity_config.fresh_us=static_cast<uint64_t>(config.detector.control_prediction_max_age_ms)*1000;
                continuity_config.max_age_us=static_cast<uint64_t>(config.highfps.track_coast_max_age_ms)*1000;
            }
            TrackContinuity continuity(continuity_config);
            uint64_t tick=0;const auto origin=std::chrono::steady_clock::now();
            while(!stopped) {
                const auto snapshot=fusion->latest();const auto now=clock_us();
                auto target=predict_full180_output(snapshot->target,unused,config,now,&snapshot->position);
                pixel_sources.transfer(target,now);
                continuity.ingest({now,snapshot->generation,target.position_source_sequence,
                    target.position_source_received_us,target.model_source_received_us,
                    target.valid,target.green.valid,target.model_confirmed,
                    target.green.center_x,target.green.center_y,target.green.apparent_size});
                target.track=continuity.at(now);
                {std::lock_guard<std::mutex> lock(stats_mutex);
                    target.upstream_missing=sequence.missing;target.upstream_duplicate=sequence.duplicate;target.upstream_reversed=sequence.reversed;}
                target.application_dropped=frames.stats().replaced+skipped.load();
                const char *extra=input_source==PipelineInputSource::Vin?
                    ",\"timestamp_source\":\"host_monotonic_output\",\"measurement_timestamp_source\":\"VIN_receive_host_monotonic\",\"exposure_age_valid\":false":
                    ",\"timestamp_source\":\"host_monotonic_output\",\"measurement_timestamp_source\":\"cached_video_submit_host_monotonic\",\"exposure_age_valid\":false,\"replay_diagnostic_only\":true";
                const auto context=std::string(extra)+",\"fusion_snapshot_source_sequence\":"+
                    std::to_string(snapshot->target.source_sequence)+",\"fusion_snapshot_received_us\":"+
                    std::to_string(snapshot->target.source_received_us)+",\"fusion_generation\":"+
                    std::to_string(snapshot->generation)+",\"fusion_snapshot_version\":"+
                    std::to_string(snapshot->stats.snapshots);
                write_target_estimate_json(log,target,nullptr,context.c_str());log<<'\n';++outputs;
                require(bool(log),"output log failed");
                const auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-origin).count();
                tick=std::max(tick+1,static_cast<uint64_t>(elapsed)*180/1000000+1);
                std::this_thread::sleep_until(origin+std::chrono::microseconds((tick*1000000+179)/180));
            }
            log.finish();require(bool(log),"output log flush failed");
        }catch(const std::exception &e){fail("approach output",e);}
    }
    void finish() {
        if(finished)return;
        finished=true;
        stopped=true;frames.close();model_frames.close();
        if(vision.joinable())vision.join();
        motion_frames.close();if(motion.joinable())motion.join();
        if(output.joinable())output.join();
        pixel_sources.close();
        if(inference.joinable())inference.join();
        fusion->finish();models.finish();if(!models || fusion->failed())failed_flag=true;
        const auto fs=frames.stats();const auto fu=fusion->stats();const auto px=pixel_sources.stats();const auto mf=model_frames.stats();
        std::lock_guard<std::mutex> lock(stats_mutex);
        std::ofstream summary("business.json");
        summary<<std::boolalpha<<"{\"input_source\":\""<<(input_source==PipelineInputSource::Vin?"vin":"nv21_cached_video")
            <<"\",\"async_fusion\":true,\"received\":"<<sequence.received<<",\"slot_replaced\":"<<fs.replaced
            <<",\"scheduled_skipped\":"<<skipped<<",\"shutdown_discarded\":"<<fs.shutdown_discarded<<",\"slot_taken\":"<<fs.taken
            <<",\"upstream_missing\":"<<sequence.missing<<",\"upstream_duplicate\":"<<sequence.duplicate
            <<",\"upstream_reversed\":"<<sequence.reversed<<",\"pts_nonincreasing\":"<<sequence.pts_reversed
            <<",\"rejected_source_frames\":"<<rejected_sources<<",\"vision_frames\":"<<vision_count
            <<",\"green_detection_calls\":"<<vision_count<<",\"armor_detection_calls\":0,\"model_submissions\":"<<submissions
            <<",\"model_completions\":"<<completions<<",\"model_rejected_stale_or_generation\":"<<rejections
            <<",\"control_outputs\":"<<outputs<<",\"requested_green_hz\":"<<config.highfps.green_hz
            <<",\"requested_armor_hz\":0,\"requested_search_hz\":"<<config.highfps.search_hz
            <<",\"requested_motion_hz\":"<<config.highfps.motion_hz<<",\"first_received_us\":"<<first_received
            <<",\"last_received_us\":"<<last_received<<",\"fusion_expirations\":"<<fu.expirations
            <<",\"fusion_acquisitions\":"<<fu.acquisitions<<",\"traditional_rejected\":"<<fu.traditional_rejected
            <<",\"pixel_measurements_queued\":"<<px.published<<",\"pixel_measurements_replaced\":"<<px.replaced
            <<",\"pixel_measurements_shutdown_discarded\":"<<px.shutdown_discarded
            <<",\"model_slot_replaced\":"<<mf.replaced<<",\"model_slot_taken\":"<<mf.taken
            <<",\"model_slot_shutdown_discarded\":"<<mf.shutdown_discarded
            <<",\"model_skipped\":"<<model_skipped<<",\"model_stale_crop_skipped\":"<<model_stale_crop
            <<",\"obsolete_context_skipped\":"<<obsolete_context
            <<",\"fast_full_verification_us\":"<<std::llround(config.highfps.fast_full_verification_ms*1000.0)
            <<",\"maneuver_velocity_correction\":"<<config.detector.center_filter.maneuver_velocity_correction
            <<",\"fast_center\":"<<config.highfps.fast_center<<",\"fast_attempts\":"<<fast_attempts
            <<",\"fast_measurements\":"<<fast_measurements<<",\"full_verifications\":"<<full_verifications
            <<",\"failed\":"<<failed()<<"}\n";
        if(!summary)failed_flag=true;
    }
};

ApproachPipeline::ApproachPipeline(const ApplicationConfig &config,bool idle,bool stress,
    PipelineInputSource source,std::shared_ptr<TargetPoseValidator> validator)
    :impl_(std::make_unique<Impl>(config,idle,stress,source,std::move(validator))){}
ApproachPipeline::~ApproachPipeline()=default;
void ApproachPipeline::submit(std::shared_ptr<Nv21Frame> frame){impl_->submit(std::move(frame));}
void ApproachPipeline::finish(){impl_->finish();}
bool ApproachPipeline::failed() const{return impl_->failed();}
}
