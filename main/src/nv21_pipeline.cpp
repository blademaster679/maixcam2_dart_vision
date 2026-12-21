#include "dart/nv21_pipeline.hpp"
#include "dart/async_log.hpp"
#include "dart/target_json.hpp"
#include "dart/visual_motion.hpp"
#include "dart/highfps_green.hpp"
#include "dart/approach_pipeline.hpp"
#include "dart/nv21_rgb_kernel.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>

namespace dart {
namespace {
uint64_t monotonic_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint8_t clip(int v) { return static_cast<uint8_t>(std::clamp(v,0,255)); }
void rgb(int y, int v, int u, uint8_t *p) {
    detail::nv21_rgb_pixel(y,v,u,p);
}
}
void Nv21View::validate() const {
    if (!y || !vu || width<=0 || height<=0 || width%2 || height%2 ||
        y_stride<width || vu_stride<width) throw std::invalid_argument("invalid NV21 planes");
}
CandidateRoi source_roi(float x,float y,int size,int w,int h) {
    if(w<=0 || h<=0 || size<=0 || !std::isfinite(x) || !std::isfinite(y))
        throw std::invalid_argument("invalid ROI dimensions/center");
    const int rw=std::min(size,w), rh=std::min(size,h);
    return {static_cast<int>(std::clamp(std::floor(x-rw/2),0.0F,static_cast<float>(w-rw))),
            static_cast<int>(std::clamp(std::floor(y-rh/2),0.0F,static_cast<float>(h-rh))),rw,rh};
}
std::vector<Point2f> nv21_green_proposals(const Nv21View &v) {
    v.validate();
    // Search on the native 2x2 chroma grid. A strict green surplus penalizes
    // yellow/cyan surfaces which can score highly under 2G-R-B. This is only
    // proposal ranking: RGB appearance verification still decides lamp validity.
    struct Peak { int score=0,x=0,y=0; };
    const int width=v.width/2, height=v.height/2;
    const int cols=(v.width+63)/64, rows=(v.height+63)/64;
    std::vector<uint8_t> response(static_cast<std::size_t>(width)*height,0);
    std::vector<uint8_t> brightest(response.size(),0);
    for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
        const auto *uv=v.vu+y*v.vu_stride+2*x;
        if(uv[0]>=128 || uv[1]>=128) continue;
        int best_y=0,offset=0;
        for(int dy=0;dy<2;++dy) for(int dx=0;dx<2;++dx) {
            const int l=v.y[(2*y+dy)*v.y_stride+2*x+dx];
            if(l>best_y){best_y=l;offset=dy*2+dx;}
        }
        uint8_t color[3];rgb(best_y,uv[0],uv[1],color);
        const int green=color[1]-std::max(color[0],color[2]);
        if(color[1]<40 || green<8 || 2*color[1]-color[0]-color[2]<35 ||
           100*color[1]<42*(color[0]+color[1]+color[2])) continue;
        response[y*width+x]=static_cast<uint8_t>(green);
        brightest[y*width+x]=static_cast<uint8_t>(offset);
    }
    // A fixed shortlist bounds the expensive ring work even on dense texture:
    // one local peak per 32px cell, then the existing final 64px tile budget.
    const int fine_cols=(v.width+31)/32, fine_rows=(v.height+31)/32;
    std::vector<Peak> shortlist(fine_cols*fine_rows);
    for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
        const int value=response[y*width+x];
        if(!value) continue;
        // Reject flat interiors and non-maxima before the multi-scale checks.
        // Keep plateau boundaries so a small uniformly lit LED still proposes.
        bool maximum=true,has_lower=false;
        for(int dy=-1;dy<=1 && maximum;++dy) for(int dx=-1;dx<=1;++dx) {
            const int xx=x+dx,yy=y+dy;
            if(xx<0 || yy<0 || xx>=width || yy>=height) continue;
            const int neighbor=response[yy*width+xx];
            if(neighbor>value){maximum=false;break;}
            has_lower=has_lower || neighbor<value;
        }
        if(!maximum || !has_lower) continue;
        auto &peak=shortlist[(y/16)*fine_cols+x/16];
        if(value>peak.score) peak={value,x,y};
    }
    std::vector<Peak> tiles(cols*rows);
    for(const auto &peak:shortlist) {
        if(!peak.score) continue;
        const int x=peak.x,y=peak.y,value=peak.score;
        int local_contrast=0;
        // 4/8/16/32 source-pixel radii. At least 7/8 surrounding directions
        // must be less green, unlike a flat region or straight surface edge.
        // The ring reaches beyond a saturated white core and its green fringe.
        for(const int radius:{2,4,8,16}) {
            const int diagonal=std::max(1,static_cast<int>(std::lround(radius*0.70710678)));
            const int dx[]={radius,diagonal,0,-diagonal,-radius,-diagonal,0,diagonal};
            const int dy[]={0,diagonal,radius,diagonal,0,-diagonal,-radius,-diagonal};
            int valid=0,support=0,contrast=0;
            for(int k=0;k<8;++k) {
                const int xx=x+dx[k],yy=y+dy[k];
                if(xx<0 || yy<0 || xx>=width || yy>=height) continue;
                ++valid;
                const int difference=value-response[yy*width+xx];
                support+=difference>=std::max(6,value/8);
                contrast+=std::max(0,difference);
            }
            if(valid>=6 && support*8>=valid*7)
                local_contrast=std::max(local_contrast,contrast/valid);
        }
        if(!local_contrast) continue;
        const int offset=brightest[y*width+x];
        const int bx=2*x+offset%2,by=2*y+offset/2;
        const int score=4*local_contrast+value;
        auto &p=tiles[(by/64)*cols+bx/64];
        if(score>p.score) p={score,bx,by};
    }
    std::sort(tiles.begin(),tiles.end(),[](const Peak&a,const Peak&b){
        if(a.score!=b.score) return a.score>b.score;
        if(a.y!=b.y) return a.y<b.y;
        return a.x<b.x;
    });
    std::vector<Point2f> result;
    for(const auto &p:tiles) {
        if(!p.score || result.size()==5) break;
        bool close=false;
        for(const auto&q:result) {
            const float dx=q.x-p.x,dy=q.y-p.y;
            if(dx*dx+dy*dy<48*48) close=true;
        }
        if(!close) result.push_back({static_cast<float>(p.x),static_cast<float>(p.y),true});
    }
    return result;
}
std::unique_ptr<maix::image::Image> nv21_rgb_region(const Nv21View &v,const CandidateRoi &r,int step) {
    v.validate();
    if(step<=0 || r.x<0 || r.y<0 || r.width<=0 || r.height<=0 ||
       r.x>v.width-r.width || r.y>v.height-r.height || r.width%step || r.height%step)
        throw std::invalid_argument("invalid NV21 conversion ROI");
    auto image=std::make_unique<maix::image::Image>(r.width/step,r.height/step,maix::image::Format::FMT_RGB888);
    auto *dest=static_cast<uint8_t*>(image->data());
    detail::nv21_rgb_region_to_buffer(v.y,v.vu,v.y_stride,v.vu_stride,
        r.x,r.y,r.width,r.height,step,dest);
    return image;
}
void invalidate_uncalibrated(TargetEstimate &t) {
    t.angles_valid=false; t.safe_for_control=false; t.pose.valid=false;
    t.yaw_rad=t.pitch_rad=t.green.yaw_rad=t.green.pitch_rad=0;
    t.line_of_sight_camera={0,0,0}; t.line_of_sight_rate_rad_s={0,0}; t.angular_covariance={0,0};
}
TargetEstimate predict_full180_output(const TargetEstimate &source,
    detail::TemporalTracker tracker,const ApplicationConfig &config,uint64_t now,const PositionFusion *position) {
    if(now<source.source_received_us) throw std::invalid_argument("output precedes source");
    auto t=source;
    t.pixel_measurement=PixelMeasurement{};
    t.track=TrackContinuityEstimate{};
    if(config.npu.independent_position && !position)
        throw std::invalid_argument("missing source-time position snapshot");
    t.green=config.npu.independent_position ? position->estimate(now) : tracker.update(nullptr,now,config.detector.camera_model,false);
    t.timestamp_us=now;t.measurement_age_us=t.green.measurement_age_us;
    const bool identity = !config.npu.enabled || (source.model_confirmed &&
        source.model_source_received_us && now >= source.model_source_received_us &&
        now - source.model_source_received_us <= 100000);
    const bool prediction_fresh = !t.green.predicted ||
        (t.green.measurement_age_us <= static_cast<uint64_t>(config.detector.control_prediction_max_age_ms)*1000 &&
         t.green.missed_frames <= config.detector.control_prediction_max_frames);
    t.model_confirmed=config.npu.enabled && identity;
    t.valid=t.green.valid && identity && prediction_fresh;t.predicted=t.green.predicted;
    t.classical_detection_ran=false;t.armor_detection_ran=false;t.classical_detection_ms=0;
    t.armor=ArmorDetection{}; t.pose=TargetPose{};
    t.armor_source_received_us=0;
    t.model_ran=false; t.model_inference_ms=0;
    t.steering_mode=SteeringMode::LampApproach;
    t.align_point={t.green.center_x,t.green.center_y,t.valid};
    t.confidence=t.valid ? t.green.confidence : 0;
    if(t.green.state==TrackState::Candidate) t.state=SteeringTrackState::Acquiring;
    else if(t.green.valid) t.state=SteeringTrackState::Coasting;
    else if(source.state!=SteeringTrackState::Search)
        t.state=t.measurement_age_us>=500000 ? SteeringTrackState::Search : SteeringTrackState::Reacquire;
    invalidate_uncalibrated(t);return t;
}
bool PixelMeasurementDelivery::transfer(TargetEstimate &output,
    const TargetEstimate &source, uint64_t now, bool new_snapshot) {
    output.pixel_measurement = PixelMeasurement{};
    const auto &measurement = source.pixel_measurement;
    if (!new_snapshot || !source.source_metadata_valid || !source.classical_detection_ran ||
        !measurement.valid || !measurement.new_measurement || !measurement.tracker_confirmed ||
        measurement.selected_count != 1 || !measurement.center.valid ||
        !std::isfinite(measurement.center.x) || !std::isfinite(measurement.center.y) ||
        !measurement.source_metadata_valid || measurement.timestamp_us > now ||
        measurement.source_sequence != source.source_sequence ||
        measurement.timestamp_us != source.source_received_us)
        return false;
    if (delivered_ && (measurement.source_sequence <= last_sequence_ ||
                      measurement.timestamp_us <= last_timestamp_))
        return false;
    output.pixel_measurement = measurement;
    output.pixel_measurement.measurement_age_us = now - measurement.timestamp_us;
    last_sequence_ = measurement.source_sequence;
    last_timestamp_ = measurement.timestamp_us;
    delivered_ = true;
    return true;
}
HighFpsPipeline::HighFpsPipeline(const ApplicationConfig &c,bool idle,bool stress,PipelineInputSource source,
    std::shared_ptr<TargetPoseValidator> validator):config_(c),idle_(idle),stress_(stress),input_source_(source),validator_(std::move(validator)) {
    if(!std::isfinite(c.highfps.fast_full_verification_ms) || c.highfps.fast_full_verification_ms<1 || c.highfps.fast_full_verification_ms>1000)
        throw std::invalid_argument("full verification period must be finite in1..1000ms");
    if(c.highfps.fast_center && !c.highfps.async_fusion)
        throw std::invalid_argument("fast center requires independent async fusion");
    if(c.highfps.track_continuity && (!c.highfps.async_fusion || c.detector.control_prediction_max_age_ms<=0 ||
       c.highfps.track_coast_max_age_ms<c.detector.control_prediction_max_age_ms || c.highfps.track_coast_max_age_ms>100))
        throw std::invalid_argument("invalid async track continuity source-age limit");
    if(c.camera.width!=1344 || c.camera.height!=760 || c.camera.fps!=180 ||
       c.target_geometry.pose_enabled || c.detector.classical_interval_frames!=1 ||
       (c.npu.enabled && (!validator_ || !c.npu.center_only || c.npu.input_size!=320)))
        throw std::invalid_argument("full180 requires native 1344x760@180, per-observation detection and a 320 center-only validator when NPU is enabled");
    if(c.highfps.async_fusion) {
        if(!c.npu.enabled || !c.npu.independent_position)
            throw std::invalid_argument("async fusion requires an independent center model");
        approach_=std::make_unique<ApproachPipeline>(c,idle,stress,source,validator_);
        return;
    }
    vision_=std::thread(&HighFpsPipeline::vision_loop,this);
    try {
        control_=std::thread(&HighFpsPipeline::control_loop,this);
        motion_=std::thread(&HighFpsPipeline::motion_loop,this);
    } catch(...) { stopped_=true; frames_.close(); motion_frames_.close();
        vision_.join(); if(control_.joinable()) control_.join(); throw; }
}
HighFpsPipeline::~HighFpsPipeline(){finish();}
bool HighFpsPipeline::failed() const { return approach_ ? approach_->failed() : failed_.load(); }
void HighFpsPipeline::submit(std::shared_ptr<Nv21Frame> f) {
    if(approach_) {approach_->submit(std::move(f));return;}
    const auto &metadata = f->metadata;
    bool accepted;
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        if (!sequence_.received) first_received_ = metadata.received_us;
        last_received_ = metadata.received_us;
        sequence_.observe(metadata);
        accepted = metadata.received_us != 0 &&
            (!have_accepted_source_ || (metadata.sequence > last_accepted_source_sequence_ &&
                                       metadata.received_us > last_accepted_received_us_));
        if (accepted) {
            have_accepted_source_ = true;
            last_accepted_source_sequence_ = metadata.sequence;
            last_accepted_received_us_ = metadata.received_us;
        } else {
            ++rejected_source_frames_;
        }
    }
    if (accepted) frames_.publish(std::move(f));
}
void HighFpsPipeline::finish() {
    if(approach_) {approach_->finish();return;}
    if(finished_) return;
    stopped_=true; frames_.close();
    if(vision_.joinable()) vision_.join();
    motion_frames_.close();
    if(motion_.joinable()) motion_.join();
    if(control_.joinable()) control_.join();
    motion_results_.close();
    estimates_.close();
    const auto fs=frames_.stats();
    std::lock_guard<std::mutex> lock(stats_mutex_);
    std::ofstream summary("business.json");
    summary << "{\"input_source\":\""<<(input_source_==PipelineInputSource::Vin?"vin":"nv21_cached_video")
        <<"\",\"received\":"<<sequence_.received<<",\"slot_replaced\":"<<fs.replaced
        <<",\"scheduled_skipped\":"<<scheduled_skipped_<<",\"shutdown_discarded\":"<<fs.shutdown_discarded
        <<",\"slot_taken\":"<<fs.taken<<",\"upstream_missing\":"<<sequence_.missing
        <<",\"rejected_source_frames\":"<<rejected_source_frames_
        <<",\"upstream_duplicate\":"<<sequence_.duplicate<<",\"upstream_reversed\":"<<sequence_.reversed
        <<",\"pts_nonincreasing\":"<<sequence_.pts_reversed<<",\"vision_frames\":"<<vision_count_
        <<",\"green_detection_calls\":"<<green_count_<<",\"armor_detection_calls\":"<<0
        <<",\"model_submissions\":"<<model_submissions_<<",\"model_completions\":"<<model_completions_
        <<",\"model_rejected_stale_or_generation\":"<<model_rejected_
        <<",\"control_outputs\":"<<output_count_
        <<",\"requested_green_hz\":"<<config_.highfps.green_hz
        <<",\"requested_armor_hz\":"<<0
        <<",\"requested_search_hz\":"<<config_.highfps.search_hz
        <<",\"requested_motion_hz\":"<<config_.highfps.motion_hz<<",\"first_received_us\":"<<first_received_
        <<",\"last_received_us\":"<<last_received_<<",\"failed\":"<<(failed_?"true":"false")<<"}\n";
    summary.flush(); if(!summary) failed_=true;
    finished_=true;
}
void HighFpsPipeline::vision_loop() {
    try {
        HighFpsGreen engine(config_,validator_);
        FrameMeasurementSchedule measurement(config_.highfps.green_hz,config_.camera.fps);
        TimestampSchedule motion_schedule(config_.highfps.motion_hz);
        AsyncLog log("vision.csv"), trace("measurements.jsonl",8*1024*1024), models("models.jsonl");
        log<<"sequence,pts_raw,received_us,started_us,finished_us,search_ran,search_us,roi_convert_us,detect_us,motion_ran,model_submitted,model_confirmed,valid\n";
        TargetEstimate last;
        while(auto f=frames_.wait()) {
            if(stopped_) break;
            const auto started=monotonic_us();
            if(idle_ || !measurement.due(f->metadata)) { ++scheduled_skipped_; continue; }
            const auto v=f->map();
            MotionPrior prior;
            if(auto ready=motion_results_.take()) {
                if(ready->timestamp_us<=f->metadata.received_us &&
                   f->metadata.received_us-ready->timestamp_us<=50000) prior=*ready;
            }
            const bool tracked=last.green.valid;
            const bool motion_ran=config_.visual_motion.enabled &&
                (!config_.visual_motion.tracking_only || tracked || stress_) && motion_schedule.due(f->metadata.received_us);
            if(motion_ran) {
                auto job=std::make_shared<MotionFrame>(); job->timestamp=f->metadata.received_us;
                job->image=std::make_shared<maix::image::Image>(v.width/8,v.height/8,maix::image::Format::FMT_RGB888);
                auto *out=static_cast<uint8_t*>(job->image->data());
                for(int y=0;y<v.height;y+=8) for(int x=0;x<v.width;x+=8) {
                    const auto value=clip((298*(v.y[y*v.y_stride+x]-16)+128)>>8);
                    *out++=value;*out++=value;*out++=value;
                }
                motion_frames_.publish(job);
            }
            auto result=engine.process(v,f->metadata,prior.valid?&prior:nullptr);
            stamp_pixel_measurement_source(result.target,f->metadata.sequence,
                f->metadata.pts_raw,f->metadata.received_us,
                input_source_==PipelineInputSource::Vin ? "VIN_SDK_sequence" : "cached_video_sequence",
                input_source_==PipelineInputSource::Vin ? "VIN_receive_host_monotonic" : "cached_video_submit_host_monotonic",true);
            last=result.target;
            const auto finished=monotonic_us();
            auto snapshot=std::make_shared<Snapshot>(config_.detector);
            snapshot->tracker=engine.tracker_snapshot();snapshot->position=engine.position_snapshot(); snapshot->target=last; estimates_.publish(snapshot);
            ++vision_count_; if(last.classical_detection_ran) ++green_count_;
            write_highfps_green_frame_json(trace,result);trace<<'\n';
            for(const auto &event:result.model_results) {write_native_model_event_json(models,event);models<<'\n';}
            log<<f->metadata.sequence<<','<<f->metadata.pts_raw<<','<<f->metadata.received_us<<','<<started<<','<<finished
               <<','<<result.search_ran<<','<<result.search_ms*1000<<','<<result.convert_ms*1000<<','<<result.detection_ms*1000
               <<','<<motion_ran<<','<<result.model_submitted<<','<<last.model_confirmed<<','<<last.valid<<'\n';
            if(!log || !trace || !models) throw std::runtime_error("vision metrics write failed");
        }
        model_submissions_=engine.model_submissions();model_completions_=engine.model_completions();
        model_rejected_=engine.rejected_results();
        log.finish();trace.finish();models.finish();
        if(!log || !trace || !models) throw std::runtime_error("vision metrics flush failed");
    } catch(const std::exception &e) { std::cerr<<"vision: "<<e.what()<<'\n';failed_=true;stopped_=true;frames_.close(); }
}
void HighFpsPipeline::motion_loop() {
    try {
        VisualMotionEstimator estimator(config_.visual_motion);
        AsyncLog log("motion.csv",256*1024);log<<"timestamp_us,started_us,finished_us,valid\n";
        uint64_t previous=0;
        while(auto job=motion_frames_.wait()) {
            if(stopped_) break;
            if(previous && job->timestamp-previous>100000) estimator.reset();
            previous=job->timestamp;
            const auto start=monotonic_us();
            auto prior=std::make_shared<MotionPrior>(estimator.update(*job->image,job->timestamp));
            prior->image_dx_px*=8;prior->image_dy_px*=8;
            motion_results_.publish(prior);
            log<<job->timestamp<<','<<start<<','<<monotonic_us()<<','<<prior->valid<<'\n';
            if(!log) throw std::runtime_error("motion metrics write failed");
        }
        log.finish();if(!log) throw std::runtime_error("motion metrics flush failed");
    } catch(const std::exception &e) {std::cerr<<"motion: "<<e.what()<<'\n';failed_=true;stopped_=true;frames_.close();}
}
void HighFpsPipeline::control_loop() {
    try {
        AsyncLog log("targets.jsonl",8*1024*1024);
        std::shared_ptr<Snapshot> latest;
        PixelMeasurementDelivery measurement_delivery;
        const auto origin=std::chrono::steady_clock::now(); uint64_t tick=0;
        while(!stopped_) {
            bool new_snapshot=false;
            if(auto next=estimates_.take()) { latest=std::move(next);new_snapshot=true; }
            // Read after acquiring the snapshot: preemption must not make the
            // output timestamp earlier than a newly published source frame.
            const auto now=monotonic_us();
            TargetEstimate t;
            if(latest) {
                t=predict_full180_output(latest->target,latest->tracker,config_,now,&latest->position);
            } else t.timestamp_us=now;
            invalidate_uncalibrated(t);
            if(latest)measurement_delivery.transfer(t,latest->target,now,new_snapshot);
            {std::lock_guard<std::mutex> lock(stats_mutex_);
             t.upstream_missing=sequence_.missing;t.upstream_duplicate=sequence_.duplicate;t.upstream_reversed=sequence_.reversed;}
            t.application_dropped=frames_.stats().replaced+scheduled_skipped_.load();
            const char *source_fields=input_source_==PipelineInputSource::Vin
                ? ",\"timestamp_source\":\"host_monotonic_output\",\"measurement_timestamp_source\":\"VIN_receive_host_monotonic\",\"pts_event\":\"SDK_payload_unknown_exposure_phase\",\"exposure_age_valid\":false"
                : ",\"timestamp_source\":\"host_monotonic_output\",\"measurement_timestamp_source\":\"cached_video_submit_host_monotonic\",\"pts_event\":\"synthetic_monotonic_replay_tick_us\",\"exposure_age_valid\":false,\"replay_diagnostic_only\":true";
            write_target_estimate_json(log,t,nullptr,source_fields);
            log<<'\n'; ++output_count_;
            if(!log) throw std::runtime_error("control metrics write failed");
            const auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-origin).count();
            tick=std::max(tick+1,static_cast<uint64_t>(elapsed)*180/1000000+1);
            std::this_thread::sleep_until(origin+std::chrono::microseconds((tick*1000000+179)/180));
        }
        log.finish(); if(!log) throw std::runtime_error("control metrics flush failed");
    } catch(const std::exception&e){std::cerr<<"control: "<<e.what()<<'\n';failed_=true;stopped_=true;frames_.close();}
}
} // namespace dart
