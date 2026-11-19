// All source frames, no fixed decimation. Synchronous model reference uses
// source PTS for tracking and is explicitly NOT a realtime throughput result.
#define main cached_replay_entry
#include "../video_replay/board_nv21_replay.cpp"
#undef main
#include "dart/highfps_green.hpp"
#include "dart/visual_motion.hpp"
#include "range_lut.hpp"

int main(int argc, char **argv) {
    if(argc>1 && std::string(argv[1])=="--async") return cached_replay_entry(argc-1,argv+1);
    try {
        if(argc==2 && std::string(argv[1])=="--range-selftest") {
            av_log_set_level(AV_LOG_ERROR);VerifiedRangeLut verified;
            std::cout<<"RANGE_LUT_EXHAUSTIVE_PASS 16777216 YUV triples; no model or camera initialized"<<std::endl;
            return 0;
        }
        if(argc<4 || argc>6) throw std::runtime_error("usage: board_full_replay CONFIG INPUT EXPECTED_FRAMES [LIMIT]");
        std::signal(SIGINT,handle_signal);std::signal(SIGTERM,handle_signal);
        cv::setNumThreads(1);av_log_set_level(AV_LOG_ERROR);
        const auto config=dart::load_application_config(argv[1]);
        if(config.highfps.green_hz!=180)throw std::runtime_error("reference requires per-frame 180Hz config");
        auto validator=dart::create_yolo_pose_validator(config.npu);
        dart::HighFpsGreen engine(config,validator,dart::ModelExecution::SynchronousReference);
        dart::VisualMotionEstimator motion(config.visual_motion);
        dart::TimestampSchedule motion_schedule(config.highfps.motion_hz);
        const bool fast=std::string(argv[argc-1])=="--fast-range";
        const uint64_t expected=std::stoull(argv[3]),limit=argc>(fast?5:4)?std::stoull(argv[4]):expected;
        std::unique_ptr<VerifiedRangeLut> range;
        if(fast){range=std::make_unique<VerifiedRangeLut>();std::cout<<"Exhaustive 16777216 YUV triple range comparison passed"<<std::endl;}
        if(!limit || limit>expected)throw std::runtime_error("invalid bounded frame limit");
        for(const char *p:{"measurements.jsonl","models.jsonl","summary.json"})
            if(std::filesystem::exists(p))throw std::runtime_error("refusing output overwrite");
        std::ofstream trace("measurements.jsonl"),models("models.jsonl");
        trace<<std::setprecision(9);models<<std::setprecision(9);
        Options options;options.input=argv[2];Decoder decoder;decoder.open(options);
        CachedFrame frame;frame.data.resize(kFrameBytes);
        Samples decode,conversion,processing,motion_time;
        uint64_t count=0;int64_t last_pts=-1;dart::TargetEstimate last;
        const auto started=Clock::now();
        while(count<limit) {
            DecodeTiming dt;if(!decoder.next(dt))throw std::runtime_error("unexpected early EOF");
            decode.add(dt.decode_ms+dt.read_ms);
            const auto pts=decoder.frame->best_effort_timestamp;
            if(count && pts<=last_pts)throw std::runtime_error("non-increasing PTS");last_pts=pts;
            const int64_t us=av_rescale_q(pts-decoder.stream_start,decoder.timebase,AVRational{1,1000000});
            if(us<0 || std::llround(us*180./1000000)!=static_cast<int64_t>(count))
                throw std::runtime_error("source PTS/index mismatch");
            auto start=Clock::now();
            if(range){
                range->convert(*decoder.frame,frame);
                if(count<10 || count%180==0){
                    CachedFrame reference;reference.data.resize(kFrameBytes);decoder.convert(reference);
                    if(reference.data!=frame.data)throw std::runtime_error("actual source range conversion mismatch");
                }
            }else decoder.convert(frame);
            conversion.add(elapsed_ms(start));
            dart::Nv21View view{frame.data.data(),frame.data.data()+kWidth*kHeight,kWidth,kHeight,kWidth,kWidth};
            dart::FrameMetadata metadata{count+1,static_cast<uint64_t>(pts),static_cast<uint64_t>(us)+1000000};
            dart::MotionPrior prior;
            if(config.visual_motion.enabled && (!config.visual_motion.tracking_only || last.green.valid) && motion_schedule.due(metadata.received_us)) {
                start=Clock::now();
                maix::image::Image small(kWidth/8,kHeight/8,maix::image::FMT_RGB888);
                auto *dst=static_cast<uint8_t*>(small.data());
                for(int y=0;y<kHeight;y+=8)for(int x=0;x<kWidth;x+=8){
                    const auto value=std::clamp((298*(int(view.y[y*kWidth+x])-16)+128)>>8,0,255);
                    *dst++=value;*dst++=value;*dst++=value;
                }
                prior=motion.update(small,metadata.received_us);prior.image_dx_px*=8;prior.image_dy_px*=8;
                motion_time.add(elapsed_ms(start));
            }
            start=Clock::now();auto result=engine.process(view,metadata,prior.valid?&prior:nullptr);
            processing.add(elapsed_ms(start));last=result.target;
            dart::write_highfps_green_frame_json(trace,result);trace<<'\n';
            for(const auto &e:result.model_results){dart::write_native_model_event_json(models,e);models<<'\n';}
            if(!trace || !models)throw std::runtime_error("trace write failed");
            ++count;
            if(count%1800==0)std::cout<<"processed "<<count<<'/'<<limit<<std::endl;
        }
        if(limit==expected){DecodeTiming dt;if(decoder.next(dt))throw std::runtime_error("unexpected extra source frames");}
        trace.close();models.close();if(!trace || !models)throw std::runtime_error("trace flush failed");
        std::ofstream summary("summary.json");summary<<std::setprecision(9)
            <<"{\"mode\":\"all_frames_synchronous_reference\",\"realtime_claim\":false,\"stride\":1,\"frames\":"<<count
            <<",\"range_lut_exhaustive_verified\":"<<(fast?"true":"false")<<",\"expected_frames\":"<<expected<<",\"source_fps\":"<<decoder.fps
            <<",\"source_first_pts\":"<<decoder.stream_start<<",\"source_last_pts\":"<<last_pts
            <<",\"timebase_num\":"<<decoder.timebase.num<<",\"timebase_den\":"<<decoder.timebase.den
            <<",\"model_submissions\":"<<engine.model_submissions()<<",\"model_completions\":"<<engine.model_completions()
            <<",\"model_rejected\":"<<engine.rejected_results()<<",\"wall_ms\":"<<elapsed_ms(started)
            <<",\"decode\":"<<decode.json()<<",\"conversion\":"<<conversion.json()<<",\"processing\":"<<processing.json()
            <<",\"motion\":"<<motion_time.json()<<",\"source_range_assumed\":"<<(decoder.range_assumed?"true":"false")
            <<",\"source_matrix_assumed\":"<<(decoder.space_assumed?"true":"false")
            <<",\"model_timing\":\"synchronous_zero_source_time_latency\",\"motion_timing\":\"synchronous_current_frame\""
            <<",\"hardware_capture_included\":false,\"hardware_decode_included\":false,\"peak_rss_kib\":"<<proc_kib("/proc/self/status","VmHWM:")<<"}\n";
        summary.close();if(!summary)throw std::runtime_error("summary write failed");
        return 0;
    }catch(const std::exception &e){std::cerr<<"fatal: "<<e.what()<<std::endl;return 1;}
}
