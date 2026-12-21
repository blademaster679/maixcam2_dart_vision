#include "dart/highfps_green.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <fstream>
#include <sstream>
struct Validator:dart::TargetPoseValidator {
    bool positive=true;unsigned calls=0;
    dart::PoseValidation validate(maix::image::Image &image,const dart::CandidateRoi &) override {
        ++calls;dart::PoseValidation out;out.valid=positive;out.confidence=.9f;
        if(positive)out.keypoints[0]={image.width()/2.f+.25f,image.height()/2.f+.75f,true};
        return out;
    }
};
struct DelayedValidator:dart::TargetPoseValidator {
    std::mutex mutex;std::condition_variable changed;bool started=false,release=false,returned=false;
    int before=0,after=0;
    dart::PoseValidation validate(maix::image::Image &image,const dart::CandidateRoi &) override {
        const auto *pixels=static_cast<const uint8_t*>(image.data());
        auto sum=[&]{int value=0;for(int i=0;i<image.width()*image.height()*3;++i)value+=pixels[i];return value;};
        before=sum();
        {std::unique_lock<std::mutex> lock(mutex);started=true;changed.notify_all();changed.wait(lock,[&]{return release;});}
        after=sum();
        dart::PoseValidation out;out.valid=true;out.confidence=.9f;
        out.keypoints[0]={image.width()/2.f+.25f,image.height()/2.f+.75f,true};
        {std::lock_guard<std::mutex> lock(mutex);returned=true;changed.notify_all();}
        return out;
    }
};
int main(){
    dart::ApplicationConfig c;c.camera.width=1344;c.camera.height=760;c.camera.fps=180;
    c.highfps.green_hz=180;c.detector.classical_interval_frames=1;
    c.npu.enabled=true;c.npu.center_only=true;c.npu.input_size=320;c.npu.interval_ms=1;
    c.detector.enable_capture_cone=false;
    bool rejected=false;
    try{dart::HighFpsGreen missing(c);}catch(const std::invalid_argument &){rejected=true;}
    assert(rejected);
    std::vector<uint8_t> data(1344*760*3/2,128);
    std::fill(data.begin(),data.begin()+1344*760,32);
    // An isolated green patch generates proposals without any frame-label oracle.
    for(int y=302;y<314;++y)for(int x=402;x<414;++x)data[y*1344+x]=140;
    for(int y=302;y<314;y+=2)for(int x=402;x<414;x+=2){data[1344*760+y/2*1344+x]=40;data[1344*760+y/2*1344+x+1]=60;}
    dart::Nv21View view{data.data(),data.data()+1344*760,1344,760,1344,1344};
    auto model=std::make_shared<Validator>();
    dart::HighFpsGreen engine(c,model,dart::ModelExecution::SynchronousReference);
    auto f=engine.process(view,{1,0,1000000});
    assert(model->calls==1 && f.model_results.size()==1);
    auto e=f.model_results.front();assert(e.source.sequence==1 && e.accepted);
    assert(std::abs(e.measurement.keypoints[0].x-(e.roi.x+e.roi.width/2.f+.25f))<1e-4);
    assert(!e.measurement.keypoints[1].valid && f.target.model_ran);
    model->positive=false;auto g=engine.process(view,{2,1,1006000});
    assert(g.model_results.size()==1 && g.model_results[0].accepted);
    assert(g.generation>f.generation && !g.target.model_confirmed && !g.target.valid);
    rejected=false;try{engine.process(view,{3,2,1006000});}catch(const std::invalid_argument &){rejected=true;}
    assert(rejected);
    // The 180Hz prediction thread must never re-enable an unconfirmed target.
    dart::detail::TemporalTracker tracker(c.detector);
    dart::TargetEstimate source;source.source_received_us=1000000;source.model_confirmed=false;
    auto output=dart::predict_full180_output(source,tracker,c,1001000);
    assert(!output.valid && !output.align_point.valid && !output.model_ran && !output.safe_for_control);
    source.model_confirmed=true;source.model_source_received_us=900000;
    output=dart::predict_full180_output(source,tracker,c,1001000);
    assert(!output.model_confirmed && !output.valid);
    {
        auto independent=c;independent.npu.independent_position=true;independent.npu.interval_ms=0;
        independent.detector.enable_normalized_multiscale=false;
        independent.detector.enable_legacy_lab_candidates=false;
        independent.detector.enable_saturated_core_candidates=false;
        auto model_only=std::make_shared<Validator>();
        dart::HighFpsGreen position(independent,model_only,dart::ModelExecution::SynchronousReference);
        dart::HighFpsGreenFrame frame;
        for(uint64_t i=1;i<=3;++i) {
            frame=position.process(view,{i,i,3000000+i*5556});
            assert(!frame.traditional_measurement.valid);
            assert(!frame.target.pixel_measurement.valid);
            assert(frame.model_results.size()==1 && frame.model_results[0].position_applied);
            assert(frame.search_ran==(i==1));
            assert(frame.model_crop_reused);
        }
        assert(model_only->calls==3 && frame.target.valid && frame.target.position_only_tracking);
        assert(!frame.target.green.predicted && frame.target.green.apparent_size==0);
        assert(frame.target.position_source_sequence==3 && frame.target.position_measurement_from_model);
        auto snapshot=position.position_snapshot();
        auto predicted=dart::predict_full180_output(frame.target,position.tracker_snapshot(),independent,
            3000000+3*5556+1000,&snapshot);
        assert(predicted.valid && predicted.green.predicted && !predicted.model_ran);
        model_only->positive=false;
        frame=position.process(view,{4,4,3000000+4*5556});
        assert(frame.target.valid && frame.target.model_confirmed && frame.target.green.predicted);
        assert(frame.model_results[0].identity_retained && !frame.model_results[0].position_applied);
        assert(frame.target.model_source_sequence==3 && frame.target.position_source_sequence==3);
        for(uint64_t i=5;i<=25;++i) {
            frame=position.process(view,{i,i,3000000+i*5556});
            if(i==6)assert(!frame.target.valid); // Existing two-miss output limit.
        }
        assert(!frame.target.valid && !frame.target.model_confirmed);
        // Empty search results do not invalidate every queued generation.
        dart::HighFpsGreen searching(independent,model_only,dart::ModelExecution::SynchronousReference);
        for(uint64_t i=1;i<=20;++i) {
            const auto empty=searching.process(view,{i,i,3500000+i*5556});
            assert(empty.generation==1 && !empty.target.model_confirmed && !empty.target.valid);
        }
        // Same input at 33ms demonstrates that the explicit 0 setting removes
        // scheduling, while keeping the bounded worker's ownership contract.
        independent.npu.interval_ms=33;model_only->positive=true;model_only->calls=0;
        dart::HighFpsGreen limited(independent,model_only,dart::ModelExecution::SynchronousReference);
        for(uint64_t i=1;i<=3;++i)limited.process(view,{i,i,4000000+i*5556});
        assert(model_only->calls==1);
    }
    {
        auto delayed=std::make_shared<DelayedValidator>();c.npu.interval_ms=1000;
        dart::HighFpsGreen async(c,delayed);
        auto first=async.process(view,{1,0,2000000});assert(first.model_submitted && !first.target.model_ran);
        {std::unique_lock<std::mutex> lock(delayed->mutex);
         assert(delayed->changed.wait_for(lock,std::chrono::seconds(1),[&]{return delayed->started;}));}
        // Producer reuses its DMA/input storage while inference is pending.
        std::fill(data.begin(),data.end(),0);
        {std::lock_guard<std::mutex> lock(delayed->mutex);delayed->release=true;delayed->changed.notify_all();}
        {std::unique_lock<std::mutex> lock(delayed->mutex);
         assert(delayed->changed.wait_for(lock,std::chrono::seconds(1),[&]{return delayed->returned;}));}
        dart::HighFpsGreenFrame next;bool found=false;
        for(uint64_t i=2;i<30 && !found;++i){
            next=async.process(view,{i,i,2000000+i*1000});found=!next.model_results.empty();std::this_thread::yield();
        }
        assert(found && delayed->before==delayed->after && delayed->before>0);
        assert(next.model_results.front().source.sequence==1);
        assert(!next.target.model_ran); // A delayed model event is never a current-frame measurement.
    }
    {
        auto settings = c;
        settings.npu.enabled = false;
        settings.detector.enable_legacy_lab_candidates = false;
        settings.detector.enable_normalized_multiscale = true;
        settings.detector.enable_sparse_component_search = true;
        settings.detector.confirm_hits = 1;
        settings.detector.confirm_window = 1;
        std::vector<uint8_t> pixels(1344*760*3/2,128);
        std::fill(pixels.begin(),pixels.begin()+1344*760,32);
        for (int y = 302; y < 314; ++y)
            for (int x = 402; x < 414; ++x)
                pixels[y*1344+x] = 140;
        for (int y = 302; y < 314; y += 2)
            for (int x = 402; x < 414; x += 2) {
                pixels[1344*760+y/2*1344+x] = 40;
                pixels[1344*760+y/2*1344+x+1] = 60;
            }
        for (int y = 306; y < 310; y += 2)
            for (int x = 406; x < 410; x += 2) {
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        pixels[(y+dy)*1344+x+dx] = 235;
                pixels[1344*760+y/2*1344+x] = 128;
                pixels[1344*760+y/2*1344+x+1] = 128;
            }
        dart::Nv21View image{pixels.data(),pixels.data()+1344*760,1344,760,1344,1344};
        dart::HighFpsGreen native(settings);
        const auto frame = native.process(image,{42,420,6000000});
        const auto &measurement = frame.target.pixel_measurement;
        assert(measurement.valid && measurement.source_metadata_valid);
        assert(measurement.source_sequence == 42 && measurement.source_pts_raw == 420);
        assert(measurement.timestamp_us == 6000000 && !measurement.source_pts_valid);
        assert(measurement.sequence_source == "FrameMetadata.sequence");
        assert(measurement.timestamp_source == "FrameMetadata.received_us");
        dart::PixelMeasurementDelivery delivery;
        dart::TargetEstimate output;
        assert(delivery.transfer(output,frame.target,6001000,true));
        assert(output.pixel_measurement.measurement_age_us == 1000);
    }
    {
        struct IdleFrame : dart::Nv21Frame {
            std::atomic<unsigned> &released;
            explicit IdleFrame(dart::FrameMetadata source, std::atomic<unsigned> &count)
                : released(count) { metadata = source; }
            ~IdleFrame() override { ++released; }
            dart::Nv21View map() override {
                throw std::runtime_error("idle pipeline must skip pixel mapping");
            }
        };
        auto settings = c;
        settings.npu.enabled = false;
        std::atomic<unsigned> released{0};
        dart::HighFpsPipeline pipeline(settings,true,false,dart::PipelineInputSource::CachedVideo);
        for (const auto &metadata : std::vector<dart::FrameMetadata>{
                 {10,10,1000000}, {10,11,1001000}, {9,12,1002000},
                 {11,13,1000000}, {11,14,999999}, {11,15,1003000},
                 {12,16,0}, {12,17,1004000}})
            pipeline.submit(std::make_shared<IdleFrame>(metadata,released));
        pipeline.finish();
        assert(!pipeline.failed() && released == 8);
        std::ifstream record("business.json");
        std::ostringstream contents;
        contents << record.rdbuf();
        const auto summary = contents.str();
        assert(summary.find("\"received\":8,") != std::string::npos);
        assert(summary.find("\"rejected_source_frames\":5,") != std::string::npos);
        assert(summary.find("\"upstream_missing\":0,") != std::string::npos);
    }
    std::cout<<"highfps model source/float/rejection/expiry checks passed\n";
}
