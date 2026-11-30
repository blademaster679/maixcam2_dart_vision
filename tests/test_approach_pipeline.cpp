#include "dart/nv21_pipeline.hpp"
#include "dart/approach_pipeline.hpp"
#include "dart/target_json.hpp"
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace dart;
using Clock=std::chrono::steady_clock;
static uint64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}
static uint64_t number(const std::string &line,const std::string &key) {
    auto pos=line.find('"'+key+'"'+':');assert(pos!=std::string::npos);
    pos+=key.size()+3;return std::stoull(line.substr(pos));
}
static bool boolean(const std::string &line,const std::string &key,std::size_t from=0) {
    auto pos=line.find('"'+key+'"'+':',from);assert(pos!=std::string::npos);
    pos+=key.size()+3;return line.compare(pos,4,"true")==0;
}
static std::vector<std::string> records(const std::string &path) {
    std::ifstream input(path);std::vector<std::string> result;std::string line;
    while(std::getline(input,line))if(!line.empty() && line.front()=='{' && line.back()=='}')result.push_back(line);
    return result;
}
template<class Predicate> static std::string await_publication(Predicate predicate) {
    const auto deadline=Clock::now()+std::chrono::seconds(2);
    std::mutex mutex;std::condition_variable changed;std::unique_lock<std::mutex> lock(mutex);
    do {
        for(const auto &line:records("targets.jsonl"))if(predicate(line))return line;
        // Poll a real observable condition, rather than guessing how long
        // inference or fusion will take. The deadline also bounds deadlocks.
        changed.wait_until(lock,std::min(deadline,Clock::now()+std::chrono::milliseconds(1)));
    } while(Clock::now()<deadline);
    assert(false && "expected native publication did not arrive before deadline");return {};
}

struct Leases {
    std::mutex mutex;std::condition_variable changed;unsigned released=0;
    void wait(unsigned count) {
        std::unique_lock<std::mutex> lock(mutex);
        assert(changed.wait_for(lock,std::chrono::seconds(2),[&]{return released>=count;}));
    }
};
struct SyntheticFrame final:Nv21Frame {
    std::shared_ptr<Leases> leases;
    std::vector<uint8_t> pixels;
    std::atomic<unsigned> maps{0};
    SyntheticFrame(uint64_t seq,std::shared_ptr<Leases> tracker,uint64_t explicit_time=0)
        :leases(std::move(tracker)),pixels(1344*760*3/2,128) {
        std::fill(pixels.begin(),pixels.begin()+1344*760,32);
        for(int y=302;y<314;++y)for(int x=402;x<414;++x)pixels[y*1344+x]=140;
        for(int y=302;y<314;y+=2)for(int x=402;x<414;x+=2) {
            pixels[1344*760+(y/2)*1344+x]=40;
            pixels[1344*760+(y/2)*1344+x+1]=60;
        }
        metadata={seq,seq*5556,explicit_time?explicit_time:now_us()};
    }
    ~SyntheticFrame() override {
        // The producer is free to reuse its source storage while inference is
        // still blocked. A model job must own its independent RGB crop.
        std::fill(pixels.begin(),pixels.end(),0);
        {std::lock_guard<std::mutex> lock(leases->mutex);++leases->released;}
        leases->changed.notify_all();
    }
    Nv21View map() override {
        // A real VIN lease may map lazily and need not be thread-safe. Two
        // independent consumers must share a single synchronized mapping.
        assert(++maps==1);
        return {pixels.data(),pixels.data()+1344*760,1344,760,1344,1344};
    }
};

struct ControlledValidator final:TargetPoseValidator {
    std::mutex mutex;std::condition_variable changed;
    unsigned started=0,returned=0,released=0;
    std::array<bool,4> positive{{true,true,true,false}};
    std::vector<uint64_t> before,after;
    PoseValidation validate(maix::image::Image &image,const CandidateRoi &) override {
        const auto *bytes=static_cast<const uint8_t *>(image.data());
        auto sum=[&]{uint64_t value=0;for(int i=0;i<image.width()*image.height()*3;++i)value+=bytes[i];return value;};
        const auto checksum=sum();unsigned call;bool is_positive;
        {
            std::unique_lock<std::mutex> lock(mutex);call=++started;
            assert(call<=positive.size());before.push_back(checksum);changed.notify_all();
            assert(changed.wait_for(lock,std::chrono::seconds(2),[&]{return released>=call;}));
            is_positive=positive[call-1];
        }
        const auto checksum_after=sum();
        PoseValidation result;result.valid=is_positive;result.confidence=.9f;
        if(is_positive)result.keypoints[0]={image.width()/2.f+.25f,image.height()/2.f+.75f,true};
        {
            std::lock_guard<std::mutex> lock(mutex);after.push_back(checksum_after);returned=call;changed.notify_all();
        }
        return result;
    }
    void wait_started(unsigned call) {
        std::unique_lock<std::mutex> lock(mutex);
        assert(changed.wait_for(lock,std::chrono::seconds(2),[&]{return started>=call;}));
    }
    void allow(unsigned call) {
        std::lock_guard<std::mutex> lock(mutex);released=call;changed.notify_all();
    }
    void wait_returned(unsigned call) {
        std::unique_lock<std::mutex> lock(mutex);
        assert(changed.wait_for(lock,std::chrono::seconds(2),[&]{return returned>=call;}));
    }
};

static ApplicationConfig settings() {
    ApplicationConfig config;config.camera.width=1344;config.camera.height=760;config.camera.fps=180;
    config.highfps.green_hz=180;config.highfps.search_hz=30;config.highfps.async_fusion=true;
    config.detector.classical_interval_frames=1;config.detector.confirm_hits=3;
    config.detector.enable_capture_cone=false;
    // Keep the real NV21 proposal/model input path, but deliberately disable
    // classical center extraction so only genuine fake-model source images can
    // establish/confirm this track. Output ticks cannot masquerade as hits.
    config.detector.enable_normalized_multiscale=false;
    config.detector.enable_legacy_lab_candidates=false;
    config.detector.enable_saturated_core_candidates=false;
    config.visual_motion.enabled=false;
    config.npu.enabled=true;config.npu.required=true;config.npu.center_only=true;
    config.npu.independent_position=true;config.npu.input_size=320;config.npu.interval_ms=0;
    return config;
}
static void bounded_finish(HighFpsPipeline &pipeline,bool expected_failure=false) {
    auto stopped=std::async(std::launch::async,[&]{pipeline.finish();});
    assert(stopped.wait_for(std::chrono::seconds(2))==std::future_status::ready);
    stopped.get();assert(pipeline.failed()==expected_failure);
}

static void test_pixel_delivery_independent_of_fusion_snapshots() {
    ApproachPixelDelivery pending;
    TargetEstimate raw;
    raw.source_metadata_valid=true;raw.source_sequence=10;raw.source_pts_raw=50;raw.source_received_us=100;
    raw.classical_detection_ran=true;
    auto &p=raw.pixel_measurement;
    p.valid=p.new_measurement=p.tracker_confirmed=p.source_metadata_valid=true;
    p.selected_count=1;p.center={4,8,true};p.source_sequence=10;p.timestamp_us=100;
    assert(pending.publish(raw));
    auto invalid=raw;invalid.pixel_measurement.valid=false;
    assert(!pending.publish(invalid)); // An invalid later frame cannot erase it.
    TargetEstimate output;
    output.source_sequence=11;output.source_received_us=150;
    output.valid=true;output.predicted=true;output.timestamp_us=200;output.measurement_age_us=50;
    output.position_source_sequence=11;output.position_source_received_us=150;
    output.model_source_sequence=11;output.model_source_received_us=150;
    output.green.center_x=70;output.green.center_y=80;
    assert(pending.transfer(output,200));
    assert(output.source_sequence==10 && output.pixel_measurement.source_sequence==10);
    assert(output.pixel_measurement.timestamp_us==100 && output.pixel_measurement.measurement_age_us==100);
    assert(output.position_source_sequence==11 && output.model_source_sequence==11);
    assert(output.green.center_x==70 && output.green.center_y==80 && output.valid && output.predicted);
    assert(output.timestamp_us==200 && output.measurement_age_us==50);
    TargetEstimate next;next.source_sequence=12;
    assert(!pending.transfer(next,201) && !next.pixel_measurement.valid);
    assert(pending.publish(raw));
    assert(!pending.transfer(next,202)); // Duplicate raw source never re-delivered.
    pending.close();
}

int main() {
    test_pixel_delivery_independent_of_fusion_snapshots();
    {
        TargetEstimate t;t.valid=false;t.source_sequence=15;t.position_source_sequence=12;
        const auto old=target_estimate_json(t);assert(old.find("\"track\":")==std::string::npos);
        t.track.enabled=true;t.track.available=true;t.track.predicted=true;t.track.state=ContinuityState::Coasting;
        t.track.source_sequence=12;t.track.source_us=100;t.track.measurement_age_us=45000;t.track.expires_at_us=60100;
        const auto json=target_estimate_json(t);const auto offset=json.find("\"track\":");assert(offset!=std::string::npos);
        assert(!boolean(json,"valid") && !t.pixel_measurement.valid);
        assert(boolean(json,"available",offset) && !boolean(json,"new_measurement",offset));
        assert(json.find("\"state\":\"COASTING\"",offset)!=std::string::npos);
        assert(t.source_sequence==15 && t.position_source_sequence==12 && !t.valid);
        auto cfg=load_application_config((std::filesystem::path(__FILE__).parent_path().parent_path()/"config/green_detector_full180_fast_center.conf").string());
        assert(cfg.highfps.track_continuity && cfg.highfps.track_coast_max_age_ms==60);
    }
    const auto original=std::filesystem::current_path();
    auto pattern=(std::filesystem::temp_directory_path()/"approach-pipeline-test-XXXXXX").string();
    std::vector<char> temp(pattern.begin(),pattern.end());temp.push_back('\0');
    const auto directory=::mkdtemp(temp.data());assert(directory);
    const std::filesystem::path root(directory);
    std::filesystem::create_directory(root/"normal");std::filesystem::current_path(root/"normal");
    auto config=settings();config.highfps.track_continuity=true;
    auto leases=std::make_shared<Leases>();auto validator=std::make_shared<ControlledValidator>();
    std::array<uint64_t,4> source_times{};
    {
        HighFpsPipeline pipeline(config,false,false,PipelineInputSource::CachedVideo,validator);
        for(unsigned seq=1;seq<=3;++seq) {
            auto frame=std::make_shared<SyntheticFrame>(seq,leases);source_times[seq-1]=frame->metadata.received_us;
            pipeline.submit(std::move(frame));validator->wait_started(seq);
            // Wait for the actual traditional pass and original frame lease to
            // finish before releasing this inference. No next frame is sent.
            leases->wait(seq);validator->allow(seq);validator->wait_returned(seq);
            const auto line=await_publication([&](const std::string &record){
                return number(record,"model_source_sequence")==seq && number(record,"position_source_sequence")==seq &&
                    (seq<3 || boolean(record,"valid"));
            });
            assert(number(line,"position_source_received_us")==source_times[seq-1]);
            assert(number(line,"model_source_received_us")==source_times[seq-1]);
            assert(!boolean(line,"safe_for_control") && !boolean(line,"angles_valid"));
            const auto track=line.find("\"track\":");assert(track!=std::string::npos);
            assert(boolean(line,"available",track)==boolean(line,"valid"));
            if(seq<3)assert(!boolean(line,"valid"));
        }
        // A fourth actual image is negative. It must not give the old center
        // a new source sequence or refresh either measurement/identity time.
        auto frame=std::make_shared<SyntheticFrame>(4,leases);source_times[3]=frame->metadata.received_us;
        pipeline.submit(std::move(frame));validator->wait_started(4);leases->wait(4);
        validator->allow(4);validator->wait_returned(4);
        await_publication([&](const std::string &record){
            return number(record,"source_sequence")==4 && number(record,"position_source_sequence")==3;
        });
        const auto expired_position=await_publication([&](const std::string &record){
            const auto age=number(record,"measurement_age_us");const auto green=record.find("\"green\":");
            return number(record,"position_source_sequence")==3 && age>35000 && age<=100000 &&
                !boolean(record,"valid") && boolean(record,"model_confirmed") && boolean(record,"valid",green);
        });
        assert(number(expired_position,"position_source_received_us")==source_times[2]);
        const auto expired_identity=await_publication([&](const std::string &record){
            return number(record,"position_source_sequence")==3 && number(record,"measurement_age_us")>100000 &&
                !boolean(record,"valid") && !boolean(record,"model_confirmed");
        });
        assert(number(expired_identity,"position_source_received_us")==source_times[2]);
        assert(!boolean(expired_identity,"available",expired_identity.find("\"track\":")));
        bounded_finish(pipeline);
    }
    assert(leases->released==4 && validator->started==4 && validator->returned==4);
    assert(validator->before==validator->after);
    for(auto checksum:validator->before)assert(checksum>0);
    const auto models=records("models.jsonl");assert(models.size()==4);
    for(unsigned i=0;i<3;++i) {
        assert(number(models[i],"source_sequence")==i+1 && boolean(models[i],"accepted") && boolean(models[i],"position_applied"));
        assert(number(models[i],"source_us")==source_times[i]);
    }
    const auto &negative=models[3];
    assert(!boolean(negative,"valid") && boolean(negative,"accepted") && !boolean(negative,"position_applied"));
    assert(boolean(negative,"identity_retained"));
    bool saw_confirmed=false;
    for(const auto &line:records("targets.jsonl"))if(boolean(line,"valid")) {
        saw_confirmed=true;assert(number(line,"position_source_sequence")>=3);
        assert(number(line,"measurement_age_us")<=35000);
        assert(number(line,"measurement_age_us")==number(line,"timestamp_us")-number(line,"position_source_received_us"));
    }
    assert(saw_confirmed);

    // No fixed 100ms sleep is needed: old sources must be discarded before
    // expensive inference. Core tests separately exercise stale completion.
    std::filesystem::create_directory(root/"stale");std::filesystem::current_path(root/"stale");
    auto stale_leases=std::make_shared<Leases>();auto stale_model=std::make_shared<ControlledValidator>();
    const auto old=now_us()-200000;
    {
        HighFpsPipeline pipeline(config,false,false,PipelineInputSource::CachedVideo,stale_model);
        pipeline.submit(std::make_shared<SyntheticFrame>(1,stale_leases,old));
        stale_leases->wait(1);
        bounded_finish(pipeline);
    }
    assert(records("models.jsonl").empty() && stale_model->started==0 && stale_leases->released==1);
    const auto stale_business=records("business.json");assert(stale_business.size()==1);
    assert(number(stale_business[0],"model_stale_crop_skipped")==1);

    struct IdleFrame final:Nv21Frame {
        std::shared_ptr<Leases> leases;std::atomic<unsigned> &maps;
        IdleFrame(uint64_t seq,uint64_t time,std::shared_ptr<Leases> tracker,std::atomic<unsigned> &mapped)
            :leases(std::move(tracker)),maps(mapped){metadata={seq,seq,time};}
        ~IdleFrame() override {
            {std::lock_guard<std::mutex> lock(leases->mutex);++leases->released;}leases->changed.notify_all();
        }
        Nv21View map() override {++maps;throw std::runtime_error("idle input must not be mapped");}
    };
    std::filesystem::create_directory(root/"idle");std::filesystem::current_path(root/"idle");
    auto idle_leases=std::make_shared<Leases>();auto idle_model=std::make_shared<ControlledValidator>();
    std::atomic<unsigned> idle_maps{0};
    {
        HighFpsPipeline pipeline(config,true,false,PipelineInputSource::CachedVideo,idle_model);
        uint64_t previous=0;
        for(uint64_t seq=1;seq<=4;++seq) {
            uint64_t time;do{time=now_us();if(time<=previous)std::this_thread::yield();}while(time<=previous);
            previous=time;pipeline.submit(std::make_shared<IdleFrame>(seq,time,idle_leases,idle_maps));
        }
        idle_leases->wait(4);bounded_finish(pipeline);
    }
    assert(idle_maps==0 && idle_model->started==0 && records("models.jsonl").empty());

    struct WrongSizeFrame final:Nv21Frame {
        std::shared_ptr<Leases> leases;std::atomic<unsigned> &maps;std::vector<uint8_t> pixels;
        WrongSizeFrame(std::shared_ptr<Leases> tracker,std::atomic<unsigned> &mapped)
            :leases(std::move(tracker)),maps(mapped),pixels(1344*760*3/2,128){metadata={1,1,now_us()};}
        ~WrongSizeFrame() override {
            {std::lock_guard<std::mutex> lock(leases->mutex);++leases->released;}leases->changed.notify_all();
        }
        Nv21View map() override {
            assert(++maps==1);return {pixels.data(),pixels.data()+1344*760,672,380,1344,1344};
        }
    };
    std::filesystem::create_directory(root/"mapping_failure");std::filesystem::current_path(root/"mapping_failure");
    auto bad_leases=std::make_shared<Leases>();auto bad_model=std::make_shared<ControlledValidator>();
    std::atomic<unsigned> bad_maps{0};
    {
        HighFpsPipeline pipeline(config,false,false,PipelineInputSource::CachedVideo,bad_model);
        pipeline.submit(std::make_shared<WrongSizeFrame>(bad_leases,bad_maps));
        const auto deadline=Clock::now()+std::chrono::seconds(2);
        while(!pipeline.failed() && Clock::now()<deadline)std::this_thread::yield();
        assert(pipeline.failed());bad_leases->wait(1);bounded_finish(pipeline,true);
    }
    assert(bad_maps==1 && bad_model->started==0);
    std::filesystem::current_path(original);
    std::cout<<"new ApproachPipeline end-to-end: independent model publication without a next input, three-source confirmation, strict age gates, negative no-refresh, stale crop/idle skip, one mapping, owned pixels and bounded shutdown passed; logs "<<root<<'\n';
}
