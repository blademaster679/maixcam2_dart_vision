// Independent failure localization only. Human-centered crops are diagnostics,
// never formal pipeline inputs or new ground truth / recall measurements.
#define main cached_replay_entry
#include "../video_replay/board_nv21_replay.cpp"
#undef main
#include "../full180_v6/range_lut.hpp"
#include <sstream>

int main(int argc,char **argv) {
    try {
        if(argc!=4)throw std::runtime_error("usage: crop_probe CONFIG INPUT CASES_TSV");
        std::signal(SIGINT,handle_signal);std::signal(SIGTERM,handle_signal);
        cv::setNumThreads(1);av_log_set_level(AV_LOG_ERROR);
        const auto config=dart::load_application_config(argv[1]);
        auto validator=dart::create_yolo_pose_validator(config.npu);
        if(!validator)throw std::runtime_error("model required");
        VerifiedRangeLut range;std::ifstream cases(argv[3]);
        if(!cases)throw std::runtime_error("missing cases file");
        std::string id;int frame,x,y,w,h,human,count=0;float tx,ty;
        std::cout<<std::setprecision(9);
        while(cases>>id>>frame>>tx>>ty>>x>>y>>w>>h>>human) {
            if(++count>12 || frame<0 || frame>=18000 || (human!=0 && human!=1))throw std::runtime_error("case bound");
            if(id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-")!=std::string::npos)throw std::runtime_error("case id");
            Options options;options.input=argv[2];options.start_seconds=frame/180.;
            Decoder decoder;decoder.open(options);DecodeTiming timing;int got=-1,decoded=0;
            while(decoder.next(timing)) {
                ++decoded;got=std::llround(av_q2d(decoder.timebase)*(decoder.frame->best_effort_timestamp-decoder.stream_start)*180.);
                if(got>=frame)break;
                if(decoded>500)throw std::runtime_error("preroll bound exceeded");
            }
            if(got!=frame)throw std::runtime_error("wrong source frame");
            CachedFrame cache;cache.data.resize(kFrameBytes);range.convert(*decoder.frame,cache);
            dart::Nv21View view{cache.data.data(),cache.data.data()+kWidth*kHeight,kWidth,kHeight,kWidth,kWidth};
            const auto proposals=dart::nv21_green_proposals(view);
            std::cout<<"PROBE_JSON={\"id\":\""<<id<<"\",\"frame\":"<<frame<<",\"decoded_with_preroll\":"<<decoded
                     <<",\"human_target_supplied_for_diagnosis_only\":"<<(human?"true":"false")<<",\"proposals\":[";
            bool first=true;
            for(const auto &p:proposals){if(!first)std::cout<<',';first=false;std::cout<<'['<<p.x<<','<<p.y<<']';}
            std::cout<<"],\"crops\":[";
            std::vector<std::pair<std::string,dart::CandidateRoi>> crops{{"actual_pipeline_roi",{x,y,w,h}}};
            if(human)for(int size:{96,128,256,384})crops.push_back({"human_centered_"+std::to_string(size),dart::source_roi(tx,ty,size,kWidth,kHeight)});
            first=true;
            for(const auto &entry:crops) {
                const auto &roi=entry.second;
                auto image=dart::nv21_rgb_region(view,roi);
                const auto started=Clock::now();auto result=validator->validate(*image,{0,0,roi.width,roi.height});
                const auto elapsed=elapsed_ms(started);const auto &p=result.keypoints[0];
                if(!first)std::cout<<',';
                first=false;
                std::cout<<"{\"kind\":\""<<entry.first<<"\",\"roi\":["<<roi.x<<','<<roi.y<<','<<roi.width<<','<<roi.height
                         <<"],\"valid\":"<<(result.valid?"true":"false")<<",\"x\":"<<(result.valid?p.x+roi.x:0)
                         <<",\"y\":"<<(result.valid?p.y+roi.y:0)<<",\"confidence\":"<<result.confidence<<",\"inference_ms\":"<<elapsed<<'}';
            }
            std::cout<<"]}"<<std::endl;
        }
        if(!cases.eof() || !count)throw std::runtime_error("invalid/empty TSV");
        return 0;
    }catch(const std::exception &e){std::cerr<<"fatal probe: "<<e.what()<<std::endl;return 1;}
}
