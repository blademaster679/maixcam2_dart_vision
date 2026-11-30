#include <map>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main original_approach_test_main
#include "test_approach_pipeline.cpp"
#undef main
#pragma GCC diagnostic pop
struct FastValidator final:TargetPoseValidator {
 std::mutex mutex;std::condition_variable changed;unsigned started=0;bool release_four=false;
 PoseValidation validate(maix::image::Image &image,const CandidateRoi&) override {
  unsigned call;{std::unique_lock<std::mutex> lock(mutex);call=++started;changed.notify_all();if(call==4)assert(changed.wait_for(lock,std::chrono::seconds(2),[&]{return release_four;}));}
  PoseValidation result;result.valid=call<=3;result.confidence=.9;
  if(result.valid){const auto*p=static_cast<const uint8_t*>(image.data());double sx=0,sy=0,n=0;
   for(int y=0;y<image.height();++y)for(int x=0;x<image.width();++x){const int i=3*(y*image.width()+x);if(int(p[i+1])-std::max(p[i],p[i+2])>=30){sx+=x;sy+=y;++n;}}
   assert(n>0);result.keypoints[0]={float(sx/n),float(sy/n),true};}
  return result;
 }
 void wait(unsigned call){std::unique_lock<std::mutex> lock(mutex);assert(changed.wait_for(lock,std::chrono::seconds(2),[&]{return started>=call;}));}
 void allow(){std::lock_guard<std::mutex>lock(mutex);release_four=true;changed.notify_all();}
};
static std::shared_ptr<SyntheticFrame> fast_frame(unsigned seq,std::shared_ptr<Leases>leases,int shift=0,bool empty=false,uint64_t source_us=0){
 auto f=std::make_shared<SyntheticFrame>(seq,std::move(leases),source_us);
 std::fill(f->pixels.begin(),f->pixels.begin()+1344*760,32);std::fill(f->pixels.begin()+1344*760,f->pixels.end(),128);
 if(!empty){for(int y=302;y<314;++y)for(int x=402+shift;x<414+shift;++x)f->pixels[y*1344+x]=140;
  for(int y=302;y<314;y+=2)for(int x=402+shift;x<414+shift;x+=2){f->pixels[1344*760+(y/2)*1344+x]=40;f->pixels[1344*760+(y/2)*1344+x+1]=60;}}
 return f;
}
int main(){
 auto config=settings();config.highfps.fast_center=true;
 {auto invalid=config;invalid.highfps.async_fusion=false;bool rejected=false;try{HighFpsPipeline p(invalid,false,false,PipelineInputSource::CachedVideo,std::make_shared<FastValidator>());}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
 const auto original=std::filesystem::current_path();auto pattern=(std::filesystem::temp_directory_path()/"fast-pipeline-test-XXXXXX").string();std::vector<char>temp(pattern.begin(),pattern.end());temp.push_back(0);const auto dir=mkdtemp(temp.data());assert(dir);std::filesystem::current_path(dir);
 {std::ofstream f("fast_config.conf");f<<"camera.width=1344\ncamera.height=760\ncamera.fps=180\nhighfps.fast_center=true\nhighfps.async_fusion=true\nhighfps.fast_full_verification_ms=100\ncenter_filter.maneuver_velocity_correction=true\n";}const auto parsed=load_application_config("fast_config.conf");assert(parsed.highfps.fast_center&&parsed.highfps.async_fusion&&parsed.highfps.fast_full_verification_ms==100&&parsed.detector.center_filter.maneuver_velocity_correction);
 {std::ofstream f("invalid_fast.conf");f<<"highfps.fast_center=true\n";}bool bad_config=false;try{load_application_config("invalid_fast.conf");}catch(const std::runtime_error&){bad_config=true;}assert(bad_config);
 auto leases=std::make_shared<Leases>();auto model=std::make_shared<FastValidator>();std::array<uint64_t,6> times{};
 const auto source_origin=now_us();
 auto submit_time=[&](unsigned seq){const auto time=source_origin+(seq-1)*5556;
  std::this_thread::sleep_until(Clock::time_point(std::chrono::microseconds(time)));return time;};
 {
  HighFpsPipeline pipeline(config,false,false,PipelineInputSource::CachedVideo,model);
  for(unsigned seq=1;seq<=3;++seq){auto f=fast_frame(seq,leases,0,false,submit_time(seq));times[seq-1]=f->metadata.received_us;pipeline.submit(std::move(f));model->wait(seq);
   await_publication([&](const std::string&r){return number(r,"model_source_sequence")==seq&&(seq<3||boolean(r,"valid"));});}
  auto fourth=fast_frame(4,leases,4,false,submit_time(4));times[3]=fourth->metadata.received_us;pipeline.submit(std::move(fourth));model->wait(4);leases->wait(4);
  const auto current=await_publication([&](const std::string&r){return number(r,"position_source_sequence")==4&&number(r,"model_source_sequence")==3;});
  assert(number(current,"position_source_received_us")==times[3]);assert(!boolean(current,"safe_for_control"));
  // A real weak two-pixel green component at the lamp location is insufficient
  // for this cheap path. It must invoke full V1 on the SAME image, rather than
  // invent a center or declare a global miss without appearance verification.
  auto fifth=fast_frame(5,leases,0,true,submit_time(5));
  fifth->pixels[306*1344+410]=fifth->pixels[306*1344+411]=122;
  fifth->pixels[1344*760+153*1344+410]=95;fifth->pixels[1344*760+153*1344+411]=101;
  times[4]=fifth->metadata.received_us;pipeline.submit(std::move(fifth));
  await_publication([&](const std::string&r){return number(r,"source_sequence")==5&&number(r,"position_source_sequence")==4&&number(r,"missed_frames")==1;});
  // A clock boundary is under test, not a guessed detector completion delay.
  std::this_thread::sleep_until(Clock::time_point(std::chrono::microseconds(times[4]+34000)));
  auto sixth=fast_frame(6,leases,4,false,times[4]+34000);times[5]=sixth->metadata.received_us;pipeline.submit(std::move(sixth));
  await_publication([&](const std::string&r){return number(r,"source_sequence")==6&&number(r,"missed_frames")==2;});
  model->allow();bounded_finish(pipeline);
 }
 const auto measurements=records("measurements.jsonl");std::map<unsigned,std::string>by_sequence;
 for(const auto&r:measurements)by_sequence.emplace(number(r,"sequence"),r);
 assert(by_sequence.size()==6);
 const auto&four=by_sequence.at(4);assert(four.find("\"measurement_kind\":\"fast_component\"")!=std::string::npos);assert(boolean(four,"fast_valid")&&!boolean(four,"full_verification_ran"));
 const auto point=four.find("\"traditional\":");assert(boolean(four,"valid",point));const auto x=four.find("\"x\":",point);assert(x!=std::string::npos);assert(std::abs(std::stof(four.substr(x+4))-411.5f)<.01f);
 assert(four.find("\"size\":0",point)!=std::string::npos);const auto pixel=four.find("\"pixel_measurement\":");assert(pixel!=std::string::npos&&!boolean(four,"valid",pixel));
 const auto&five=by_sequence.at(5);assert(boolean(five,"fast_attempted")&&!boolean(five,"fast_valid")&&boolean(five,"full_verification_ran"));assert(five.find("full_v1_fallback")!=std::string::npos);
 const auto&six=by_sequence.at(6);assert(boolean(six,"full_verify_due")&&boolean(six,"full_verification_ran")&&!boolean(six,"fast_attempted"));
 assert(!boolean(by_sequence.at(1),"fast_attempted"));assert(!boolean(by_sequence.at(2),"fast_attempted"));
 assert(leases->released==6);std::filesystem::current_path(original);
 // A100ms configuration skips the old33.334ms periodic full pass, while
 // retaining immediate same-image fallback on a weak current component.
 {
  const auto second=std::filesystem::path(dir)/"period100";std::filesystem::create_directory(second);std::filesystem::current_path(second);
  auto longer=config;longer.highfps.fast_full_verification_ms=100;longer.detector.center_filter.maneuver_velocity_correction=true;
  auto owned=std::make_shared<Leases>();auto validator=std::make_shared<FastValidator>();const auto origin=now_us();
  auto at=[&](uint64_t offset){const auto t=origin+offset;std::this_thread::sleep_until(Clock::time_point(std::chrono::microseconds(t)));return t;};
  {
   HighFpsPipeline pipeline(longer,false,false,PipelineInputSource::CachedVideo,validator);
   for(unsigned seq=1;seq<=3;++seq){pipeline.submit(fast_frame(seq,owned,0,false,at((seq-1)*5556)));validator->wait(seq);await_publication([&](const std::string&r){return number(r,"model_source_sequence")==seq&&(seq<3||boolean(r,"valid"));});}
   pipeline.submit(fast_frame(4,owned,4,false,at(16668)));validator->wait(4);
   await_publication([&](const std::string&r){return number(r,"position_source_sequence")==4;});
   pipeline.submit(fast_frame(5,owned,4,false,at(22224)));
   await_publication([&](const std::string&r){return number(r,"position_source_sequence")==5;});
   pipeline.submit(fast_frame(6,owned,4,false,at(56224)));
   await_publication([&](const std::string&r){return number(r,"position_source_sequence")==6;});
   auto weak=fast_frame(7,owned,0,true,at(61780));weak->pixels[306*1344+410]=weak->pixels[306*1344+411]=122;
   weak->pixels[1344*760+153*1344+410]=95;weak->pixels[1344*760+153*1344+411]=101;pipeline.submit(std::move(weak));
   await_publication([&](const std::string&r){return number(r,"source_sequence")==7&&number(r,"missed_frames")==1;});
   validator->allow();bounded_finish(pipeline);
  }
  const auto rows=records("measurements.jsonl");std::map<unsigned,std::string> indexed;for(const auto&r:rows)indexed.emplace(number(r,"sequence"),r);
  assert(indexed.size()==7);assert(!boolean(indexed.at(6),"full_verify_due")&&boolean(indexed.at(6),"fast_valid")&&!boolean(indexed.at(6),"full_verification_ran"));
  assert(boolean(indexed.at(7),"fast_attempted")&&!boolean(indexed.at(7),"fast_valid")&&boolean(indexed.at(7),"full_verification_ran"));
  assert(owned->released==7);std::filesystem::current_path(original);
 }
 std::cout<<"fast runtime current source, model-independent completion, rawPixel unknown, weak-two-pixel same-frame fallback, source30Hz full verification and lease release passed; logs "<<dir<<'\n';
}
