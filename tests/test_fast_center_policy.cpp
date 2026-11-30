#include "dart/fast_center_measurement.hpp"
#include "dart/fast_center_tracker.hpp"
#include "dart/async_green_fusion.hpp"
#include <cassert>
#include <iostream>
#include <vector>
using namespace dart;
int main(){
 {
  FastFullVerificationSchedule cadence;assert(cadence.due(1000000,1));cadence.completed(1000000,1);
  assert(!cadence.due(1015000,1));cadence.completed(1015000,1); // A real same-image fallback counts as full verification.
  assert(!cadence.due(1033334,1));assert(!cadence.due(1048333,1));assert(cadence.due(1048334,1));
  assert(cadence.due(1048334,2)); // A different identity must verify immediately.
 }
 {
  FastFullVerificationSchedule cadence(100000);assert(cadence.due(1000000,1));cadence.completed(1000000,1);
  assert(!cadence.due(1033334,1));assert(!cadence.due(1099999,1));assert(cadence.due(1100000,1));
  cadence.completed(1040000,1); // Same-source fallback postpones periodic full.
  assert(!cadence.due(1139999,1));assert(cadence.due(1140000,1));
  assert(cadence.due(1050000,2)); // New generation always forces full.
  bool rejected=false;try{FastFullVerificationSchedule bad(0);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }
 for(int diameter=1;diameter<=5;++diameter){
  std::vector<uint8_t> image(128*128*3,10);const int left=62,top=61;
  for(int y=top;y<top+diameter;++y)for(int x=left;x<left+diameter;++x)image[(y*128+x)*3+1]=255;
  const auto m=measure_fast_green(image.data(),128,128,64,64,8);
  assert(m.valid&&std::abs(m.x-(left+(diameter-1)*.5f))<.001f&&std::abs(m.y-(top+(diameter-1)*.5f))<.001f);
 }
 {
  std::vector<uint8_t> image(128*128*3,10);
  image[3*(64*128+64)+1]=image[3*(64*128+65)+1]=162;
  // Even when these are the actual weak lamp pixels at the anchor, this
  // cheap path declines and lets the same image run full V1 verification.
  assert(!measure_fast_green(image.data(),128,128,64.5f,64,8).valid);
  image[3*(64*128+64)+1]=image[3*(64*128+65)+1]=255;
  const auto strong=measure_fast_green(image.data(),128,128,64.5f,64,8);
  assert(strong.valid&&std::abs(strong.x-64.5f)<.001f&&std::abs(strong.y-64)<.001f);
 }
 {
  std::vector<uint8_t> image(256*256*3,10);
  for(int y=0;y<256;++y)for(int x=0;x<256;++x){const int d=(x-128)*(x-128)+(y-128)*(y-128);auto*p=image.data()+3*(y*256+x);if(d<=80*80){p[1]=255;if(d<=45*45)p[0]=p[2]=255;}}
  const auto m=measure_fast_green(image.data(),256,256,128,128,24);assert(m.valid&&std::abs(m.x-128)<.001f&&std::abs(m.y-128)<.001f);
 }
 {
  std::vector<uint8_t> image(128*128*3,10);double sx=0,sy=0,n=0;
  // A specified half-disc: oracle is the actual visible pixel geometry,
  // never the anchor or a model/tracker prediction.
  for(int y=0;y<128;++y)for(int x=64;x<128;++x)if((x-64)*(x-64)+(y-64)*(y-64)<=12*12){image[(y*128+x)*3+1]=255;sx+=x;sy+=y;++n;}
  const auto m=measure_fast_green(image.data(),128,128,64,64,12);assert(m.valid&&std::abs(m.x-sx/n)<.001&&std::abs(m.y-sy/n)<.001&&m.x>68);
  std::fill(image.begin(),image.end(),10);assert(!measure_fast_green(image.data(),128,128,64,64,12).valid);
  for(int y=50;y<78;++y)for(int x=0;x<128;++x)image[(y*128+x)*3+1]=255;
  assert(!measure_fast_green(image.data(),128,128,64,64,24).valid);
  std::fill(image.begin(),image.end(),10);for(int y=56;y<72;++y)for(int x=120;x<128;++x)image[(y*128+x)*3+1]=255;
  assert(!measure_fast_green(image.data(),128,128,124,64,24).valid);
 }
 DetectorConfig c;c.confirm_hits=3;PositionFusion p(c);
 for(uint64_t i=1;i<=3;++i){p.register_frame(i,1000000+i*5556);assert(p.add_model(i,1000000+i*5556,{500,300,true},.9f));}
 const auto t=p.measurement_time();assert(select_fast_center(p,t,t,2,2,false).eligible);
 assert(!select_fast_center(p,t,t,1,2,false).eligible);
 assert(!select_fast_center(p,t,t,2,2,true).eligible);
 assert(!select_fast_center(p,t,t+100001,2,2,false).eligible);
 assert(!select_fast_center(p,t,t-1,2,2,false).eligible);
 const auto before_confirmation=p.source_snapshot(1011112);assert(!select_fast_center(before_confirmation,1011112,1011112,2,2,false).eligible);
 const auto earlier=p.source_snapshot(1005556);assert(earlier.measurement_sequence()==1);
 p.register_frame(4,t+5556);assert(p.add_traditional(4,t+5556,{500,300,true},12));
 const auto original_size=p.estimate(t+5556).apparent_size;assert(original_size==12);
 p.register_frame(5,t+11112);assert(p.add_traditional(5,t+11112,{501,300,true},0));
 assert(p.estimate(t+11112).apparent_size==12);assert(!p.add_traditional(5,t+11112,{501,300,true},90));
 // An unknown identity cannot be manufactured by a bright image component.
 PositionFusion empty(c);empty.register_frame(1,1000000);assert(!select_fast_center(empty,1000000,1000000,1,1,false).eligible);
 assert(empty.add_traditional(1,1000000,{500,300,true},0));assert(!empty.initialized());
 c.confirm_hits=4;PositionFusion once(c);
 for(uint64_t i=1;i<=3;++i){const auto time=1000000+i*5556;once.register_frame(i,time);assert(once.add_model(i,time,{500,300,true},.9));assert(once.add_traditional(i,time,{500,300,true},0));assert(!once.estimate(time).valid);}
 once.register_frame(4,1022224);assert(once.add_traditional(4,1022224,{500,300,true},0));assert(once.estimate(1022224).valid);
 {
  ApplicationConfig app;AsyncGreenFusionCore core(app);uint64_t gen=core.generation();
  for(uint64_t seq=1;seq<=3;++seq){FrameMetadata source{seq,seq,1000000+seq*5556};assert(core.register_frame(source,source.received_us));gen=core.generation();FusionModelEvent model;model.source=source;model.generation=gen;model.valid=true;model.center={500,300,true};model.confidence=.9f;assert(core.model(model,source.received_us).position_applied);}
  const auto last=core.snapshot(1016668);assert(last.target.valid&&last.target.model_source_sequence==3);
  FrameMetadata source{4,4,1022224};assert(core.register_frame(source,source.received_us));gen=core.generation();FusionModelEvent negative;negative.source=source;negative.generation=gen;assert(core.model(negative,source.received_us).identity_retained);
  FusionTraditionalEvent point;point.source=source;point.generation=gen-1;point.center={501,300,true};assert(!core.traditional(point,source.received_us));
  point.generation=gen;assert(core.traditional(point,source.received_us));const auto measured=core.snapshot(source.received_us);assert(measured.target.position_source_sequence==4&&measured.target.model_source_sequence==3);
  assert(!core.snapshot(1116669).target.valid); // Current colors/negative model cannot refresh identity.
 }
 std::cout<<"fast image geometry, tiny/large/occluded/edge/rail, identity/generation/source-prefix, unknown size and same-frame dedup passed\n";
}
