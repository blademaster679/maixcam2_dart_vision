#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace dart {
struct SmoothedCenter { bool valid=false,reset=false; double x=0,y=0; };
struct CenterKalmanConfig {
 double process_acceleration=250000;
 double size_sigma_factor=.06,minimum_sigma=1.5,maximum_sigma=4.0;
 uint64_t maximum_measurement_gap_us=50000;
 bool maneuver_velocity_correction=false;
};
struct CenterPredictionUncertainty {
 // Filter-model covariance, not a calibrated bound on image-space error.
 bool valid=false;
 double position_variance_x=0,position_variance_y=0,velocity_x=0,velocity_y=0;
 uint64_t measurement_age_us=0;
};
// Causal constant-velocity Kalman filter on accepted image measurements only.
// No predicted output on missing measurements. Units: pixels and seconds.
class CenterKalman {
 struct Axis {double p=0,v=0,p00=0,p01=0,p11=0,previous_innovation=0;};
 Axis x_,y_;bool initialized_=false;uint64_t timestamp_=0,generation_=0;
 CenterKalmanConfig config_;
 void predict(Axis &a,double dt) const {
  const double q=config_.process_acceleration; // continuous white acceleration spectral density
  a.p+=dt*a.v;
  a.p00+=2*dt*a.p01+dt*dt*a.p11+q*dt*dt*dt/3;
  a.p01+=dt*a.p11+q*dt*dt/2;a.p11+=q*dt;
 }
 static void correct(Axis &a,double z,double r,bool maneuver,double dt,bool size_based_sigma) {
  const double e=z-a.p;
  // Follow a sustained maneuver quickly instead of increasing smoothing lag.
  if(maneuver) {
   const double extra=e*e*.25;
   a.p00+=extra;
   // A sustained deceleration must be supported by two actual source-frame
   // innovations, not by a predicted/interpolated point or a single outlier.
   if(size_based_sigma && dt>=.005 && dt<=.05 && a.v*e<0 &&
      a.previous_innovation*e>0 && e*e>4*r &&
      a.previous_innovation*a.previous_innovation>4*r) {
    const double g=1/std::max(dt,.010); // <=100/s; bounded velocity-jump covariance.
    // PSD rank-one covariance: extra * [1,g]^T[1,g]. The old code
    // increased only p00, which reduced K1 during a large innovation.
    a.p01+=extra*g;a.p11+=extra*g*g;
   }
  }
  a.previous_innovation=e;
  const double p00=a.p00,p01=a.p01,p11=a.p11;
  const double k0=p00/(p00+r),k1=p01/(p00+r);
  a.p+=k0*e;a.v+=k1*e;
  // Joseph form avoids loss of positive covariance through cancellation.
  a.p00=(1-k0)*(1-k0)*p00+k0*k0*r;
  a.p01=(1-k0)*(p01-k1*p00)+k0*k1*r;
  a.p11=p11-2*k1*p01+k1*k1*(p00+r);
 }
 public:
 CenterKalman():CenterKalman(CenterKalmanConfig{}){}
 explicit CenterKalman(const CenterKalmanConfig &config):config_(config) {
  if(!std::isfinite(config.process_acceleration)||config.process_acceleration<0 ||
     !std::isfinite(config.size_sigma_factor)||config.size_sigma_factor<0 ||
     !std::isfinite(config.minimum_sigma)||config.minimum_sigma<=0 ||
     !std::isfinite(config.maximum_sigma)||config.maximum_sigma<config.minimum_sigma ||
     config.maximum_measurement_gap_us==0)
   throw std::invalid_argument("invalid center filter configuration");
 }
 void reset(){initialized_=false;}
 SmoothedCenter predict_at(uint64_t ts) const {
  if(!initialized_ || ts<timestamp_)return {};
  const double dt=(ts-timestamp_)/1000000.0;
  return {true,false,x_.p+dt*x_.v,y_.p+dt*y_.v};
 }
 CenterPredictionUncertainty predict_covariance(uint64_t ts) const {
  if(!initialized_ || ts<timestamp_)return {};
  const double dt=(ts-timestamp_)/1000000.0;
  auto x=x_,y=y_;predict(x,dt);predict(y,dt);
  const bool valid=std::isfinite(x.p00)&&std::isfinite(y.p00)&&x.p00>=0&&y.p00>=0;
  return {valid,x.p00,y.p00,x.v,y.v,ts-timestamp_};
 }
 SmoothedCenter update(bool valid,double x,double y,double diameter,uint64_t ts,uint64_t generation) {
  if(!valid||!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(diameter)) {reset();return {};}
  const double sigma=std::clamp(diameter*config_.size_sigma_factor,config_.minimum_sigma,config_.maximum_sigma),r=sigma*sigma;
  if(!initialized_||generation!=generation_||ts<=timestamp_||ts-timestamp_>config_.maximum_measurement_gap_us) {
   x_={x,0,r,0,1000000};y_={y,0,r,0,1000000};initialized_=true;timestamp_=ts;generation_=generation;
   return {true,true,x,y};
  }
  const double dt=(ts-timestamp_)/1000000.0;timestamp_=ts;
  predict(x_,dt);predict(y_,dt);
  const double ex=x-x_.p,ey=y-y_.p;
  // A gross discontinuity should not be turned into a long trail.
  if(std::hypot(ex,ey)>std::max(40.0,diameter*4)) {reset();return update(valid,x,y,diameter,ts,generation);}
  const bool maneuver=ex*ex/(x_.p00+r)+ey*ey/(y_.p00+r)>16;
  const bool size_based_sigma=config_.maneuver_velocity_correction &&
      diameter*config_.size_sigma_factor>config_.minimum_sigma;
  correct(x_,x,r,maneuver,dt,size_based_sigma);correct(y_,y,r,maneuver,dt,size_based_sigma);
  return {true,false,x_.p,y_.p};
 }
};
}
