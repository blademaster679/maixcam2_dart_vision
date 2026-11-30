#include "dart/center_kalman.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    dart::CenterKalmanConfig continuous_config;
    continuous_config.maximum_measurement_gap_us = 100000;
    dart::CenterKalman legacy_default, continuous(continuous_config), unread(continuous_config);
    for (uint64_t i=0; i<6; ++i) {
        const auto t=1000000+i*20000;
        // Synthetic observations have an independently specified 50 px/s motion.
        const double x=100+i;
        legacy_default.update(true,x,200,10,t,7);
        continuous.update(true,x,200,10,t,7);
        unread.update(true,x,200,10,t,7);
    }
    const auto now=1100000ULL;
    const auto current=continuous.predict_covariance(now);
    const auto absent=continuous.predict_covariance(now+80000);
    assert(current.valid && absent.valid && current.velocity_x>0);
    assert(absent.measurement_age_us==80000);
    assert(absent.position_variance_x>current.position_variance_x);
    assert(absent.position_variance_y>current.position_variance_y);
    assert(!continuous.predict_covariance(now-1).valid);
    const auto prediction=continuous.predict_at(now+80000);
    assert(prediction.valid && prediction.x>105);
    // Queries are non-mutating: they neither consume time nor create observations.
    const auto a=continuous.update(true,109,200,10,now+80000,7);
    const auto b=unread.update(true,109,200,10,now+80000,7);
    assert(a.x==b.x && a.y==b.y && a.reset==b.reset);
    assert(!a.reset);
    const auto reset=legacy_default.update(true,109,200,10,now+80000,7);
    assert(reset.reset && reset.x==109);
    assert(legacy_default.predict_covariance(now+80000).velocity_x==0);
    assert(continuous.predict_covariance(now+80000).velocity_x>0);
    // An expired gap or new identity still resets velocity for the optional mode.
    assert(continuous.update(true,120,200,10,now+180001,7).reset);
    assert(continuous.update(true,121,200,10,now+190001,8).reset);
    assert(continuous.predict_covariance(now+190001).velocity_x==0);
    continuous.reset();
    assert(!continuous.predict_covariance(now+200000).valid);
    bool rejected=false;
    try {
        auto bad=continuous_config;bad.minimum_sigma=0;
        dart::CenterKalman invalid(bad);
    } catch(const std::invalid_argument &) { rejected=true; }
    assert(rejected);
    std::cout << "optional bounded-gap continuity, covariance growth, query purity and identity reset passed\n";
}
