#include "dart/track_continuity.hpp"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
int main() {
    using namespace dart;
    std::vector<TrackContinuity> arms;
    for(auto method:{CoastMethod::Hold,CoastMethod::Linear,CoastMethod::Damped}) {
        TrackContinuityConfig c;c.enabled=true;c.method=method;arms.emplace_back(c);
    }
    TrackContinuityConfig longer;longer.enabled=true;longer.max_age_us=75000;arms.emplace_back(longer);
    std::cout<<std::setprecision(12);
    char kind;
    while(std::cin>>kind) {
        if(kind=='P') {
            ContinuityInput p;
            std::cin>>p.timestamp_us>>p.generation>>p.position_sequence>>p.position_us>>p.model_us
                >>p.strict_valid>>p.position_valid>>p.model_confirmed>>p.x>>p.y>>p.size;
            if(!std::cin)return 2;
            for(auto &arm:arms)arm.ingest(p);
        } else if(kind=='Q') {
            uint64_t frame,t;std::cin>>frame>>t;if(!std::cin)return 2;
            for(unsigned a=0;a<arms.size();++a) {
                auto r=arms[a].at(t);
                std::cout<<frame<<','<<a<<','<<t<<','<<continuity_state_name(r.state)<<','<<r.available<<','<<r.predicted
                    <<','<<r.x<<','<<r.y<<','<<r.generation<<','<<r.track_id<<','<<r.source_sequence<<','<<r.source_us
                    <<','<<r.measurement_age_us<<','<<r.prediction_gap_us<<','<<r.expires_at_us<<','<<r.reason<<'\n';
            }
        } else return 3;
    }
}
