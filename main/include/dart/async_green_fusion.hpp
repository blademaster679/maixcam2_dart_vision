#pragma once
#include "dart/async_frame.hpp"
#include "dart/position_fusion.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace dart {

struct FusionTraditionalEvent {
    FrameMetadata source;
    uint64_t generation=0;
    Point2f center;
    float size=0;
    TargetEstimate source_target;
};

struct FusionModelEvent {
    FrameMetadata source;
    uint64_t generation=0;
    CandidateRoi roi;
    Point2f center;
    bool valid=false;
    float confidence=0, inference_ms=0;
    uint64_t inference_started_us=0, inference_completed_us=0, consumed_us=0;
    bool accepted=false,position_applied=false,identity_retained=false;
    std::string rejection_reason;
};

struct FusionStats {
    uint64_t registered=0,traditional_completed=0,model_completions=0;
    uint64_t model_accepted=0,model_applied=0,model_rejected=0;
    uint64_t rejected_stale=0,rejected_generation=0,rejected_duplicate=0,rejected_unknown_frame=0;
    uint64_t rejected_source=0,acquisitions=0,expirations=0,traditional_rejected=0;
    uint64_t snapshots=0;
};

struct FusionSnapshot {
    TargetEstimate target;
    PositionFusion position;
    uint64_t generation=1,updated_us=0;
    float roi_size_hint=0;
    FusionStats stats;
    explicit FusionSnapshot(const DetectorConfig &config={}) :position(config){}
    FusionSnapshot(const DetectorConfig &config,const CenterKalmanConfig &filter)
        :position(config,filter){}
};

// This state machine has exactly one owner. The separate queue wrapper below
// makes that owner a thread; deterministic tests call it directly with a clock.
class AsyncGreenFusionCore {
    struct Registration {
        FrameMetadata source;
        uint64_t generation,adopted_generation=0;
        bool model_applied=false;
    };
    ApplicationConfig config_;
    CenterKalmanConfig filter_config_;
    PositionFusion position_;
    std::deque<Registration> registered_;
    FrameMetadata latest_source_,identity_source_;
    TargetEstimate latest_traditional_;
    uint64_t latest_traditional_sequence_=0,latest_traditional_generation_=0;
    uint64_t generation_=1,last_model_source_=0;
    FusionStats stats_;

    static bool valid_source(const FrameMetadata &source,uint64_t now) {
        return source.sequence && source.received_us && source.received_us<=now;
    }
    bool known(const FrameMetadata &source,uint64_t generation) const {
        for(const auto &r:registered_)if(r.source.sequence==source.sequence &&
            r.source.received_us==source.received_us && r.generation==generation)return true;
        return false;
    }
    bool traditional_source_allowed(const FrameMetadata &source,uint64_t generation) const {
        for(const auto &r:registered_)if(r.source.sequence==source.sequence && r.source.received_us==source.received_us) {
            if(generation==generation_ && generation==r.generation)return true;
            // A model can acquire identity before the traditional branch from
            // that exact image completes. Preserve its ORIGINAL token, and
            // admit only the actual model's current identity anchor, never an
            // arbitrary pending crop from the previous search generation.
            return generation==r.generation && r.model_applied &&
                r.adopted_generation==generation_ && position_.identity_origin_sequence()==source.sequence;
        }
        return false;
    }
    void identity_change(uint64_t previous_origin) {
        const auto origin=position_.identity_origin_sequence();
        if(origin && origin!=previous_origin) {
            ++generation_;++stats_.acquisitions;
            for(auto &r:registered_)if(r.source.sequence==origin && r.model_applied)
                r.adopted_generation=generation_;
        }
    }
    void expire(uint64_t now) {
        if(position_.initialized() && !position_.has_track(now)) {
            position_.reset();registered_.clear();identity_source_={};last_model_source_=0;
            latest_traditional_={};latest_traditional_sequence_=latest_traditional_generation_=0;
            ++generation_;++stats_.expirations;
        }
    }
    static void uncalibrated(TargetEstimate &t) {
        t.angles_valid=false;t.safe_for_control=false;t.pose.valid=false;
        t.yaw_rad=t.pitch_rad=t.green.yaw_rad=t.green.pitch_rad=0;
        t.line_of_sight_camera={0,0,0};t.line_of_sight_rate_rad_s={0,0};t.angular_covariance={0,0};
    }
public:
    explicit AsyncGreenFusionCore(const ApplicationConfig &config)
        :AsyncGreenFusionCore(config,config.detector.center_filter){}
    AsyncGreenFusionCore(const ApplicationConfig &config,const CenterKalmanConfig &filter)
        :config_(config),filter_config_(filter),position_(config.detector,filter){}
    uint64_t generation() const {return generation_;}
    const FusionStats &stats() const {return stats_;}
    bool register_frame(const FrameMetadata &source,uint64_t now) {
        expire(now);
        if(!valid_source(source,now) || (latest_source_.received_us &&
            (source.received_us<=latest_source_.received_us || source.sequence<=latest_source_.sequence))) {
            ++stats_.rejected_source;return false;
        }
        latest_source_=source;
        // Registration is deliberately under the current owner generation,
        // including when this event just caused expiry. Old ROI results keep
        // their old token and will be rejected rather than relabelled.
        while(!registered_.empty() && (registered_.size()>=64 ||
            source.received_us-registered_.front().source.received_us>200000))registered_.pop_front();
        position_.register_frame(source.sequence,source.received_us);
        registered_.push_back({source,generation_});++stats_.registered;return true;
    }
    bool traditional(const FusionTraditionalEvent &event,uint64_t now) {
        expire(now);
        const auto previous_origin=position_.identity_origin_sequence();
        if(!valid_source(event.source,now) || now-event.source.received_us>100000 ||
            !traditional_source_allowed(event.source,event.generation) ||
            !position_.add_traditional(event.source.sequence,event.source.received_us,event.center,event.size)) {
            ++stats_.traditional_rejected;return false;
        }
        // Replaying an earlier traditional observation can also cause an
        // already-applied later model to start a new identity. Invalidate old
        // pending jobs just as when a model event itself changes the origin.
        identity_change(previous_origin);
        ++stats_.traditional_completed;
        if(event.source.sequence>=latest_traditional_sequence_) {
            latest_traditional_=event.source_target;latest_traditional_sequence_=event.source.sequence;
            latest_traditional_generation_=(event.generation==generation_ ||
                event.source.sequence==position_.identity_origin_sequence())?generation_:event.generation;
        }
        return true;
    }
    FusionModelEvent model(FusionModelEvent event,uint64_t now) {
        event.consumed_us=now;event.accepted=event.position_applied=event.identity_retained=false;
        event.rejection_reason.clear();++stats_.model_completions;
        expire(now);
        if(!valid_source(event.source,now) || (event.inference_completed_us &&
            (event.inference_completed_us>now || event.inference_completed_us<event.source.received_us))) {
            event.rejection_reason="invalid_source_or_completion";++stats_.rejected_source;
        } else if(now-event.source.received_us>100000) {
            event.rejection_reason="actual_consumption_age";++stats_.rejected_stale;
        } else if(event.generation!=generation_) {
            event.rejection_reason="generation";++stats_.rejected_generation;
        } else if(event.source.received_us<=last_model_source_) {
            event.rejection_reason="duplicate_or_older_model";++stats_.rejected_duplicate;
        } else if(!known(event.source,event.generation)) {
            event.rejection_reason="unknown_source_frame";++stats_.rejected_unknown_frame;
        } else {
            last_model_source_=event.source.received_us;event.accepted=true;
            const bool point_valid=event.valid && event.center.valid && std::isfinite(event.confidence) && std::isfinite(event.center.x) &&
                std::isfinite(event.center.y) && event.center.x>=0 && event.center.x<1344 && event.center.y>=0 && event.center.y<760;
            event.valid=point_valid;if(!point_valid)event.center={};
            if(point_valid) {
                const auto previous_origin=position_.identity_origin_sequence();
                event.position_applied=position_.add_model(event.source.sequence,event.source.received_us,event.center,event.confidence);
                if(!event.position_applied) {
                    event.accepted=false;event.rejection_reason="position_history_unavailable";++stats_.rejected_unknown_frame;
                } else {
                    identity_source_=event.source;++stats_.model_applied;
                    for(auto &r:registered_)if(r.source.sequence==event.source.sequence &&
                        r.source.received_us==event.source.received_us)r.model_applied=true;
                    // Keep the acquired model/history, but any other pending
                    // jobs keep their original (now old) token.
                    identity_change(previous_origin);
                }
            } else {
                // A negative model result does not update a position, size,
                // confidence, hit count, or the previous identity's timestamp.
                event.identity_retained=identity_source_.received_us &&
                    now>=identity_source_.received_us && now-identity_source_.received_us<=100000 && position_.has_track(now);
            }
        }
        if(event.accepted)++stats_.model_accepted;else ++stats_.model_rejected;
        return event;
    }
    FusionSnapshot snapshot(uint64_t now) {
        FusionSnapshot result(config_.detector,filter_config_);
        result.position=position_;result.generation=generation_;result.updated_us=now;
        auto &t=result.target;
        if(latest_traditional_sequence_==latest_source_.sequence && latest_traditional_generation_==generation_)
            t=latest_traditional_;
        t.source_metadata_valid=latest_source_.received_us!=0;
        t.source_sequence=latest_source_.sequence;t.source_pts_raw=latest_source_.pts_raw;
        t.source_received_us=latest_source_.received_us;t.timestamp_us=now;
        t.green=position_.estimate(now);t.position_only_tracking=true;
        t.position_source_sequence=position_.measurement_sequence();t.position_source_received_us=position_.measurement_time();
        t.position_measurement_from_model=position_.measurement_from_model();t.position_measurement_fused=position_.measurement_fused();
        t.model_source_sequence=identity_source_.sequence;t.model_source_received_us=identity_source_.received_us;
        t.model_confirmed=identity_source_.received_us && now>=identity_source_.received_us &&
            now-identity_source_.received_us<=100000 && position_.has_track(now);
        t.measurement_age_us=t.green.measurement_age_us;t.predicted=t.green.predicted;
        const bool fresh=!t.green.predicted || (t.green.measurement_age_us<=
            static_cast<uint64_t>(config_.detector.control_prediction_max_age_ms)*1000 &&
            t.green.missed_frames<=config_.detector.control_prediction_max_frames);
        t.valid=t.green.valid && t.model_confirmed && fresh;
        t.confidence=t.valid?t.green.confidence:0;
        t.align_point={t.green.center_x,t.green.center_y,t.valid};
        t.model_ran=false;t.model_inference_ms=0;t.armor={};t.pose={};t.armor_source_received_us=0;
        t.steering_mode=SteeringMode::LampApproach;
        t.state=t.green.state==TrackState::Candidate?SteeringTrackState::Acquiring:
            (t.green.valid?SteeringTrackState::Coasting:SteeringTrackState::Search);
        if(t.pixel_measurement.valid && (t.pixel_measurement.source_sequence!=latest_source_.sequence ||
            t.pixel_measurement.timestamp_us!=latest_source_.received_us))t.pixel_measurement={};
        result.roi_size_hint=position_.has_track(now)?position_.last_reliable_size(now):0;
        uncalibrated(t);++stats_.snapshots;result.stats=stats_;return result;
    }
};

class AsyncGreenFusion {
public:
    using Clock=std::function<uint64_t()>;
    using ModelObserver=std::function<void(const FusionModelEvent &)>;
private:
    enum class Kind {Register,Traditional,Model};
    struct Event {Kind kind;uint64_t ticket=0;FrameMetadata source;FusionTraditionalEvent traditional;FusionModelEvent model;};
    AsyncGreenFusionCore core_;
    Clock clock_;
    ModelObserver observer_;
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable ready_,completed_;
    std::deque<Event> queue_;
    bool stopping_=false,finished_=false;
    uint64_t submitted_=0,processed_=0;
    std::atomic<bool> failed_{false};
    std::shared_ptr<const FusionSnapshot> latest_;
    std::thread thread_;
    static uint64_t monotonic_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool post(Event event) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(stopping_ || failed_)return false;
            if(queue_.size()>=capacity_) {failed_=true;stopping_=true;ready_.notify_one();completed_.notify_all();return false;}
            event.ticket=++submitted_;queue_.push_back(std::move(event));
        }
        ready_.notify_one();return true;
    }
    void loop() noexcept {
        try {
            for(;;) {
                Event event;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    ready_.wait(lock,[this]{return stopping_ || !queue_.empty();});
                    if(queue_.empty())break;
                    event=std::move(queue_.front());queue_.pop_front();
                }
                const auto now=clock_();
                FusionModelEvent audit;
                if(event.kind==Kind::Register)core_.register_frame(event.source,now);
                else if(event.kind==Kind::Traditional)core_.traditional(event.traditional,now);
                else audit=core_.model(std::move(event.model),now);
                std::shared_ptr<const FusionSnapshot> snapshot=std::make_shared<FusionSnapshot>(core_.snapshot(clock_()));
                std::atomic_store(&latest_,std::move(snapshot));
                if(event.kind==Kind::Model && observer_)observer_(audit);
                {std::lock_guard<std::mutex> lock(mutex_);processed_=event.ticket;}
                completed_.notify_all();
            }
        } catch(...) {failed_=true;}
        completed_.notify_all();
    }
public:
    explicit AsyncGreenFusion(const ApplicationConfig &config,Clock clock={},ModelObserver observer={},std::size_t capacity=256)
        :AsyncGreenFusion(config,std::move(clock),std::move(observer),config.detector.center_filter,capacity){}
    AsyncGreenFusion(const ApplicationConfig &config,Clock clock,ModelObserver observer,
                     const CenterKalmanConfig &filter,std::size_t capacity=256)
        :core_(config,filter),clock_(clock?std::move(clock):Clock(monotonic_us)),observer_(std::move(observer)),capacity_(capacity) {
        if(!capacity_)throw std::invalid_argument("fusion event queue capacity must be positive");
        latest_=std::make_shared<FusionSnapshot>(core_.snapshot(clock_()));
        thread_=std::thread(&AsyncGreenFusion::loop,this);
    }
    ~AsyncGreenFusion(){finish();}
    AsyncGreenFusion(const AsyncGreenFusion &)=delete;
    AsyncGreenFusion &operator=(const AsyncGreenFusion &)=delete;
    bool register_frame(const FrameMetadata &source) {Event e;e.kind=Kind::Register;e.source=source;return post(std::move(e));}
    bool submit_traditional(FusionTraditionalEvent event) {Event e;e.kind=Kind::Traditional;e.traditional=std::move(event);return post(std::move(e));}
    bool submit_model(FusionModelEvent event) {Event e;e.kind=Kind::Model;e.model=std::move(event);return post(std::move(e));}
    std::shared_ptr<const FusionSnapshot> latest() const {return std::atomic_load(&latest_);}
    FusionStats stats() const {return latest()->stats;}
    bool failed() const {return failed_;}
    // Wait only for events already enqueued at entry, never for inference.
    bool synchronize() {
        std::unique_lock<std::mutex> lock(mutex_);const auto ticket=submitted_;
        completed_.wait(lock,[this,ticket]{return processed_>=ticket || failed_;});
        return !failed_;
    }
    bool flush(){return synchronize();}
    // Producers/model worker must be stopped before destruction. Already
    // enqueued events are drained before the owner thread exits.
    void finish() {
        {std::lock_guard<std::mutex> lock(mutex_);if(finished_)return;stopping_=true;finished_=true;}
        ready_.notify_one();if(thread_.joinable())thread_.join();
    }
};
} // namespace dart
