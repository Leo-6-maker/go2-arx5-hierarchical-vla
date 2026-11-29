// Join the direct Core call to the actual node publication, without changing
// messages. This proves publication only; consumer/tick joins need real traces.
#pragma once
#include "v91_selected_observer.hpp"
namespace v91 {
inline void node_arm(int64_t source_clock_ns,int64_t start_clock_ns,int clock_type,
                     int32_t stamp_sec,uint32_t stamp_nanosec) noexcept {
  FILE* f=stream();if(!f||current_call==0||current_call>100000)return;
  flockfile(f);
  std::fprintf(f,"{\"schema\":\"V91_DIRECT_SELECTED_USE\",\"event\":\"NODE_ARM_PUBLISH_RETURNED\",\"call\":%llu,\"monotonic_ns\":%llu,\"source_ROS_clock_ns\":%lld,\"bridge_start_ROS_clock_ns\":%lld,\"ROS_clock_type\":%d,\"arm_message_stamp_sec\":%d,\"arm_message_stamp_nanosec\":%u,\"physics_tick\":null,\"consumer_ack\":null}\n",
    (unsigned long long)current_call,(unsigned long long)monotonic_ns(),(long long)source_clock_ns,
    (long long)start_clock_ns,clock_type,stamp_sec,stamp_nanosec);
  funlockfile(f);
}
inline void node_base() noexcept {
  FILE* f=stream();if(!f||current_call==0||current_call>100000)return;
  flockfile(f);
  std::fprintf(f,"{\"schema\":\"V91_DIRECT_SELECTED_USE\",\"event\":\"NODE_BASE_PUBLISH_RETURNED\",\"call\":%llu,\"monotonic_ns\":%llu,\"base_message_sequence\":null,\"consumer_ack\":null,\"physics_tick\":null}\n",
    (unsigned long long)current_call,(unsigned long long)monotonic_ns());
  funlockfile(f);
}
}
