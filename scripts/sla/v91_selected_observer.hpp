// Passive direct-use observer for an isolated, separately qualified controller.
// The baseline build has no include/call when V91_OBSERVER is not defined.
// Logging is disabled unless a new V91_SELECTED_TRACE file is explicitly set.
#pragma once
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <ocs2_mpc/MRT_BASE.h>
#include <wbc_bridge/wbc_bridge_core.hpp>

namespace v91 {
inline thread_local uint64_t current_call = 0;
inline std::atomic<uint64_t> calls{0};
inline std::atomic<uint64_t> dropped{0};
inline FILE* stream() noexcept {
  static FILE* file = []() noexcept -> FILE* {
    const char* path = std::getenv("V91_SELECTED_TRACE");
    if (!path || !*path) return nullptr;
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return nullptr;
    FILE* f = ::fdopen(fd, "w");
    if (!f) { ::close(fd); return nullptr; }
    ::setvbuf(f, nullptr, _IOFBF, 1024 * 1024);
    return f;
  }();
  return file;
}
inline bool enabled() noexcept { return stream() != nullptr; }
inline uint64_t monotonic_ns() noexcept {
  timespec ts{}; clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
inline void number(FILE* f, double x) noexcept {
  if (std::isfinite(x)) std::fprintf(f, "%.17g", x); else std::fputs("null", f);
}
template<class Vector> inline void vector(FILE* f, const Vector& v) noexcept {
  std::fputc('[', f);
  for (long i=0;i<v.size();++i) { if(i)std::fputc(',',f); number(f,v[i]); }
  std::fputc(']', f);
}
inline uint64_t bytes(uint64_t hash, const void* raw, size_t n) noexcept {
  auto p=static_cast<const unsigned char*>(raw);
  for(size_t i=0;i<n;++i)hash=(hash^p[i])*1099511628211ULL;
  return hash;
}
template<class Vector> inline uint64_t hash_vector(uint64_t h,const Vector& v) noexcept {
  const int64_t n=v.size(); h=bytes(h,&n,sizeof(n));
  return bytes(h,v.data(),sizeof(double)*v.size());
}
inline uint64_t policy_identity(const ocs2::PrimalSolution& p,const ocs2::CommandData& c) noexcept {
  uint64_t h=14695981039346656037ULL;
  h=hash_vector(h,p.timeTrajectory_);
  for(const auto& v:p.stateTrajectory_)h=hash_vector(h,v);
  for(const auto& v:p.inputTrajectory_)h=hash_vector(h,v);
  h=hash_vector(h,c.mpcTargetTrajectories_.timeTrajectory);
  for(const auto& v:c.mpcTargetTrajectories_.stateTrajectory)h=hash_vector(h,v);
  for(const auto& v:c.mpcTargetTrajectories_.inputTrajectory)h=hash_vector(h,v);
  h=bytes(h,&c.mpcInitObservation_.time,sizeof(double));
  return h;
}
// Called immediately after the real evaluatePolicy returned, following the
// internal updatePolicy. It never calls updatePolicy or evaluatePolicy itself.
inline void used(const ocs2::MRT_BASE& mrt,const ocs2::SystemObservation& obs,
                 double evaluation_time,const ocs2::vector_t& evaluated_state,
                 const ocs2::vector_t& evaluated_input,size_t evaluated_mode) noexcept {
  const uint64_t started=monotonic_ns(); FILE* f=stream();if(!f)return;
  const uint64_t id=++calls;current_call=id;
  if(id>100000){++dropped;return;}
  try {
    const auto& policy=mrt.getPolicy();const auto& command=mrt.getCommand();
    const uint64_t content=policy_identity(policy,command);
    flockfile(f);
    std::fprintf(f,"{\"schema\":\"V91_DIRECT_SELECTED_USE\",\"event\":\"POLICY_USED\",\"call\":%llu,\"monotonic_ns\":%llu,\"observation_time_s\":",(unsigned long long)id,(unsigned long long)started);
    number(f,obs.time);std::fputs(",\"evaluation_time_s\":",f);number(f,evaluation_time);
    std::fprintf(f,",\"solution_content_fnv64\":\"%016llx\",\"active_solution_address\":\"%p\",\"solver_init_time_s\":",(unsigned long long)content,(const void*)&policy);
    number(f,command.mpcInitObservation_.time);
    std::fputs(",\"policy_time_trajectory\":",f);vector(f,policy.timeTrajectory_);
    std::fputs(",\"selected_target_times\":",f);vector(f,command.mpcTargetTrajectories_.timeTrajectory);
    std::fputs(",\"selected_target_states\":[",f);
    for(size_t i=0;i<command.mpcTargetTrajectories_.stateTrajectory.size();++i){if(i)std::fputc(',',f);vector(f,command.mpcTargetTrajectories_.stateTrajectory[i]);}
    std::fputs("],\"actual_observation_state\":",f);vector(f,obs.state);
    std::fputs(",\"evaluated_policy_state\":",f);vector(f,evaluated_state);
    std::fputs(",\"evaluated_policy_input\":",f);vector(f,evaluated_input);
    std::fprintf(f,",\"evaluated_mode\":%zu,\"physics_tick\":null,\"wire_sha256\":null,\"solver_native_sequence\":null,\"dropped_before\":%llu,\"observer_work_ns\":%llu}\n",evaluated_mode,(unsigned long long)dropped.load(),(unsigned long long)(monotonic_ns()-started));
    funlockfile(f);
  } catch(...) { ++dropped; }
}
inline void command(const wbc_bridge::CmdMsg& out) noexcept {
  FILE* f=stream();if(!f||current_call==0||current_call>100000)return;
  const auto now=monotonic_ns();flockfile(f);
  std::fprintf(f,"{\"schema\":\"V91_DIRECT_SELECTED_USE\",\"event\":\"BRIDGE_COMMAND\",\"call\":%llu,\"monotonic_ns\":%llu,\"policy_time_s\":",(unsigned long long)current_call,(unsigned long long)now);
  number(f,out.policy_time);
  std::fputs(",\"arm_q_cmd\":[",f);for(int i=0;i<6;++i){if(i)std::fputc(',',f);number(f,out.arm_q_cmd[i]);}
  std::fputs("],\"arm_dq_cmd\":[",f);for(int i=0;i<6;++i){if(i)std::fputc(',',f);number(f,out.arm_dq_cmd[i]);}
  std::fputs("],\"base_request\":[",f);number(f,out.base_lin_vel_body_xy[0]);std::fputc(',',f);number(f,out.base_lin_vel_body_xy[1]);std::fputc(',',f);number(f,out.base_ang_vel_body_z);std::fputc(',',f);number(f,out.body_height_cmd);std::fputc(',',f);number(f,out.body_pitch_cmd);std::fputc(',',f);number(f,out.body_roll_cmd);
  std::fprintf(f,"],\"solver_ok\":%u,\"mode\":%u,\"physics_tick\":null}\n",unsigned(out.solver_ok),unsigned(out.mode));
  funlockfile(f);
}
} // namespace v91
