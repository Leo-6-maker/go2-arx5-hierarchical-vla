// Real MRT/bridge math, synthetic buffered policies; no simulator or ROS node.
// Linked separately to the byte-proven baseline and the passive observer.
#include <wbc_bridge/wbc_bridge_core.hpp>
#include <ocs2_mpc/MRT_BASE.h>
#include <ocs2_core/control/FeedforwardController.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>

struct HarnessMrt final : ocs2::MRT_BASE {
  void resetMpcNode(const ocs2::TargetTrajectories&) override {}
  void setCurrentObservation(const ocs2::SystemObservation&) override {}
  void buffer(double marker, bool expired=false) {
    auto c=std::make_unique<ocs2::CommandData>();
    c->mpcInitObservation_.time=marker;
    c->mpcInitObservation_.state=ocs2::vector_t::Zero(12);
    c->mpcInitObservation_.input=ocs2::vector_t::Zero(12);
    c->mpcTargetTrajectories_.timeTrajectory={0.,1.};
    c->mpcTargetTrajectories_.stateTrajectory={ocs2::vector_t::Constant(7,marker),ocs2::vector_t::Constant(7,marker)};
    c->mpcTargetTrajectories_.inputTrajectory={ocs2::vector_t::Zero(12),ocs2::vector_t::Zero(12)};
    auto p=std::make_unique<ocs2::PrimalSolution>();
    p->timeTrajectory_=expired?ocs2::scalar_array_t{0.,.1}:ocs2::scalar_array_t{0.,.5,1.};
    for(double t:p->timeTrajectory_) {
      auto x=ocs2::vector_t::Constant(12,marker).eval();
      x(2)=.36+t*.01; x(3)=.05; x(4)=.02; x(5)=-.03;
      for(int j=6;j<12;++j)x(j)+=t*.04;
      p->stateTrajectory_.push_back(x);
      p->inputTrajectory_.push_back(ocs2::vector_t::Constant(12,.02+marker*.01));
    }
    p->controllerPtr_=std::make_unique<ocs2::FeedforwardController>(p->timeTrajectory_,p->inputTrajectory_);
    p->modeSchedule_.modeSequence={0};
    moveToBuffer(std::move(c),std::move(p),std::make_unique<ocs2::PerformanceIndex>());
  }
};
template<class T> void emit(std::ofstream& f,const T& value) {
  f.write(reinterpret_cast<const char*>(&value),sizeof(T));
}
int main(int argc,char**argv) {
  if(argc!=2)return 2;
  std::ofstream binary(argv[1],std::ios::binary|std::ios::out);
  if(!binary)return 3;
  for(int i=0;i<512;++i) {
    const int kind=i%8; HarnessMrt mrt;
    ocs2::mobile_manipulator::ManipulatorModelInfo info{};
    info.manipulatorModelType=ocs2::mobile_manipulator::ManipulatorModelType::FullyActuatedFloatingArmManipulator;
    info.stateDim=12;info.inputDim=12;info.armDim=6;
    wbc_bridge::BridgeConfig cfg;
    cfg.mode=kind==5?wbc_bridge::CMD_MODE_IDLE:wbc_bridge::CMD_MODE_FULL;
    if(kind==7){cfg.pose_lookahead_s=.7;cfg.arm_pose_lookahead_s=.45;}
    wbc_bridge::WbcBridgeCore bridge(mrt,info,cfg);
    double visual=-1.,expected=-1.;
    if(kind!=0){
      mrt.buffer(.11);mrt.updatePolicy();
      visual=mrt.getCommand().mpcTargetTrajectories_.stateTrajectory.front()(0);
      if(kind==1||kind==6||kind==7){expected=kind==6?9.:.22;mrt.buffer(expected);}
      else if(kind==3){expected=.33;mrt.buffer(expected,true);}
      else expected=.11;
    }
    ocs2::SystemObservation obs;
    obs.time=.5;obs.state=ocs2::vector_t::Constant(12,.1);obs.input=ocs2::vector_t::Zero(12);obs.mode=0;
    if(kind==4)obs.state(0)=std::numeric_limits<double>::quiet_NaN();
    wbc_bridge::CmdMsg out{};
    const auto t0=std::chrono::steady_clock::now();
    bool ok=bridge.Evaluate(obs,out);
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t0).count();
    emit(binary,i);emit(binary,ok);
    for(float x:out.base_lin_vel_body_xy)emit(binary,x);
    emit(binary,out.base_ang_vel_body_z);emit(binary,out.body_height_cmd);
    emit(binary,out.body_pitch_cmd);emit(binary,out.body_roll_cmd);
    for(float x:out.arm_q_cmd)emit(binary,x);
    for(float x:out.arm_dq_cmd)emit(binary,x);
    emit(binary,out.gripper_cmd);emit(binary,out.policy_time);emit(binary,out.solver_ok);emit(binary,out.mode);
    std::cout<<"{\"case\":"<<i<<",\"kind\":"<<kind<<",\"ok\":"<<(ok?"true":"false")
      <<",\"visualizer_marker\":"<<visual<<",\"expected_used_marker\":"<<expected
      <<",\"evaluate_ns\":"<<ns<<"}\n";
  }
  return binary.good()?0:4;
}
