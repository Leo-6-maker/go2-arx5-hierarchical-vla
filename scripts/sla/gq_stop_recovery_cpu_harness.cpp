// Fault then repaired-input recovery test. Private MjData and timestamp stub
// only; NEVER invokes the MuJoCo integrator or any native controller.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <signal.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <cstdint>
#include <cstdlib>
static int downstream_calls=0, signals=0;
static void stub(const mjModel*,mjData* d){++downstream_calls;d->time+=.002;}
static void* next(void*,const char* name){return std::strcmp(name,"mj_step")==0?reinterpret_cast<void*>(&stub):nullptr;}
#define dlsym next
#define mj_step GQDriverStep
#include GQ_DRIVER_SOURCE
#undef mj_step
#undef dlsym
static void interrupted(int){++signals;}
static void packet(uint64_t seq,double source,double value,double until){
 std::ofstream f(std::getenv("GR00T_TASK_GRIPPER_COMMAND"),std::ios::binary|std::ios::trunc);
 f.write("GRTGRIP1",8);f.write(reinterpret_cast<char*>(&seq),8);
 f.write(reinterpret_cast<char*>(&source),8);f.write(reinterpret_cast<char*>(&value),8);f.write(reinterpret_cast<char*>(&until),8);
}
int main(int argc,char**argv){
 if(argc!=3)return 2;signal(SIGINT,interrupted);
 mjModel* m=mj_loadModel(argv[1],nullptr);if(!m)return 3;mjData* d=mj_makeData(m);
 int jl=mj_name2id(m,mjOBJ_JOINT,"task_left_slide"),jr=mj_name2id(m,mjOBJ_JOINT,"task_right_slide");if(jl<0||jr<0)return 4;
 int ql=m->jnt_qposadr[jl],qr=m->jnt_qposadr[jr],vl=m->jnt_dofadr[jl],vr=m->jnt_dofadr[jr];
 d->time=0;d->qpos[ql]=d->qpos[qr]=.022;d->qvel[vl]=d->qvel[vr]=0;
 std::string kind=argv[2];double source=0,value=.042/.044,until=.4;uint64_t seq=0;
 if(kind=="invalid_low")value=(.002-1e-9)/.044;
 if(kind=="invalid_high")value=(.042+1e-9)/.044;
 if(kind=="nan_packet")value=std::numeric_limits<double>::quiet_NaN();
 if(kind=="inf_packet")value=std::numeric_limits<double>::infinity();
 if(kind=="stale_packet")source=-.026;
 if(kind=="future_packet")source=.026;
 if(kind=="expired_packet")until=-.001;
 if(kind=="overlong_expiry")until=.4000001;
 if(kind=="first_seq_bad")seq=1;
 if(kind=="actual_speed_left")d->qvel[vl]=.2500001;
 if(kind=="actual_speed_right")d->qvel[vr]=-.2500001;
 if(kind=="nonfinite_left")d->qpos[ql]=std::numeric_limits<double>::quiet_NaN();
 if(kind=="nonfinite_right")d->qpos[qr]=std::numeric_limits<double>::infinity();
 if(kind=="nonfinite_velocity")d->qvel[vr]=std::numeric_limits<double>::quiet_NaN();
 if(kind=="invalid_quota"){std::ofstream f(std::getenv("GR00T_TASK_STEP_QUOTA"));f<<"bad\n";}
 int before=0;
 if(kind=="reordered"){
  packet(0,0,value,.4);GQDriverStep(m,d);before=downstream_calls;seq=2;source=d->time;
 }
 double ctrl_before[20];for(int k=0;k<20;++k)ctrl_before[k]=d->ctrl[k];
 bool accepted_before=has_command;uint64_t sequence_before=sequence;
 packet(seq,source,value,until);GQDriverStep(m,d);
 int at_fault=downstream_calls,at_fault_signals=signals;
 double ctrl_change=0;for(int k=0;k<20;++k)ctrl_change=std::max(ctrl_change,std::abs(d->ctrl[k]-ctrl_before[k]));
 bool accepted_at_fault=has_command!=accepted_before||sequence!=sequence_before;
 // Repair the synthetic sensor and message inputs. A latched stop must still
 // prevent downstream execution; input repair is NOT a live-state operation.
 d->qpos[ql]=d->qpos[qr]=.022;d->qvel[vl]=d->qvel[vr]=0;
 {std::ofstream f(std::getenv("GR00T_TASK_STEP_QUOTA"));f<<"500\n";}
 packet(kind=="reordered"?1:0,d->time,.042/.044,d->time+.4);
 for(int k=0;k<3;++k)GQDriverStep(m,d);
 std::cout<<std::setprecision(17)<<"{\"scenario\":\""<<kind<<"\",\"calls_before_fault\":"<<before
  <<",\"calls_at_fault\":"<<at_fault<<",\"signals_at_fault\":"<<at_fault_signals
  <<",\"calls_after_input_repair\":"<<downstream_calls<<",\"signals_after_input_repair\":"<<signals
  <<",\"downstream_calls_after_fault_entry\":"<<downstream_calls-before
  <<",\"max_abs_ctrl_change_at_fault\":"<<ctrl_change<<",\"command_accepted_during_fault_entry\":"<<(accepted_at_fault?"true":"false")
  <<",\"actual_physics_integrations\":0}"<<std::endl;
 mj_deleteData(d);mj_deleteModel(m);return 0;
}
