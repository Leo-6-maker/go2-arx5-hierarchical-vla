// CPU-only source-bound driver invocation. The downstream step is a stub:
// it advances a synthetic timestamp and NEVER calls MuJoCo integration.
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
#include <sstream>
static int downstream_calls=0, signals=0;
static void synthetic_step(const mjModel*,mjData* d){++downstream_calls;d->time+=.002;}
static void* cpu_next(void*,const char* name){return std::strcmp(name,"mj_step")==0?reinterpret_cast<void*>(&synthetic_step):nullptr;}
#define dlsym cpu_next
#define mj_step GQDriverStep
#include GQ_DRIVER_SOURCE
#undef mj_step
#undef dlsym
static void interrupted(int){++signals;}
static std::string number(double x){if(!std::isfinite(x))return "null";std::ostringstream out;out<<std::setprecision(17)<<x;return out.str();}
static void packet(const char* path,uint64_t seq,double source,double value,double until){
 std::ofstream f(path,std::ios::binary|std::ios::trunc);f.write("GRTGRIP1",8);
 f.write(reinterpret_cast<const char*>(&seq),8);f.write(reinterpret_cast<const char*>(&source),8);
 f.write(reinterpret_cast<const char*>(&value),8);f.write(reinterpret_cast<const char*>(&until),8);
}
int main(int argc,char**argv){
 if(argc!=3)return 2;signal(SIGINT,interrupted);
 mjModel* m=mj_loadModel(argv[1],nullptr);if(!m)return 3;
 mjData* d=mj_makeData(m);d->time=0.;
 int jl=mj_name2id(m,mjOBJ_JOINT,"task_left_slide"),jr=mj_name2id(m,mjOBJ_JOINT,"task_right_slide");
 if(jl<0||jr<0)return 4;
 int ql=m->jnt_qposadr[jl],qr=m->jnt_qposadr[jr],vl=m->jnt_dofadr[jl],vr=m->jnt_dofadr[jr];
 d->qpos[ql]=d->qpos[qr]=.022;d->qvel[vl]=d->qvel[vr]=0.;
 const char* file=std::getenv("GR00T_TASK_GRIPPER_COMMAND");std::string kind=argv[2];
 double value=.042/.044,until=.4,source=0.;int count=25;
 if(kind=="close")value=.002/.044;
 if(kind=="outside_low")value=(.002-1e-9)/.044;
 if(kind=="outside_high")value=(.042+1e-9)/.044;
 if(kind=="nan_packet")value=std::numeric_limits<double>::quiet_NaN();
 if(kind=="inf_packet")value=std::numeric_limits<double>::infinity();
 if(kind=="stale_packet")source=-.026;
 if(kind=="future_packet")source=.026;
 if(kind=="expired_packet")until=-.001;
 if(kind=="expired_hold")until=.01;
 if(kind=="actual_speed_left")d->qvel[vl]=.2500001;
 if(kind=="actual_speed_right")d->qvel[vr]=-.2500001;
 if(kind=="nonfinite_left")d->qpos[ql]=std::numeric_limits<double>::quiet_NaN();
 if(kind=="nonfinite_right")d->qpos[qr]=std::numeric_limits<double>::infinity();
 if(kind=="outside_actual_right")d->qpos[qr]=.0440001;
 packet(file,0,source,value,until);
 double first=0.;
 for(int i=0;i<count;++i){
  if(kind=="reordered"&&i==1)packet(file,2,d->time,value,.4);
  GQDriverStep(m,d);if(i==0)first=target[0];if(signals)break;
 }
 std::cout<<std::setprecision(17)<<"{\"scenario\":\""<<kind<<"\",\"signals\":"<<signals
  <<",\"stub_downstream_calls\":"<<downstream_calls<<",\"synthetic_time_s\":"<<d->time
  <<",\"left_target_m\":"<<number(target[0])<<",\"right_target_m\":"<<number(target[1])
  <<",\"first_left_target_m\":"<<number(first)<<",\"left_ctrl_N\":"<<number(d->ctrl[18])
  <<",\"right_ctrl_N\":"<<number(d->ctrl[19])<<",\"actual_physics_integrations\":0}"<<std::endl;
 mj_deleteData(d);mj_deleteModel(m);return 0;
}
