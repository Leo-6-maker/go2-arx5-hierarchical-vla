// CPU qualification of the exact preloaded guard libraries. The final
// interposed mj_step is a timestamp-only stub, NEVER the MuJoCo integrator.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <signal.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <limits>
#ifdef GQ_BOTTOM_STUB
static int calls=0;
extern "C" int GQBottomCalls(){return calls;}
extern "C" void mj_step(const mjModel*,mjData* d){++calls;d->time+=.002;}
#else
static volatile sig_atomic_t signals=0;
static void interrupted(int){++signals;}
static void packet(uint64_t seq,double source,double value,double until){
 std::ofstream f(std::getenv("GR00T_TASK_GRIPPER_COMMAND"),std::ios::binary|std::ios::trunc);
 f.write("GRTGRIP1",8);f.write(reinterpret_cast<char*>(&seq),8);
 f.write(reinterpret_cast<char*>(&source),8);f.write(reinterpret_cast<char*>(&value),8);f.write(reinterpret_cast<char*>(&until),8);
}
int main(int argc,char**argv){
 if(argc!=4)return 2;signal(SIGINT,interrupted);
 mjModel* m=mj_loadModel(argv[1],nullptr);if(!m)return 3;
 mjData* d=mj_makeData(m);std::ifstream in(argv[2]);int nq,nv,nu;in>>nq>>nv>>nu>>d->time;
 if(nq!=m->nq||nv!=m->nv||nu!=m->nu)return 4;
 for(int k=0;k<nq;++k)in>>d->qpos[k];for(int k=0;k<nv;++k)in>>d->qvel[k];for(int k=0;k<nu;++k)in>>d->ctrl[k];
 if(!in)return 5;mj_forward(m,d);
 int jl=mj_name2id(m,mjOBJ_JOINT,"task_left_slide"),jr=mj_name2id(m,mjOBJ_JOINT,"task_right_slide");
 if(jl<0||jr<0)return 6;
 std::string kind=argv[3];double source=d->time,value=.042/.044,until=d->time+.4;
 if(kind=="close")value=.002/.044;
 if(kind=="invalid_low")value=(.002-1e-9)/.044;
 if(kind=="invalid_high")value=(.042+1e-9)/.044;
 if(kind=="nan_packet")value=std::numeric_limits<double>::quiet_NaN();
 if(kind=="future_packet")source=d->time+.026;
 if(kind=="stale_packet")source=d->time-.026;
 if(kind=="expired_hold")until=d->time+.003;
 if(kind=="actual_speed_left")d->qvel[m->jnt_dofadr[jl]]=.2500001;
 if(kind=="actual_speed_right")d->qvel[m->jnt_dofadr[jr]]=-.2500001;
 if(kind=="outside_range_right")d->qpos[m->jnt_qposadr[jr]]=.0442;
 auto count=reinterpret_cast<int(*)()>(dlsym(RTLD_DEFAULT,"GQBottomCalls"));
 auto outer=reinterpret_cast<const char*(*)()>(dlsym(RTLD_DEFAULT,"WM02OuterNext"));
 auto observer=reinterpret_cast<const char*(*)()>(dlsym(RTLD_DEFAULT,"WM02ObserverNext"));
 if(!count||!outer||!observer||count()!=0)return 7;
 Dl_info info{};if(!dladdr(dlsym(RTLD_DEFAULT,"mj_step"),&info))return 8;
 std::ofstream maps(std::getenv("GQ_LOADED_MAPS"));std::ifstream proc("/proc/self/maps");maps<<proc.rdbuf();maps.close();
 packet(0,source,value,until);
 std::cout<<std::setprecision(17)<<"{\"scenario\":\""<<kind<<"\",\"first_step_library\":\""<<info.dli_fname
   <<"\",\"outer_next\":\""<<outer()<<"\",\"observer_next\":\""<<observer()<<"\",\"calls\":[";
 for(int k=0;k<4;++k){
  if(kind=="reordered"&&k==1)packet(2,d->time,value,until);
  mj_step(m,d);if(k)std::cout<<',';
  std::cout<<"{\"attempt\":"<<k<<",\"signals\":"<<signals<<",\"bottom_stub_calls\":"<<count()<<",\"synthetic_time_s\":"<<d->time<<'}';
 }
 std::cout<<"],\"actual_MuJoCo_integrations\":0,\"controller_or_GUI_started\":false}"<<std::endl;
 mj_deleteData(d);mj_deleteModel(m);return 0;
}
#endif
