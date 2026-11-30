// Explicit timestamp-only downstream stub: zero real MuJoCo integrations.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <signal.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <limits>
#include <unistd.h>
#ifdef GQ_BOTTOM_STUB
static int calls=0;
extern "C" int GQBottomCalls(){return calls;}
extern "C" void mj_step(const mjModel*,mjData*d){++calls;d->time+=.002;}
#else
#pragma pack(push,1)
struct Deadline {char magic[8];uint64_t token,sequence;double source,expiry;};
#pragma pack(pop)
static volatile sig_atomic_t signals=0;
static void interrupted(int){++signals;}
static void write_packet(const Deadline&p,int bytes=40){std::ofstream f(std::getenv("GQ_EEF_EXPIRY_PACKET"),std::ios::binary|std::ios::trunc);f.write(reinterpret_cast<const char*>(&p),bytes);}
int main(int argc,char**argv){
 if(argc!=3)return 2;signal(SIGINT,interrupted);
 mjModel*m=mj_loadModel(argv[1],nullptr);if(!m)return 3;mjData*d=mj_makeData(m);
 auto count=reinterpret_cast<int(*)()>(dlsym(RTLD_DEFAULT,"GQBottomCalls"));
 auto read=reinterpret_cast<int(*)(double*,uint64_t*,uint32_t*)>(dlsym(RTLD_DEFAULT,"GQReadWholeReferenceDeadlineV1"));
 if(!count||!read)return 4;
 d->time=12.;std::string mode=argv[2];Deadline p{};std::memcpy(p.magic,"GQEEF001",8);p.token=123;p.sequence=1;p.source=d->time;p.expiry=p.source+.4;
 bool arm=mode!="unarmed";if(arm){std::ofstream marker(std::getenv("GQ_EEF_EXPIRY_ARMED"));marker<<"CPU_ONLY\n";}
 if(mode=="expired"){p.source-=.401;p.expiry=p.source+.4;}
 if(mode=="future")p.source+=.002;
 if(mode=="future")p.expiry=p.source+.4;
 if(mode=="bad_duration")p.expiry+=.001;
 if(mode=="nan")p.source=std::numeric_limits<double>::quiet_NaN();
 if(mode=="wrong_token")p.token=124;
 write_packet(p,mode=="truncated"?39:40);
 if(mode=="missing")unlink(std::getenv("GQ_EEF_EXPIRY_PACKET"));
 int n=mode=="natural_expiry"?204:4;int unchanged_faults=0;
 for(int i=0;i<n;++i){
  if(i==2&&(mode=="renew"||mode=="same_sequence_mutation"||mode=="reordered")){
   if(mode=="renew")++p.sequence;if(mode=="reordered")p.sequence=0;p.source=d->time;p.expiry=p.source+.4;write_packet(p);
  }
  if(i==2&&mode=="sticky_after_expiry"){
   unlink(std::getenv("GQ_EEF_EXPIRY_ARMED"));p.sequence=2;p.source=d->time;p.expiry=p.source+.4;write_packet(p);
  }
  if(i==0&&mode=="sticky_after_expiry"){p.source=d->time-.401;p.expiry=p.source+.4;write_packet(p);}
  auto before=count();double t=d->time;
  mj_step(m,d);
  if(count()==before){if(d->time!=t)return 5;++unchanged_faults;}
 }
 double v[2];uint64_t c[2];uint32_t flags=0;if(read(v,c,&flags)!=1)return 6;
 std::cout<<std::setprecision(17)<<"{\"scenario\":\""<<mode<<"\",\"attempts\":"<<n<<",\"stub_calls\":"<<count()
  <<",\"signals\":"<<signals<<",\"flags\":"<<flags<<",\"unchanged_fault_attempts\":"<<unchanged_faults<<",\"final_synthetic_time\":"<<d->time
  <<",\"actual_physics_integrations\":0}"<<std::endl;
 mj_deleteData(d);mj_deleteModel(m);return 0;
}
#endif
