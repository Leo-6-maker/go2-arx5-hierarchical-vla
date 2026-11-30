// Read-only pre/post step observation. No signal installation, state/control
// mutation, reference installation, inhibition or physics replacement.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <signal.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <time.h>
#pragma pack(push,1)
struct Event {
 char magic[8];uint32_t kind,version;uint64_t call;double native_time;
 uint64_t monotonic_ns,tid,actual_steps,handler,signal_flags;
 double q[41],v[38],u[20];
};
#pragma pack(pop)
static_assert(sizeof(Event)==864);
static int file=-1;
static std::atomic<uint64_t> calls{0},steps{0};
static uintptr_t last_handler=0;
static void record(const mjModel* m,const mjData* d,uint32_t kind,uint64_t call){
 if(m->nq!=41||m->nv!=38||m->nu!=20)std::abort();
 if(file<0){const char* path=std::getenv("GQ_STEP_TRACE");if(!path)std::abort();
  file=::open(path,O_WRONLY|O_APPEND|O_CREAT|O_EXCL,0600);if(file<0)std::abort();}
 struct sigaction action{};if(sigaction(SIGINT,nullptr,&action)!=0)std::abort();
 auto pointer=(action.sa_flags&SA_SIGINFO)?reinterpret_cast<uintptr_t>(action.sa_sigaction):reinterpret_cast<uintptr_t>(action.sa_handler);
 if(pointer!=last_handler||call==1||steps.load()==5703){
  const char* path=std::getenv("GQ_SIGNAL_IDENTITY");if(!path)std::abort();
  FILE* out=std::fopen(path,"a");if(!out)std::abort();Dl_info info{};dladdr(reinterpret_cast<void*>(pointer),&info);
  std::fprintf(out,"%llu\t%u\t%.17g\t%llu\t%llu\t%s\t%s\t%llu\n",
   (unsigned long long)call,kind,d->time,(unsigned long long)pointer,(unsigned long long)action.sa_flags,
   info.dli_fname?info.dli_fname:"UNKNOWN",info.dli_sname?info.dli_sname:"UNKNOWN",
   (unsigned long long)(pointer-reinterpret_cast<uintptr_t>(info.dli_fbase)));
  if(std::fclose(out)!=0)std::abort();last_handler=pointer;
 }
 Event e{};std::memcpy(e.magic,"GQSTEP01",8);e.kind=kind;e.version=1;e.call=call;e.native_time=d->time;
 timespec t{};if(clock_gettime(CLOCK_MONOTONIC,&t)!=0)std::abort();
 e.monotonic_ns=uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;e.tid=syscall(SYS_gettid);
 e.actual_steps=steps.load();e.handler=pointer;e.signal_flags=action.sa_flags;
 std::memcpy(e.q,d->qpos,sizeof(e.q));std::memcpy(e.v,d->qvel,sizeof(e.v));std::memcpy(e.u,d->ctrl,sizeof(e.u));
 if(::write(file,&e,sizeof(e))!=sizeof(e))std::abort();
}
extern "C" void mj_step(const mjModel* m,mjData* d){
 using Step=void(*)(const mjModel*,mjData*);static auto next=reinterpret_cast<Step>(dlsym(RTLD_NEXT,"mj_step"));
 if(!next)std::abort();const uint64_t call=++calls;const double before=d->time;
 record(m,d,0,call);next(m,d);
 if(d->time>before)++steps;
 record(m,d,1,call);
}
extern "C" const char* GQReadOnlyObserverNext(){Dl_info info{};return dladdr(dlsym(RTLD_NEXT,"mj_step"),&info)?info.dli_fname:nullptr;}
