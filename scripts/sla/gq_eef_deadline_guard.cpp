// Isolated proposal: synchronously inhibit integration on whole-reference expiry.
// No gains, model parameters, joint/force/contact guards or WBC code change.
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <signal.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>

#pragma pack(push,1)
struct Deadline {char magic[8];uint64_t token,sequence;double source,expiry;};
#pragma pack(pop)
static_assert(sizeof(Deadline)==40);
static bool armed=false,latched=false,have=false;
static Deadline accepted{};
static uint64_t attempts=0;
static void stop(const char*reason){
 if(!latched){
  latched=true;
  if(const char*p=std::getenv("GQ_EEF_EXPIRY_ERROR")){
   FILE*f=std::fopen(p,"a");if(!f)std::abort();std::fprintf(f,"%s\n",reason);if(std::fclose(f)!=0)std::abort();
  }
  raise(SIGINT);
 }
}
extern "C" int GQReadWholeReferenceDeadlineV1(double*v,uint64_t*c,uint32_t*f){
 if(!v||!c||!f)return 0;
 v[0]=accepted.source;v[1]=accepted.expiry;c[0]=accepted.sequence;c[1]=attempts;
 *f=(armed?1u:0u)|(have?2u:0u)|(latched?4u:0u);return 1;
}
extern "C" void mj_step(const mjModel*m,mjData*d){
 using Step=void(*)(const mjModel*,mjData*);
 static auto next=reinterpret_cast<Step>(dlsym(RTLD_NEXT,"mj_step"));if(!next)std::abort();
 ++attempts;if(latched)return;
 const char*marker=std::getenv("GQ_EEF_EXPIRY_ARMED");
 if(!marker){next(m,d);return;} // Other immutable runtime variants remain unaffected.
 if(!armed&&access(marker,F_OK)==0)armed=true;
 if(!armed){next(m,d);return;}
 const char*path=std::getenv("GQ_EEF_EXPIRY_PACKET");const char*key=std::getenv("GQ_EEF_EXPIRY_TOKEN");
 if(!path||!key){stop("EEF_DEADLINE_CONFIGURATION_MISSING");return;}
 char*end=nullptr;const auto token=std::strtoull(key,&end,10);
 if(!end||*end||end==key){stop("EEF_DEADLINE_TOKEN_INVALID");return;}
 Deadline packet{};FILE*f=std::fopen(path,"rb");
 if(!f){stop("EEF_DEADLINE_PACKET_MISSING");return;}
 const bool exact=std::fread(&packet,1,sizeof(packet),f)==sizeof(packet)&&std::fgetc(f)==EOF;
 const int closed=std::fclose(f);
 if(!exact||closed||std::memcmp(packet.magic,"GQEEF001",8)||packet.token!=token){stop("EEF_DEADLINE_PACKET_INVALID");return;}
 if(!std::isfinite(packet.source)||!std::isfinite(packet.expiry)||packet.source>d->time+1e-8||
    std::abs((packet.expiry-packet.source)-.4)>1e-10){stop("EEF_DEADLINE_CLOCK_INVALID");return;}
 if(have&&(packet.sequence<accepted.sequence||packet.source<accepted.source||
   (packet.sequence==accepted.sequence&&std::memcmp(&packet,&accepted,sizeof(packet))))){stop("EEF_DEADLINE_REORDERED_OR_MUTATED");return;}
 if(d->time>=packet.expiry){stop("EEF_WHOLE_REFERENCE_EXPIRED");return;}
 accepted=packet;have=true;next(m,d);
}
