"""Append-only read-only driver state API proposal; CPU stubs, never deployed."""
import argparse,json,subprocess
from pathlib import Path
from v91_runtime_audit import sha,write

EXPORT='''
// Read only at the mj_step boundary on the same owning thread. No integration,
// packet acceptance, policy update, internal-reference mutation or allocation.
extern "C" int GQReadReferenceStateV1(double* values,uint64_t* counters,uint32_t* flags) {
 if(!values || !counters || !flags)return 0;
 values[0]=target[0];values[1]=target[1];values[2]=opening;values[3]=expiry;
 counters[0]=sequence;counters[1]=steps;
 flags[0]=(initialized?1u:0u)|(has_command?2u:0u)|(gq_fault_latched?4u:0u);
 return 1;
}
'''

HARNESS=r'''
#include <mujoco/mujoco.h>
#include <dlfcn.h>
#include <signal.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cassert>
static int calls=0,signals=0;
static void stub(const mjModel*,mjData*d){++calls;d->time+=.002;}
static void* next(void*,const char*n){return std::strcmp(n,"mj_step")==0?reinterpret_cast<void*>(&stub):nullptr;}
#define dlsym next
#define mj_step GQDriverStep
#include GQ_DRIVER_SOURCE
#undef mj_step
#undef dlsym
static void signal_return(int){++signals;}
static void packet(uint64_t seq,double t,double q){
 std::ofstream f(std::getenv("GR00T_TASK_GRIPPER_COMMAND"),std::ios::binary|std::ios::trunc);
 double until=t+.4;f.write("GRTGRIP1",8);f.write((char*)&seq,8);f.write((char*)&t,8);f.write((char*)&q,8);f.write((char*)&until,8);
}
static void inspect(const mjData*d){
 double q[41],v[38],u[20],time=d->time;std::memcpy(q,d->qpos,sizeof(q));std::memcpy(v,d->qvel,sizeof(v));std::memcpy(u,d->ctrl,sizeof(u));
 int count=calls,sig=signals;double left=target[0],right=target[1],opening_before=opening,expiry_before=expiry;uint64_t seq=sequence,step=steps;
 for(int k=0;k<100;++k){double value[4];uint64_t counters[2];uint32_t flags[1];assert(GQReadReferenceStateV1(value,counters,flags)==1);
  assert(value[0]==left && value[1]==right && value[2]==opening_before && value[3]==expiry_before);
  assert(counters[0]==seq && counters[1]==step);assert(flags[0]==((initialized?1u:0u)|(has_command?2u:0u)|(gq_fault_latched?4u:0u)));
 }
 assert(calls==count && signals==sig && d->time==time && steps==step && sequence==seq);
 assert(!std::memcmp(q,d->qpos,sizeof(q))&&!std::memcmp(v,d->qvel,sizeof(v))&&!std::memcmp(u,d->ctrl,sizeof(u)));
 assert(GQReadReferenceStateV1(nullptr,nullptr,nullptr)==0);
}
int main(int argc,char**argv){
 assert(argc==2);signal(SIGINT,signal_return);auto*m=mj_loadModel(argv[1],nullptr);assert(m);auto*d=mj_makeData(m);
 auto jl=mj_name2id(m,mjOBJ_JOINT,"task_left_slide"),jr=mj_name2id(m,mjOBJ_JOINT,"task_right_slide");
 d->qpos[m->jnt_qposadr[jl]]=d->qpos[m->jnt_qposadr[jr]]=.022;inspect(d);
 for(int k=0;k<25;++k){packet(k,d->time,(.044-.002)/.044);GQDriverStep(m,d);inspect(d);}
 assert(calls==25 && !gq_fault_latched);
 packet(25,d->time,.043/.044);GQDriverStep(m,d);inspect(d);assert(calls==25 && signals==1 && gq_fault_latched);
 std::cout<<"{\"snapshots\":2700,\"same_thread_readonly\":true,\"fault_flag_observed\":true,\"actual_physics_integrations\":0}"<<std::endl;
 mj_deleteData(d);mj_deleteModel(m);
}
'''


def run(root):
    from gq_stop_latch_prepare import setup_case
    output=root/'GQ/REFERENCE_TELEMETRY_CPU_01';assert not output.exists();output.mkdir(mode=0o700)
    old=root/'GQ/STOP_LATCH_PREPARATION_02';p=json.loads((old/'ACTUAL.json').read_bytes())
    build=json.loads((root/'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes());command=build['command']
    includes=[x for x in command if x.startswith('-I')];rpaths=[x for x in command if x.startswith('-Wl,-rpath,')]
    original=root/'GQ/G40_BUILD_BINDING_01/task_actuation.cpp'
    links=[x for x in command if x.endswith('.so')and x!=str(original.with_suffix('.so'))]
    harness=output/'HARNESS.private.cpp';harness.write_text(HARNESS);results={}
    model=Path('/var/tmp/sla-v6-core-uid2009-owned-20261118/sla-core-hopper-v1-geometries-20261121-01/population/CHV1-VAL-F1-G00/SCENE.private.mjb')
    for name in ('G40_STOP_LATCH','G60_STOP_LATCH'):
        source=old/name/'task_actuation.cpp';assert sha(source)==p['variants'][name]['source_SHA256']
        directory=output/name;directory.mkdir();new=directory/'task_actuation.cpp';new.write_text(source.read_text()+EXPORT)
        assert new.read_text()[:-len(EXPORT)]==source.read_text()
        library=directory/'task_actuation.so'
        argv=[str(new)if x==str(original)else str(library)if x==str(original.with_suffix('.so'))else x for x in command]
        v=subprocess.run(argv,capture_output=True,text=True,timeout=120);assert v.returncode==0,v.stderr
        program=directory/'readonly_cpu';argv=['g++','-std=c++17','-O2',*includes,'-DGQ_DRIVER_SOURCE="'+str(new)+'"',str(harness),*links,*rpaths,'-ldl','-o',str(program)]
        v=subprocess.run(argv,capture_output=True,text=True,timeout=120);assert v.returncode==0,v.stderr
        env=setup_case(directory/'case');v=subprocess.run([str(program),str(model)],env=env,capture_output=True,text=True,timeout=30)
        assert v.returncode==0,(v.returncode,v.stderr)
        result=json.loads(v.stdout);assert result['snapshots']==2700 and result['actual_physics_integrations']==0
        results[name]=dict(baseline_source_SHA256=sha(source),baseline_body_exact_unchanged=True,proposal_source_SHA256=sha(new),proposal_library_SHA256=sha(library),CPU=result)
    write(output/'ACTUAL.json',dict(status='APPEND_ONLY_SAME_THREAD_READONLY_INTERNAL_REFERENCE_API_CPU_PASS_NOT_NATIVE_DEPLOYED',
        variants=results,API='GQReadReferenceStateV1(values4,counters2,flags1)',
        exposes=['left_internal_reference','right_internal_reference','opening_command_fraction','expiry_native_s','sequence','actual_step_counter','initialized_hascommand_fault_flags'],
        single_owner_mj_step_boundary_only_not_cross_thread_snapshot=True,
        no_control_or_packet_or_physics_write_from_read_API=True,normal_fault_control_body_source_exact_unchanged=True,
        old_R2_STOP_qualification_not_automatically_transferred_to_new_ELF=True,
        original_R2_libraries_not_replaced=True,defaultG40_unchanged=True,
        direct_WBC_selected_policy_reference_still_not_observed=True,native_STOPlive_integration_and_new_contract_needed_before_use=True,
        source_SHA256=sha(Path(__file__)),new_model_calls=0,optimizer_updates=0,new_native_starts=0,physics_ticks=0))
    print('GQ_READONLY_INTERNAL_REFERENCE_EXPORT_CPU_PASS_NOT_DEPLOYED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(**vars(p.parse_args()))
