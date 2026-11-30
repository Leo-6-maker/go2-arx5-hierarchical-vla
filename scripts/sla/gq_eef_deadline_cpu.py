"""Build isolated deadline wrapper and exercise before a nonintegrating stub."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path


def run(root,source):
    out=root/'GQ/EEF_DEADLINE_GUARD_CPU_01';assert not out.exists();out.mkdir(mode=0o700)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    build=json.loads((root/'GQ/G40_BUILD_BINDING_01/ACTUAL.json').read_bytes())
    includes=[x for x in build['command']if x.startswith('-I')]
    mj=next(x for x in build['command']if x.endswith('/libmujoco.so'))
    rpath=[x for x in build['command']if x.startswith('-Wl,-rpath,')]
    guard=out/'eef_deadline_guard.so';bottom=out/'bottom_stub.so';harness=out/'eef_deadline_cpu'
    cpp=source/'gq_eef_deadline_guard.cpp';test=source/'gq_eef_deadline_cpu_harness.cpp'
    commands=[['g++','-std=c++17','-O2','-shared','-fPIC',*includes,str(cpp),'-ldl','-o',str(guard)],
        ['g++','-std=c++17','-O2','-shared','-fPIC','-DGQ_BOTTOM_STUB',*includes,str(test),'-o',str(bottom)],
        ['g++','-std=c++17','-O2',*includes,str(test),mj,*rpath,'-ldl','-o',str(harness)]]
    for i,cmd in enumerate(commands):
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
        (out/f'BUILD{i}.log').write_text(p.stdout+p.stderr);assert p.returncode==0,p.stderr
    case=json.loads((root/'GQ_GOVERNOR_NATIVE_01/cases/GQ-G40-GOVERNOR-API-01/EXECUTION_SPEC.json').read_bytes())
    results={}
    for mode in ['unarmed','normal','renew','expired','natural_expiry','future','bad_duration','nan','wrong_token','truncated','missing','same_sequence_mutation','reordered','sticky_after_expiry']:
        p=out/mode;p.mkdir(mode=0o700)
        env=dict(os.environ,LD_PRELOAD=str(guard)+':'+str(bottom),GQ_EEF_EXPIRY_ARMED=str(p/'armed'),
            GQ_EEF_EXPIRY_PACKET=str(p/'deadline.bin'),GQ_EEF_EXPIRY_TOKEN='123',GQ_EEF_EXPIRY_ERROR=str(p/'error'))
        actual=subprocess.run([str(harness),case['model_path'],mode],env=env,capture_output=True,text=True,timeout=30)
        assert actual.returncode==0,(mode,actual.stderr)
        row=json.loads(actual.stdout);row['errors']=(p/'error').read_text().splitlines()if(p/'error').exists()else[]
        assert row['actual_physics_integrations']==0
        if mode in ['unarmed','normal','renew']:assert row['stub_calls']==4 and row['signals']==0
        elif mode in ['same_sequence_mutation','reordered']:assert row['stub_calls']==2 and row['signals']==1 and row['flags']&4
        elif mode=='natural_expiry':assert row['stub_calls']==200 and row['signals']==1 and row['unchanged_fault_attempts']==4
        else:assert row['stub_calls']==0 and row['signals']==1 and row['unchanged_fault_attempts']==4
        results[mode]=row
    result=dict(status='ISOLATED_WHOLE_REFERENCE_DEADLINE_WRAPPER14_CPU_STUB_CASES_PASS_NOT_CHAIN_OR_NATIVE',
        guard_source_SHA256=sha(cpp),guard_library_SHA256=sha(guard),harness_SHA256=sha(test),
        whole_reference_expiry_s=.4,normal_downstream_parity=True,synchronous_return_before_downstream_at_expiry=True,
        fault_latched_even_after_deadline_refresh_or_marker_removal=True,results=results,
        existing_driver_observer_WBC_not_modified=True,not_deployed=True,
        real_full_guard_chain_CPU_binding='PENDING',typed_native_expiry_fault_clock='PENDING',
        actual_physics_ticks=0,new_native_starts=0,new_model_calls=0,new_optimizer_updates=0)
    (out/'ACTUAL.json').open('x').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='results'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('source',type=Path);a=p.parse_args();run(a.root,a.source)
